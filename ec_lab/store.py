"""分片存储层。

磁盘布局 (每个 node 一个目录, 每个 epoch 一层子目录):
  <root>/node<N>/v<epoch>/o<object>_s<shard>.ec   分片文件
  <root>/o<object>.manifest.json                  对象清单 (含当前版本指针)

分片文件格式 (固定 47 字节头 + 负载):
  magic(4)=ECLF | version(2) | object(4) | epoch(8) | shard(2)
  | k(2) | m(2) | payload_len(8) | checksum(32, 负载的 SHA-256)
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
from dataclasses import dataclass, field

from . import rs

MAGIC = b"ECLF"
# 大端 (网络字节序), 无对齐填充
# 字段顺序: magic4 version2 object4 epoch8 shard2 k2 m2 len8 checksum32
HEADER_FMT = ">4sHIQHHHQ32s"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
_FIELD_WIDTHS = [4, 2, 4, 8, 2, 2, 2, 8, 32]
assert HEADER_SIZE == sum(_FIELD_WIDTHS) == 64


class StoreError(Exception):
    """存储层基础异常。"""


class VersionMismatchError(StoreError):
    """读到的分片属于旧 epoch, 与清单当前版本不符 (版本防混)。"""


class ChecksumMismatchError(StoreError):
    """分片负载校验和不通过 (片损坏)。"""


class ShardOfflineError(StoreError):
    """承载该分片的节点处于离线状态。"""


def shard_checksum(payload: bytes) -> bytes:
    return hashlib.sha256(payload).digest()


def pack_header(version: int, object_id: int, epoch: int, shard: int,
                k: int, m: int, payload_len: int, checksum: bytes) -> bytes:
    return struct.pack(
        HEADER_FMT, MAGIC, version, object_id, epoch, shard,
        k, m, payload_len, checksum,
    )

def unpack_header(blob: bytes) -> tuple[int, int, int, int, int, int, int, bytes]:
    if len(blob) < HEADER_SIZE or blob[:4] != MAGIC:
        raise StoreError("bad shard header")
    _, version, object_id, epoch, shard, k, m, payload_len, checksum = \
        struct.unpack(HEADER_FMT, blob[:HEADER_SIZE])
    return version, object_id, epoch, shard, k, m, payload_len, checksum


@dataclass
class IOCounters:
    """按字节统计的真实存储 I/O (负载字节; 头部只计元数据 I/O)。"""
    payload_read: int = 0
    payload_write: int = 0
    meta_read: int = 0
    meta_write: int = 0

    def snapshot(self) -> "IOCounters":
        return IOCounters(self.payload_read, self.payload_write,
                          self.meta_read, self.meta_write)

    def diff(self, base: "IOCounters") -> "IOCounters":
        return IOCounters(
            self.payload_read - base.payload_read,
            self.payload_write - base.payload_write,
            self.meta_read - base.meta_read,
            self.meta_write - base.meta_write,
        )

    def as_dict(self) -> dict[str, int]:
        return {
            "payload_read": self.payload_read,
            "payload_write": self.payload_write,
            "meta_read": self.meta_read,
            "meta_write": self.meta_write,
        }


@dataclass
class Manifest:
    object_id: int
    epoch: int
    k: int
    m: int
    shard_len: int          # 每片长度 (含零填充)
    data_len: int           # 原始对象字节数
    checksum: str           # 整对象 (原始数据) 的 SHA-256 hex
    shards: list[int] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(self.__dict__, indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "Manifest":
        return cls(**json.loads(text))


class ShardStore:
    """k+m 个节点各放一个片; 支持离线、损坏注入、临时写与版本校验。"""

    def __init__(self, root: str, k: int, m: int):
        self.root = root
        self.k = k
        self.m = m
        self.n = k + m
        self.offline: set[int] = set()
        self.io = IOCounters()
        os.makedirs(root, exist_ok=True)
        for node in range(self.n):
            os.makedirs(os.path.join(root, f"node{node}"), exist_ok=True)

    # ---------- 路径 ----------
    def _node_dir(self, node: int) -> str:
        return os.path.join(self.root, f"node{node}")

    def _epoch_dir(self, node: int, epoch: int) -> str:
        return os.path.join(self._node_dir(node), f"v{epoch}")

    def shard_path(self, object_id: int, epoch: int, shard: int) -> str:
        return os.path.join(
            self._epoch_dir(shard, epoch), f"o{object_id}_s{shard}.ec")

    def tmp_path(self, object_id: int, epoch: int, shard: int) -> str:
        return os.path.join(
            self._epoch_dir(shard, epoch), f"o{object_id}_s{shard}.tmp")

    def manifest_path(self, object_id: int) -> str:
        return os.path.join(self.root, f"o{object_id}.manifest.json")

    # ---------- 清单 ----------
    def write_manifest(self, manifest: Manifest) -> None:
        path = self.manifest_path(manifest.object_id)
        data = manifest.to_json().encode()
        with open(path, "wb") as fh:
            fh.write(data)
        self.io.meta_write += len(data)

    def read_manifest(self, object_id: int) -> Manifest:
        path = self.manifest_path(object_id)
        with open(path, "rb") as fh:
            data = fh.read()
        self.io.meta_read += len(data)
        return Manifest.from_json(data.decode())

    # ---------- 分片写 ----------
    def write_shard(self, object_id: int, epoch: int, shard: int,
                    payload: bytes, tmp_suffix: bool = False,
                    auto_commit: bool = True) -> None:
        """写片。

        tmp_suffix=False: 直接写最终文件 (PUT 的常规路径)。
        tmp_suffix=True : 写 .tmp 暂存文件:
          auto_commit=True  -> 写完立即原子 rename (PUT 的两段式路径);
          auto_commit=False -> 只落 tmp, 由调用方显式 commit_tmp
                               (修复路径, 崩溃点精确落在 rename 之前)。
        """
        if shard in self.offline:
            raise ShardOfflineError(f"node{shard} offline")
        header = pack_header(
            1, object_id, epoch, shard, self.k, self.m,
            len(payload), shard_checksum(payload))
        final = self.shard_path(object_id, epoch, shard)
        target = self.tmp_path(object_id, epoch, shard) if tmp_suffix else final
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "wb") as fh:
            fh.write(header + payload)
        self.io.meta_write += HEADER_SIZE
        self.io.payload_write += len(payload)
        if tmp_suffix and auto_commit:
            os.replace(target, final)

    def commit_tmp(self, object_id: int, epoch: int, shard: int) -> None:
        target = self.tmp_path(object_id, epoch, shard)
        final = self.shard_path(object_id, epoch, shard)
        os.replace(target, final)

    # ---------- 分片读 ----------
    def read_shard(self, object_id: int, epoch: int, shard: int,
                   verify_version: bool = True) -> bytes:
        """读片并校验头部版本与负载校验和, 返回负载。

        verify_version=True 时, 若磁盘上的片不属于调用方声明的 epoch
        (典型场景: 后台修复拿着旧 epoch 读到了新版本片), 直接拒绝。
        """
        if shard in self.offline:
            raise ShardOfflineError(f"node{shard} offline")
        path = self.shard_path(object_id, epoch, shard)
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        with open(path, "rb") as fh:
            blob = fh.read()
        self.io.meta_read += HEADER_SIZE
        header = unpack_header(blob)
        _, _, on_disk_epoch, on_disk_shard, _, _, payload_len, checksum = header
        if on_disk_shard != shard:
            raise StoreError("shard index mismatch in header")
        if verify_version and on_disk_epoch != epoch:
            raise VersionMismatchError(
                f"shard {shard}: requested epoch {epoch}, "
                f"on-disk epoch {on_disk_epoch}")
        payload = blob[HEADER_SIZE:HEADER_SIZE + payload_len]
        if shard_checksum(payload) != checksum:
            raise ChecksumMismatchError(
                f"shard {shard} epoch {epoch} corrupted")
        self.io.payload_read += len(payload)
        return payload

    def probe_shard(self, object_id: int, epoch: int,
                    shard: int) -> str:
        """不产生负载 I/O 的状态探测。

        返回 ok / missing / corrupt / offline / offline_missing:
        离线节点上若片文件仍在, 视为健康离线 (不阻塞其他片修复);
        若片文件缺失或损坏, 节点回归前无法修复 -> offline_missing。
        """
        path = self.shard_path(object_id, epoch, shard)
        if shard in self.offline:
            if not os.path.exists(path):
                return "offline_missing"
            return "offline"
        if not os.path.exists(path):
            return "missing"
        with open(path, "rb") as fh:
            blob = fh.read()
        self.io.meta_read += HEADER_SIZE
        try:
            _, _, on_disk_epoch, on_disk_shard, _, _, payload_len, checksum = \
                unpack_header(blob)
            if on_disk_shard != shard or on_disk_epoch != epoch:
                return "corrupt"
            payload = blob[HEADER_SIZE:HEADER_SIZE + payload_len]
            if shard_checksum(payload) != checksum:
                return "corrupt"
        except StoreError:
            return "corrupt"
        return "ok"

    # ---------- 故障注入 ----------
    def take_node_offline(self, node: int) -> None:
        self.offline.add(node)

    def bring_node_online(self, node: int) -> None:
        self.offline.discard(node)

    def corrupt_shard(self, object_id: int, epoch: int, shard: int,
                      n_bytes: int = 7) -> None:
        """翻转片负载中的若干字节 (头部校验和随后必然不通过)。"""
        path = self.shard_path(object_id, epoch, shard)
        with open(path, "r+b") as fh:
            blob = bytearray(fh.read())
            for offset in range(HEADER_SIZE,
                              min(HEADER_SIZE + n_bytes, len(blob))):
                blob[offset] ^= 0xFF
            fh.seek(0)
            fh.write(blob)

    def delete_shard(self, object_id: int, epoch: int, shard: int) -> None:
        path = self.shard_path(object_id, epoch, shard)
        if os.path.exists(path):
            os.remove(path)

    def has_tmp(self, object_id: int, epoch: int, shard: int) -> bool:
        return os.path.exists(self.tmp_path(object_id, epoch, shard))

    # ---------- 对象级操作 ----------
    def put(self, object_id: int, payload: bytes, epoch: int) -> Manifest:
        """整对象写入: 零填充对齐 -> RS 编码 -> 逐片原子写 -> 清单切换。"""
        shard_len = (len(payload) + self.k - 1) // self.k
        padded = payload + b"\x00" * (shard_len * self.k - len(payload))
        data_shards = [padded[i * shard_len:(i + 1) * shard_len]
                       for i in range(self.k)]
        parity = rs.encode(data_shards, self.m)
        all_shards = data_shards + parity
        for shard, piece in enumerate(all_shards):
            self.write_shard(object_id, epoch, shard, piece, tmp_suffix=True)
        manifest = Manifest(
            object_id=object_id, epoch=epoch, k=self.k, m=self.m,
            shard_len=shard_len, data_len=len(payload),
            checksum=hashlib.sha256(payload).hexdigest(),
            shards=list(range(self.n)))
        self.write_manifest(manifest)
        return manifest

    def get(self, object_id: int,
            expected_epoch: int | None = None) -> tuple[bytes, Manifest]:
        """读请求: 版本校验 -> 取任意 k 片 -> RS 解码 -> 整对象校验和。

        任一分片版本不符或损坏都直接报错, 绝不静默拼出混版本对象。
        """
        manifest = self.read_manifest(object_id)
        if expected_epoch is not None and manifest.epoch != expected_epoch:
            raise VersionMismatchError(
                f"object epoch {manifest.epoch} != expected {expected_epoch}")
        available: dict[int, bytes] = {}
        for shard in range(self.n):
            try:
                available[shard] = self.read_shard(
                    object_id, manifest.epoch, shard)
            except (ShardOfflineError, ChecksumMismatchError,
                    VersionMismatchError, FileNotFoundError, StoreError):
                continue
            if len(available) == self.k:
                break
        if len(available) < self.k:
            raise StoreError(
                f"only {len(available)} healthy shards, need {self.k}")
        rebuilt = rs.reconstruct(available, self.k, self.m,
                                 set(range(self.k)))
        padded = b"".join(rebuilt[i] for i in range(self.k))
        payload = padded[:manifest.data_len]
        digest = hashlib.sha256(payload).hexdigest()
        if digest != manifest.checksum:
            raise ChecksumMismatchError(
                "reconstructed object checksum mismatch")
        return payload, manifest
