"""后台修复引擎。

核心问题: 修复是多轮 I/O 的长事务, 期间前台可能覆盖同一对象,
后台陆续读到的片可能分属不同 epoch。两种覆盖语义:

  RESTART_ON_OVERWRITE (fence):
      覆盖即令旧 epoch 修复失效, worker 入口版本闸 + 分片版本头双重拦截,
      旧修复中止, 由新 epoch 的修复重新开始。

  PRESERVE_READABILITY (版本保留):
      覆盖产生新 epoch, 旧 epoch 分片留在磁盘; 清单只指向新版本。
      旧修复的读请求若撞上新版本片会抛 VersionMismatchError,
      supervisor 按新清单重新派发, 修复始终围绕清单当前版本收敛。
"""

from __future__ import annotations

import enum
import os
from dataclasses import dataclass, field

from . import rs
from .store import (
    ChecksumMismatchError,
    IOCounters,
    ShardOfflineError,
    ShardStore,
    StoreError,
    VersionMismatchError,
)


class ConflictPolicy(enum.Enum):
    RESTART_ON_OVERWRITE = "restart_on_overwrite"
    PRESERVE_READABILITY = "preserve_readability"


class RepairWorkerError(StoreError):
    """修复 worker 基础异常。"""


class RepairWorkerCrash(RepairWorkerError):
    """模拟重建进程退出 (tmp 片保留在磁盘上)。"""


class RepairFenced(RepairWorkerError):
    """旧 epoch 修复被版本闸拦下。"""


class RepairBlocked(RepairWorkerError):
    """目标节点离线, 当前无法写入, 等待节点回归。"""


BARRIERS = ("entry", "after_read", "after_tmp", "after_commit")


class Fault:
    """一次性故障注入规则集合。

    rules: [(barrier, action), ...]; action 为 "crash" 或
    callable(worker)。每条规则在对应屏障只触发一次。
    """

    def __init__(self, rules: list[tuple[str, object]] | None = None):
        self.rules = list(rules or [])

    def trigger(self, barrier: str, worker: "RepairWorker") -> None:
        # 不能边遍历边 pop: 会跳过相邻元素, 使故障在错误的屏障触发
        for idx, (when, action) in enumerate(self.rules):
            if when != barrier:
                continue
            self.rules.pop(idx)
            if action == "crash":
                raise RepairWorkerCrash(
                    f"injected crash at barrier {barrier} "
                    f"(epoch {worker.epoch}, shard set {worker.missing})")
            if callable(action):
                action(worker)
            return


@dataclass
class RepairReport:
    object_id: int
    epoch: int
    policy: str
    status: str                      # completed | fenced | blocked
    missing: list[int]
    recovered: list[int]
    survivors_read: int
    rounds: int = 1
    tmp_cleaned: list[str] = field(default_factory=list)
    redispatches: int = 0
    io: IOCounters = field(default_factory=IOCounters)


class RepairWorker:
    """单轮局部修复: 探测缺失 -> 读 k 个存活片 -> 重建 -> tmp 写 -> 提交。"""

    def __init__(self, store: ShardStore, fault: Fault | None = None):
        self.store = store
        self.fault = fault or Fault()
        self.object_id = -1
        self.epoch = -1
        self.missing: set[int] = set()

    def _clean_stale_tmp(self) -> list[str]:
        cleaned = []
        for shard in range(self.store.n):
            tmp = self.store.tmp_path(self.object_id, self.epoch, shard)
            if os.path.exists(tmp):
                os.remove(tmp)
                cleaned.append(tmp)
        return cleaned

    def run_one(self, object_id: int, epoch: int,
                quarantined: set[int]) -> RepairReport:
        self.object_id = object_id
        self.epoch = epoch
        base = self.store.io.snapshot()

        # 崩溃留下的 tmp 先清理 (tmp 从不参与读, 不会污染存活片集合)
        stale = self._clean_stale_tmp()

        # 屏障 1: 入口版本闸。覆盖后清单 epoch 已变, 旧修复立即失效。
        self.fault.trigger("entry", self)
        manifest = self.store.read_manifest(object_id)
        if manifest.epoch != epoch:
            raise RepairFenced(
                f"repair epoch {epoch} fenced, current epoch "
                f"{manifest.epoch}")

        # 单轮探测确定缺失/损坏/离线集合 (只读元数据 + 校验, 状态分类用)。
        # 离线但健康的片不属待修集合, 不阻塞其他片修复;
        # 离线且缺失/损坏的片在节点回归前无法写入, 才真正阻塞。
        missing: set[int] = set()
        healthy: set[int] = set()
        for shard in quarantined:
            status = self.store.probe_shard(object_id, epoch, shard)
            if status in ("missing", "corrupt", "offline_missing"):
                missing.add(shard)
            elif status == "offline":
                healthy.add(shard)  # 健康离线: 无需修复, 移出隔离集
            else:
                healthy.add(shard)
        quarantined -= healthy  # 健康片移出隔离集, 保证循环可收敛
        offline_targets = {s for s in missing if s in self.store.offline}
        if offline_targets:
            raise RepairBlocked(
                f"target node(s) offline: {sorted(offline_targets)}")
        self.missing = set(missing)
        if not missing:
            return RepairReport(
                object_id, epoch, "", "completed", [], [], 0,
                tmp_cleaned=[os.path.basename(p) for p in stale],
                io=self.store.io.diff(base))

        # 收集任意 k 个健康存活片 (每个片自带 epoch 版本头, 混版本即拒读)
        available: dict[int, bytes] = {}
        for shard in range(self.store.n):
            if shard in missing:
                continue
            try:
                available[shard] = self.store.read_shard(
                    object_id, epoch, shard)
            except (ShardOfflineError, ChecksumMismatchError,
                    VersionMismatchError, FileNotFoundError):
                continue
            if len(available) == self.store.k:
                break
        if len(available) < self.store.k:
            raise RepairBlocked(
                f"only {len(available)} survivors, need {self.store.k}")

        # 屏障 2: 存活片读完、重建前
        self.fault.trigger("after_read", self)
        # 重建后、写回前复核 epoch (fencing token / lease 检查):
        # 覆盖若发生在读片之后, 在此立即暴露, 绝不把旧 epoch 片写回
        current = self.store.read_manifest(object_id)
        if current.epoch != epoch:
            raise VersionMismatchError(
                f"epoch changed during repair: {epoch} -> {current.epoch}")
        rebuilt = rs.reconstruct(available, self.store.k, self.store.m,
                                 missing)

        recovered: list[int] = []
        for shard in sorted(missing):
            # 屏障 3: tmp 写完、rename 前 — 崩溃点, 计入已写字节但不可见
            self.store.write_shard(
                object_id, epoch, shard, rebuilt[shard],
                tmp_suffix=True, auto_commit=False)
            self.fault.trigger("after_tmp", self)
            self.store.commit_tmp(object_id, epoch, shard)
            recovered.append(shard)
            # 屏障 4: 单分片提交后
            self.fault.trigger("after_commit", self)

        return RepairReport(
            object_id=object_id, epoch=epoch, policy="",
            status="completed", missing=sorted(missing),
            recovered=recovered, survivors_read=len(available),
            tmp_cleaned=[os.path.basename(p) for p in stale],
            io=self.store.io.diff(base))


class RepairSupervisor:
    """负责派发/重试 worker, 处理覆盖冲突与节点离线。"""

    def __init__(self, store: ShardStore, policy: ConflictPolicy):
        self.store = store
        self.policy = policy

    def repair_object(self, object_id: int,
                      fault: Fault | None = None,
                      max_rounds: int = 10,
                      epoch: int | None = None,
                      quarantined: set[int] | None = None) -> RepairReport:
        fault = fault or Fault()
        manifest = self.store.read_manifest(object_id)
        if epoch is None:
            epoch = manifest.epoch
        if quarantined is None:
            quarantined = set(manifest.shards)
        aggregate = IOCounters()
        rounds = 0
        redispatches = 0
        last_missing: list[int] = []
        all_recovered: set[int] = set()
        tmp_cleaned: list[str] = []

        for _ in range(max_rounds):
            rounds += 1
            base = self.store.io.snapshot()
            worker = RepairWorker(self.store, fault)
            try:
                report = worker.run_one(object_id, epoch, quarantined)
            except RepairFenced:
                if self.policy is ConflictPolicy.RESTART_ON_OVERWRITE:
                    # fence 语义: 旧修复彻底中止, 调用方需对新 epoch 重新发起
                    return RepairReport(
                        object_id, epoch, self.policy.value, "fenced",
                        last_missing, [], rounds, tmp_cleaned,
                        redispatches, io=aggregate)
                # preserve 语义不会从入口走到这里 (epoch 已在下面重定向),
                # 兜底: 重定向到当前清单
                manifest = self.store.read_manifest(object_id)
                epoch = manifest.epoch
                quarantined = set(manifest.shards)
                redispatches += 1
                continue
            except VersionMismatchError:
                # 读存活片或写回复核时撞到新版本: 按当前清单重新派发
                manifest = self.store.read_manifest(object_id)
                if self.policy is ConflictPolicy.RESTART_ON_OVERWRITE:
                    return RepairReport(
                        object_id, epoch, self.policy.value, "fenced",
                        last_missing, [], rounds, tmp_cleaned,
                        redispatches, io=aggregate)
                redispatches += 1
                epoch = manifest.epoch
                quarantined = set(manifest.shards)
                continue
            except RepairBlocked as exc:
                return RepairReport(
                    object_id, epoch, self.policy.value, "blocked",
                    last_missing, [], rounds, tmp_cleaned,
                    redispatches, io=aggregate)
            except RepairWorkerCrash:
                # 进程退出: 本轮已产生的 tmp/字节写入留在计数器里,
                # 下一轮新 worker 清理 tmp 后重做。崩溃轮的 I/O 必须
                # 计入总账, 否则崩溃惩罚在读写量对比里就消失了。
                crashed_io = self.store.io.diff(base)
                aggregate.payload_read += crashed_io.payload_read
                aggregate.payload_write += crashed_io.payload_write
                aggregate.meta_read += crashed_io.meta_read
                aggregate.meta_write += crashed_io.meta_write
                base = self.store.io.snapshot()
                continue

            aggregate.payload_read += report.io.payload_read
            aggregate.payload_write += report.io.payload_write
            aggregate.meta_read += report.io.meta_read
            aggregate.meta_write += report.io.meta_write
            tmp_cleaned.extend(report.tmp_cleaned)
            all_recovered.update(report.recovered)
            last_missing = report.missing
            quarantined -= set(report.recovered)
            if not quarantined:
                return RepairReport(
                    object_id, epoch, self.policy.value, "completed",
                    last_missing, sorted(all_recovered),
                    report.survivors_read, rounds, tmp_cleaned,
                    redispatches, io=aggregate)

        raise RepairWorkerError("max repair rounds exceeded")

    # ---------- 对照: 整对象重建 ----------
    def full_rebuild(self, object_id: int) -> tuple[IOCounters, dict]:
        """整对象重建路径: 读 k 片解码整对象, 再编码全部 n 片并整体写回。

        写到 .full 影子文件后删除, 计数器记录的是这条路径真实搬动的字节。
        """
        base = self.store.io.snapshot()
        manifest = self.store.read_manifest(object_id)
        epoch = manifest.epoch

        available: dict[int, bytes] = {}
        for shard in range(self.store.n):
            try:
                available[shard] = self.store.read_shard(
                    object_id, epoch, shard)
            except (ShardOfflineError, ChecksumMismatchError,
                    VersionMismatchError, FileNotFoundError):
                continue
            if len(available) == self.store.k:
                break
        all_pieces = rs.reconstruct(
            available, self.store.k, self.store.m,
            set(range(self.store.n)))

        scratch = []
        for shard, payload in sorted(all_pieces.items()):
            path = os.path.join(
                self.store._epoch_dir(shard, epoch),
                f"o{object_id}_s{shard}.full")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as fh:
                fh.write(b"\x00" * 47 + payload)
            self.store.io.meta_write += 47
            self.store.io.payload_write += len(payload)
            scratch.append(path)
        for path in scratch:
            os.remove(path)

        info = {
            "survivors_read": len(available),
            "shards_rewritten": self.store.n,
        }
        return self.store.io.diff(base), info
