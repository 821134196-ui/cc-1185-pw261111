"""单元测试: 域运算、RS 编解码、存储校验、修复与版本防混。"""

import hashlib
import os
import shutil
import tempfile
import unittest

from ec_lab import gf, rs
from ec_lab.repair import (
    ConflictPolicy,
    Fault,
    RepairSupervisor,
)
from ec_lab.store import (
    HEADER_SIZE,
    ChecksumMismatchError,
    ShardStore,
    StoreError,
    VersionMismatchError,
)

K, M = 4, 2
L = 1024


def make_payload(seed: int, length: int = K * L) -> bytes:
    return bytes((seed * 31 + i * 7) % 256 for i in range(length))


class GFTest(unittest.TestCase):
    def test_inverse_and_mul(self):
        for a in range(1, 256):
            self.assertEqual(gf.mul(a, gf.inv(a)), 1)

    def test_div(self):
        for a in range(1, 256):
            for b in (3, 17, 255):
                self.assertEqual(gf.div(a, b) and gf.mul(gf.div(a, b), b), a)

    def test_add_self(self):
        for a in range(256):
            self.assertEqual(gf.add(a, a), 0)

    def test_mul_table(self):
        for c in (0, 1, 53, 255):
            table = gf.mul_table(c)
            for x in range(256):
                self.assertEqual(table[x], gf.mul(c, x))


class RSTest(unittest.TestCase):
    def setUp(self):
        self.data = [bytes((i + j * 13) % 256 for i in range(L))
                     for j in range(K)]

    def test_roundtrip_any_k_shards(self):
        parity = rs.encode(self.data, M)
        all_shards = self.data + parity
        # 最多丢失 m 片: 任意 k 个存活片都应能重建
        for missing in ({4}, {0, 5}, {1, 3}, {0, 1}, {2, 5}):
            available = {i: s for i, s in enumerate(all_shards)
                         if i not in missing}
            self.assertGreaterEqual(len(available), K)
            rebuilt = rs.reconstruct(available, K, M, missing)
            for idx in missing:
                self.assertEqual(rebuilt[idx], all_shards[idx])

    def test_too_few_shards_rejected(self):
        with self.assertRaises(ValueError):
            rs.reconstruct({0: b"\x00" * L, 1: b"\x00" * L}, K, M, {2})

    def test_matrix_inverse(self):
        matrix = rs.coding_matrix(K, M)
        # 单位行、混合行、纯校验行补单位行, 三种 4x4 组合都应可逆
        for rows in (matrix[:K],
                     [matrix[1], matrix[2], matrix[4], matrix[5]],
                     [matrix[0], matrix[1], matrix[4], matrix[5]]):
            inv = rs.invert_matrix(rows)
            n = len(rows)
            for i in range(n):
                for j in range(n):
                    got = 0
                    for t in range(n):
                        got ^= gf.mul(rows[i][t], inv[t][j])
                    self.assertEqual(got, 1 if i == j else 0)


class StoreTest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="ec_test_")
        self.store = ShardStore(self.root, K, M)
        self.payload = make_payload(1)
        self.store.put(1, self.payload, epoch=1)

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_get_checksum_ok(self):
        got, manifest = self.store.get(1)
        self.assertEqual(got, self.payload)
        self.assertEqual(manifest.checksum,
                         hashlib.sha256(self.payload).hexdigest())

    def test_corrupt_shard_rejected(self):
        self.store.corrupt_shard(1, 1, 2)
        self.assertEqual(self.store.probe_shard(1, 1, 2), "corrupt")
        with self.assertRaises(ChecksumMismatchError):
            self.store.read_shard(1, 1, 2)
        # 其余 5 片健康, GET 仍成功
        got, _ = self.store.get(1)
        self.assertEqual(got, self.payload)

    def test_offline_node(self):
        self.store.take_node_offline(3)
        with self.assertRaises(Exception):
            self.store.read_shard(1, 1, 3)
        self.assertEqual(self.store.probe_shard(1, 1, 3), "offline")
        got, _ = self.store.get(1)
        self.assertEqual(got, self.payload)

    def test_version_header_rejects_mixed_epoch(self):
        v2 = make_payload(2)
        self.store.put(1, v2, epoch=2)
        # 旧 epoch 分片保留在独立版本目录, 两个版本都能按各自 epoch 读
        old = self.store.read_shard(1, 1, 0)
        new = self.store.read_shard(1, 2, 0)
        self.assertNotEqual(old, new)
        # 版本头防混: 篡改片头部的 epoch 字段, 读取即被版本校验拒绝。
        # 偏移由存储层格式串动态计算, 不手写魔数。
        import struct
        from ec_lab.store import HEADER_FMT
        path = self.store.shard_path(1, 2, 0)
        with open(path, "r+b") as fh:
            blob = bytearray(fh.read())
        endian = HEADER_FMT[0]  # '>' 大端
        epoch_offset = struct.calcsize(f"{endian}4sHI")  # magic+version+object
        epoch_size = struct.calcsize(f"{endian}Q")
        self.assertEqual(
            int.from_bytes(blob[epoch_offset:epoch_offset + epoch_size],
                           "big"), 2)
        blob[epoch_offset:epoch_offset + epoch_size] = \
            (99).to_bytes(epoch_size, "big")
        with open(path, "wb") as fh:
            fh.write(blob)
        with self.assertRaises(VersionMismatchError):
            self.store.read_shard(1, 2, 0)
        got, manifest = self.store.get(1)
        self.assertEqual(got, v2)
        self.assertEqual(manifest.epoch, 2)

    def test_double_failure_get_blocked(self):
        self.store.corrupt_shard(1, 1, 0)
        self.store.take_node_offline(1)
        self.store.take_node_offline(2)
        with self.assertRaises(StoreError):
            self.store.get(1)

    def test_io_counters_partial_formula(self):
        base = self.store.io.snapshot()
        self.store.delete_shard(1, 1, 4)
        sup = RepairSupervisor(self.store,
                               ConflictPolicy.PRESERVE_READABILITY)
        report = sup.repair_object(1)
        delta = self.store.io.diff(base)
        self.assertEqual(report.status, "completed")
        self.assertEqual(delta.payload_read, K * L)
        self.assertEqual(delta.payload_write, L)
        self.assertGreaterEqual(delta.meta_write, HEADER_SIZE)


class RepairTest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="ec_test_")
        self.store = ShardStore(self.root, K, M)
        self.payload = make_payload(4)
        self.store.put(7, self.payload, epoch=1)
        self.golden = {s: self.store.read_shard(7, 1, s)
                       for s in range(self.store.n)}

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def _assert_golden(self, recovered):
        for shard in recovered:
            self.assertEqual(
                self.store.read_shard(7, 1, shard), self.golden[shard])

    def test_repair_corrupt_shard(self):
        self.store.corrupt_shard(7, 1, 2)
        sup = RepairSupervisor(self.store,
                               ConflictPolicy.PRESERVE_READABILITY)
        report = sup.repair_object(7)
        self.assertEqual(report.status, "completed")
        self.assertEqual(report.recovered, [2])
        self._assert_golden([2])

    def test_repair_two_missing(self):
        self.store.delete_shard(7, 1, 0)
        self.store.delete_shard(7, 1, 5)
        sup = RepairSupervisor(self.store,
                               ConflictPolicy.PRESERVE_READABILITY)
        report = sup.repair_object(7)
        self.assertEqual(report.status, "completed")
        self.assertEqual(sorted(report.recovered), [0, 5])
        self.assertEqual(report.io.payload_write, 2 * L)
        self._assert_golden([0, 5])
        got, _ = self.store.get(7)
        self.assertEqual(got, self.payload)

    def test_crash_then_restart_recovers(self):
        self.store.delete_shard(7, 1, 3)
        sup = RepairSupervisor(self.store,
                               ConflictPolicy.PRESERVE_READABILITY)
        report = sup.repair_object(
            7, fault=Fault([("after_tmp", "crash")]))
        self.assertEqual(report.status, "completed")
        self.assertTrue(report.tmp_cleaned)  # 崩溃残留被新 worker 清理
        self.assertEqual(report.rounds, 2)
        self.assertEqual(report.io.payload_write, 2 * L)  # 白写一轮 + 干净轮
        self._assert_golden([3])

    def test_offline_target_blocks_then_recovers(self):
        self.store.delete_shard(7, 1, 4)
        self.store.take_node_offline(4)
        sup = RepairSupervisor(self.store,
                               ConflictPolicy.PRESERVE_READABILITY)
        report = sup.repair_object(7)
        self.assertEqual(report.status, "blocked")
        self.store.bring_node_online(4)
        report2 = sup.repair_object(7)
        self.assertEqual(report2.status, "completed")
        self._assert_golden([4])

    def test_fence_policy_aborts_old_repair(self):
        self.store.delete_shard(7, 1, 1)
        # 前台覆盖: v2 写入独立版本目录
        v2 = make_payload(9)
        self.store.put(7, v2, epoch=2)
        # 制造一个属于旧 epoch 的未完成 tmp (崩溃的修复现场)
        golden_v1 = {s: self.store.read_shard(7, 1, s)
                     for s in range(self.store.n) if s != 1}
        rebuilt = rs.reconstruct(golden_v1, K, M, {1})
        self.store.write_shard(7, 1, 1, rebuilt[1],
                               tmp_suffix=True, auto_commit=False)
        self.assertTrue(self.store.has_tmp(7, 1, 1))
        sup = RepairSupervisor(self.store,
                               ConflictPolicy.RESTART_ON_OVERWRITE)
        # 对旧 epoch(1) 的隔离集 {1} 发起修复, 入口版本闸应立即 fence
        report = sup.repair_object(7, epoch=1, quarantined={1})
        self.assertEqual(report.status, "fenced")
        self.assertEqual(report.epoch, 1)
        # 旧 epoch 的 tmp 被新 worker 入口清理
        self.assertFalse(self.store.has_tmp(7, 1, 1))
        # 新 epoch 重新发起修复
        self.store.corrupt_shard(7, 2, 1)
        report2 = sup.repair_object(7)
        self.assertEqual(report2.status, "completed")
        self.assertEqual(report2.epoch, 2)
        got, manifest = self.store.get(7)
        self.assertEqual(got, v2)
        self.assertEqual(manifest.epoch, 2)

    def test_preserve_policy_redirects_after_overwrite(self):
        self.store.delete_shard(7, 1, 2)

        def overwrite(worker):
            worker.store.put(7, make_payload(11), epoch=2)

        sup = RepairSupervisor(self.store,
                               ConflictPolicy.PRESERVE_READABILITY)
        report = sup.repair_object(
            7, fault=Fault([("after_read", overwrite)]))
        self.assertEqual(report.status, "completed")
        self.assertEqual(report.epoch, 2)
        got, manifest = self.store.get(7)
        self.assertEqual(manifest.epoch, 2)
        self.assertEqual(hashlib.sha256(got).hexdigest(),
                         manifest.checksum)

    def test_full_rebuild_io_formula(self):
        self.store.delete_shard(7, 1, 1)
        sup = RepairSupervisor(self.store,
                               ConflictPolicy.PRESERVE_READABILITY)
        sup.repair_object(7)  # 先恢复, 保证整重建对照在健康对象上
        base = self.store.io.snapshot()
        full_io, info = sup.full_rebuild(7)
        delta = self.store.io.diff(base)
        self.assertEqual(delta.payload_read, K * L)
        self.assertEqual(delta.payload_write, (K + M) * L)
        self.assertEqual(info["shards_rewritten"], K + M)

    def test_mixed_epoch_bytes_produce_wrong_checksum(self):
        v1 = self.payload
        golden_v1 = {s: self.store.read_shard(7, 1, s)
                     for s in range(self.store.n)}
        v2 = make_payload(13)
        self.store.put(7, v2, epoch=2)
        golden_v2 = {s: self.store.read_shard(7, 2, s)
                     for s in range(self.store.n)}
        # 手工混版本: 缺失的两个数据片用 v1 校验片 + v2 存活片来"恢复",
        # 解码真正依赖了跨版本片, 拼出的对象既不是 v1 也不是 v2
        mixed = {2: golden_v2[2], 3: golden_v2[3],
                 4: golden_v1[4], 5: golden_v1[5]}
        rebuilt = rs.reconstruct(mixed, K, M, {0, 1})
        full_v2 = rs.reconstruct(golden_v2, K, M, set(range(K)))
        full_v1 = rs.reconstruct(golden_v1, K, M, set(range(K)))
        for idx in (0, 1):
            self.assertNotEqual(rebuilt[idx], full_v2[idx])
            self.assertNotEqual(rebuilt[idx], full_v1[idx])
        obj = b"".join([rebuilt[0], rebuilt[1], golden_v2[2],
                        golden_v2[3]])[:len(v1)]
        digest = hashlib.sha256(obj).hexdigest()
        self.assertNotEqual(digest, hashlib.sha256(v1).hexdigest())
        self.assertNotEqual(digest, hashlib.sha256(v2).hexdigest())
        # 同版本的 v1 片组合能还原 v1, 证明差异确实来自版本混用
        clean_obj = b"".join(full_v1[i] for i in range(K))[:len(v1)]
        self.assertEqual(hashlib.sha256(clean_obj).hexdigest(),
                         hashlib.sha256(v1).hexdigest())


if __name__ == "__main__":
    unittest.main(verbosity=2)
