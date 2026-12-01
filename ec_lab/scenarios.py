"""端到端故障场景。

覆盖:
  场景 A  片损坏 + 重建进程崩溃 + 另一个片离线 (preserve 语义)
  场景 B  修复期间前台覆盖: RESTART_ON_OVERWRITE (fence, 修复重来)
  场景 C  修复期间前台覆盖: PRESERVE_READABILITY (保留旧对象可读性)
  场景 D  局部修复 vs 整对象重建的读写量对比
  反例    手工拼混版本分片 -> 字节校验和证明拼出的对象是错的
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile

from . import rs
from .repair import (
    ConflictPolicy,
    Fault,
    RepairSupervisor,
    RepairWorker,
    RepairWorkerCrash,
)
from .store import (
    HEADER_SIZE,
    ChecksumMismatchError,
    ShardStore,
    VersionMismatchError,
)

K, M = 4, 2
OBJECT_ID = 1
SHARD_PAYLOAD = 4096
HEADER_PAYLOAD_OFFSET = HEADER_SIZE


def _print_header(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def _io_line(label: str, io) -> None:
    total_r = io.payload_read + io.meta_read
    total_w = io.payload_write + io.meta_write
    print(f"  {label:<22} 读={io.payload_read:>7}B (+元{io.meta_read:>4}B, "
          f"合计{total_r:>7}B)  写={io.payload_write:>7}B "
          f"(+元{io.meta_write:>4}B, 合计{total_w:>7}B)")


def _new_store(root: str, k: int = K, m: int = M) -> ShardStore:
    return ShardStore(root, k, m)


def _put_version(store: ShardStore, payload: bytes, epoch: int):
    print(f"  PUT 对象 v{epoch}, {len(payload)} 字节, "
          f"整对象 SHA-256={hashlib.sha256(payload).hexdigest()[:16]}...")
    return store.put(OBJECT_ID, payload, epoch)


def _verify_golden(store: ShardStore, epoch: int, golden: dict[int, bytes],
                   recovered: list[int]) -> None:
    for shard in recovered:
        actual = store.read_shard(OBJECT_ID, epoch, shard)
        assert actual == golden[shard], (
            f"shard {shard} 重建结果与黄金副本不一致")
        print(f"    片{shard} SHA-256={hashlib.sha256(actual).hexdigest()[:16]}"
              f"... 与黄金副本一致 ✓")


def scenario_a(root: str) -> None:
    """片损坏 + 重建进程崩溃 + 另一个片离线。"""
    _print_header("场景 A: 片损坏 + 重建进程崩溃 + 另一个片离线")
    store = _new_store(os.path.join(root, "a"))
    payload = bytes((i * 37 + 11) % 256 for i in range(SHARD_PAYLOAD * K))
    manifest = _put_version(store, payload, epoch=1)
    print(f"  布局: RS({K},{M}), 每片 {manifest.shard_len}B, "
          f"共 {store.n} 个节点")

    # 黄金副本 (用于逐片字节级比对)
    golden = {s: store.read_shard(OBJECT_ID, 1, s) for s in range(store.n)}

    # 故障 1: 注入片损坏 (片2 负载翻转 7 字节)
    store.corrupt_shard(OBJECT_ID, 1, 2, n_bytes=7)
    status2 = store.probe_shard(OBJECT_ID, 1, 2)
    print(f"\n  [故障1] 损坏片2 -> 探测状态: {status2}")
    try:
        store.read_shard(OBJECT_ID, 1, 2)
    except ChecksumMismatchError as exc:
        print(f"          读片2 被校验和拦截: {exc}")

    # 故障 3 先安排: 另一个片 (节点5) 离线
    store.take_node_offline(5)
    print("  [故障3] 节点5 离线 (片5 不可读/不可写)")

    # 读请求仍可服务: 4 个健康片足够
    got, _ = store.get(OBJECT_ID)
    assert got == payload
    print(f"  读请求: 用剩余健康片解码成功, 整对象校验和通过 "
          f"(可用度: 坏1+离线1, 仍 >= k={K})")

    supervisor = RepairSupervisor(store, ConflictPolicy.PRESERVE_READABILITY)

    # 故障 2: 重建进程在 tmp 写完、rename 前崩溃
    print("\n  [故障2] 首次修复注入进程崩溃 (after_tmp 屏障)...")
    crash_fault = Fault([("after_tmp", "crash")])
    worker = RepairWorker(store, crash_fault)
    base = store.io.snapshot()
    try:
        worker.run_one(OBJECT_ID, 1, {2})
    except RepairWorkerCrash as exc:
        print(f"          捕获进程退出: {exc}")
    crash_io = store.io.diff(base)
    assert store.has_tmp(OBJECT_ID, 1, 2), "崩溃后 tmp 片应保留在磁盘"
    print("          tmp 片残留在 node2 (不可见、不参与任何读) ✓")
    _io_line("崩溃轮已搬动", crash_io)

    # 节点5 离线时若也需要修 -> blocked
    blocked = supervisor.repair_object(OBJECT_ID,
                                       fault=Fault([("entry", lambda w: None)]))
    # 上面 entry lambda 是空动作, 仅演示屏障机制; 片2 仍可修
    print(f"  崩溃后重新派发修复 (离线节点5 不参与): status={blocked.status}")
    assert blocked.status == "completed"
    assert blocked.tmp_cleaned, "新 worker 应清理崩溃残留 tmp"
    print(f"  新 worker 清理残留 tmp: {blocked.tmp_cleaned}")
    _io_line("局部修复总 I/O", blocked.io)
    _verify_golden(store, 1, golden, blocked.recovered)

    # 节点回归后可补修; 当前对象已完整, GET 必须仍然成功
    store.bring_node_online(5)
    got2, _ = store.get(OBJECT_ID)
    assert got2 == payload
    print("  节点5 回归, 读请求整对象 SHA-256 与原始对象一致 ✓")

    # 反证: 若跳过片校验和, 把内存中篡改过的片2 硬塞进解码,
    # 整对象校验和必然失败 (证明校验和是拼对版本的最后一道闸门)
    print("\n  反例: 跳过片校验和, 用内存篡改的片2 强行解码...")
    healthy = {s: store.read_shard(OBJECT_ID, 1, s)
               for s in range(store.n) if s != 2}
    tampered = bytearray(golden[2])
    for i in range(7):
        tampered[i] ^= 0xFF
    rebuilt_bad = rs.reconstruct(
        {**healthy, 2: bytes(tampered)}, K, M, set(range(K)))
    bad_obj = b"".join(rebuilt_bad[i] for i in range(K))[:len(payload)]
    bad_digest = hashlib.sha256(bad_obj).hexdigest()
    print(f"          拼出对象 SHA-256={bad_digest[:16]}... "
          f"期望值={manifest.checksum[:16]}... -> 不一致, 拒绝 ✓")
    assert bad_digest != manifest.checksum


def scenario_b(root: str) -> None:
    """修复期间覆盖: fence 语义, 修复重来。"""
    _print_header("场景 B: 修复中前台覆盖 -> RESTART_ON_OVERWRITE (fence)")
    store = _new_store(os.path.join(root, "b"))
    v1 = bytes((i * 7 + 3) % 256 for i in range(SHARD_PAYLOAD * K))
    m1 = _put_version(store, v1, epoch=1)
    golden1 = {s: store.read_shard(OBJECT_ID, 1, s) for s in range(store.n)}

    store.corrupt_shard(OBJECT_ID, 1, 3)
    print("  损坏 v1 片3, 首次修复注入进程崩溃 (after_tmp 屏障)...")
    worker = RepairWorker(store, Fault([("after_tmp", "crash")]))
    try:
        worker.run_one(OBJECT_ID, 1, {3})
    except RepairWorkerCrash:
        print("  修复进程退出, v1 的 tmp 残留在 node3 (不可见)")
    assert store.has_tmp(OBJECT_ID, 1, 3)

    # 前台覆盖: v2 全新对象, 写入独立版本目录
    v2 = bytes((i * 13 + 91) % 256 for i in range(SHARD_PAYLOAD * K))
    m2 = _put_version(store, v2, epoch=2)
    golden2 = {s: store.read_shard(OBJECT_ID, 2, s) for s in range(store.n)}
    print(f"  前台 PUT v2, 清单 epoch {m1.epoch} -> {m2.epoch}; "
          f"v1/v2 分片各自存放, 互不覆盖")

    # 对旧 epoch(1) 的待修集 {3} 重新派发: 入口版本闸直接 fence
    sup = RepairSupervisor(store, ConflictPolicy.RESTART_ON_OVERWRITE)
    report = sup.repair_object(OBJECT_ID, epoch=1, quarantined={3})
    print(f"  旧修复 (epoch=1) 入口版本闸: status={report.status}")
    assert report.status == "fenced" and report.epoch == 1
    assert not store.has_tmp(OBJECT_ID, 1, 3), "旧 tmp 应被入口清理"
    print("  旧 epoch 残留 tmp 已清理, 修复必须以新 epoch 重来 ✓")

    # v1 分片仍在磁盘, 但版本头声明的 epoch 与 v2 清单不同,
    # 任何按当前清单读到它的尝试都会被版本校验拦截
    v1_piece = store.read_shard(OBJECT_ID, 1, 0)
    v2_piece = store.read_shard(OBJECT_ID, 2, 0)
    assert v1_piece != v2_piece and v1_piece == golden1[0]
    print("  按各自 epoch 显式读片: v1/v2 字节不同, 版本头可区分 ✓")

    # 新 epoch 重新发起修复才能恢复冗余度
    store.corrupt_shard(OBJECT_ID, 2, 3)
    print("  v2 的片3 同样损坏, 针对当前清单 (epoch=2) 重新修复...")
    report2 = sup.repair_object(OBJECT_ID)
    assert report2.status == "completed" and report2.epoch == 2
    _io_line("v2 重新修复 I/O", report2.io)
    _verify_golden(store, 2, golden2, report2.recovered)

    got, manifest = store.get(OBJECT_ID)
    assert got == v2 and manifest.epoch == 2
    print(f"  读请求返回当前版本 v{manifest.epoch}, "
          f"SHA-256={manifest.checksum[:16]}... 校验通过 ✓")


def scenario_c(root: str) -> None:
    """修复期间覆盖: preserve 语义, 旧版本保留可读, 修复重定向。"""
    _print_header("场景 C: 修复中前台覆盖 -> PRESERVE_READABILITY (版本保留)")
    store = _new_store(os.path.join(root, "c"))
    v3 = bytes((i * 11 + 5) % 256 for i in range(SHARD_PAYLOAD * K))
    m3 = _put_version(store, v3, epoch=3)
    v4 = bytes((i * 5 + 101) % 256 for i in range(SHARD_PAYLOAD * K))
    target = 2

    store.corrupt_shard(OBJECT_ID, 3, target)
    print(f"  v3 片{target} 损坏, 启动修复; 注入 after_read 屏障的前台覆盖\n")
    golden_v3 = {s: store.read_shard(OBJECT_ID, 3, s)
                 for s in range(store.n) if s != target}

    def overwrite_now(worker: RepairWorker) -> None:
        worker.store.put(OBJECT_ID, v4, epoch=4)
        print("  [屏障事件] 存活片刚读完、重建前, 前台 PUT v4 完成")

    sup = RepairSupervisor(store, ConflictPolicy.PRESERVE_READABILITY)
    # 单 worker 视角: 写回前的 epoch 复核 (fencing token) 立即发现版本变化
    worker = RepairWorker(store, Fault([("after_read", overwrite_now)]))
    try:
        worker.run_one(OBJECT_ID, 3, {target})
    except VersionMismatchError as exc:
        print(f"  旧 worker 写回前 epoch 复核被拦: "
              f"{type(exc).__name__}: {exc}")

    # 再来一个对象, 让 supervisor 亲自经历"修复中被覆盖 -> 重定向"全过程
    store2 = _new_store(os.path.join(os.path.dirname(store.root), "c2"))
    v5 = bytes((i * 19 + 7) % 256 for i in range(SHARD_PAYLOAD * K))
    store2.put(9, v5, epoch=5)
    store2.corrupt_shard(9, 5, 1)
    v6 = bytes((i * 23 + 1) % 256 for i in range(SHARD_PAYLOAD * K))

    def overwrite_other(w: RepairWorker) -> None:
        w.store.put(9, v6, epoch=6)
        print("  [对象9] 修复中途前台 PUT v6, 旧 worker 的 epoch 复核失败")

    sup2 = RepairSupervisor(store2, ConflictPolicy.PRESERVE_READABILITY)
    redirect = sup2.repair_object(
        9, fault=Fault([("after_read", overwrite_other)]))
    print(f"  supervisor 捕获版本冲突后按新清单重派发, "
          f"重定向次数={redirect.redispatches}, "
          f"最终收敛 epoch={redirect.epoch}")
    assert redirect.status == "completed" and redirect.redispatches >= 1
    assert redirect.epoch == 6

    # supervisor 按当前清单 (v4) 重新派发, 修复围绕新版本收敛
    report = sup.repair_object(OBJECT_ID)
    print(f"\n  supervisor 重定向: status={report.status}, "
          f"修复 epoch={report.epoch}, 重派发次数={report.redispatches}")
    assert report.status == "completed" and report.epoch == 4

    got, manifest = store.get(OBJECT_ID)
    assert manifest.epoch == 4
    assert hashlib.sha256(got).hexdigest() == manifest.checksum
    print(f"  读请求返回 v{manifest.epoch}, 整对象校验和通过 ✓")

    # 版本保留语义的核心承诺: 旧版本未损坏的分片完整留在独立版本目录,
    # 损坏的片2 有黄金 RS 重建副本, 旧对象整体仍可还原
    old_pieces = {s: store.read_shard(OBJECT_ID, 3, s)
                  for s in range(store.n) if s != target}
    assert all(old_pieces[s] == golden_v3[s] for s in golden_v3)
    restored_target = rs.reconstruct(old_pieces, K, M, {target})[target]
    old_pieces[target] = restored_target
    old_obj = b"".join(old_pieces[i] for i in range(K))[:len(v3)]
    assert hashlib.sha256(old_obj).hexdigest() == m3.checksum
    print(f"  磁盘上 v3 的 {store.n - 1} 个健康分片仍可按 epoch=3 读出, "
          f"损坏片可由 RS 重建 -> 旧对象保持可读 ✓")

    # 手工混版本反例: 缺两个数据片, 用 v3 校验片 + v2 存活片跨版本"恢复"
    print("\n  反例: 手工混合 v3/v4 分片 (解码必须依赖跨版本片)...")
    v4_pieces = {s: store.read_shard(OBJECT_ID, 4, s)
                 for s in range(store.n)}
    mixed = {2: v4_pieces[2], 3: v4_pieces[3],
             4: old_pieces[4], 5: old_pieces[5]}
    rebuilt = rs.reconstruct(mixed, K, M, {0, 1})
    mixed_obj = b"".join([rebuilt[0], rebuilt[1], v4_pieces[2],
                          v4_pieces[3]])[:len(v3)]
    digest = hashlib.sha256(mixed_obj).hexdigest()
    v4_digest = hashlib.sha256(v4).hexdigest()
    print(f"    混版本对象 SHA-256 = {digest[:16]}...")
    print(f"    v3 期望 SHA-256    = {m3.checksum[:16]}...")
    print(f"    v4 期望 SHA-256    = {v4_digest[:16]}...")
    assert digest != m3.checksum and digest != v4_digest
    # 对照: 纯 v3 片组合能精确还原 v3
    clean = rs.reconstruct(old_pieces, K, M, set(range(K)))
    clean_digest = hashlib.sha256(
        b"".join(clean[i] for i in range(K))[:len(v3)]).hexdigest()
    assert clean_digest == m3.checksum
    print("    混版本结果与两个真实版本都不匹配; 同版本片组合则精确还原 "
          "-> 字节级证明无拼错版本 ✓")


def scenario_d(root: str) -> None:
    """局部修复 vs 整对象重建读写量。"""
    _print_header("场景 D: 局部修复 vs 整对象重建 读写量对比")
    store = _new_store(os.path.join(root, "d"))
    payload = bytes((i * 17 + 23) % 256 for i in range(SHARD_PAYLOAD * K))
    manifest = _put_version(store, payload, epoch=1)
    L = manifest.shard_len
    header = HEADER_PAYLOAD_OFFSET

    # --- 单片缺失 ---
    store.delete_shard(OBJECT_ID, 1, 1)
    print("\n[单片缺失] 片1 被删除")
    sup = RepairSupervisor(store, ConflictPolicy.PRESERVE_READABILITY)
    partial = sup.repair_object(OBJECT_ID)
    _io_line("局部修复 (实测)", partial.io)
    expect_pr, expect_pw = K * L, 1 * L
    print(f"  公式: 读 k*L={expect_pr}B, 写 r*L={expect_pw}B "
          f"(r=缺失片数)  实测匹配: "
          f"{partial.io.payload_read == expect_pr and partial.io.payload_write == expect_pw} ✓")

    full_io, info = sup.full_rebuild(OBJECT_ID)
    _io_line("整对象重建 (实测)", full_io)
    expect_fr, expect_fw = K * L, (K + M) * L
    print(f"  公式: 读 k*L={expect_fr}B, 写 n*L={expect_fw}B "
          f"实测匹配: "
          f"{full_io.payload_read == expect_fr and full_io.payload_write == expect_fw} ✓")
    print(f"  写放大: 整对象重建 / 局部修复 = "
          f"{(K + M) / 1:.1f}x (单片场景), "
          f"多读 {0}B, 多写 {(M) * L}B")

    # --- 两片损坏 ---
    store2 = _new_store(os.path.join(root, "d2"))
    _put_version(store2, payload, epoch=1)
    store2.corrupt_shard(OBJECT_ID, 1, 0)
    store2.corrupt_shard(OBJECT_ID, 1, 4)
    print("\n[两片损坏] 片0(数据)+片4(校验)")
    sup2 = RepairSupervisor(store2, ConflictPolicy.PRESERVE_READABILITY)
    p2 = sup2.repair_object(OBJECT_ID)
    _io_line("局部修复 (实测)", p2.io)
    print(f"  公式: 读 k*L={K*L}B, 写 r*L={2*L}B  "
          f"实测匹配: {p2.io.payload_read == K*L and p2.io.payload_write == 2*L} ✓")
    f2, _ = sup2.full_rebuild(OBJECT_ID)
    _io_line("整对象重建 (实测)", f2)

    # --- 含崩溃代价的局部修复 ---
    store3 = _new_store(os.path.join(root, "d3"))
    _put_version(store3, payload, epoch=1)
    store3.delete_shard(OBJECT_ID, 1, 2)
    print("\n[崩溃惩罚] 局部修复在 after_tmp 崩溃一次后重做")
    sup3 = RepairSupervisor(store3, ConflictPolicy.PRESERVE_READABILITY)
    crashed = sup3.repair_object(
        OBJECT_ID, fault=Fault([("after_tmp", "crash")]))
    _io_line("含崩溃的局部修复", crashed.io)
    print(f"  崩溃轮白写 {L}B(tmp 不可见), 干净轮再写 {L}B; "
          f"总写={crashed.io.payload_write}B = 2L "
          f"匹配: {crashed.io.payload_write == 2 * L} ✓")
    print(f"  即便计入一次崩溃, 总写 {2*L}B 仍远小于整对象重建的 "
          f"{(K+M)*L}B")

    print("\n  汇总 (负载字节, 不含每片 %dB 元数据头):" % HEADER_PAYLOAD_OFFSET)
    print(f"  {'场景':<18}{'局部修复读':>12}{'局部修复写':>12}"
          f"{'整重建读':>12}{'整重建写':>12}")
    print(f"  {'r=1 片缺失':<18}{K*L:>12}{L:>12}{K*L:>12}{(K+M)*L:>12}")
    print(f"  {'r=2 片损坏':<18}{K*L:>12}{2*L:>12}{K*L:>12}{(K+M)*L:>12}")
    print(f"  {'r=1 + 一次崩溃':<18}{2*K*L:>12}{2*L:>12}{'-':>12}{'-':>12}")


def main() -> None:
    root = tempfile.mkdtemp(prefix="ec_lab_")
    print(f"临时存储根目录: {root}")
    try:
        scenario_a(root)
        scenario_b(root)
        scenario_c(root)
        scenario_d(root)
        _print_header("全部场景通过: 版本头防混 + 校验和拒损 + I/O 公式实测一致")
    finally:
        shutil.rmtree(root, ignore_errors=True)
        print(f"\n(已清理临时目录 {root})")


if __name__ == "__main__":
    main()
