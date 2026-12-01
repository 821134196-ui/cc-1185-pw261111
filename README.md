# 纠删码对象存储: 修复期间版本冲突实验台

纯 Python 标准库实现的 Reed-Solomon 纠删码存储, 用于复现和验证一个核心
分布式存储问题:

> 对象由 k 个数据片 + m 个校验片组成。后台修复是多轮 I/O 的长事务,
> 期间前台可能覆盖同一对象, 后台陆续读到的片可能分属不同 epoch。
> 覆盖正在修复的对象时, 应该让修复重来, 还是保留旧对象的可读性?

## 运行

```bash
python3 -m unittest tests.test_ec_lab -v   # 21 个单元测试
python3 run_demo.py                        # 四个端到端故障场景
```

无第三方依赖, 仅需 Python 3.10+。

## 模块

| 文件 | 职责 |
| --- | --- |
| `ec_lab/gf.py` | GF(2⁸) 有限域运算 (本原多项式 0x11d, 生成元 3) |
| `ec_lab/rs.py` | RS(k,m) Cauchy 编码矩阵; 任意 k 个存活片重建任意缺失片 |
| `ec_lab/store.py` | 分片存储: 版本头、SHA-256 校验、节点离线/损坏注入、字节级 I/O 计数 |
| `ec_lab/repair.py` | 修复 worker/supervisor、故障屏障、两种覆盖语义、整对象重建对照 |
| `ec_lab/scenarios.py` | 四个端到端场景与读写量对比 |

## 磁盘格式与版本防混

分片按 `node<N>/v<epoch>/o<obj>_s<shard>.ec` 存放, 覆盖产生新版本目录,
旧版本片物理保留。每个片带固定头部:

```
magic(4) version(2) object(4) epoch(8) shard(2) k(2) m(2) len(8) checksum(32)
```

- 读片时校验头部 epoch 与调用方声明的 epoch 是否一致, 不符抛
  `VersionMismatchError`, 杜绝跨版本拼片;
- 负载 SHA-256 与头部 checksum 不符抛 `ChecksumMismatchError`;
- 修复 worker 在"读存活片后、写回前"再复核一次清单 epoch (fencing
  token), 覆盖发生在读取窗口内也会立即中止;
- 写片走 `.tmp` + 原子 rename, 崩溃只留不可见 tmp, 下一轮入口清理。

## 两种覆盖语义

| 策略 | 覆盖时行为 | 旧对象可读性 |
| --- | --- | --- |
| `RESTART_ON_OVERWRITE` | 入口版本闸 fence 旧 epoch 修复, 清理残留 tmp, 必须对新 epoch 重新发起 | 旧片保留在版本目录, 但清单只指向新版本 |
| `PRESERVE_READABILITY` | worker 检测到 epoch 变化后 supervisor 按当前清单重定向, 围绕新版本收敛 | 旧版本分片完整保留, 可按旧 epoch 还原 |

## 故障注入

`Fault([(barrier, action), ...])` 在四个屏障注入:
`entry` / `after_read` / `after_tmp` / `after_commit`。
action 为 `"crash"` (模拟重建进程退出, tmp 与已写字节保留) 或任意
callable (如前台覆盖、节点离线)。

## 读写量结论 (RS(4,2), 片长 L)

| 场景 | 局部修复读 | 局部修复写 | 整对象重建读 | 整对象重建写 |
| --- | --- | --- | --- | --- |
| r=1 片缺失 | kL = 4L | rL = L | kL = 4L | nL = 6L |
| r=2 片损坏 | kL = 4L | rL = 2L | kL = 4L | nL = 6L |
| r=1 + 一次崩溃 | 2kL = 8L | 2L | — | — |

局部修复读量与整对象重建相同 (都要凑 k 个存活片), 但写量从 nL 降到 rL;
即便崩溃重做一次, 写量 2L 仍显著低于整对象重建的 6L。实测字节数与
公式逐项断言一致 (见场景 D 与 `test_io_counters_partial_formula`)。

## "没有拼错版本"的证据链

1. 片级: 版本头 epoch 校验拒绝跨版本读, SHA-256 拒绝损坏片;
2. 对象级: 解码后整对象 SHA-256 与清单 checksum 比对;
3. 反例: 手工把 v3/v4 分片混合后解码, 结果摘要与两个真实版本都不匹配,
   而同版本片组合精确还原 (场景 C、`test_mixed_epoch_bytes_produce_wrong_checksum`)。
