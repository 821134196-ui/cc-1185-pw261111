"""Erasure-coded object store repair laboratory.

模块组成:
  gf.py       GF(2^8) 有限域运算
  rs.py       Reed-Solomon 编码 / 缺失片重建
  store.py    分片存储: 版本头、SHA-256 校验、节点离线、I/O 计数
  repair.py   后台修复 worker / supervisor, 故障注入与覆盖语义
  scenarios.py 端到端故障场景与读写量对比
"""
