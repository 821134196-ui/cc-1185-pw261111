"""Reed-Solomon 编解码 (k 数据片 + m 校验片), 系统码, Cauchy 编码矩阵。

任意 k 个存活片即可重建全部 k+m 个片。约束 k+m <= 256。
"""

from . import gf

# Cauchy 矩阵: 行参数 x 取低端 [0, m), 列参数 y 取高端
# [256-k, 256), 两组参数不相交 -> 任意 x!=y, 任意方阵子式可逆。
def coding_matrix(k: int, m: int) -> list[list[int]]:
    """返回 (k+m) x k 编码矩阵: 前 k 行为单位阵, 后 m 行为 Cauchy 行。"""
    if k + m > 256 or k < 1 or m < 1:
        raise ValueError("require 1 <= k, m and k + m <= 256")
    matrix: list[list[int]] = []
    for i in range(k):
        matrix.append([1 if j == i else 0 for j in range(k)])
    for i in range(m):
        x = i
        row = []
        for j in range(k):
            y = 256 - k + j
            denom = x ^ y
            if denom == 0:
                raise ValueError("cauchy parameter collision")
            row.append(gf.div(1, denom))
        matrix.append(row)
    return matrix


def invert_matrix(matrix: list[list[int]]) -> list[list[int]]:
    """GF(256) 高斯-约当消元求逆矩阵。"""
    n = len(matrix)
    aug = [row[:] + [1 if i == j else 0 for j in range(n)]
           for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = next((r for r in range(col, n) if aug[r][col] != 0), None)
        if pivot is None:
            raise ValueError("matrix is singular")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        scale = gf.inv(aug[col][col])
        aug[col] = [gf.mul(v, scale) for v in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                aug[r] = [a ^ gf.mul(factor, b) for a, b in zip(aug[r], aug[col])]
    return [row[n:] for row in aug]


def _row_tables(row: list[int]) -> list[list[int]]:
    return [gf.mul_table(c) for c in row]


def _apply(rows: list[list[int]], shards: list[bytes]) -> list[bytes]:
    """矩阵 rows 乘列向量 shards, 返回等长结果片列表。"""
    if not shards:
        raise ValueError("no input shards")
    length = len(shards[0])
    tables = [_row_tables(row) for row in rows]
    outputs: list[bytes] = []
    for row_tables in tables:
        buf = bytearray(length)
        for table, shard in zip(row_tables, shards):
            for t, byte in enumerate(shard):
                buf[t] ^= table[byte]
        outputs.append(bytes(buf))
    return outputs


def encode(data_shards: list[bytes], m: int) -> list[bytes]:
    """k 个等长数据片 -> m 个校验片。"""
    k = len(data_shards)
    lengths = {len(s) for s in data_shards}
    if len(lengths) != 1:
        raise ValueError("data shards must be equal length")
    parity_rows = coding_matrix(k, m)[k:]
    return _apply(parity_rows, data_shards)


def reconstruct(available: dict[int, bytes], k: int, m: int,
                needed: set[int]) -> dict[int, bytes]:
    """从 available (至少 k 个存活片) 重建 needed 中的任意片。

    步骤: 取存活片对应的 k 行编码矩阵 -> 求逆 -> 恢复数据片 ->
    再用编码矩阵行算出每个缺失片 (数据片或校验片通用)。
    """
    if len(available) < k:
        raise ValueError(f"need >= {k} shards, got {len(available)}")
    unknown = set(needed) - set(available)
    if not unknown:
        return {i: available[i] for i in needed}
    matrix = coding_matrix(k, m)
    picked = sorted(available)[:k]
    survivor_rows = [matrix[i] for i in picked]
    inverse = invert_matrix(survivor_rows)
    survivor_shards = [available[i] for i in picked]
    data_shards = _apply(inverse, survivor_shards)
    result: dict[int, bytes] = {}
    for idx in unknown:
        result[idx] = _apply([matrix[idx]], data_shards)[0]
    for idx in needed & set(available):
        result[idx] = available[idx]
    return result
