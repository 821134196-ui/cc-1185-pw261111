"""GF(2^8) 有限域运算, 本原多项式 x^8+x^4+x^3+x^2+1 (0x11d), 生成元 3。"""

_POLY = 0x11D

EXP = [0] * 512
LOG = [0] * 256


def _build_tables() -> None:
    x = 1
    for i in range(255):
        EXP[i] = x
        LOG[x] = i
        x <<= 1
        if x & 0x100:
            x ^= _POLY
    for i in range(255, 512):
        EXP[i] = EXP[i - 255]


_build_tables()


def add(a: int, b: int) -> int:
    """GF(2^8) 加法即异或。"""
    return a ^ b


def mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return EXP[LOG[a] + LOG[b]]


def div(a: int, b: int) -> int:
    """a / b, b 不能为 0。"""
    if b == 0:
        raise ZeroDivisionError("GF(256) division by zero")
    if a == 0:
        return 0
    return EXP[(LOG[a] - LOG[b]) % 255]


def inv(a: int) -> int:
    """乘法逆元: a^-1 = a^254 (非零元素满足 a^255 = 1)。"""
    if a == 0:
        raise ZeroDivisionError("zero has no inverse")
    return EXP[255 - LOG[a]]


def mul_table(coef: int) -> list[int]:
    """系数 coef 的 256 项乘法查表, 加速矩阵乘向量。"""
    if coef == 0:
        return [0] * 256
    log_c = LOG[coef]
    return [0 if x == 0 else EXP[log_c + LOG[x]] for x in range(256)]
