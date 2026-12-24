"""Executable specification of the integer operators.

Written with Python's unbounded integers and no shared code with the C runtime, so agreement between
the two also shows that the C code never overflows on the inputs tested. Slow by design: use it to
check another implementation (NEON, RTL, a proof circuit), not to run a model.

Scales are pairs (m, e) meaning m * 2^e, with 2^30 <= m < 2^31, or (0, 0).
"""
from math import isqrt
from decimal import Decimal, getcontext
getcontext().prec = 50

_r = lambda d: int(d.to_integral_value())
HI = [_r(Decimal(2) ** (-Decimal(i) / 256) * 2**30) for i in range(256)]
LO = [_r(Decimal(2) ** (-Decimal(i) / 65536) * 2**30) for i in range(256)]
H = [_r((Decimal(i) / 128) / (1 + (Decimal(i) / 128).exp()) * 2**24) for i in range(2049)]


def norm(v, e=0):
    if v == 0:
        return 0, 0
    s = v.bit_length() - 31
    return (v >> s if s >= 0 else v << -s), e + s


def mul(a, b): return norm(a[0] * b[0], a[1] + b[1])
def div(a, b): return norm((a[0] << 32) // b[0], a[1] - b[1] - 32)


def sqrt(a):
    odd = a[1] % 2
    return norm(isqrt(a[0] << (32 - odd)), (a[1] - 32 + odd) // 2)


def rshr(v, s):
    """v * 2^-s, rounded half up"""
    return (v + (1 << (s - 1))) >> s if s > 0 else v << -s


def exp2_neg(d):
    """2^-(d / 2^16) in Q30"""
    n = d >> 16
    return 0 if n > 30 else rshr(HI[d >> 8 & 255] * LO[d & 255], 30) >> n


def silu(x):
    """Q16 -> Q16"""
    a, h = abs(x), 0
    if a < 16 << 16:
        i, f = divmod(a, 512)
        h = rshr(H[i] * (512 - f) + H[i + 1] * f, 17)
    return max(x, 0) - h


def quant(x, wide=0):
    """vector -> (integers, scale); wide: 0 = +-127, 1 = +-16256, otherwise the largest integer to use"""
    qmax, mx = {0: 127, 1: 16256}.get(wide, wide), max(map(abs, x))
    if mx == 0:
        return [0] * len(x), (0, 0)
    inv = div(norm(qmax), norm(mx))
    return [rshr(v * inv[0], -inv[1]) for v in x], mul((1 << 30, -30), div(norm(mx), norm(qmax)))


def rmsnorm(x, g, ge, eps):
    mx, n = max(map(abs, x)), len(x)
    if mx == 0:
        return [0] * n, (0, 0)
    sh = max(mx.bit_length() - 23, -8)          # the floor keeps eps representable for near-zero vectors
    m = [rshr(v, sh) for v in x]
    S = sum(v * v for v in m) + rshr(eps[0], 2 * sh - eps[1])
    u = div(sqrt(norm(n)), sqrt(norm(S)))
    return [rshr(a * b, 16) for a, b in zip(m, g)], (u[0], u[1] + 16 + ge)


def attention_weights(z, sv):
    """scores (Q16, log2 units) and per-token value scales -> integer weights and their unit"""
    vm = max(sv, key=lambda s: (s[0] > 0, s[1], s[0]))
    if vm[0] == 0:
        return [0] * len(z), (0, 0)
    inv, top = div((1 << 30, -30), vm), max(z)
    e = [exp2_neg(top - v) for v in z]
    rel = [rshr(m, -(x + 30)) if m else 0 for m, x in (mul(s, inv) if s[0] else (0, 0) for s in sv)]
    w = [(a * b) >> 30 for a, b in zip(e, rel)]
    sh = max(0, max(w).bit_length() - 14, sum(w).bit_length() - 23)
    u = div(vm, norm(sum(e)))
    return [rshr(v, sh) for v in w], (u[0], u[1] + sh)
