"""Operator conformance: C runtime (SIMD and scalar builds) against engine/spec.py, bit for bit,
plus exhaustive accuracy bounds against real arithmetic."""
import ctypes as C, hashlib, math, os, random, sys
import numpy as np
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "engine"))
import spec
from ioai import lib

L = {n: lib(n) for n in ("ioai", "ioai_scalar")}
both = pytest.mark.parametrize("name", list(L))
P = lambda a: a.ctypes.data_as(C.c_void_p)
i32 = lambda v: np.array(v, np.int32)


def vec(rng, n):
    """vectors spanning every magnitude, with occasional massive outliers"""
    b = rng.randint(1, 31)
    v = [rng.randint(-(2**b) + 1, 2**b - 1) >> rng.choice([0, 0, 4, 12]) for _ in range(n)]
    if rng.random() < .3:
        v[rng.randrange(n)] = rng.choice([-1, 1]) * (2**31 - 1)
    return v


@both
def test_silu_exhaustive(name):
    """every Q16 input in [-17, 17]: error below one Q16 step"""
    x = np.arange(-17 << 16, (17 << 16) + 1, dtype=np.int32); y = np.empty_like(x)
    L[name].ioai_op_silu(P(x), P(y), len(x))
    r = x / 65536
    assert np.abs(y / 65536 - r / (1 + np.exp(-r))).max() < 1.0 / 65536
    for v in [*range(-300, 300), -2**31 + 1, 2**31 - 1, 16 << 16, -(16 << 16), (16 << 16) - 1]:
        a = i32([v]); b = i32([0]); L[name].ioai_op_silu(P(a), P(b), 1); assert b[0] == spec.silu(v)


@both
def test_exp2_exhaustive(name):
    """every fractional input, and every octave: relative error of the mantissa below 3e-9"""
    x = np.arange(1 << 16, dtype=np.uint32); y = np.empty(1 << 16, np.int32)
    L[name].ioai_op_exp2(P(x), P(y), len(x))
    assert np.abs(y / 2.0**30 * np.exp2(x / 65536) - 1).max() < 3e-9
    assert (np.diff(y) < 0).all(), "must be strictly monotone"
    x = np.array([k * 65536 + j for k in range(40) for j in (0, 1, 255, 256, 65535)] + [2**32 - 1], np.uint32)
    y = np.empty(len(x), np.int32); L[name].ioai_op_exp2(P(x), P(y), len(x))
    assert y.tolist() == [spec.exp2_neg(int(v)) for v in x]


@both
def test_quant(name):
    rng = random.Random(1)
    for k in range(400):
        v = vec(rng, rng.choice([1, 7, 64])); wide = (0, 1, 2047, 32767)[k & 3]; q = np.empty(len(v), np.int32); m, e = C.c_uint32(), C.c_int32()
        L[name].ioai_op_quant(P(i32(v)), len(v), wide, P(q), C.byref(m), C.byref(e))
        assert (q.tolist(), (m.value, e.value)) == spec.quant(v, wide)
        assert np.abs(q).max() <= {0: 127, 1: 16256}.get(wide, wide)


@both
def test_rmsnorm(name):
    rng = random.Random(2)
    for _ in range(300):
        n = rng.choice([1, 8, 96]); x, g = vec(rng, n), [rng.randint(-2**23 + 1, 2**23 - 1) for _ in range(n)]
        eps, ge = spec.norm(rng.randint(1, 2**31), rng.randint(-40, -8)), rng.randint(-24, -10)
        y = np.empty(n, np.int32); m, e = C.c_uint32(), C.c_int32()
        L[name].ioai_op_rmsnorm(P(i32(x)), P(i32(g)), ge, C.c_uint64(eps[0]), eps[1], n, P(y), C.byref(m), C.byref(e))
        assert (y.tolist(), (m.value, e.value)) == spec.rmsnorm(x, g, ge, eps)


@both
def test_attention_weights(name):
    rng = random.Random(3)
    for _ in range(300):
        n = rng.choice([1, 5, 200]); z = [rng.randint(-2**22, 2**22) >> rng.choice([0, 6]) for _ in range(n)]
        sv = [spec.norm(rng.randint(1, 2**31), rng.randint(-50, -20)) if rng.random() > .05 else (0, 0) for _ in range(n)]
        w = np.empty(n, np.int32); m, e = C.c_uint32(), C.c_int32()
        L[name].ioai_op_attn(P(i32(z)), None, None, P(np.array([s[0] for s in sv], np.uint32)), P(i32([s[1] for s in sv])),
                             n, P(w), C.byref(m), C.byref(e))
        got = spec.attention_weights(z, sv)
        assert (w.tolist(), (m.value, e.value)) == got
        assert sum(got[0]) * 127 < 2**31                            # the accumulator bound the kernel relies on


def test_attention_matches_real_softmax():
    rng = random.Random(4)
    z = [rng.randint(-2**20, 0) for _ in range(500)]; sv = [spec.norm(rng.randint(2**29, 2**31), -35) for _ in z]
    w, u = spec.attention_weights(z, sv)
    p = np.exp2(np.array(z) / 65536); p /= p.sum(); true = p * np.array([m * 2.0**e for m, e in sv])
    assert np.abs(np.array(w) * u[0] * 2.0**u[1] - true).max() < 1e-4 * true.max()


def test_tables_are_reproducible():
    import gen_tables
    with open(os.path.join(os.path.dirname(gen_tables.__file__), "tables.h"), newline="") as f:
        assert f.read().replace("\r\n", "\n") == gen_tables.out


@both
def test_sha256(name):
    for n in (0, 1, 55, 56, 63, 64, 65, 1000):
        d = bytes(range(256)) * 4; out = (C.c_uint8 * 32)()
        L[name].ioai_sha256(d, C.c_uint64(n), out); assert bytes(out) == hashlib.sha256(d[:n]).digest()
