/* Integer-only primitives. The normative definition of every rounding rule lives here
 * and is mirrored, independently, in engine/spec.py. No floating point anywhere.
 *
 * Conventions
 *   - signed right shift is arithmetic (true of every compiler targeted here)
 *   - rounding is "add half, shift" (round half up)
 *   - narrowing to int32 saturates to +-(2^31-1)
 */
#ifndef IOAI_OPS_H
#define IOAI_OPS_H
#include <stdint.h>
#include "tables.h"

/* value = m * 2^e, m in [2^30, 2^31) (or m = 0) */
typedef struct { uint32_t m; int32_t e; } sc_t;

static inline int msb64(uint64_t v) { return 63 - __builtin_clzll(v); }   /* v > 0 */
static inline int nbits64(uint64_t v) { return v ? msb64(v) + 1 : 0; }

static inline sc_t sc_norm(uint64_t v, int e) {
    sc_t r = {0, 0};
    if (!v) return r;
    int s = msb64(v) - 30;
    r.m = (uint32_t)(s >= 0 ? v >> s : v << -s);
    r.e = e + s;
    return r;
}
static inline sc_t sc_mul(sc_t a, sc_t b) { return sc_norm((uint64_t)a.m * b.m, a.e + b.e); }
static inline sc_t sc_div(sc_t a, sc_t b) {           /* b != 0 */
    return sc_norm(((uint64_t)a.m << 32) / b.m, a.e - b.e - 32);
}
static inline uint64_t isqrt64(uint64_t v) {          /* floor(sqrt(v)), bit by bit */
    uint64_t r = 0, b = 1ull << 62;
    while (b > v) b >>= 2;
    while (b) { if (v >= r + b) { v -= r + b; r = (r >> 1) + b; } else r >>= 1; b >>= 2; }
    return r;
}
static inline sc_t sc_sqrt(sc_t a) {
    if (!a.m) return a;
    int odd = a.e & 1;                                /* make the exponent even */
    return sc_norm(isqrt64((uint64_t)a.m << (32 - odd)), (a.e - 32 + odd) / 2);
}

static inline int64_t rshr(int64_t v, int s) {        /* v * 2^-s, rounded, saturated to 62 bit */
    if (s > 62 || v == 0) return 0;
    if (s > 0) return (v + (1ll << (s - 1))) >> s;
    s = -s;
    uint64_t a = v < 0 ? (uint64_t)-v : (uint64_t)v;
    if (a && nbits64(a) + s > 62) return v < 0 ? -(1ll << 62) : (1ll << 62);
    return (int64_t)((uint64_t)v << s);
}
static inline int32_t sat32(int64_t v) {
    return v > INT32_MAX ? INT32_MAX : v < -INT32_MAX ? -INT32_MAX : (int32_t)v;
}
static inline int32_t sat_add(int32_t a, int32_t b) { return sat32((int64_t)a + b); }

/* 2^-(d/2^16) in Q30, d >= 0 */
static inline int32_t exp2_neg(uint32_t d) {
    uint32_t n = d >> 16;
    if (n > 30) return 0;
    int64_t f = ((int64_t)EXP2_HI[(d >> 8) & 255] * EXP2_LO[d & 255] + (1ll << 29)) >> 30;
    return (int32_t)(f >> n);
}
/* silu on Q16: relu(x) - h(|x|); h is even, bounded by 0.2785 and below half an ulp past 16 */
static inline int32_t silu_q16(int32_t x) {
    uint32_t a = x < 0 ? (uint32_t)-(int64_t)x : (uint32_t)x;
    int32_t h = 0;
    if (a < (1u << 20)) {
        int32_t i = a >> 9, f = a & 511, t0 = SILU_H[i], t1 = SILU_H[i + 1];
        h = (int32_t)((((int64_t)t0 * (512 - f) + (int64_t)t1 * f) + (1 << 16)) >> 17);
    }
    return (x > 0 ? x : 0) - h;
}
#endif
