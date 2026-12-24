/* Dot-product kernels. Every variant returns the same integers: the exact sum of products.
 * |acc| <= 128*127*n fits int32 for n <= 132,000, far above any layer width used here. */
#ifndef IOAI_KERNELS_H
#define IOAI_KERNELS_H
#include <stdint.h>
#if !defined(IOAI_SCALAR) && defined(__AVX2__)
#include <immintrin.h>
#define K_AVX2 1
#if defined(__AVXVNNI__)
#define K_NAME "avx-vnni"
#else
#define K_NAME "avx2"
#endif
#elif !defined(IOAI_SCALAR) && defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#define K_NEON 1
#define K_NAME "neon-dotprod"
#else
#define K_NAME "scalar"
#endif

/* Weights are stored interleaved: 8 rows at a time, 4 consecutive columns per row, so one SIMD register
 * holds 8 rows x 4 columns and the matrix is read strictly in memory order.
 *   w[4*(8*c + r) + j] = W[r][4*c + j]
 * out[k][r] = <row r, x[k]> for the 8 rows of one block and K = 1 or 2 vectors; n is a multiple of 4. */
static inline __attribute__((always_inline)) void
dot_block(int K, const int8_t *w, int n, const int8_t *const *x, const int32_t *sum, int32_t out[2][8]) {
    int c = 0; const int nc = n / 4;
#if K_AVX2
    __m256i a[2][4];
    for (int k = 0; k < K; k++) for (int u = 0; u < 4; u++) a[k][u] = _mm256_setzero_si256();
#define X4(k, c) _mm256_set1_epi32(*(const __attribute__((aligned(1), may_alias)) int32_t *)(x[k] + 4 * (c)))
#if defined(__AVXVNNI__)
    const __m256i off = _mm256_set1_epi8((char)0x80);
#define STEP(u) do { __m256i wv = _mm256_loadu_si256((const void *)(w + 32l * (c + u))); \
    for (int k = 0; k < K; k++) a[k][u] = _mm256_dpbusd_avx_epi32(a[k][u], _mm256_xor_si256(X4(k, c + u), off), wv); } while (0)
    for (; c + 4 <= nc; c += 4) { STEP(0); STEP(1); STEP(2); STEP(3); }
    for (; c < nc; c++) STEP(0);
    for (int k = 0; k < K; k++) {
        __m256i s = _mm256_add_epi32(_mm256_add_epi32(a[k][0], a[k][1]), _mm256_add_epi32(a[k][2], a[k][3]));
        s = _mm256_sub_epi32(s, _mm256_slli_epi32(_mm256_loadu_si256((const void *)sum), 7));   /* undo the +128 */
        _mm256_storeu_si256((void *)out[k], s);
    }
#undef STEP
#else
    for (; c < nc; c++) {                       /* rows 0-3 in a[k][0], rows 4-7 in a[k][1], two partial sums each */
        __m256i w0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const void *)(w + 32l * c)));
        __m256i w1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const void *)(w + 32l * c + 16)));
        for (int k = 0; k < K; k++) {
            __m256i u = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(X4(k, c)));
            a[k][0] = _mm256_add_epi32(a[k][0], _mm256_madd_epi16(w0, u));
            a[k][1] = _mm256_add_epi32(a[k][1], _mm256_madd_epi16(w1, u));
        }
    }
    for (int k = 0; k < K; k++)
        _mm256_storeu_si256((void *)out[k], _mm256_permute4x64_epi64(_mm256_hadd_epi32(a[k][0], a[k][1]), 0xD8));
#endif
#undef X4
#elif K_NEON
    int32x4_t a[2][4];
    for (int k = 0; k < K; k++) for (int u = 0; u < 4; u++) a[k][u] = vdupq_n_s32(0);
#define STEP(l, h, j) do { int8x16_t w0 = vld1q_s8(w + 32l * (c + j)), w1 = vld1q_s8(w + 32l * (c + j) + 16); \
    for (int k = 0; k < K; k++) { a[k][l] = vdotq_laneq_s32(a[k][l], w0, xv[k], j); a[k][h] = vdotq_laneq_s32(a[k][h], w1, xv[k], j); } } while (0)
    for (; c + 4 <= nc; c += 4) {
        int8x16_t xv[2];
        for (int k = 0; k < K; k++) xv[k] = vld1q_s8(x[k] + 4l * c);
        STEP(0, 1, 0); STEP(2, 3, 1); STEP(0, 1, 2); STEP(2, 3, 3);
    }
#undef STEP
    for (int k = 0; k < K; k++) { vst1q_s32(out[k], vaddq_s32(a[k][0], a[k][2])); vst1q_s32(out[k] + 4, vaddq_s32(a[k][1], a[k][3])); }
#else
    for (int k = 0; k < K; k++) for (int r = 0; r < 8; r++) out[k][r] = 0;
#endif
    (void)sum;
    for (; c < nc; c++) for (int k = 0; k < K; k++) for (int r = 0; r < 8; r++) {
        const int8_t *p = w + 4l * (8l * c + r), *q = x[k] + 4l * c;
        out[k][r] += p[0] * q[0] + p[1] * q[1] + p[2] * q[2] + p[3] * q[3];
    }
}

/* 4-bit weights: groups of 32 columns, each (row, group) with its own 8-bit integer scale.
 * One block of 8 rows is, per group: 8 scale bytes, then 4 x 32 bytes; the low nibbles of byte i hold column
 * quad 2u, the high nibbles quad 2u+1, in the order of the 8-bit layout. Nibbles store w + 8, w in [-7, 7].
 * out[k][r] = sum_g scale[g][r] * <w[r][g], x[k][g]>;  bounded by 7*127*32*255*(n/32) < 2^31 for n <= 9472.
 * xs[k][g] = 8 * sum of x[k] over group g. */
#define W4_STRIDE 136
static inline __attribute__((always_inline)) void
dot_block4(int K, const uint8_t *w, int n, const int8_t *const *x, const int32_t *const *xs, int32_t out[2][8]) {
#if K_AVX2
    __m256i t[2]; const __m256i lo = _mm256_set1_epi8(15);
    for (int k = 0; k < K; k++) t[k] = _mm256_setzero_si256();
#define X4(q) _mm256_set1_epi32(*(const __attribute__((aligned(1), may_alias)) int32_t *)(q))
    for (int g = 0; g < n / 32; g++, w += W4_STRIDE) {
        __m256i sc = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const void *)w)), a[2];
#if defined(__AVXVNNI__)
        for (int k = 0; k < K; k++) a[k] = _mm256_set1_epi32(-xs[k][g]);
        for (int u = 0; u < 4; u++) {
            __m256i b = _mm256_loadu_si256((const void *)(w + 8 + 32 * u));
            __m256i b0 = _mm256_and_si256(b, lo), b1 = _mm256_and_si256(_mm256_srli_epi16(b, 4), lo);
            for (int k = 0; k < K; k++) {
                const int8_t *q = x[k] + 32l * g + 8 * u;
                a[k] = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(a[k], b0, X4(q)), b1, X4(q + 4));
            }
        }
#else       /* unsigned nibbles * signed x: pairs reach 2*15*127, so maddubs cannot saturate */
        const __m256i one = _mm256_set1_epi16(1);
        for (int k = 0; k < K; k++) a[k] = _mm256_setzero_si256();
        for (int u = 0; u < 4; u++) {
            __m256i b = _mm256_loadu_si256((const void *)(w + 8 + 32 * u));
            __m256i b0 = _mm256_and_si256(b, lo), b1 = _mm256_and_si256(_mm256_srli_epi16(b, 4), lo);
            for (int k = 0; k < K; k++) {
                const int8_t *q = x[k] + 32l * g + 8 * u;
                __m256i p = _mm256_add_epi16(_mm256_maddubs_epi16(b0, X4(q)), _mm256_maddubs_epi16(b1, X4(q + 4)));
                a[k] = _mm256_add_epi32(a[k], _mm256_madd_epi16(p, one));
            }
        }
        for (int k = 0; k < K; k++) a[k] = _mm256_sub_epi32(a[k], _mm256_set1_epi32(xs[k][g]));
#endif
        for (int k = 0; k < K; k++) t[k] = _mm256_add_epi32(t[k], _mm256_mullo_epi32(a[k], sc));
    }
#undef X4
    for (int k = 0; k < K; k++) _mm256_storeu_si256((void *)out[k], t[k]);
#elif K_NEON
    int32x4_t t[2][2]; const uint8x16_t flip = vdupq_n_u8(0x88), hi = vdupq_n_u8(0xF0);
    (void)xs;
    for (int k = 0; k < K; k++) t[k][0] = t[k][1] = vdupq_n_s32(0);
    for (int g = 0; g < n / 32; g++, w += W4_STRIDE) {
        uint16x8_t s16 = vmovl_u8(vld1_u8(w));
        int32x4_t s0 = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(s16))), s1 = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(s16)));
        int32x4_t a[2][2]; int8x16_t xv[2][2];
        for (int k = 0; k < K; k++) {
            a[k][0] = a[k][1] = vdupq_n_s32(0);
            xv[k][0] = vld1q_s8(x[k] + 32l * g); xv[k][1] = vld1q_s8(x[k] + 32l * g + 16);
        }
        /* flipping the top bit gives two's complement; keeping it in the high nibble computes 16*w */
#define STEP(u, v, l0, l1) do { uint8x16_t b0 = veorq_u8(vld1q_u8(w + 8 + 32 * (u)), flip), b1 = veorq_u8(vld1q_u8(w + 24 + 32 * (u)), flip); \
        int8x16_t p0 = vreinterpretq_s8_u8(vshlq_n_u8(b0, 4)), p1 = vreinterpretq_s8_u8(vshlq_n_u8(b1, 4)); \
        int8x16_t r0 = vreinterpretq_s8_u8(vandq_u8(b0, hi)), r1 = vreinterpretq_s8_u8(vandq_u8(b1, hi)); \
        for (int k = 0; k < K; k++) { \
            a[k][0] = vdotq_laneq_s32(vdotq_laneq_s32(a[k][0], p0, xv[k][v], l0), r0, xv[k][v], l1); \
            a[k][1] = vdotq_laneq_s32(vdotq_laneq_s32(a[k][1], p1, xv[k][v], l0), r1, xv[k][v], l1); } } while (0)
        STEP(0, 0, 0, 1); STEP(1, 0, 2, 3); STEP(2, 1, 0, 1); STEP(3, 1, 2, 3);
#undef STEP
        for (int k = 0; k < K; k++) {
            t[k][0] = vmlaq_s32(t[k][0], vshrq_n_s32(a[k][0], 4), s0);
            t[k][1] = vmlaq_s32(t[k][1], vshrq_n_s32(a[k][1], 4), s1);
        }
    }
    for (int k = 0; k < K; k++) { vst1q_s32(out[k], t[k][0]); vst1q_s32(out[k] + 4, t[k][1]); }
#else
    (void)xs;
    for (int k = 0; k < K; k++) for (int r = 0; r < 8; r++) {
        int32_t t = 0;
        for (int g = 0; g < n / 32; g++) {
            const uint8_t *b = w + (long)W4_STRIDE * g; int32_t a = 0;
            for (int i = 0; i < 32; i++) {
                int byte = b[8 + 32 * (i / 8) + 4 * r + i % 4];
                a += ((i / 4 % 2 ? byte >> 4 : byte & 15) - 8) * x[k][32 * g + i];
            }
            t += b[r] * a;
        }
        out[k][r] = t;
    }
#endif
}

/* <q, k>, both int16. The caller bounds the magnitudes: qmax * kmax * n < 2^31. */
static inline int32_t dot_i16(const int16_t *q, const int16_t *k, int n) {
    int i = 0; int32_t s = 0;
#if K_AVX2
    __m256i a = _mm256_setzero_si256();
    for (; i + 16 <= n; i += 16)
        a = _mm256_add_epi32(a, _mm256_madd_epi16(_mm256_loadu_si256((const void *)(q + i)),
                                                  _mm256_loadu_si256((const void *)(k + i))));
    __m128i t = _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
    t = _mm_hadd_epi32(t, t); t = _mm_hadd_epi32(t, t); s = _mm_cvtsi128_si32(t);
#elif K_NEON
    int32x4_t a = vdupq_n_s32(0);
    for (; i + 8 <= n; i += 8) {
        int16x8_t kv = vld1q_s16(k + i), qv = vld1q_s16(q + i);
        a = vmlal_s16(a, vget_low_s16(qv), vget_low_s16(kv)); a = vmlal_high_s16(a, qv, kv);
    }
    s = vaddvq_s32(a);
#endif
    for (; i < n; i++) s += (int32_t)q[i] * k[i];
    return s;
}
/* o += w * v ; caller guarantees sum(w) * 127 < 2^31 */
static inline void axpy_i8(int32_t *o, const int8_t *v, int32_t w, int n) {
    for (int i = 0; i < n; i++) o[i] += w * v[i];
}
#endif
