/* Integer-only LLaMA / Qwen2 / Qwen3 / LFM2 decoder: token ids in, Q16 logits out. No floating point.
 * Every activation scale is per token and depends only on that token's own past, so the output
 * is identical for any batch split, thread count, or kernel. */
#include "ioai.h"
#include "kernels.h"
#include "ops.h"
#include <stdio.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#define CHUNK 32
#define F16 16
#define QMAX8 127
#define KMAX 2047                    /* keys keep 12 bits: Qwen2 keys carry a huge constant bias */
#define QMAX15 16256                /* 127 * 128: splits into two signed 8-bit digits */

typedef struct {
    char magic[8];
    int32_t vocab, dim, n_layers, n_heads, n_kv, head_dim, ffn, ctx, res_f, bias, tied, abits;
    uint32_t eps_m; int32_t eps_e;  /* rms_norm_eps * dim * 2^(2*res_f) */
    int32_t qknorm; uint32_t qeps_m; int32_t qeps_e;            /* Qwen3: RMSNorm on each q and k head */
    int32_t conv_k; uint32_t conv_mask[2];                      /* LFM2: taps, and which layers are convolutions */
    int32_t lab_on; uint8_t lab[164];                           /* optional activation mask for each layer, then the head */
} hdr_t;

typedef struct { int rows, cols, bits; int64_t bstride; int32_t e; const uint32_t *sw; const int32_t *bias; const int8_t *w; int32_t *sum; } lin_t;
typedef struct { int32_t e; const int32_t *g; } norm_t;
typedef struct { norm_t n1, n2, qn, kn, cv; int conv; int32_t *hist; lin_t q, k, v, o, gate, up, down; } layer_t;

struct ioai {
    hdr_t h; const uint8_t *base; uint64_t size;
#ifdef _WIN32
    HANDLE fh, mh;
#endif
    const int32_t *rcos, *rsin;
    lin_t emb, head; norm_t nf; layer_t *L; uint8_t *ab;
    int pos; int64_t maxres; sc_t sqrtn, sqrthd, attc; int qmax;
    int16_t *kc; int8_t *vc; sc_t *ks, *vs, *qu;                /* [layer][kv head][pos][head_dim] */
    int32_t *x, *y, *a, *b, *c, *t; int8_t *hi, *lo; int32_t *xs; sc_t sx[CHUNK], un[CHUNK];
};

/* ---- integer building blocks ------------------------------------------------------------- */
/* The loops below are plain C shaped so that compilers vectorize them. RSH(p, s) equals rshr(p, s) for
 * 0 < s <= 62 and |p| < 2^62: the offset makes the operand positive, so a logical shift (which AVX2 has,
 * unlike the 64-bit arithmetic one) gives the same bits. */
#define RSH_C(s) ((1ull << 62) + (1ull << ((s) - 1)))
#define RSH(p, c, s) ((int64_t)(((uint64_t)(int64_t)(p) + (c)) >> (s)) - (int64_t)((1ull << 62) >> (s)))

static uint32_t absmax(const int32_t *restrict v, int n) {
    uint32_t mx = 0;
    for (int i = 0; i < n; i++) { uint32_t a = v[i] < 0 ? -(uint32_t)v[i] : (uint32_t)v[i]; mx = a > mx ? a : mx; }
    return mx;
}
static void scale32(const int32_t *restrict v, int n, int32_t im, int s, int32_t *restrict q) {
    const uint64_t c = RSH_C(s);
    for (int i = 0; i < n; i++) q[i] = (int32_t)RSH((int64_t)v[i] * im, c, s);
}
static void silu_vec(int32_t *restrict x, int n) {              /* same function as silu_q16 */
    for (int i = 0; i < n; i++) {
        uint32_t a = x[i] < 0 ? -(uint32_t)x[i] : (uint32_t)x[i], j = a >> 9, fr = a & 511;
        j = j > 2047 ? 2047 : j;
        uint32_t h = ((uint32_t)SILU_H[j] * (512 - fr) + (uint32_t)SILU_H[j + 1] * fr + (1u << 16)) >> 17;
        x[i] = (x[i] > 0 ? x[i] : 0) - (int32_t)(a < (1u << 20) ? h : 0);
    }
}
static uint64_t absmax_mul(const int32_t *restrict a, const int32_t *restrict b, int n) {
    uint64_t mx = 0;
    for (int i = 0; i < n; i++) { int64_t p = (int64_t)a[i] * b[i]; mx |= (uint64_t)(p < 0 ? -p : p); }
    return mx;
}
static void mul_shift(int32_t *restrict a, const int32_t *restrict b, int n, int s) {
    if (s == 0) { for (int i = 0; i < n; i++) a[i] *= b[i]; return; }
    const uint64_t c = RSH_C(s);
    for (int i = 0; i < n; i++) a[i] = (int32_t)RSH((int64_t)a[i] * b[i], c, s);
}
static void rotate(int32_t *restrict q, int32_t *restrict p, const int32_t *restrict co, const int32_t *restrict si, int n) {
    const uint64_t c = RSH_C(30);
    for (int j = 0; j < n; j++) {
        int64_t u = q[j], v = p[j], a = RSH(u * co[j] - v * si[j], c, 30), b = RSH(v * co[j] + u * si[j], c, 30);
        a = a > INT32_MAX ? INT32_MAX : a; q[j] = (int32_t)(a < -INT32_MAX ? -INT32_MAX : a);
        b = b > INT32_MAX ? INT32_MAX : b; p[j] = (int32_t)(b < -INT32_MAX ? -INT32_MAX : b);
    }
}
static sc_t quant(const int32_t *v, int n, int wide, sc_t unit, int8_t *restrict hi, int8_t *restrict lo) {
    uint32_t mx = absmax(v, n); int qm = wide ? QMAX15 : QMAX8;
    if (!mx) { memset(hi, 0, n); if (wide) memset(lo, 0, n); return (sc_t){0, 0}; }
    sc_t m = sc_norm(mx, 0), inv = sc_div(sc_norm(qm, 0), m);
    int32_t q[256];
    for (int i = 0; i < n; i += 256) {
        int k = n - i < 256 ? n - i : 256;
        scale32(v + i, k, (int32_t)inv.m, -inv.e, q);               /* 0 < -inv.e <= 62 for every mx */
        if (!wide) for (int j = 0; j < k; j++) hi[i + j] = (int8_t)q[j];
        else for (int j = 0; j < k; j++) { int32_t h = (q[j] + 64) >> 7; hi[i + j] = (int8_t)h; lo[i + j] = (int8_t)(q[j] - h * 128); }
    }
    return sc_mul(unit, sc_div(m, sc_norm(qm, 0)));
}
static sc_t quant16(const int32_t *v, int n, int qm, sc_t unit, int16_t *restrict q) {
    uint32_t mx = absmax(v, n); int32_t t[512];
    if (!mx) { memset(q, 0, 2 * (size_t)n); return (sc_t){0, 0}; }
    sc_t m = sc_norm(mx, 0), inv = sc_div(sc_norm(qm, 0), m);
    scale32(v, n, (int32_t)inv.m, -inv.e, t);
    for (int i = 0; i < n; i++) q[i] = (int16_t)t[i];
    return sc_mul(unit, sc_div(m, sc_norm(qm, 0)));
}

/* y (raw int32) and its unit. sqrt(sum) only enters the unit: one integer root per token. */
static sc_t rmsnorm(const int32_t *x, const int32_t *g, int ge, sc_t eps, sc_t sqrtn, int n, int32_t *y) {
    uint32_t mx = absmax(x, n);
    if (!mx) { memset(y, 0, 4 * (size_t)n); return (sc_t){0, 0}; }
    int sh = nbits64(mx) - 23; uint64_t S = 0;
    if (sh < -8) sh = -8;                   /* keeps eps << -2sh in range for near-zero vectors */
    if (sh > 0) for (int i = 0; i < n; i++) y[i] = (x[i] >> sh) + ((x[i] >> (sh - 1)) & 1);
    else for (int i = 0; i < n; i++) y[i] = x[i] * (1 << -sh);
    for (int i = 0; i < n; i++) S += (uint64_t)((int64_t)y[i] * y[i]);
    for (int i = 0; i < n; i++) y[i] = (int32_t)((uint64_t)((int64_t)y[i] * g[i] + (1 << 15)) >> 16);
    S += (uint64_t)rshr(eps.m, 2 * sh - eps.e);
    sc_t u = sc_div(sqrtn, sc_sqrt(sc_norm(S, 0)));
    u.e += 16 + ge;
    return u;
}

/* attention weights: w = p * (sv / max sv), rescaled to int16 with sum(w)*127 < 2^31.
 * z[] in: score in Q16 log2 units. Returns the unit of sum(w * v). */
static sc_t attn_weights(int32_t *z, const sc_t *sv, int n) {
    int32_t mx = INT32_MIN; sc_t vm = {0, 0}; uint64_t se = 0, sz = 0; uint32_t zm = 0;
    for (int t = 0; t < n; t++) {
        if (z[t] > mx) mx = z[t];
        if (sv[t].m && (!vm.m || sv[t].e > vm.e || (sv[t].e == vm.e && sv[t].m > vm.m))) vm = sv[t];
    }
    if (!vm.m) { memset(z, 0, 4 * (size_t)n); return vm; }
    sc_t inv = sc_div((sc_t){1u << 30, -30}, vm);
    for (int t = 0; t < n; t++) {
        int32_t e = exp2_neg((uint32_t)((int64_t)mx - z[t]));
        sc_t r = sc_mul(sv[t], inv);
        uint32_t rq = (uint32_t)rshr(r.m, -(r.e + 30));             /* Q30, <= 1 */
        uint32_t w = (uint32_t)(((uint64_t)(uint32_t)e * rq) >> 30);
        se += (uint32_t)e; sz += w; if (w > zm) zm = w; z[t] = (int32_t)w;
    }
    int sh = nbits64(zm) - 14, s2 = nbits64(sz) - 23;               /* 14 so that rounding stays in int16 */
    if (s2 > sh) sh = s2;
    if (sh < 0) sh = 0;
    int32_t half = sh ? 1 << (sh - 1) : 0;
    for (int t = 0; t < n; t++) z[t] = (z[t] + half) >> sh;
    sc_t u = sc_div(vm, sc_norm(se, 0)); u.e += sh;
    return u;
}

/* quantize T token vectors, then W @ q for one or more matrices sharing that input */
static void quant_in(ioai *m, const int32_t *in, int T, int n, int wide) {
#pragma omp parallel for schedule(static) if (T > 1)
    for (int t = 0; t < T; t++)
        m->sx[t] = quant(in + (long)t * n, n, wide, m->un[t], m->hi + (long)t * n, m->lo + (long)t * n);
}
typedef struct { const lin_t *l; int32_t *out; } job_t;
/* one parallel region for all matrices that share an input: small regions waste more time than small matrices */
static void lin(const ioai *m, const job_t *J, int nj, int T, int wide, int F) {
    const int n = J[0].l->cols, V = wide ? 2 * T : T, ng = n / 32; int end[4], tot = 0, w4 = 0;
    const int8_t *x[2 * CHUNK]; const int32_t *xs[2 * CHUNK];
    for (int t = 0; t < T; t++)
        if (wide) { x[2 * t] = m->hi + (long)t * n; x[2 * t + 1] = m->lo + (long)t * n; }
        else x[t] = m->hi + (long)t * n;
    for (int i = 0; i < nj; i++) { tot += (J[i].l->rows + 7) / 8; end[i] = tot; w4 |= J[i].l->bits == 4; }
    if (w4) for (int v = 0; v < V; v++) {
        int32_t *q = m->xs + (long)v * ng; xs[v] = q;
        for (int g = 0; g < ng; g++) { int32_t a = 0; for (int i = 0; i < 32; i++) a += x[v][32 * g + i]; q[g] = 8 * a; }
    }
#pragma omp parallel for schedule(dynamic, 8)
    for (int bl = 0; bl < tot; bl++) {
        int ji = 0; while (bl >= end[ji]) ji++;
        const lin_t *l = J[ji].l; int32_t *out = J[ji].out; const int R = l->rows, r0 = 8 * (bl - (ji ? end[ji - 1] : 0));
        int nr = R - r0 < 8 ? R - r0 : 8; const int8_t *w = l->w + (r0 / 8) * l->bstride;
        uint32_t sw[8] = {0}; memcpy(sw, l->sw + r0, 4 * (size_t)nr);
        for (int v = 0; v < V; v += 2) {
            int32_t o[2][8]; int nv = V - v < 2 ? 1 : 2;
            if (l->bits == 4) {
                if (nv == 2) dot_block4(2, (const uint8_t *)w, n, x + v, xs + v, o);
                else dot_block4(1, (const uint8_t *)w, n, x + v, xs + v, o);
            } else if (nv == 2) dot_block(2, w, n, x + v, l->sum + r0, o);
            else dot_block(1, w, n, x + v, l->sum + r0, o);
            for (int k = 0; k < (wide ? 1 : nv); k++) {
                int t = wide ? v / 2 : v + k, s = -(l->e + m->sx[t].e + 35 + F);
                int32_t *y = out + (long long)t * R + r0;
                if (s > 0 && s <= 62) {                 /* the normal case, vectorizable: acc*mul split in 32x32 products */
                    const uint64_t c = RSH_C(s); int64_t p[8], mx = m->sx[t].m; int32_t b[8] = {0};
                    if (l->bias) for (int r = 0; r < nr; r++) b[r] = l->bias[r0 + r];
                    for (int r = 0; r < 8; r++) p[r] = (int32_t)(((uint64_t)sw[r] * (uint32_t)mx) >> 35);
                    if (wide) for (int r = 0; r < 8; r++) p[r] = (int64_t)o[0][r] * (int32_t)p[r] * 128 + (int64_t)o[1][r] * (int32_t)p[r];
                    else for (int r = 0; r < 8; r++) p[r] = (int64_t)o[k][r] * (int32_t)p[r];
                    for (int r = 0; r < 8; r++) p[r] = RSH(p[r], c, s) + b[r];
                    for (int r = 0; r < nr; r++) y[r] = sat32(p[r]);
                } else for (int r = 0; r < nr; r++) {
                    int64_t acc = wide ? (int64_t)o[0][r] * 128 + o[1][r] : o[k][r];        /* < 2^35 */
                    int64_t mul = (int64_t)(((uint64_t)l->sw[r0 + r] * m->sx[t].m) >> 35);  /* < 2^27 */
                    y[r] = sat32(rshr(acc * mul, s) + (l->bias ? l->bias[r0 + r] : 0));
                }
            }
        }
    }
}

/* ---- decoder ------------------------------------------------------------------------------ */
static void attention(ioai *m, int li, int T) {
    const hdr_t *h = &m->h; layer_t *l = &m->L[li]; const int H = h->n_heads, K = h->n_kv, D = h->head_dim, hd = D / 2;
    int wide = m->ab[li] & A_QKV, p0 = m->pos;
    quant_in(m, m->y, T, h->dim, wide);
    lin(m, (job_t[]){{&l->q, m->a}, {&l->k, m->b}, {&l->v, m->c}}, 3, T, wide, F16);
    const long kvbase = (long)li * K * h->ctx;
    const sc_t u16 = {1u << 30, -30 - F16};
#pragma omp parallel for schedule(static) if (T > 1)
    for (int t = 0; t < T; t++) {
        const int32_t *co = m->rcos + (long)(p0 + t) * hd, *si = m->rsin + (long)(p0 + t) * hd;
        for (int pass = 0; pass < 2; pass++) {
            int32_t *q = pass ? m->b + (long)t * K * D : m->a + (long)t * H * D;
            for (int i = 0; i < (pass ? K : H); i++, q += D) {
                sc_t un = u16;
                if (h->qknorm) {
                    const norm_t *nm = pass ? &l->kn : &l->qn;
                    un = rmsnorm(q, nm->g, nm->e, (sc_t){h->qeps_m, h->qeps_e}, m->sqrthd, D, q);
                }
                rotate(q, q + hd, co, si, hd);
                if (pass) { long s = kvbase + (long)i * h->ctx + p0 + t; m->ks[s] = quant16(q, D, KMAX, un, m->kc + s * D); }
                else m->qu[t * H + i] = un;
            }
        }
        for (int i = 0; i < K; i++) {
            long s = kvbase + (long)i * h->ctx + p0 + t;
            m->vs[s] = quant(m->c + ((long)t * K + i) * D, D, 0, u16, m->vc + s * D, 0);
        }
    }
#pragma omp parallel for schedule(dynamic, 1)
    for (int j = 0; j < T * H; j++) {
        int t = j / H, i = j % H, n = p0 + t + 1; long s = kvbase + (long)(i / (H / K)) * h->ctx;
        const int32_t *q = m->a + (long)j * D; int32_t *z = m->t + (long)j * h->ctx, *o = m->c + (long)j * D;
        int16_t q16[512]; int32_t acc[512];
        sc_t sq = sc_mul(quant16(q, D, m->qmax, m->qu[j], q16), m->attc);
        for (int p = 0; p < n; p++) {
            sc_t f = sc_mul(sq, m->ks[s + p]);
            z[p] = sat32(rshr((int64_t)dot_i16(q16, m->kc + (s + p) * D, D) * f.m, -(f.e + 16)));
        }
        sc_t u = attn_weights(z, m->vs + s, n);
        memset(acc, 0, 4 * (size_t)D);
        for (int p = 0; p < n; p++) if (z[p]) axpy_i8(acc, m->vc + (s + p) * D, z[p], D);
        for (int d = 0; d < D; d++) o[d] = sat32(rshr((int64_t)acc[d] * u.m, -(u.e + F16)));
    }
    for (int t = 0; t < T; t++) m->un[t] = u16;
    wide = m->ab[li] & A_O;
    quant_in(m, m->c, T, H * D, wide);
    lin(m, &(job_t){&l->o, m->y}, 1, T, wide, h->res_f);
}

/* LFM2 mixer: (B, C, X) = in(x); y = out(C * conv(B * X)), conv causal and depthwise with a few taps.
 * q holds the input matrix, o the output one. The full history of B*X is kept, so rewinding stays exact. */
static void convmix(ioai *m, int li, int T) {
    const hdr_t *h = &m->h; layer_t *l = &m->L[li]; const int d = h->dim, K = h->conv_k, p0 = m->pos; int wide = m->ab[li] & A_QKV;
    quant_in(m, m->y, T, d, wide);
    lin(m, &(job_t){&l->q, m->a}, 1, T, wide, F16);
    for (int t = 0; t < T; t++) {
        const int32_t *B = m->a + (long)t * 3 * d, *X = B + 2 * d; int32_t *s = l->hist + (long)(p0 + t) * d;
        for (int i = 0; i < d; i++) s[i] = sat32(rshr((int64_t)B[i] * X[i], F16));
    }
#pragma omp parallel for schedule(static) if (T > 1)
    for (int t = 0; t < T; t++) {
        const int32_t *C = m->a + (long)t * 3 * d + d; int32_t *o = m->c + (long)t * d; const int p = p0 + t;
        for (int i = 0; i < d; i++) {
            int64_t a = 0;                                          /* K <= 8 terms, each < 2^54 */
            for (int k = 0; k < K; k++) if (p - K + 1 + k >= 0) a += (int64_t)l->hist[(long)(p - K + 1 + k) * d + i] * l->cv.g[i * K + k];
            o[i] = sat32(rshr(a, -l->cv.e));
        }
        int sh = nbits64(absmax_mul(o, C, d)) - 30; if (sh < 0) sh = 0;
        mul_shift(o, C, d, sh);
        m->un[t] = (sc_t){1u << 30, sh - 2 * F16 - 30};
    }
    wide = m->ab[li] & A_O;
    quant_in(m, m->c, T, d, wide);
    lin(m, &(job_t){&l->o, m->y}, 1, T, wide, h->res_f);
}

static void mlp(ioai *m, int li, int T) {
    const hdr_t *h = &m->h; layer_t *l = &m->L[li]; const int n = h->ffn; int wide = m->ab[li] & A_GU;
    quant_in(m, m->y, T, h->dim, wide);
    lin(m, (job_t[]){{&l->gate, m->a}, {&l->up, m->b}}, 2, T, wide, F16);
#pragma omp parallel for schedule(static) if (T > 1)
    for (int t = 0; t < T; t++) {
        int32_t *g = m->a + (long)t * n, *u = m->b + (long)t * n; 
        silu_vec(g, n);
        int sh = nbits64(absmax_mul(g, u, n)) - 30; if (sh < 0) sh = 0;
        mul_shift(g, u, n, sh);
        m->un[t] = (sc_t){1u << 30, sh - 32 - 30};
    }
    wide = m->ab[li] & A_DOWN;
    quant_in(m, m->a, T, n, wide);
    lin(m, &(job_t){&l->down, m->y}, 1, T, wide, h->res_f);
}

static void norm_all(ioai *m, const norm_t *nm, int T, const int32_t *x) {
    const int n = m->h.dim; const sc_t eps = {m->h.eps_m, m->h.eps_e};
#pragma omp parallel for schedule(static) if (T > 1)
    for (int t = 0; t < T; t++) m->un[t] = rmsnorm(x + (long)t * n, nm->g, nm->e, eps, m->sqrtn, n, m->y + (long)t * n);
}
static void add_res(ioai *m, int T) {
    long n = (long)T * m->h.dim; int64_t mx = m->maxres;
    for (long i = 0; i < n; i++) {
        m->x[i] = sat_add(m->x[i], m->y[i]);
        int64_t a = m->x[i] < 0 ? -(int64_t)m->x[i] : m->x[i]; if (a > mx) mx = a;
    }
    m->maxres = mx;
}

int ioai_forward(ioai *m, const int32_t *tok, int n, int32_t *logits, int mode) {
    const hdr_t *h = &m->h; const int d = h->dim;
    if (n < 0 || m->pos + n > h->ctx) return -1;
    for (int i = 0; i < n; i++) if (tok[i] < 0 || tok[i] >= h->vocab) return -1;
    for (int i0 = 0; i0 < n; i0 += CHUNK) {
        int T = n - i0 < CHUNK ? n - i0 : CHUNK;
        for (int t = 0; t < T; t++) {
            int id = tok[i0 + t]; const int8_t *w = m->emb.w + (long long)(id & ~7) * d + 4 * (id & 7); int64_t s = m->emb.sw[tok[i0 + t]];
            for (int i = 0; i < d; i++) m->x[(long)t * d + i] = sat32(rshr(w[(i >> 2) * 32 + (i & 3)] * s, -(m->emb.e + h->res_f)));
        }
        for (int li = 0; li < h->n_layers; li++) {
            norm_all(m, &m->L[li].n1, T, m->x); if (m->L[li].conv) convmix(m, li, T); else attention(m, li, T);
            add_res(m, T);
            norm_all(m, &m->L[li].n2, T, m->x); mlp(m, li, T); add_res(m, T);
        }
        m->pos += T;
        int first = mode == L_ALL ? 0 : T - 1, last_chunk = i0 + T == n;
        if (mode == L_NONE || (mode == L_LAST && !last_chunk)) continue;
        int nt = T - first; int32_t *out = mode == L_ALL ? logits + (long)i0 * h->vocab : logits;
        norm_all(m, &m->nf, nt, m->x + (long)first * d);
        int wide = m->ab[h->n_layers] & A_HEAD;
        quant_in(m, m->y, nt, d, wide); lin(m, &(job_t){&m->head, out}, 1, nt, wide, F16);
    }
    return 0;
}

/* ---- loading ------------------------------------------------------------------------------ */
static const uint8_t *al(const uint8_t *p, const uint8_t *b) { return b + (((uint64_t)(p - b) + 63) & ~63ull); }
/* section header; past the end of a truncated file it yields zeros and the final size check rejects the file */
static void rd_i32(const uint8_t *p, const uint8_t *b, uint64_t size, int32_t *v) {
    if ((uint64_t)(p - b) + 4 <= size) memcpy(v, p, 4); else *v = 0;
}
static const uint8_t *rd_lin(lin_t *l, int rows, int cols, int bias, const uint8_t *p, const uint8_t *b, uint64_t sz) {
    p = al(p, b); l->rows = rows; l->cols = cols; rd_i32(p, b, sz, &l->e); rd_i32(p + 4, b, sz, &l->bits); p += 64;
    l->bstride = l->bits == 4 ? (int64_t)cols / 32 * W4_STRIDE : 8ll * cols;
    l->sw = (const uint32_t *)p; p = al(p + 4l * rows, b); l->bias = 0;
    if (bias) { l->bias = (const int32_t *)p; p = al(p + 4l * rows, b); }
    l->w = (const int8_t *)p; return p + (uint64_t)((rows + 7) / 8) * l->bstride;
}
static const uint8_t *rd_norm(norm_t *n, int d, const uint8_t *p, const uint8_t *b, uint64_t sz) {
    p = al(p, b); rd_i32(p, b, sz, &n->e); n->g = (const int32_t *)(p + 64); return p + 64 + 4l * d;
}
static void sums(lin_t *l) {
    l->sum = calloc((size_t)l->rows + 8, 4);
    if (l->bits == 4) return;
#pragma omp parallel for schedule(static)
    for (int r = 0; r < l->rows; r++) {
        int32_t s = 0; const int8_t *w = l->w + (long long)(r & ~7) * l->cols + 4 * (r & 7);
        for (int i = 0; i < l->cols; i++) s += w[(i >> 2) * 32 + (i & 3)];
        l->sum[r] = s;
    }
}
static void *zal(uint64_t n) { void *p = calloc(1, n ? n : 1); if (!p) { fprintf(stderr, "ioai: out of memory\n"); exit(2); } return p; }

ioai *ioai_load(const char *path) {
    ioai *m = zal(sizeof *m);
#ifdef _WIN32
    LARGE_INTEGER sz;
    m->fh = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, 0, OPEN_EXISTING, 0, 0);
    if (m->fh == INVALID_HANDLE_VALUE) { free(m); return 0; }
    GetFileSizeEx(m->fh, &sz); m->size = (uint64_t)sz.QuadPart;
    m->mh = CreateFileMappingA(m->fh, 0, PAGE_READONLY, 0, 0, 0);
    m->base = m->mh ? MapViewOfFile(m->mh, FILE_MAP_READ, 0, 0, 0) : 0;
    if (!m->base) { CloseHandle(m->fh); free(m); return 0; }
#else
    int fd = open(path, O_RDONLY); struct stat st;
    if (fd < 0) { free(m); return 0; }
    fstat(fd, &st); m->size = (uint64_t)st.st_size;
    m->base = mmap(0, m->size, PROT_READ, MAP_PRIVATE, fd, 0); close(fd);
    if (m->base == MAP_FAILED) { free(m); return 0; }
#endif
    if (m->size < sizeof(hdr_t) || memcmp(m->base, "IOAI0003", 8)) { ioai_free(m); return 0; }
    memcpy(&m->h, m->base, sizeof(hdr_t));
    const hdr_t *h = &m->h; const uint8_t *b = m->base, *p = b + sizeof(hdr_t);
    int d = h->dim, qd = h->n_heads * h->head_dim, kd = h->n_kv * h->head_dim, hd = h->head_dim / 2;
    if (h->vocab < 1 || h->dim < 1 || h->ffn < 1 || h->ctx < 1 || h->n_layers > 4096 || h->n_heads < 1 || h->n_heads % (h->n_kv < 1 ? 1 : h->n_kv) || h->head_dim < 2 || h->res_f != 16 ||
        h->conv_k < 0 || h->conv_k > 8 || (h->conv_k && h->n_layers > 64) ||
        h->head_dim > 510 || h->dim % 4 || h->ffn % 4 || h->head_dim % 4 || h->dim > 65536 || h->ffn > 65536 || h->n_layers < 1 || h->n_kv < 1) { ioai_free(m); return 0; }
    p = al(p, b); m->rcos = (const int32_t *)p; p = al(p + 4l * h->ctx * hd, b);
    m->rsin = (const int32_t *)p; p += 4l * h->ctx * hd;
    p = rd_lin(&m->emb, h->vocab, d, 0, p, b, m->size);
    m->L = zal(sizeof(layer_t) * h->n_layers); m->ab = zal(h->n_layers + 1);
    for (int i = 0; i < h->n_layers; i++) {
        layer_t *l = &m->L[i];
        p = rd_norm(&l->n1, d, p, b, m->size); p = rd_norm(&l->n2, d, p, b, m->size);
        l->q.bits = l->k.bits = l->v.bits = 8; l->conv = h->conv_k && (h->conv_mask[i / 32] >> (i % 32) & 1);
        if (l->conv) {
            p = rd_norm(&l->cv, d * h->conv_k, p, b, m->size);
            p = rd_lin(&l->q, 3 * d, d, 0, p, b, m->size); p = rd_lin(&l->o, d, d, 0, p, b, m->size); goto ffn;
        }
        if (h->qknorm) { p = rd_norm(&l->qn, h->head_dim, p, b, m->size); p = rd_norm(&l->kn, h->head_dim, p, b, m->size); }
        p = rd_lin(&l->q, qd, d, h->bias, p, b, m->size); p = rd_lin(&l->k, kd, d, h->bias, p, b, m->size);
        p = rd_lin(&l->v, kd, d, h->bias, p, b, m->size); p = rd_lin(&l->o, d, qd, 0, p, b, m->size);
ffn:
        p = rd_lin(&l->gate, h->ffn, d, 0, p, b, m->size); p = rd_lin(&l->up, h->ffn, d, 0, p, b, m->size);
        p = rd_lin(&l->down, d, h->ffn, 0, p, b, m->size);
    }
    p = rd_norm(&m->nf, d, p, b, m->size);
    if (h->tied) m->head = m->emb; else p = rd_lin(&m->head, h->vocab, d, 0, p, b, m->size);
    if ((uint64_t)(p - b) > m->size) { fprintf(stderr, "ioai: truncated model file\n"); ioai_free(m); return 0; }
    for (int i = 0; i < h->n_layers; i++) {
        lin_t *l = &m->L[i].q; for (int j = 0; j < 7; j++) sums(l + j);
    }
    sums(&m->head);
    for (int i = 0; i <= h->n_layers; i++) for (int j = 0; j < (i < h->n_layers ? 7 : 1); j++) {
        const lin_t *l = i < h->n_layers ? &m->L[i].q + j : &m->head;
        if ((l->bits != 8 && l->bits != 4) || (l->bits == 4 && (l->cols % 32 || l->cols > 9472))) { fprintf(stderr, "ioai: unsupported weight layout\n"); ioai_free(m); return 0; }
    }
    for (int i = 0; i < h->n_layers; i++) if (m->L[i].conv && (m->L[i].cv.e >= 0 || m->L[i].cv.e < -62)) { fprintf(stderr, "ioai: bad convolution scale\n"); ioai_free(m); return 0; }
    if (m->emb.bits != 8) { fprintf(stderr, "ioai: embeddings must be 8 bit\n"); ioai_free(m); return 0; }
    memset(m->ab, h->abits, h->n_layers + 1);
    if (h->lab_on == 1 && h->n_layers < (int)sizeof h->lab) memcpy(m->ab, h->lab, h->n_layers + 1);
    _Static_assert(offsetof(hdr_t, lab_on) == 88 && sizeof(hdr_t) == 256, "file format");
    uint64_t kv = (uint64_t)h->n_layers * h->n_kv * h->ctx; int w = h->ffn > qd ? h->ffn : qd; if ((h->conv_k ? 3 * d : d) > w) w = h->conv_k ? 3 * d : d;
    for (int i = 0; i < h->n_layers; i++) if (m->L[i].conv) m->L[i].hist = zal(4ull * h->ctx * d);
    m->kc = zal(2 * kv * h->head_dim); m->qu = zal(sizeof(sc_t) * CHUNK * h->n_heads); m->vc = zal(kv * h->head_dim); m->ks = zal(kv * sizeof(sc_t)); m->vs = zal(kv * sizeof(sc_t));
    m->x = zal(4ull * CHUNK * d); m->y = zal(4ull * CHUNK * d);
    m->a = zal(4ull * CHUNK * w); m->b = zal(4ull * CHUNK * w); m->c = zal(4ull * CHUNK * w);
    m->t = zal(4ull * CHUNK * h->n_heads * h->ctx); m->hi = zal((uint64_t)CHUNK * w); m->lo = zal((uint64_t)CHUNK * w); m->xs = zal(8ull * CHUNK * (w / 32 + 1));
    m->sqrtn = sc_sqrt(sc_norm(d, 0)); m->sqrthd = sc_sqrt(sc_norm(h->head_dim, 0));
    m->qmax = INT32_MAX / (KMAX * h->head_dim); if (m->qmax > 32767) m->qmax = 32767;
    m->attc = sc_div((sc_t){LOG2E_Q30, -30}, sc_sqrt(sc_norm(h->head_dim, 0)));   /* log2(e)/sqrt(D) */
    return m;
}
void ioai_free(ioai *m) {
    if (!m) return;
    if (m->L) { for (int i = 0; i < m->h.n_layers; i++) { lin_t *l = &m->L[i].q; for (int j = 0; j < 7; j++) free(l[j].sum); free(m->L[i].hist); } free(m->head.sum); }
    free(m->L); free(m->ab); free(m->kc); free(m->vc); free(m->ks); free(m->qu); free(m->vs); free(m->x); free(m->y);
    free(m->a); free(m->b); free(m->c); free(m->t); free(m->hi); free(m->lo); free(m->xs);
#ifdef _WIN32
    UnmapViewOfFile(m->base); CloseHandle(m->mh); CloseHandle(m->fh);
#else
    munmap((void *)m->base, m->size);
#endif
    free(m);
}
int ioai_info(const ioai *m, int w) {
    int64_t v[] = {m->h.vocab, m->h.dim, m->h.n_layers, m->h.ctx, m->pos, m->maxres, m->h.res_f};
    return w >= 0 && w < 7 ? (int)v[w] : -1;
}
const char *ioai_kernel(void) { return K_NAME; }
void ioai_seek(ioai *m, int pos) { if (pos >= 0 && pos <= m->pos) m->pos = pos; }
void ioai_set_abits(ioai *m, int layer, int mask) {
    if (layer < 0) memset(m->ab, mask, m->h.n_layers + 1); else if (layer <= m->h.n_layers) m->ab[layer] = (uint8_t)mask;
}
int ioai_argmax(const int32_t *l, int n) { int b = 0; for (int i = 1; i < n; i++) if (l[i] > l[b]) b = i; return b; }

/* ---- operators exported for conformance tests ---------------------------------------------- */
void ioai_op_silu(const int32_t *x, int32_t *y, int n) { for (int i = 0; i < n; i++) y[i] = x[i]; silu_vec(y, n); }
void ioai_op_exp2(const uint32_t *x, int32_t *y, int n) { for (int i = 0; i < n; i++) y[i] = exp2_neg(x[i]); }
void ioai_op_quant(const int32_t *x, int n, int wide, int32_t *q, uint32_t *m, int32_t *e) {
    if (wide > 1) {                                                 /* wide = qmax of the int16 path */
        int16_t *t = zal(2 * (uint64_t)n); sc_t s = quant16(x, n, wide, (sc_t){1u << 30, -30}, t);
        for (int i = 0; i < n; i++) q[i] = t[i];
        *m = s.m; *e = s.e; free(t); return;
    }
    int8_t *hi = zal(n), *lo = zal(n); sc_t s = quant(x, n, wide, (sc_t){1u << 30, -30}, hi, lo);
    for (int i = 0; i < n; i++) q[i] = wide ? hi[i] * 128 + lo[i] : hi[i];
    *m = s.m; *e = s.e; free(hi); free(lo);
}
void ioai_op_rmsnorm(const int32_t *x, const int32_t *g, int ge, uint64_t em, int ee, int n, int32_t *y, uint32_t *m, int32_t *e) {
    sc_t s = rmsnorm(x, g, ge, sc_norm(em, ee), sc_sqrt(sc_norm(n, 0)), n, y); *m = s.m; *e = s.e;
}
void ioai_op_attn(const int32_t *z, const uint32_t *unused_m, const int32_t *unused_e, const uint32_t *vm, const int32_t *ve,
                  int n, int32_t *w, uint32_t *m, int32_t *e) {
    (void)unused_m; (void)unused_e;
    sc_t *sv = zal(sizeof(sc_t) * n); for (int i = 0; i < n; i++) { sv[i].m = vm[i]; sv[i].e = ve[i]; w[i] = z[i]; }
    sc_t s = attn_weights(w, sv, n); *m = s.m; *e = s.e; free(sv);
}

/* ---- SHA-256 (for model and transcript fingerprints) ---------------------------------------- */
static uint32_t rr(uint32_t x, int n) { return x >> n | x << (32 - n); }
void ioai_sha256(const void *data, uint64_t len, uint8_t out[32]) {
    static const uint32_t k[64] = {
0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
    uint32_t s[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    const uint8_t *d = data; uint64_t total = ((len + 8) / 64 + 1) * 64;
    for (uint64_t o = 0; o < total; o += 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; i++) {
            uint32_t v = 0;
            for (int j = 0; j < 4; j++) {
                uint64_t p = o + 4 * i + j; uint8_t c;
                if (p < len) c = d[p]; else if (p == len) c = 0x80; else if (p >= total - 8) c = (uint8_t)((len * 8) >> (8 * (total - 1 - p))); else c = 0;
                v = v << 8 | c;
            }
            w[i] = v;
        }
        for (int i = 16; i < 64; i++) w[i] = w[i-16] + (rr(w[i-15],7)^rr(w[i-15],18)^(w[i-15]>>3)) + w[i-7] + (rr(w[i-2],17)^rr(w[i-2],19)^(w[i-2]>>10));
        uint32_t a[8]; memcpy(a, s, 32);
        for (int i = 0; i < 64; i++) {
            uint32_t t1 = a[7] + (rr(a[4],6)^rr(a[4],11)^rr(a[4],25)) + ((a[4]&a[5])^(~a[4]&a[6])) + k[i] + w[i];
            uint32_t t2 = (rr(a[0],2)^rr(a[0],13)^rr(a[0],22)) + ((a[0]&a[1])^(a[0]&a[2])^(a[1]&a[2]));
            memmove(a + 1, a, 28); a[4] += t1; a[0] = t1 + t2;
        }
        for (int i = 0; i < 8; i++) s[i] += a[i];
    }
    for (int i = 0; i < 32; i++) out[i] = (uint8_t)(s[i / 4] >> (24 - 8 * (i % 4)));
}
