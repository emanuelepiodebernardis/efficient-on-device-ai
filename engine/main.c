/* ioai <model.bin> <ids.txt> <n_generate> [chunk] [abits]
 * Reads whitespace-separated token ids, decodes greedily, prints ids and a fingerprint of all logits. */
#include "ioai.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static int64_t us(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (int64_t)t.tv_sec * 1000000 + t.tv_nsec / 1000; }
int main(int c, char **v) {
    if (c < 4) { fprintf(stderr, "usage: %s model.bin ids.txt n_generate [chunk] [abits]\n", v[0]); return 2; }
    ioai *m = ioai_load(v[1]); FILE *f = fopen(v[2], "r");
    if (!m || !f) { fprintf(stderr, "cannot open model or ids\n"); return 2; }
    int ctx = ioai_info(m, 3), V = ioai_info(m, 0), n = 0, ng = atoi(v[3]), ch = c > 4 ? atoi(v[4]) : 0;
    if (c > 5 && atoi(v[5]) >= 0) ioai_set_abits(m, -1, atoi(v[5]));
    int32_t *t = malloc(4 * (size_t)ctx), *l = malloc(4 * (size_t)V); uint8_t st[64] = {0};
    while (n < ctx && fscanf(f, "%d", &t[n]) == 1) n++;
    if (ch < 1) ch = n;
    int64_t t0 = us();
    for (int i = 0; i < n; i += ch) if (ioai_forward(m, t + i, n - i < ch ? n - i : ch, l, L_LAST)) return 1;
    int64_t t1 = us(); int g = 0;
    for (;;) {
        ioai_sha256(l, 4ull * V, st + 32); ioai_sha256(st, 64, st);    /* chain = H(chain || H(logits)) */
        if (g == ng || n + g >= ctx) break;
        int32_t k = ioai_argmax(l, V); printf("%d ", k); g++;
        if (ioai_forward(m, &k, 1, l, L_LAST)) return 1;
    }
    int64_t t2 = us(); printf("\nsha256 "); for (int i = 0; i < 32; i++) printf("%02x", st[i]);
    fprintf(stderr, "kernel %s | prefill %d tok %lld ms | decode %d tok %lld ms\n", ioai_kernel(), n, (long long)(t1 - t0) / 1000, g, (long long)(t2 - t1) / 1000);
    printf("\n"); ioai_free(m); return 0;
}
