#ifndef IOAI_H
#define IOAI_H
#include <stdint.h>
#ifdef _WIN32
#define IOAI_API __declspec(dllexport)
#else
#define IOAI_API __attribute__((visibility("default")))
#endif
typedef struct ioai ioai;
/* activation precision per projection group: 0 = 8 bit, 1 = 15 bit (two INT8 passes) */
enum { A_QKV = 1, A_O = 2, A_GU = 4, A_DOWN = 8, A_HEAD = 16 };
enum { L_NONE = 0, L_LAST = 1, L_ALL = 2 };

IOAI_API ioai *ioai_load(const char *path);
IOAI_API void ioai_free(ioai *m);
IOAI_API int ioai_info(const ioai *m, int what);   /* 0 vocab 1 dim 2 layers 3 ctx 4 pos 5 max|residual| (raw Q) 6 res_f */
IOAI_API const char *ioai_kernel(void);
IOAI_API void ioai_seek(ioai *m, int pos);         /* drop the KV cache after pos (0 = reset) */
IOAI_API void ioai_set_abits(ioai *m, int layer, int mask);     /* layer -1 = all */
/* Append n tokens. Logits are Q16 int32. Returns 0, or -1 on bad input / full context.
 * The result does not depend on how a sequence is split across calls. */
IOAI_API int ioai_forward(ioai *m, const int32_t *tok, int n, int32_t *logits, int mode);
IOAI_API int ioai_argmax(const int32_t *logits, int n);
IOAI_API void ioai_sha256(const void *data, uint64_t len, uint8_t out[32]);
/* raw operators, exported for the conformance tests */
IOAI_API void ioai_op_silu(const int32_t *x, int32_t *y, int n);
IOAI_API void ioai_op_exp2(const uint32_t *x, int32_t *y, int n);
IOAI_API void ioai_op_quant(const int32_t *x, int n, int wide, int32_t *q, uint32_t *m, int32_t *e);
IOAI_API void ioai_op_rmsnorm(const int32_t *x, const int32_t *g, int ge, uint64_t eps_m, int eps_e, int n,
                              int32_t *y, uint32_t *m, int32_t *e);
IOAI_API void ioai_op_attn(const int32_t *acc, const uint32_t *sm, const int32_t *se, const uint32_t *vm,
                           const int32_t *ve, int n, int32_t *w, uint32_t *m, int32_t *e);
#endif
