# Local measurements on the project itself (first-party, run 2026-12-23)

Not web research. Source: diagnostica_int8.py / diagnostica_int8.json in this folder, plus results/raw/*.json.
Model: Qwen2.5-0.5B-Instruct, CPU, x86. Ratio = perplexity vs FP. "wiki" = 512 tokens of WikiText-2 test
(2 windows of 256): SMALL sample, differences of 1-3% are not significant (no error bars). "short" = the project's ~100-token passage.

| Config | short ratio | wiki ratio | lowest sampled cosine excluding token 0 |
|---|---|---|---|
| INT8 as in project (per-tensor) | 61,190 | 47,510 | -0.30 |
| INT8 per-token linears + smoothing, as in project (norm still per-tensor) | 49,990 | 100,300 | -0.31 |
| INT8 per-tensor linears, RMSNorm per-token | 4.46 | 4.42 | 0.81 |
| INT8 per-tensor linears, RMSNorm per-token, down_proj of layers 2,3,21 at INT16 | 1.28 | 1.45 | 0.91 |
| INT8 per-token everywhere | 1.027 | 1.051 | 0.996 |
| INT8 per-token everywhere + smoothing alpha 0.5 | 1.062 | 1.070 | 0.997 |
| INT16 as in project | 1.004 | 1.021 | 0.9985 |
| INT16, RMSNorm per-token | 0.983 | 1.009 | 0.9986 |

Findings
1. FP model: token 0 holds 98.8%-99.95% of the residual-stream energy from hidden state 3 to 21, and ~9% from 22 on.
2. So per-tensor RMSNorm scale is set by token 0 and other tokens get rounded away. The damage starts around layers 3-7
   (cosine without token 0 falls to 0.38 by hidden state 7) but the project's cosine still reads 0.999. The sudden "collapse at layer 22" is
   only where the massive activation disappears and stops masking the error. The project metric was misleading.
3. The dominant fix is the per-token scale in RMSNorm. All per-token scales here are dynamic and integer-pipeline compatible in
   principle, but the scale computation (max per token, division) is simulated in float.
4. Smoothing adds no measurable benefit here once everything is per-token (1.070 vs 1.051, inside sample noise).
   It also uses statistics of the evaluated batch (oracle), so its numbers would be optimistic if anything.

Contradictions with project docs (must be stated in the report)
- docs/findings says INT8 stays bounded and faithful, error accumulation risk "retired", and per-token "almost does not help".
  Real model: INT8 as implemented collapses; per-token is the decisive fix. Synthetic tests lacked a massive token-0 activation:
  their massive activations were in fixed channels on all tokens.
- INT16 as implemented: final cosine 0.99964, misses the project's own >= 0.9999 criterion.
- CLAUDE.md lists the real-model validation as still open, while results/raw already holds three real runs from 29 June, not in findings.

Scope limits of the "integer-only" claim in the code today
- On the real model only Linear matmuls and RMSNorm are patched. SiLU, softmax, q@k, a@v, rotary embeddings, residual adds,
  elementwise gate product and lm_head are floating point. int_silu_t and int_softmax_t exist but are not wired in.
- Every operator dequantizes to float at its output (fake-quant style); rescaling between operators is float, no integer requantization.
- Scales are computed at runtime with float max/division. Bias is float.
- Nothing has run on edge hardware: bench/ is a skeleton. No latency or energy number exists.
