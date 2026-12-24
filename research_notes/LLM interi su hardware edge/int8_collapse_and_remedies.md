# INT8 activation collapse in small GLU/SwiGLU LLMs, and known remedies (as of December 2026)

Reading guide for the writer:
- Unless marked otherwise, every number below was read in the full text of the primary source (arXiv HTML, repo source file). Items marked **[unverified]** were not.
- Most 2026 items are arXiv preprints; I did not check peer-review status. The Substack post is not peer reviewed.
- "Inferences" are my own reasoning, not claims made by the sources.
- PPL = perplexity. "Per-tensor static" = one scale fixed offline. "Per-token dynamic" = one scale per token, computed at run time.

## 1. Who documented this, and where and on which token do the spikes occur?

### Takeaway
The collapse is well known and has a precise published match: GLU models develop huge activations at the `down_proj` input of a few early and late layers, on one or a few tokens (usually the first). An independent profile of Qwen2.5-0.5B-Instruct finds the same three layers (2, 3, 21), and W8A8 per-tensor static PPL near 10,000 is published for LLaMA2-7B and LLaMA3-8B.

### Cited Findings

**Closest match: activation spikes in GLU (Yang et al., May 2024)**
- Spikes occur at the inputs of FFN `down` modules in early and late layers. They come from the Hadamard product inside the GLU; non-GLU models do not show them at module inputs — [arXiv 2405.14428](https://arxiv.org/html/2405.14428)
- Spikes sit on a couple of tokens (BOS, newline, apostrophe). The largest is on the first instance of the token; later instances are modest — [arXiv 2405.14428](https://arxiv.org/html/2405.14428)
- Their diagnostic is the max/median ratio of token-wise input scales. Quantizing only the 4 modules with the highest ratio raises PPL: LLaMA-2-13B 6.84 → 15.09, Mistral-7B 8.35 → 69.45, Gemma-7B 10.85 → 85.83. Quantizing the 4 middle or 4 lowest modules changes almost nothing — [arXiv 2405.14428, Table 1](https://arxiv.org/html/2405.14428)
- Models tested: LLaMA-2/3, Mistral, Mixtral, SOLAR, Gemma. Qwen and Llama 3.2 were not tested — [arXiv 2405.14428](https://arxiv.org/html/2405.14428)

**Same collapse magnitude: CushionCache (Son et al., June 2024)**
- W8A8 per-tensor static, WikiText-2 PPL: LLaMA2-7B 5.47 → 9250.33; LLaMA3-8B 6.13 → 9759.46; Mistral-7B 5.25 → 85.51. Non-GLU models barely move: OPT-6.7B 10.86 → 11.45, BLOOM-7B 11.37 → 11.93 — [arXiv 2406.12016, Table 1](https://arxiv.org/html/2406.12016)
- SmoothQuant does not rescue it (O3, per-tensor static): 15439.73 and 14022.91 on LLaMA2-7B and LLaMA3-8B, worse than without it — [arXiv 2406.12016, Table 1](https://arxiv.org/html/2406.12016)

**Qwen2 / Qwen2.5 specifically**
- Qwen2.5-0.5B-Instruct, `mlp.down_proj` peak activation: layer 2 = 1,656; layer 3 = 1,012; layer 21 = 1,648; layer 5 = 52; 20 layers stay between 5.34 and 36.75. Excess kurtosis is about 36,000 in layers 2, 3 and 21 — [Swizzle/ML Blueprints blog](https://mlblueprints.substack.com/p/weight-space-programming-on-real) (not peer reviewed; the post contains other hype-like claims, but these layer figures are specific)
- Pre-trained Qwen2.5-0.5B shows outliers > 1000 in most layers on real data, and still does with Gaussian-noise input. A randomly initialized copy stays < 10. The authors conclude the outliers come from the weights, not the data — [TWEO, arXiv 2511.23225, Fig. 1](https://arxiv.org/html/2511.23225)
- Qwen2.5-7B: massive activations at token position 0, channels 458 (−9057) and 2570 (−5757), cancelled near the end with opposite sign (+9178, +4646). Llama-3.2-3B: position 0, channels 588 (−328) and 1016 (−303) — [arXiv 2505.21670, Table 1](https://arxiv.org/html/2505.21670)
- Qwen-2-7B and Llama-3-8B have outlier tokens **only at the initial position**; Llama-2-7B also has them on delimiters — [PrefixQuant, arXiv 2410.05265](https://arxiv.org/html/2410.05265)
- Residual-stream maxima: Qwen2.5-1.5B 7,968; 7B 13,248; 32B 30,848. Qwen2.5 follows a "jump-and-plateau" pattern. The survey does not include 0.5B — [arXiv 2605.15572](https://arxiv.org/html/2605.15572)
- The Qwen2.5-0.5B tokenizer has `add_bos_token: false` and `bos_token: null` — [HF tokenizer_config](https://huggingface.co/Qwen/Qwen2.5-0.5B/raw/main/tokenizer_config.json)

**Foundational and mechanism work**
- Sun et al. named massive activations: fewer than about 10 among tens of millions, in fixed feature dimensions, on the starting token and sometimes the first delimiter. They appear abruptly after one early layer and fade in the last layers. Setting them to zero gives infinite PPL on LLaMA2-7B — [arXiv 2402.17762](https://arxiv.org/html/2402.17762)
- Super weights: the critical single weight is always in an early-layer `mlp.down_proj` and creates the "super activation" that persists through skip connections. Pruning one raises PPL by 3 orders of magnitude — [arXiv 2411.07191](https://arxiv.org/html/2411.07191)
- 2026: massive activations emerge in one "Massive Emergence Layer", driven jointly by the pre-FFN RMSNorm and the FFN weights; attention sinks appear in the next layer (case study: Qwen3-4B) — [arXiv 2605.08504](https://arxiv.org/html/2605.08504)
- 2026: PhaseQuant finds quantization damage concentrated where massive activations appear (early) and disappear (late) — [arXiv 2606.12487](https://arxiv.org/html/2606.12487)

### Inferences
- The local result (layers 2, 3, 21) is independently corroborated, so it is a property of the model and not a harness bug. Early layers 2–3 probably create the massive residual values and layer 21 of 24 probably cancels them, matching the opposite-sign pattern reported on Qwen2.5-7B.
- Qwen2.5 has no BOS token, so the spike should sit on **whatever token comes first**. The model itself can therefore see it at every new sequence start, including each evaluation window.
- Range arithmetic: with a peak of 1,656, the INT8 step is 1656/127 ≈ 13. For the residual stream of Qwen2.5-1.5B (peak 7,968; the peak token's median magnitude is 13.9) the INT8 step is ≈ 63, so typical values round to zero. At INT16 the step is ≈ 0.24. This alone explains "INT8 collapses, INT16 is lossless".

### Gaps
- No peer-reviewed paper gives a per-layer, per-token spike map for Qwen2.5-0.5B, or for Llama 3.2 1B.
- I found no published W8A8 per-tensor PPL for Qwen2.5-0.5B.

## 2. How do the remedies compare, and which need extra runtime work?

### Takeaway
The cheapest proven fix is to give a few `down_proj` inputs 16 bits: about 10% of layers (3 of 28) recovers almost all the loss. Per-token scaling and a fixed prefix also nearly close the gap at W8A8. SmoothQuant alone fails on per-tensor activations, and mergeable rotations do not reach the `down_proj` input.

### Cited Findings

**Residual stream / norm input: often overlooked**
- SmoothQuant leaves LayerNorm, Softmax and element-wise operations in FP16 — [arXiv 2211.10438](https://arxiv.org/html/2211.10438)
- When the residual stream is also quantized, SmoothQuant collapses. GPT-2 XL (FP 13.84), per-tensor activations: 14.81 with residual in FP → **1876.70** with residual quantized. With per-token scales: 14.01 → 21.93 — [TWEO, arXiv 2511.23225, Table 4](https://arxiv.org/html/2511.23225)

**Mixed precision (a few layers at INT16)**
- Quant.npu, Llama-3.2-3B, integer-only static on a Qualcomm NPU: promoting only 3 of 28 `down_proj` inputs to 16-bit gives PPL 22.09, against 30.89 with all at 8-bit and 21.56 with all at 16-bit (W4 weights) — [arXiv 2605.20295, Table 2](https://arxiv.org/html/2605.20295)
  - Caution: the FP32 row of that table (22.64) equals the paper's Qwen3-1.7B baseline, not its Llama-3.2-3B baseline (16.85 in Table 1). Use the relative differences only.
- Quant.npu, W8A8 with 8-bit KV and **16-bit `down_proj` inputs in the baselines**: Qwen2.5-3B PPL 13.84 (FP) → 14.68 with plain ExecuTorch PTQ, 13.82 with the full method. Llama-3.2-3B 16.85 → 17.76 and 16.42 — [arXiv 2605.20295, Tables 1 and 7](https://arxiv.org/html/2605.20295)
- QFeM (leave high-ratio modules unquantized) on W8A8: LLaMA-2-13B 34.09 → 5.24 with only 6 of 160 modules excluded (FP 4.79); LLaMA-2-7B 8.63 → 5.76 with 17 of 128 excluded (FP 5.27) — [arXiv 2405.14428, Tables 2 and 3](https://arxiv.org/html/2405.14428)
- Cost on a phone NPU: moving from W8A16 to MobileQuant's W8A8 (non-linear operators kept higher) cuts TinyLlama prompt encoding from 510 to 276 ms and per-token generation from 54 to 46 ms — [MobileQuant, arXiv 2408.13933, Table 8](https://arxiv.org/html/2408.13933)

**Per-token dynamic scaling**
- W8A8 linear layers, WikiText-2: LLaMA3-8B 6.22 (FP 6.13), LLaMA2-7B 5.47 (FP 5.47). Per-tensor dynamic is much worse: 23.86 and 8.01 — [arXiv 2406.12016, Table 1](https://arxiv.org/html/2406.12016)
- Latency overhead on a GPU is small: 51.75 vs 48.71 ms per token against per-tensor static — [arXiv 2406.12016, Table 8](https://arxiv.org/html/2406.12016)
- I-LLM shows dynamic scaling can be integer-only: scales are dyadic numbers (m/2^k), min/max come from the integer accumulator, log2 uses the most significant bit, and RMSNorm uses an integer square root — [arXiv 2405.17849](https://arxiv.org/html/2405.17849)
- I-LLM reports that quantizing the norm causes a visible accuracy drop, "due to residual connections". Its authors state they had **no hardware latency results** — [arXiv 2405.17849](https://arxiv.org/html/2405.17849)

**Prefix tokens**

| Method (W8A8) | Model | PPL | FP | Source |
|---|---|---|---|---|
| PrefixQuant, per-tensor static | LLaMA-2-7B | 5.48 | 5.47 | [2410.05265, T13](https://arxiv.org/html/2410.05265) |
| PrefixQuant, per-tensor static | LLaMA-3-8B | 6.17 | 6.14 | [2410.05265, T12–13](https://arxiv.org/html/2410.05265) |
| CushionCache, per-tensor static | LLaMA-3-8B | 7.41 (from 9759) | 6.13 | [2406.12016, T1](https://arxiv.org/html/2406.12016) |
| QFeP, per-tensor dynamic | LLaMA-2-7B | 5.76 (from 8.63) | 5.27 | [2405.14428, T3](https://arxiv.org/html/2405.14428) |

- For Qwen-2-7B, PrefixQuant needs a single prefix token ("[BOS]"). At W4A8KV4 static it gets PPL 8.04 (FP 7.14), and 7.36 with dynamic scales — [arXiv 2410.05265, Tables 5 and 15](https://arxiv.org/html/2410.05265)
- Search takes 12 seconds for Llama-2-7B, against about 12 hours of greedy search for CushionCache on LLaMA3-8B — [arXiv 2410.05265](https://arxiv.org/html/2410.05265); [arXiv 2406.12016, Table 6](https://arxiv.org/html/2406.12016)
- PrefixQuant's prefix KV entries stay in full precision even in the quantized model — [arXiv 2410.05265](https://arxiv.org/html/2410.05265)

**SmoothQuant and learned scaling**
- SmoothQuant's LLaMA results use per-token activations and alpha 0.8, not per-tensor — [arXiv 2211.10438, Tables 6–7](https://arxiv.org/html/2211.10438)
- With per-tensor dynamic activations it does not fix the spikes: LLaMA-2-13B PPL 34.87 with SmoothQuant alone, 5.12 when QFeM is added — [arXiv 2405.14428, Table 4](https://arxiv.org/html/2405.14428)
- On small models, static per-tensor SmoothQuant gives TinyLlama-1.1B 177 (FP 14.9). Adding a scaling between `up_proj` and `down_proj` gives 27.1; learned scaling plus learned ranges end to end (MobileQuant) gives 15.5 — [arXiv 2408.13933, Tables 1 and 4](https://arxiv.org/html/2408.13933)
- MobileQuant also attributes the drop mainly to `down_proj` input activations — [arXiv 2408.13933](https://arxiv.org/html/2408.13933)

**Rotations**
- QuaRot at INT8 is near lossless: Llama-2-7B 5.50 (FP 5.47). It inserts an online Hadamard before `down_proj`, run in FP16/FP32 — [arXiv 2404.00456, Tables 3 and 10](https://arxiv.org/html/2404.00456)
- SpinQuant W4A8KV8 on Llama-3.2-1B (FP 13.4): RTN 20.7, SmoothQuant about 100, merged rotations only 15.3, with online Hadamard 14.3. The online step adds about 8% latency — [arXiv 2405.16406, Table 1](https://arxiv.org/html/2405.16406)
- Rotations R1 and R2 merge into the weights. The one covering the `down_proj` input (R4) must run online; without it that input keeps severe outliers — [arXiv 2605.20295](https://arxiv.org/html/2605.20295)
- Rotation does not remove token-wise outliers. In Llama-2-7B the top-1/median ratio at `down_proj` inputs falls from 4161 to 461 with Hadamard, and to 2.4 with prefix tokens added — [arXiv 2410.05265](https://arxiv.org/html/2410.05265)
- DFRot refines the rotation with extra weight on massive-activation tokens. Its key result: keeping just those tokens in FP16 removes the whole gap between random-orthogonal and Hadamard rotation — [arXiv 2412.00648](https://arxiv.org/html/2412.00648)
- Qwen2.5-0.5B's `down_proj` width is 4864 = 256·19, which QuaRot's code cannot rotate in one piece. A full-width Hadamard (H76⊗H64) exists, but here it changes little: A4 per-token PPL 15.15 vs 15.38 for blocks (FP 13.07) — [arXiv 2609.23125](https://arxiv.org/html/2609.23125v2)

**Holding out the outlier (split execution)**
- Restoring one scalar super activation per tensor recovers 71–83% of SmoothQuant's gain on Llama-7B/13B/30B. This was measured with per-token activations, where the baseline was already fine — [arXiv 2411.07191, Table 3](https://arxiv.org/html/2411.07191)
- llm.npu runs outlier channels (0.1–0.3% of channels) separately on the CPU while the NPU does per-tensor INT8. Accuracy is on average 1% below FP16, and up to 32.9% above SmoothQuant — [arXiv 2407.05858](https://arxiv.org/html/2407.05858)

**Group / block scaling**
- Finer activation and weight groups help modestly at 4 bits: QuaRot Llama-2-7B 6.10 → 5.88 with groups of 64 — [arXiv 2404.00456, Table 4](https://arxiv.org/html/2404.00456)
- On mobile NPUs, per-group quantization cost 8.1–10.7× more inference overhead than per-tensor — [arXiv 2407.05858](https://arxiv.org/html/2407.05858)

**Training-time fixes**
- TWEO adds a loss term that keeps activations below about 20. GPT-2 Medium, full per-tensor W8A8: 16.50 against 1491.11 for the standard model — [arXiv 2511.23225, Table 3](https://arxiv.org/html/2511.23225)
- Gated attention reduces massive activations and attention sinks, but is an architecture change — [arXiv 2505.06708](https://arxiv.org/html/2505.06708)

**Conflict in the literature: can the spike simply be clipped?**
- arXiv 2505.21670 reports that replacing the massive activations at the `down_proj` *input* with zero barely changes PPL (Qwen2.5-7B 6.52 → 6.64; Llama-3.2-3B 5.57 → 6.24), while doing so at the `down_proj` *output* is catastrophic (Qwen2.5-7B → 71,836) — [arXiv 2505.21670, Table 2](https://arxiv.org/html/2505.21670)
- Sun et al. report that zeroing them in the hidden state destroys the model, but **replacing them with their fixed mean value leaves PPL unchanged** (LLaMA2-7B 5.47, LLaMA2-13B 4.88). They conclude massive activations act as fixed biases — [arXiv 2402.17762, Table 3](https://arxiv.org/html/2402.17762)

### Inferences

Compatibility with a strictly integer-only CPU runtime:

| Remedy | Integer-only? | Extra runtime work |
|---|---|---|
| INT16 at a few `down_proj` inputs and all norm inputs | Yes | INT16×INT8 kernel for about 3 layers. Overflow risk: 32767·127·4864 ≈ 2.0e10 exceeds INT32, so use a 64-bit accumulator, fewer bits, or two INT8 passes (high/low byte) |
| Per-token INT8 scale | Yes, with dyadic scales | One max-abs scan and one multiplier/shift per token |
| Fixed prefix token(s) | Yes, if prefix KV is stored as INT8/INT16 (papers keep it in FP; needs testing) | None per token; uses 1–3 KV slots |
| Offline scaling (SmoothQuant, learned) | Yes | None |
| Merged rotations R1/R2 | Yes | None, but the residual changes basis, so RMSNorm gain must be folded into the weights |
| Online Hadamard at `down_proj` | Possible (add/subtract only) but wider intermediates; papers use FP | One transform per layer per token; awkward width 4864 |
| Outlier split | Yes | Detection, small second matmul, merge |

- **Most likely reason the local rescue failed:** RMSNorm stayed per-tensor INT8. The TWEO Table 4 experiment reproduces exactly that pattern, and SmoothQuant and MobileQuant explicitly keep normalization above 8 bits. I-LLM does use 8-bit norm inputs, but with per-channel scales after learned smoothing. I did not confirm how CushionCache and PrefixQuant treat norm inputs; their tables describe linear-layer and KV quantization.
- RMSNorm is scale-invariant per token, so a per-token scale on its input cancels out. An integer RMSNorm needs only the integer mantissas, which makes per-token or block-floating-point norm input nearly free.
- Because massive activations behave as constants (Sun et al.), an integer runtime could store them as precomputed INT32 constants added after the INT8 path. This is my extrapolation; I found no implementation of it.
- SmoothQuant cannot fix a token-wise spike by design: it uses one factor per channel for all tokens, and the spike lives on one token.

### Gaps
- No source compares all remedies on one model with one protocol; the numbers above come from different setups and must not be ranked against each other directly.
- I found no published CPU (Arm) latency for INT16 `down_proj` inputs in an integer-only LLM runtime.
- The clipping claim of arXiv 2505.21670 has not been reproduced elsewhere that I found, and it sits oddly with its own output-side result. Test it before relying on it.

## 3. Do massive activations dominate cosine similarity and relative L2?

### Takeaway
Yes in principle, and there is strong indirect evidence, but I found no paper that makes exactly this argument about cosine. The nearest direct evidence is that global similarity metrics (CKA, MSE) misorder quantization damage.

### Cited Findings
- Two of 2,048 tokens account for 94.7% of the quantization MSE at the output of block 2 in Llama-2-7B (4-bit per-token) — [arXiv 2410.05265, Fig. 1](https://arxiv.org/html/2410.05265)
- Similarity scores can look healthy on a broken model: one setting raised PPL to 7,437,245 times baseline while CKA was still 0.916. Ordering settings by MSE was wrong 29.0% of the time, by CKA 37.6% — [arXiv 2609.23125, App. D.4.1](https://arxiv.org/html/2609.23125v2)
- That study keeps the first-position massive activation in the forward pass but **excludes it from every statistic** — [arXiv 2609.23125, Sec. 2](https://arxiv.org/html/2609.23125v2)
- A 2026 analysis of why PTQ works tracks relative hidden-error norm (≈0.15) together with cosine (≈0.98) at the final layer. It excludes about 0.28% of positions whose extreme values would dominate the averages — [arXiv 2609.11716](https://arxiv.org/html/2609.11716v1)
- PPL also has limits. Across four models it ranks 33 of 34 pairs of quantizer settings correctly, but a 6–16% PPL rise comes with a 10–23% drop in closed-book QA accuracy — [arXiv 2609.23125](https://arxiv.org/html/2609.23125v2)
- DFRot also warns that WikiText-2 PPL is not a good indicator of downstream performance — [arXiv 2412.00648](https://arxiv.org/html/2412.00648)
- Useful diagnostics proposed: max/median ratio of token-wise scales — [arXiv 2405.14428](https://arxiv.org/html/2405.14428); mean relative error per element — [arXiv 2605.20295, Eq. 4](https://arxiv.org/html/2605.20295); crest factor (peak/RMS) and share of energy rounded to zero — [arXiv 2609.23125](https://arxiv.org/html/2609.23125v2)

### Inferences
- A cosine or relative L2 computed over the flattened hidden state is governed by the first token, whose squared norm is orders of magnitude above the rest. It can read ≈1.0 while other tokens are destroyed.
- The effect can also reverse: if the massive value itself is damaged, the global metric looks bad while ordinary tokens are fine.
- The project's cosine success thresholds should therefore be computed per token, reported as median and 5th percentile, with position 0 reported separately and, ideally, massive channels masked in a second version.
- Add a knowledge-heavy task (closed-book QA) next to PPL.

### Gaps
- No source found that directly demonstrates cosine inflation by massive activations in quantization evaluation. A small controlled experiment on this could be a novel, publishable point; I cannot rule out prior work I missed.

## 4. What precision do practical deployments use?

### Takeaway
Shipping recipes avoid per-tensor INT8 activations. Qualcomm's static NPU path uses 16-bit activations, including for Qwen2.5-0.5B. The CPU path uses 8-bit per-token dynamic activations.

### Cited Findings
- ExecuTorch's Qualcomm recipe for **Qwen2.5-0.5B** is 16a4w by default with 16a4w block weights (block 16), per-tensor min/max activations. It does not enable the 8-bit KV annotation, so KV I/O is 16-bit — [static_llm_quant_recipe.py](https://github.com/pytorch/executorch/blob/main/examples/qualcomm/oss_scripts/llama/static_llm_quant_recipe.py) (main branch, read 2026-12-23; may change)
- The Llama 3.2 1B recipe uses 16-bit activations, raises weights to 8-bit for `down_proj` in layers 0–3 with the note "Down proj layer is sensitive", and uses 8-bit KV — [static_llm_quant_recipe.py](https://github.com/pytorch/executorch/blob/main/examples/qualcomm/oss_scripts/llama/static_llm_quant_recipe.py)
- In that file, every LLM recipe that sets a default uses 16-bit activations (16a4w, 16a4w_block or 16a8w); none defaults to 8a8w — [same file](https://github.com/pytorch/executorch/blob/main/examples/qualcomm/oss_scripts/llama/static_llm_quant_recipe.py)
- 8a8w is nevertheless the generic default of the QNN quantizer, with 16a16w, 16a8w, 16a4w and 16a4w_block also supported — [ExecuTorch Qualcomm docs](https://github.com/pytorch/executorch/blob/main/docs/source/backends-qualcomm.md)
- RMSNorm in the Qualcomm annotator is quantized with 16-bit input and 16-bit weight ("current only support 16a16w") — [custom_annotation.py](https://github.com/pytorch/executorch/blob/main/backends/qualcomm/quantizer/custom_annotation.py)
- CPU path (XNNPACK), Llama 3.2 1B/3B: 4-bit groupwise weights (group 32) with **8-bit per-token dynamic** activations; the classifier uses 8-bit per-channel weights — [ExecuTorch Llama README](https://github.com/pytorch/executorch/blob/main/examples/models/llama/README.md)
- MobileQuant keeps activations tied to non-linear operators (softmax, normalization) above 8 bits — [arXiv 2408.13933](https://arxiv.org/html/2408.13933)
- Quant.npu keeps KV and linear outputs at 8-bit, and SiLU and remaining operations at 16-bit — [arXiv 2605.20295](https://arxiv.org/html/2605.20295)

### Inferences
- The local finding "INT16 lossless, INT8 collapses" matches what the industry adopted for this exact model. It is confirmation, not a discovery; the novelty has to come from locating the minimum INT16 budget, the integer-only CPU implementation, and measured cost.

### Gaps
- I did not find an official PPL figure for the Qwen2.5-0.5B 16a4w recipe.
- Precision of norms in the XNNPACK path is not stated in the README passage I read (presumably floating point) **[unverified]**.

## 5. Do attention matmuls and the KV cache quantize well to INT8?

### Takeaway
Yes. INT8 KV and INT8 attention matmuls cost almost nothing once the spikes are handled. Softmax input is the delicate part.

### Cited Findings
- Adding INT8 quantization of the attention matmuls changes average accuracy by less than 0.5 points: LLaMA-2-7B + QFeP 68.69% → 68.30%, 13B 69.91% → 69.77%, 70B 72.62% → 72.69% — [arXiv 2405.14428, Table 7](https://arxiv.org/html/2405.14428)
- SmoothQuant runs attention matmuls on INT8 inputs, with Softmax in FP16 — [arXiv 2211.10438](https://arxiv.org/html/2211.10438)
- KV at 8-bit vs 16-bit, SpinQuant on Llama-3.2-1B (W4A8): PPL 14.3 vs 14.4; Llama-3.2-3B 11.2 vs 11.5 — [arXiv 2405.16406, Table 1](https://arxiv.org/html/2405.16406)
- Quant.npu's W8A8 results on Qwen2.5-3B and Llama-3.2-3B use an 8-bit KV cache and match FP — [arXiv 2605.20295](https://arxiv.org/html/2605.20295)
- ExecuTorch's 8-bit KV scheme is asymmetric in width: keys are 8-bit, but the query and the matmul output stay 16-bit — [custom_annotation.py](https://github.com/pytorch/executorch/blob/main/backends/qualcomm/quantizer/custom_annotation.py)
- I-LLM warns that plain 8-bit quantization of Softmax inputs loses substantial precision; it clips the range to 15 below the maximum instead — [arXiv 2405.17849](https://arxiv.org/html/2405.17849)

### Inferences
- A sensible first integer-attention design is: K, V in INT8 (per head), Q in INT16 or per-token INT8, scores in INT16/INT32 into softmax, clipped at max − 15.

### Gaps
- No result found for INT8 attention matmuls on Qwen2.5-0.5B, whose Qualcomm recipe does not use 8-bit KV. The reason is not documented in the file, so small Qwen models may be more sensitive here.
- I found no source isolating the error of the attention-probability input (`a@v`) at INT8.

## 6. Recommended remedies, in priority order

### Takeaway
Fix the norm input first, then give INT16 to `down_proj` in layers 2, 3 and 21, then use per-token INT8 elsewhere. Treat the prefix token as the best candidate for going fully static, and rotations as a later option for 4-bit activations.

### Cited Findings
Evidence is in sections 2–5; the key supports are:
- Norm/residual quantization alone can break an otherwise good W8A8 model (14.81 → 1876.70) — [arXiv 2511.23225, Table 4](https://arxiv.org/html/2511.23225)
- Three `down_proj` layers at 16-bit recover nearly all of the loss — [arXiv 2605.20295, Table 2](https://arxiv.org/html/2605.20295)
- Per-token W8A8 on linear layers is near lossless — [arXiv 2406.12016, Table 1](https://arxiv.org/html/2406.12016)
- One prefix token suffices for Qwen-2-7B — [arXiv 2410.05265](https://arxiv.org/html/2410.05265)

### Inferences

| # | Action | Why | Expected result (to be tested) |
|---|---|---|---|
| 1 | RMSNorm input to INT16, or per-token INT8 | Only component left per-tensor in the failed rescue; per-token scale cancels in RMSNorm | With per-token linears, most of the collapse should disappear |
| 2 | INT16 inputs for `down_proj` in layers 2, 3, 21; INT8 elsewhere | Spike layers known and corroborated; 3 of 24 layers | Main low-cost configuration, compatible with static scales |
| 3 | Per-token dyadic INT8 for remaining linear inputs | Near lossless in the literature; cheap on CPU | Compare with #2 for accuracy and cycles |
| 4 | One fixed prefix token with precomputed KV (e.g. `<|endoftext|>`, since Qwen has no BOS) | Qwen-2-7B spikes only at the first position | Could allow per-tensor static INT8 everywhere |
| 5 | Hold out the spike, or replace it with a stored constant | Very cheap; mean replacement kept PPL on LLaMA2, but clipping to zero is disputed | One quick ablation; do not rely on it |
| 6 | Learned scaling including `up_proj`→`down_proj` | TinyLlama 177 → 15.5 in MobileQuant | Useful polish after #1–#3 |
| 7 | Rotations (merged R1/R2, then online) | Mainly pay off at 4-bit activations; online step is extra work | Defer until A4 is a goal |

Suggested diagnostic ablation (cheap, separates the causes), each measured by PPL:
1. Quantize only linear inputs, norms in FP.
2. Quantize only norm inputs, linears in FP.
3. Quantize everything except `down_proj` 2, 3, 21.
4. Repeat 1–3 with position 0 left unquantized.
5. Repeat the best case with one prefix token.

If run 4 restores PPL, the first token is the sole culprit and the prefix route is the most attractive for a static integer-only runtime.

### Gaps
- None of these actions has been validated on Qwen2.5-0.5B in a source I could verify, except that Qualcomm's shipping recipe uses 16-bit activations for it.
- INT16 vs per-token INT8 cost on a cheap Arm CPU is unmeasured in the literature I found. The project could supply that measurement.
