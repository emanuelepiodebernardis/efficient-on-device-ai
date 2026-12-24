# Integer-only transformer/LLM inference: prior art (as of 23 December 2026)

Numbers below were read in the linked primary source (paper full text, repo file or author post) unless tagged **[unverified]** (search snippet) or **[background]** (general knowledge, not checked). All results are author-reported; nothing was reproduced.

## What the known papers do, and on which hardware

### Takeaway
"Prior integer-only work was validated only on datacenter GPUs" is false. IntAttention (MLSys 2026) measured latency and energy on an RK3588S2 Arm board. I-LLM never published hardware latency at all, and SoftmAP's accelerator numbers come from a simulator.

### Cited Findings

| Work | Integer operators | Bit-widths | Models | Hardware | Key result |
|---|---|---|---|---|---|
| [I-BERT](https://arxiv.org/pdf/2101.01321) (2021) | MatMul, embedding, GELU, softmax, LayerNorm | INT8 mult / INT32 accumulate; non-linears computed on INT32, requantized to INT8 | RoBERTa Base/Large | Tesla T4 with TensorRT | 3.08x / 3.56x average speedup vs FP32 (up to 4.0x). Average GLUE +0.3 / +0.5. Needs fine-tuning |
| [I-ViT](https://arxiv.org/pdf/2207.01405) | Shiftmax, ShiftGELU, I-LayerNorm | INT8 streams, INT32 at labelled points | DeiT, Swin | RTX 2080 Ti with TVM | 3.72-4.11x vs FP |
| [I-LLM](https://arxiv.org/pdf/2405.17849) (2024) | DI-MatMul, DI-ClippedSoftmax, DI-Exp, DI-Norm, DI-SwiGLU | Non-linear activations 8-bit; linears W4A4, W6A6, W8A8; dyadic scales | OPT, LLaMA 1/2/3 | A6000, accuracy only | LLaMA-7B W6A6 WikiText2 PPL 5.83 before integer operators, 5.85 with all; W4A4 9.44 to 9.52 |
| [SoftmAP](https://arxiv.org/pdf/2411.17847) (2024) | Softmax only | Best tested: input M=8, sum-headroom N=16 | Llama2 7B/13B/70B | Accuracy on RTX 3090 / A100; accelerator is a 16 nm **simulator** | Llama2-7B PPL 5.51 vs 5.47 FP; M=4 collapses to PPL 46-176 |
| [IntAttention](https://arxiv.org/pdf/2511.21513) (MLSys 2026) | Attention path only: INT8 QK, IndexSoftmax, U8xS8 PV | INT32 logits to UINT8 probabilities, 32-entry UINT8 LUT | Llama-3.2-1B, OPT-1.3B, Qwen3-1.7B, 3 ViTs | **RK3588S2 board and Apple M2**, 8 threads, Arm Compute Library | Up to 3.7x vs FP16, 2.0x vs INT8 + FP softmax; energy per attention iteration 39.18% of FP16 |

- IntAttention RK3588S2 attention latency at 1K / 16K tokens: FP16 10.96 / 1677.49 ms; quant-only 5.96 / 1279.94 ms; IntAttention 2.95 / 794.36 ms — [Table 8](https://arxiv.org/pdf/2511.21513)
- **IntAttention already answers "does the non-GEMM part become the bottleneck on an edge CPU?" for softmax**: the dequantize-softmax-requantize share goes from 13-19% (FP32) to 57-65% once matmuls are INT8 — [paper, Fig. 2](https://arxiv.org/pdf/2511.21513)
- IntAttention accuracy is not uniformly lossless. WikiText PPL: Llama-3.2-1B 12.663 to 13.070; OPT-1.3B 16.413 to 16.802; Qwen3-1.7B 23.013 to 27.751. Qwen3 average task accuracy: 59.49% to 55.02% — [Table 1](https://arxiv.org/pdf/2511.21513)
- I-LLM states that, "due to time constraints", device latency was still being evaluated with no quantitative results — [App. A.4](https://arxiv.org/pdf/2405.17849)

**2026 follow-ups**

- **[LLM Inference in a Flash!](https://arxiv.org/pdf/2609.16161)** (Sept 2026) is the closest algorithmic match. End-to-end integer-only W8A8 with I-BERT-style second-order polynomial softmax, **IntSiLU**, and RMSNorm via Newton-Raphson integer sqrt, plus SmoothQuant and group-wise quantization.
  - Naive integer non-linears made activations diverge to NaN. Requantizing softmax and RMSNorm inputs to **token-wise INT16** fixed it.
  - Final WikiText-2 PPL on Llama-3.1-8B: 7.5803 vs 7.5454 FP16.
  - Hardware results are **analytical-model projections** for a compute-in-flash SSD, not measurements.
- **[DetLLM](https://nathan.rs/posts/detllm/)** ([NeurIPS 2026 ML for Systems workshop](https://openreview.net/forum?id=qZ9aVMCui6)): Qwen3-0.6B, fully integer from input ids to logits, operators derived from I-LLM (matmul, RMSNorm, SwiGLU, softmax, RoPE).
  - WikiText2 PPL 20.717 vs 20.955 FP16; C4 0.4% worse.
  - Bit-identical on A100, H100, AMD EPYC, Intel Xeon and Apple M1 Pro. Speed reported on GPUs only: 106.3 tok/s, A100, batch 1.
  - Largest error source was INT8 quantization of QK^T; per-channel key rescaling cut ablation PPL from 44.9 to 25.2. I-LLM's 7-bit attention probabilities cost about 2 PPL points, so it uses 15-bit probabilities.
- **[HCCS](https://arxiv.org/pdf/2604.02292)** (CERN/SLAC): clipped-linear softmax with no exponential, for AMD Versal AI Engines. Measured in a cycle-accurate simulator on BERT-tiny/small only; needs QAT (direct substitution loses 20.6 and 12.7 points on SST-2).
- **[MIVE](https://arxiv.org/pdf/2606.17781)**: one integer vector engine for softmax, LayerNorm and RMSNorm (ASIC implementation). Llama2-7B WikiText PPL 5.8 to 6.0. No SiLU found.

### Inferences
- RK3588S2 uses Cortex-A76 big cores **[background]**, the same core type as Raspberry Pi 5, so IntAttention is a direct baseline and not a distant relative.
- The project's INT16 safety net and "smoothing that stays integer" ideas overlap substantially with LLM Inference in a Flash.

### Gaps
- No explicit limitations section was found in IntAttention.

## End-to-end integer-only LLM deployments and open code

### Takeaway
They exist, including **TinyLlama-1.1B run end to end in pure integer C on a Raspberry Pi 5, with a published timing log**. That run is a slow 64-bit correctness reference; no efficient low-bit equivalent on a Pi-class CPU was found.

### Cited Findings

**Arm CPUs**
- **[int-llm](https://github.com/nmicic/int-llm)** (Apache-2.0, 8 stars, single author): Q16.48 fixed point, integer RMSNorm, RoPE, softmax and SwiGLU, no libm in the compute core; floats only at boundaries such as weight conversion.
  - [Pi 5 log, 30 July 2026](https://raw.githubusercontent.com/nmicic/int-llm/main/validation/cpu/PI_5_MODEL_B_16GB/results/2026-07-30-pi5-tinyllama.txt): Pi 5 16 GB, Cortex-A76; 80/80 greedy tokens match the float reference; **0.26-0.27 tok/s**; decode 3071.7 ms/token; 8.2 GiB weights; 313.5 s wall; temperatures logged. The log contains no energy figure and no baseline.
  - The [author's post](https://huggingface.co/blog/nmicic/int-llm) says 80-token agreement does not establish wider quality.
- **[int-llm-exact-inference](https://github.com/nmicic/int-llm-exact-inference)** (Apache-2.0): faster successor with 16-bit weights and Q16.16 activations, 11 checkpoints including Qwen2.5-0.5B.
  - Ryzen 7 7700, TinyLlama 64+32 tokens: 933.71 ms vs 1,818.47 ms for PyTorch BF16. Sample PPL 17.327 vs 17.303 on 768 targets.
  - Published benchmarks are RTX 5090 and Ryzen; I found no Arm numbers in its README or in a search of its model-support page.
- **[ARC engine](https://arxiv.org/pdf/2603.24904)** (March 2026; [code](https://github.com/FerrumVir/arc-chain), licence not checked): INT8 weights, Q16 activations, integer RMSNorm/SiLU; RoPE tables use floats at load time.
  - Llama-2-7B on Apple M2 Ultra CPU: 139 ms/token vs 175 ms/token for Candle Q4 float. Not cheap edge hardware, and Candle is one baseline, not a comparison with llama.cpp.
  - INT8 KV cache failed after about 10 tokens, so K and V are kept in 64-bit Q16.
- **[tritify](https://arxiv.org/pdf/2611.13730)** (Nov 2026): integer runtime for Qwen2.5-0.5B, OLMoE and others, with LUT GELU/exp and integer inverse sqrt. Two Raspberry Pis served as expert workers in a six-machine run. Explicitly makes no speed claim against float.
- **[IntAttention code](https://github.com/WanliZhong/IntAttention)** (29 stars): artifact-evaluation workflow and sample implementation. No file at `/LICENSE` on main, so clarify terms before reuse.

**Mobile NPU**
- **[Quant.npu](https://arxiv.org/pdf/2605.20295)** (May 2026): self-described "integer-only fully static quantization" on Qualcomm SM8650, with memory and energy profiling on SM8750. 1.7B-3B models, W4A8, KV cache 8-bit, SiLU and other remaining operations 16-bit.
  - Up to 15.1% faster than ExecuTorch W4A16; average cost across models 2.58% accuracy and +1.23 PPL. Qwen2.5-3B uses 27.23 J per HellaSwag run on SM8750. No code link found.
- [Distribution-aware softmax](https://www.mdpi.com/2079-9292/15/6/1312) on Hexagon HTP v73: PPL 7.09827 vs 7.09042 FP32, kernel cycles only; no end-to-end LLM latency (read through an automated page extraction).

**Microcontrollers**
- **[Deeploy](https://arxiv.org/pdf/2408.04413)** (2024; [MIT, 87 stars](https://github.com/pulp-platform/Deeploy)): 8-layer TinyStories Llama on Siracusa (RISC-V + NPU), projected to the integer domain, I-BERT softmax, Hardswish replacing Swish, RMSNorm division in 32-bit. **340 tok/s and 490 uJ/token**. This is a **2024 precedent for a fully integer Llama-style model on low-power edge silicon with energy per token**, though tiny and on a research chip.
- int-llm runs a 14,272-parameter GPT on seven 32-bit MCU boards — [README](https://github.com/nmicic/int-llm)
- [ruvllm-esp32](https://docs.rs/crate/ruvllm-esp32/0.3.1) (MIT) claims 20-50 tok/s at about 260K parameters. Low reliability: the page retracts earlier speed claims and does not explain softmax or norm.
- Arm Ethos-U85: int8 Tiny Llama2 of about 15M parameters, 7.5-8 tok/s on a 32 MHz FPGA — [Arm newsroom](https://newsroom.arm.com/blog/small-language-model-generative-ai-edge) **[unverified]**

**FPGA**
- int-llm-verilog reproduces MicroGPT inference on a ULX3S board — [int-llm README](https://github.com/nmicic/int-llm)
- [Kang & Wang](https://pmc.ncbi.nlm.nih.gov/articles/PMC12843610/): fixed-point LUT softmax and RMSNorm operators on FPGA.
- TeLLMe v2 on KV260: ternary weights, 8-bit activations, up to 25 tok/s — [arXiv](https://arxiv.org/html/2510.15926v2) **[unverified; whether its non-linears are integer was not checked]**

### Gaps
- RK3588 NPU: no primary source found on whether RKLLM runs softmax/norm in integer. Unknown.
- GitHub commit activity was not retrieved (API rate limit).

## Best integer approximations and intermediate bit-widths

### Takeaway
Exponential accuracy is not the bottleneck. What matters is the precision and granularity of non-linear **inputs**, attention scores, probabilities and KV cache. Successful designs mostly keep 16 or 32 bits there.

### Cited Findings

| Function | Method | Reported error or effect | Precision |
|---|---|---|---|
| exp / softmax | [I-BERT i-exp](https://arxiv.org/pdf/2101.01321): 0.3585(p+1.353)^2+0.344, then shift | Max error 1.9e-3 (exp) | INT32 |
| exp / softmax | [I-LLM DI-Exp](https://arxiv.org/pdf/2405.17849): shifts + linear interpolation; clip c=15 | Max quantization error 0.047; no PPL loss from the softmax step on LLaMA-7B | 8-bit input |
| softmax | [IndexSoftmax](https://arxiv.org/pdf/2511.21513): 32-entry LUT + integer normalization | C4 PPL 30.015 vs 29.935 FP16 (softmax-only ablation); 3-bit EXAQ 32.413 | INT32 in, UINT8 out |
| exp (Hexagon) | [Piecewise Horner](https://www.mdpi.com/2079-9292/15/6/1312) | PPL +0.008 | Q15 in, Q31 coefficients |
| GELU | [I-BERT i-GELU](https://arxiv.org/pdf/2101.01321) | L2 0.0082, Linf 0.018 on [-4,4] | INT32 |
| SiLU | [ARC](https://arxiv.org/pdf/2603.24904): 257-entry exp LUT + interpolation | < 0.03% | Q16 |
| SiLU | [LLM in a Flash](https://arxiv.org/pdf/2609.16161): polynomial exp | No standalone error found | integer |
| RMSNorm | [ARC](https://arxiv.org/pdf/2603.24904): LUT seed + 3 Newton-Raphson steps | < 0.01% | 64-bit sum, Q16 |
| LayerNorm sqrt | [I-BERT](https://arxiv.org/pdf/2101.01321): Newton integer sqrt | At most 4 iterations for INT32 | INT32 |
| RMSNorm | [LLM in a Flash](https://arxiv.org/pdf/2609.16161) | See PPL above | Token-wise INT16 in, 32-bit reciprocal |

### Inferences
- For a Pi-class CPU, benchmark IndexSoftmax against the polynomial: a 32-byte table avoids polynomial evaluation. Not tested here.
- A sensible starting recipe is W8 (or W4) linears, per-token INT16 inputs to softmax/RMSNorm, 15-16-bit attention probabilities, and careful K/V scaling.

### Gaps
- Error figures use different domains and metrics and cannot be ranked against each other.

## Limitations the authors admit

### Takeaway
Real-device latency, low-bit non-linears, and speed against strong float baselines remain the recurring open points.

### Cited Findings
- No device latency yet — [I-LLM](https://arxiv.org/pdf/2405.17849)
- 16-bit SiLU still a latency bottleneck; reducing it without accuracy loss is open; sensitive to calibration data — [Quant.npu](https://arxiv.org/pdf/2605.20295)
- Phone and NPU hardware, larger models, other architectures, prefill speed (about 0.13x FP16) and integer sampling open — [DetLLM](https://nathan.rs/posts/detllm/)
- Not faster than optimized float; dynamic per-tensor scales make results depend on prefill/decode schedule — [tritify](https://arxiv.org/pdf/2611.13730)
- Generation phase only; prefill is hard to map — [LLM in a Flash](https://arxiv.org/pdf/2609.16161)

## Verdict on the novelty claim

### Takeaway
**The claim does not survive as written.** Both halves have direct counterexamples. A narrower measurement claim still appears open.

### Cited Findings (what is taken)

| Claim | Status | Counterexample |
|---|---|---|
| First fully integer LLM pipeline (non-linears included) | Taken | [I-LLM](https://arxiv.org/pdf/2405.17849), [DetLLM](https://nathan.rs/posts/detllm/), [LLM in a Flash](https://arxiv.org/pdf/2609.16161) |
| First run on cheap edge hardware / Raspberry Pi 5 | Taken | [int-llm Pi 5 log](https://raw.githubusercontent.com/nmicic/int-llm/main/validation/cpu/PI_5_MODEL_B_16GB/results/2026-07-30-pi5-tinyllama.txt) |
| First with energy per token on edge silicon | Taken at tiny scale | [Deeploy](https://arxiv.org/pdf/2408.04413) |
| Prior work only on datacenter GPUs | False | [IntAttention](https://arxiv.org/pdf/2511.21513), [Quant.npu](https://arxiv.org/pdf/2605.20295) |
| First to show softmax dominates on edge CPU after INT8 | Taken | [IntAttention](https://arxiv.org/pdf/2511.21513) |
| INT16 non-linear inputs rescue integer LLMs | Taken on a real 8B model | [LLM in a Flash](https://arxiv.org/pdf/2609.16161) |

### Inferences (what appears open; absence of evidence, not proof)
1. An **efficient, low-bit (W8 or W4), NEON-optimized**, fully integer sub-2B LLM on a Pi-class CPU, with whole-model tok/s and J/token. int-llm is 64-bit at 0.26 tok/s; IntAttention covers attention only.
2. A same-device comparison of fully integer vs **llama.cpp Q8/Q4** vs FP16. None was found on Pi-class hardware; a negative result would also be informative.
3. A whole-model per-operator time and energy breakdown including RMSNorm, SiLU, RoPE and requantization.
4. A systematic 8 vs 16-bit map per non-linear input on several sub-2B models, tied to device cost. Pieces exist in DetLLM, LLM in a Flash and Quant.npu.

**Defensible wording:** "To our knowledge, the first whole-model latency and energy characterization of a low-bit, SIMD-optimized, fully integer (non-linear operators included) sub-2B LLM on a Raspberry Pi 5-class CPU, against weight-only and floating-point baselines on the same device." It is only true once those measurements exist.

**Main risk:** in decode the softmax workload is one row per head per token, so the gain seen by IntAttention on L x L attention may shrink. This is reasoning, not a sourced result; report prefill and decode separately.

**Needed corrections to the positioning document:** remove the statement that I-LLM, I-ViT, I-BERT, IntAttention and SoftmAP validate on A100/A6000. Actual hardware: A6000 (accuracy only), RTX 2080 Ti, T4, RK3588S2 + Apple M2, and RTX 3090/A100 + simulator. Add IntAttention and int-llm as baselines or explicit comparisons.

### Gaps
- Coverage was a targeted search, not a systematic review. This area moved quickly in the second half of 2026; repeat the search before submission.
