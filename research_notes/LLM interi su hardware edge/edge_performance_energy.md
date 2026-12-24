# Measured performance and energy of small LLMs on cheap edge hardware (as of Dec 2026)

Verification convention: every figure was read in the linked source text (PDF, web page or source code) unless tagged **[UNVERIFIED: snippet only]**. "Derived" marks my own arithmetic. llama.cpp/BitNet source was read from the `master`/`main` branches on 2026-12-23 (exact commit hash not captured).

## 1. What tokens/s and energy/token are already published, and how was energy measured?

### Takeaway
Tokens/s and J/token for llama.cpp on the Raspberry Pi 5 are already well covered, including by an official Arm tutorial with a ready-made joules-per-token script. A plain "we measured J/token on a Pi 5" contribution is therefore not new. I found no Pi 5 energy measurement of a fully integer LLM, nor of bitnet.cpp.

### Cited Findings

**Raspberry Pi 5, llama.cpp, CPU speed (Arm Learning Path; Pi 5 2 GB, commit 836d571, 128 prompt + 128 generated tokens)** — [Arm, llm-decode-roofline: diagnose](https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/diagnose/)

| Model | Quant | Decode tok/s, 1/2/3/4 threads | Prefill tok/s, 1/2/3/4 threads |
|---|---|---|---|
| Qwen2.5-0.5B | Q4_0 | 32.30 / 34.22 / 30.15 / 28.92 | 105.9 / 197.0 / 265.3 / 326.5 |
| Qwen2.5-0.5B | Q8_0 | 22.59 / 22.12 / 19.72 / 18.55 | 76.5 / 101.0 / 197.0 / 250.0 |
| Qwen2.5-1.5B | Q4_0 | 10.48 / 12.43 / 11.23 / 9.91 | 29.0 / 51.5 / 72.5 / 82.6 |

**Raspberry Pi 5, llama.cpp, energy (Qwen2.5-0.5B Q4_0; PMIC rail sum, NOT wall/USB-C input; means of five alternating passes)** — [Arm, rpi5-energy-per-token: clock-and-threads](https://learn.arm.com/learning-paths/cross-platform/rpi5-energy-per-token/clock-and-threads/)

| Clock, threads | tok/s | Rail sum W | J/token | Net J/token (idle subtracted) |
|---|---|---|---|---|
| 1.5 GHz, 1 | 21.69 | 2.83 | 0.1305 | 0.0570 |
| 2.0 GHz, 1 | 26.93 | 3.46 | 0.1285 | 0.0684 |
| 2.4 GHz, 1 | 31.94 | 4.23 | 0.1323 | 0.0817 |
| 2.4 GHz, 2 | 31.51 | 4.82 | 0.1529 | 0.1020 |
| 2.4 GHz, 4 (llama-bench default) | 24.02 | 5.12 | 0.2131 | 0.1451 |

- Four threads cost 61% more energy per token than one thread at 2.4 GHz while running 25% slower. — [same page](https://learn.arm.com/learning-paths/cross-platform/rpi5-energy-per-token/clock-and-threads/)

**Raspberry Pi 5, whole-board input energy**
- Qwen2-1.5B-Instruct Q4_K_M, llama-server on 4 threads: 8.07 tok/s, 8.66 W, 1156 mJ/token. The same model as W4A8 on a Hailo-10H (AI HAT+ 2): 22.33 tok/s, 5.97 W, 425 mJ/token. Energy is whole-request energy divided by generated tokens, measured with an INA228 hardware energy accumulator in series with the 5 V input. — [arXiv 2610.20136](https://arxiv.org/pdf/2610.20136)
- In the same study (Qwen2-VL-2B), CPU-only decode throttled after 14-17 min and lost about 24% of its rate, even with the official active cooler; the NPU path did not throttle. — [arXiv 2610.20136](https://arxiv.org/pdf/2610.20136)
- Llama 3.2 on Pi 5, Q4_K_M: 12.21 tok/s and 6,317.6 tokens/Wh (HellaSwag). Derived: 0.57 J/token. External Otii Ace Pro, 100 Hz. — [arXiv 2511.11624](https://arxiv.org/pdf/2511.11624)
  - Caution: that paper's "Energy/Sec (W)" column shows about 0.002, impossible as watts. Derived: read as Wh/s it gives about 6.9 W, consistent with tok/s and tokens/Wh. The table layout was garbled in text extraction; check the PDF visually before quoting.
- 25 models (all Q4_K_M) on Pi 4, Pi 5 and Orange Pi 5 Pro with Ollama/Llamafile, USB-C inline meter. Pi 5 peak power 10 W. It reports peak power, not J/token. — [arXiv 2511.07425](https://arxiv.org/pdf/2511.07425)
- Pi 5 versus Jetson Orin Nano over many models: Orin GPU generation energy is 1.9-7.8x lower than the Pi 5 and Orin CPU 47-58% lower; Q4_0 beats Q4_K_M on energy for almost all models and devices. Per-model J/token appear only in figures. — [arXiv 2503.09114](https://arxiv.org/pdf/2503.09114)

**Raspberry Pi 5, ternary models**
- bitnet-b1.58-2B-4T with bitnet.cpp: "over 8 tokens per second". Kernel and thread count not stated, no energy. — [Stratosphere/Slips docs](https://stratospherelinuxips.readthedocs.io/en/develop/immune/research_rpi_llm_performance.html)
- T-MAC on Pi 5 (May 2024 llama.cpp b2794 baseline): BitNet-3B 11.09 tok/s versus 2.71 for llama.cpp Q2_K at 2 threads; Llama-2-7B W4 3.35 versus 1.63. — [T-MAC profiling data](https://github.com/microsoft/T-MAC/blob/main/docs/profiling_data.md), [T-MAC README](https://github.com/microsoft/T-MAC)
- bitnet.cpp's headline ARM numbers (1.37-5.07x faster, 55.4-70.0% less energy) come from an **Apple M2 Ultra Mac Studio** against llama.cpp **FP16**, not from a Pi and not against INT4/INT8. — [arXiv 2410.16144](https://arxiv.org/pdf/2410.16144)

**RK3588 NPU (vendor, RKLLM 2.0.0, 128 input / 64 output tokens, max frequency; no energy)** — [airockchip/rknn-llm benchmark.md](https://github.com/airockchip/rknn-llm/blob/main/benchmark.md)

| Model | W4A8 decode | W8A8 decode | W8A8 prefill |
|---|---|---|---|
| Qwen2 0.5B | 59.86 | 45.94 | 1268.58 |
| TinyLlama 1.1B | 42.27 | 25.38 | 856.93 |
| Qwen2.5 1.5B | 27.50 | 17.49 | 612.59 |
| Gemma-2 2B | 16.18 | 10.63 | 398.77 |

- W4A16 decodes at about the same rate as W4A8 (Qwen2.5-1.5B: 27.08 versus 27.50) but prefills more slowly (361.65 versus 513.91). — [same file](https://github.com/airockchip/rknn-llm/blob/main/benchmark.md)
- RK3588 CPU: Qwen2.5-1.5B Q4_K_M at 22.57 tok/s in llama.cpp **[UNVERIFIED: snippet only]** — [Turing Pi](https://turingpi.com/llm-inference-benchmarks-rk3588-gguf-quantization/)

**Hailo-10H conflict**
- A second study reports only 6.914 tok/s, 1.87 W and 270.5 mJ/token on Pi 5 + Hailo-10H, described as total system power. — [arXiv 2603.23640](https://arxiv.org/pdf/2603.23640)
- That conflicts with 22.33 tok/s and 5.97 W in [arXiv 2610.20136](https://arxiv.org/pdf/2610.20136) (Qwen2-1.5B; the other study's comparison is to Hailo's Qwen2.5-1.5B figure). The 1.87 W also sits below the 3.5 W Pi idle power listed in the first study's own hardware table, so it probably does not cover the whole board.

### Inferences
- Whole-board J/token for a ~1-1.5B Q4 model on a Pi 5 CPU is about 0.6-1.2 J; the 0.13-0.21 J figures are for 0.5B and rail-sum only. The two scopes must not be compared directly.
- A fair Pi 5 baseline must sweep threads. A 4-thread-only baseline inflates any claimed energy gain by up to ~60%.
- NPUs win on energy, but only about 2.7x at whole-board level for the 1.5B text case (1156 vs 425 mJ, derived).

### Gaps
- No source found for bitnet.cpp J/token on a Pi 5, or for a like-for-like bitnet.cpp vs llama.cpp Q4_0 comparison on a Pi 5.
- No RK3588 NPU energy/token source found.
- No published Pi 5 result found for a complete LLM with integer softmax/RMSNorm/SiLU. Absence from this search is not proof of absence.

## 2. On Arm CPUs, what share of time is matmul versus softmax/norm/activation, and when is decode memory-bound?

### Takeaway
On Cortex-A76, matmul takes more than 97% of LLM time and decode on the Pi 5 runs at 84-86% of memory bandwidth. In llama.cpp-style inference, replacing float softmax/RMSNorm/SiLU with integer versions therefore cannot give more than about a 3% speedup in the measured setting. The exception is an INT8 *attention* pipeline at long sequence length, where float softmax plus conversions becomes the main cost.

### Cited Findings
- On RK3588 boards running llama.cpp, "more than 97% of TTFT and TPOT is spent on MatMuls". — [ProfInfer, arXiv 2601.20755](https://arxiv.org/pdf/2601.20755)
- Same paper, decode on Cortex-A76: 5.85 / 8.29 / 9.30 / 9.44 tok/s at 1/2/3/4 threads. Gains are large only up to 2 threads; 4 threads can leave more than 80% of backend cycles stalled. — [ProfInfer](https://arxiv.org/pdf/2601.20755)
- Same paper: as the KV cache grows, the QK and QKV matmuls contribute most to slowdown (not softmax). — [ProfInfer](https://arxiv.org/pdf/2601.20755)
- Arm's operator profile agrees qualitatively: in prefill, MUL, Softmax, Norm and RoPE "consume only a small portion of execution time". No percentages. — [Arm Streamline Learning Path](https://learn.arm.com/learning-paths/servers-and-cloud-computing/llama_cpp_streamline/5_operator_deepdive/)
- Pi 5 sustained read bandwidth is 13.8 GB/s. Decode follows `tok/s = 11.82 GB/s / bytes per token` (R² = 0.9996 over three models), i.e. 84-86% of the ceiling. "A faster CPU changes nothing here. Fewer bytes does." Prefill is compute-bound and scales 3.1x from 1 to 4 threads. — [Arm, diagnose](https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/diagnose/)
- The Pi 5 decode knee is 2 threads for Q4_0; 4 threads lose 19.4%. — [Arm, threads-and-size](https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/threads-and-size/). [arXiv 2503.09114](https://arxiv.org/pdf/2503.09114) independently finds 2 threads best for Q4_0 and a plateau at 3-4 threads for Q4_K_M.

**The key counter-evidence and closest prior work: IntAttention**
- On RK3588S2 with Arm Compute Library, once QK and PV matmuls are INT8, softmax plus dequantize/requantize takes 57-65% of *attention* latency for sequence lengths ≥2K. In the FP32 pipeline the share is 13-19%, in FP16 23-30%. — [arXiv 2511.21513](https://arxiv.org/pdf/2511.21513)
- Its integer softmax (32-entry LUT, UINT8 probabilities) makes attention 1.6-2.0x faster than the INT8+float-softmax pipeline and 2.1-3.7x faster than FP16 on RK3588S2. Energy per attention iteration is 61% below FP16 and 37% below INT8+float-softmax. — [arXiv 2511.21513](https://arxiv.org/pdf/2511.21513)
- Attention latency on RK3588S2 (8 threads), INT8+float softmax versus IntAttention: 5.96 vs 2.95 ms at 1K; 1279.94 vs 794.36 ms at 16K. — [arXiv 2511.21513, Table 8](https://arxiv.org/pdf/2511.21513)
- On Hexagon, softmax likewise dominates attention as query length grows (prompt 4096). LUT-based exp sped up softmax 1.26-2.19x over FP32 exp, but the authors kept **FP16** inputs and outputs, not integers. The paper neglects LayerNorm, activations and RoPE as small. — [arXiv 2509.23324](https://arxiv.org/pdf/2509.23324)

**What llama.cpp's float operators look like**
- On AArch64, softmax uses a vectorized NEON `ggml_v_expf` on four floats at a time, and SiLU is also vectorized. — [ggml vec.cpp](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/vec.cpp)
- RMSNorm's sum of squares is still a scalar loop with a double accumulator, with the comment "worth switching to explicit SIMD?". — [ggml ops.cpp](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/ops.cpp)

### Inferences
- **Upper bound (Amdahl).** With at least 97% in matmul, making every other operator free gives at most 1/0.97 = 1.031x.
- **The two results do not conflict.** IntAttention times a standalone L×L attention block that includes float/int conversion. ProfInfer times whole-model llama.cpp, where decode has one query row and FFN/LM-head weights dominate.
- **Rough decode estimate (my assumption-laden arithmetic).** At 1K, IntAttention saves ~3 µs per query row per head. With 512 heads (32×16, Llama-3.2-1B-like) that is ~1.5 ms per token, against ~80 ms/token for a 1.5B Q4_0 model on a Pi 5: about 2%. At 16K the same method gives ~15 ms per token. IntAttention used 8 threads on an RK3588S2, so the saving in ms on four A76 cores could be larger. The estimate also mixes head sizes and models, and assumes an INT8 attention baseline that llama.cpp does not use, so use it only to decide what to profile.
- **Energy.** On a memory-bound Pi 5, bytes moved and thread count are the main levers. Integer non-linear operators do not reduce weight traffic.
- **Defensible claims for integer non-linear operators on a Pi 5:** (a) bit-exact, FPU-free execution as a proxy for integer-only targets; (b) removing conversions in INT8 attention during prefill or at long context; (c) an honest negative or neutral result on speed. "Faster/more efficient decode on Pi 5" is not supported by the evidence.
- An integer RMSNorm must be compared with a NEON-vectorized float RMSNorm, otherwise the gain would partly be vectorization.

### Gaps
- No published per-operator percentages for softmax, RMSNorm and SiLU separately on a Pi 5. The >97% matmul figure does not state its context length and I did not find a per-model breakdown.
- IntAttention does not report whole-model tok/s or J/token in the text I read, nor its power instrument.

## 3. Which CPU kernels are state of the art, and what does Cortex-A76 support?

### Takeaway
Cortex-A76 has NEON and DotProd (SDOT/UDOT) plus FP16 arithmetic, but not I8MM, SVE or BF16. On a Pi 5 the baseline to beat is llama.cpp's automatic Q4_0 repack with DotProd. INT16 activations have no equivalent fast path, which matters for an INT16 design.

### Cited Findings
- Pi 5 CPU flags: `fp asimd ... fphp asimdhp ... asimdrdm lrcpc dcpop asimddp`. Arm states `asimddp` is DotProd, llama.cpp uses it on Cortex-A76, and the Pi 5 has no `i8mm` or `sve`. The llama.cpp build reports `-mcpu=cortex-a76+crypto+dotprod+noi8mm+nosve`. — [Arm, setup](https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/setup/)
- BF16 is absent from the same flag list; GCC defines cortex-a76 as Armv8.2-A with F16, RCPC and DOTPROD only, whereas cortex-a710 adds I8MM and BF16. — [GCC aarch64-cores.def](https://github.com/gcc-mirror/gcc/blob/master/gcc/config/aarch64/aarch64-cores.def)
- llama.cpp repack chooses `q4_0_4x8` with I8MM and `q4_0_4x4` with DotProd only. DotProd variants also exist for Q4_K, Q5_K and Q6_K (`8x4`), plus Q8_0. — [ggml repack.cpp](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/repack.cpp)
- KleidiAI (`-DGGML_CPU_KLEIDIAI=ON`) selects dotprod, i8mm, SVE or SME kernels at runtime and accelerates **only selected `MUL_MAT` paths**, not softmax/norm. — [llama.cpp build.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md)
- bitnet.cpp: for BitNet-b1.58-2B-4T, **ARM supports I2_S and TL1, not TL2** (TL2 is the x86 option). — [BitNet README](https://github.com/microsoft/BitNet)
- I2_S, TL1_1 and TL2_1 are lossless for BitNet b1.58; TL1_0 and TL2_0 have negligible loss. TL2_0 beats T-MAC by up to 1.19x on M2 Ultra and 2.32x on i7-13700H; no Pi was tested. — [arXiv 2502.11880](https://arxiv.org/pdf/2502.11880)
- bitnet.cpp's I2_S kernel uses `vdotq_s32` when DotProd is available. — [ggml-bitnet-mad.cpp](https://github.com/microsoft/BitNet/blob/main/src/ggml-bitnet-mad.cpp)
- T-MAN extends table lookup to Snapdragon NPUs: BitNet-2B decode at 49.1 tok/s on Snapdragon 8 Gen 3, with 4.9x less decode energy than CPU bitnet.cpp. — [arXiv 2511.11248](https://arxiv.org/pdf/2511.11248)

### Inferences
- A project plan that lists "TL1/TL2" for a Pi 5 should read "TL1 and I2_S".
- Published I8MM/SVE/SME speedups do not transfer to the Pi 5. An RK3588 board has the same A76 big cores, so it is a cheap second platform with a different memory system and an NPU.
- An INT16×INT8 matmul cannot use SDOT (8-bit inputs) and would need widening multiply-accumulate instructions, so an INT16 activation path could be slower than llama.cpp's INT8 path. This should be measured first. (Architecture reasoning, not sourced.)

### Gaps
- No Pi 5 comparison found of current KleidiAI versus native repack, or TL1 versus I2_S.
- The Cortex-A76 TRM itself was not consulted; feature claims rest on the Arm page, live flags and GCC.

## 4. Are llama.cpp "INT4/INT8" models really weight-only?

### Takeaway
No, "weight-only" is inaccurate for ggml's CPU backend. The matmul input is converted at run time to INT8 blocks and the dot product is integer. The rest of the graph (softmax, RMSNorm, SiLU, residual stream) stays in floating point. "Dynamic block-wise INT8 activation quantization inside matmul, float elsewhere" is the accurate description.

### Cited Findings
- In `type_traits_cpu`, `Q4_0` and `Q8_0` have `.vec_dot_type = GGML_TYPE_Q8_0`, with kernels `ggml_vec_dot_q4_0_q8_0` and `ggml_vec_dot_q8_0_q8_0`; `Q4_K` has `.vec_dot_type = GGML_TYPE_Q8_K`. — [ggml-cpu.c](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/ggml-cpu.c)
- In the mul_mat forward function, `if (src1->type != vec_dot_type)`, each `src1` (activation) row is converted with `from_float` into a work buffer before the multiplication. — [ggml-cpu.c](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/ggml-cpu.c)
- The repack kernels follow the same pattern, e.g. `tensor_traits<block_q4_0, ..., GGML_TYPE_Q8_0>`. — [repack.cpp](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/repack.cpp)
- `ggml_vec_soft_max_f32` and `ggml_compute_forward_rms_norm_f32` work on float32. — [vec.cpp](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/vec.cpp), [ops.cpp](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/ops.cpp)

### Inferences
- The real difference from an integer-only design is (a) static or integer-derived scales rather than per-block dynamic float scales, (b) integer non-linear operators, and (c) an integer residual stream.
- Dynamic block-wise scaling adapts to outliers at run time, so llama.cpp Q8_0 is a strong accuracy baseline against static per-tensor INT8 activations.
- The statement applies to the CPU backend; GPU backends were not checked.

### Gaps
- No ggml documentation page found that states this in prose; the evidence is source code.

## 5. How should energy be measured, and how accurate is the Pi 5 PMIC?

### Takeaway
Use an external meter on the 5 V input as the primary figure and the PMIC as a secondary, per-rail view. Raw PMIC sums omit part of the board's consumption, but can be calibrated to under 2.5% average error over windows longer than 100 ms.

### Cited Findings
**What the PMIC does and does not measure**
- `vcgencmd pmic_read_adc` gives current and voltage for 12 rails. There is no input-current reading, so regulator losses, the fan and USB devices are not included. DDR rails read 0 A at idle and should be treated as a lower bound for memory power. — [Arm, read-the-pmic](https://learn.arm.com/learning-paths/cross-platform/rpi5-energy-per-token/read-the-pmic/)
- A linear calibration against a Monsoon power monitor gave a mean absolute percentage error below 2.5% (Pi 5 and Orin Nano), used for windows longer than 100 ms. Effective Pi 5 sampling was one reading every 30-35 ms; faster polling disturbed llama.cpp. — [arXiv 2503.09114](https://arxiv.org/pdf/2503.09114)
- A hobbyist calibration against a USB-C meter: `real W = pmic W × 1.1451 + 0.5879` (one board). — [jfikar/RPi5-power](https://github.com/jfikar/RPi5-power)

**The sampler itself costs performance**
- Reading all rails (~40 samples/s) slowed generation by 1.8% at 1 thread and 4.5% at 4 threads. Polling one rail faster slowed it by 8.0% and 14.0%. — [Arm, clock-and-threads](https://learn.arm.com/learning-paths/cross-platform/rpi5-energy-per-token/clock-and-threads/)

**Protocol details worth copying**
- Exclude model load and warm-up, using `llama-bench --progress` timestamps; report both J/token and net J/token; log `get_throttled` and temperature before and after. — [Arm, energy-per-token](https://learn.arm.com/learning-paths/cross-platform/rpi5-energy-per-token/energy-per-token/)
- Repeat the sweep at least five times in alternating order. Idle power moved between 1.45 and 1.76 W, almost all on the Wi-Fi rail. J/token varied by up to 3.8% and net J/token by up to 6.7%. — [Arm, clock-and-threads](https://learn.arm.com/learning-paths/cross-platform/rpi5-energy-per-token/clock-and-threads/)
- INA228 in series with the 5 V input, reading its hardware energy accumulator (immune to host sampling jitter), a 50 Hz software trace as cross-check, trials starting only below 60 °C, one discarded warm-up, three measured trials. — [arXiv 2610.20136](https://arxiv.org/pdf/2610.20136)
- The gross/net choice changes conclusions: the NPU-vs-CPU saving was 65.5% gross but 80.4% idle-subtracted. "Energy reports should state which one" they use. — [arXiv 2610.20136](https://arxiv.org/pdf/2610.20136)
- On-board sensors under-report on Jetson too: VDD_IN read about 0.75x of true input power. — [arXiv 2610.20136](https://arxiv.org/pdf/2610.20136)
- MLPerf Power requires at least 60 s of power data, looping shorter workloads until that threshold. — [arXiv 2410.12032](https://arxiv.org/pdf/2410.12032)

### Inferences
- Recommended setup: INA228 on the 5 V input, logged by a **separate** microcontroller so the Pi carries no sampling load; PMIC as an optional second pass; runs of at least 60 s; threads 1/2/4; fixed clock; Wi-Fi off; active cooler.
- INA219/INA260 are workable but need host-side integration of power samples; the INA228 accumulator avoids that. (Instrument reasoning; datasheets not reviewed.)
- Run-to-run noise of 4-7% is larger than the ~3% ceiling in section 2. Detecting a real gain from integer non-linear operators needs operator-level microbenchmarks, not only end-to-end J/token.

### Gaps
- No official Raspberry Pi accuracy specification for the PMIC ADC was found.
- INA219/INA226/INA260 and USB-C meters were not compared against each other in any source found.

## 6. Which hardware really benefits from integer-only inference?

### Takeaway
Microcontroller NPUs and integer accelerators (Arm Ethos-U, Siracusa/ITA) are the best-supported targets. Phone NPUs and the Pi 5 are not: Hexagon has float units, and the A76 has fast float SIMD.

### Cited Findings
- **Arm Ethos-U85 / U55 / U65.** Vela schedules operators on the NPU only if constraints are met; otherwise they run on the CPU. For U85, tensor types are limited to BOOL/UINT8/INT8/INT16/INT32/INT64, so float is excluded. SOFTMAX, LOGISTIC, EXP and RSQRT are supported; RSQRT needs INT8 or INT16 input. — [Vela SUPPORTED_OPS.md](https://gitlab.arm.com/artificial-intelligence/ethos-u/ethos-u-vela/-/blob/main/SUPPORTED_OPS.md)
- **Siracusa (RISC-V MCU + NPU).** A TinyStories-class Llama model runs at 340 tok/s and 490 µJ/token. Matmul uses INT8, softmax the I-BERT approximation, Swish is replaced by Hardswish, and RMSNorm uses 32-bit numerators and denominators. This is a fully quantized small LLM on real integer-focused hardware, hence direct prior art. — [Deeploy, arXiv 2408.04413](https://arxiv.org/pdf/2408.04413)
- Even there, the NPU speeds up autoregressive mode by only 19%, and data marshaling takes 40% of autoregressive time. — [arXiv 2408.04413](https://arxiv.org/pdf/2408.04413)
- **ITA accelerator.** Integer streaming softmax in hardware enables end-to-end 8-bit transformers, e.g. MobileBERT at 1.60 mJ per inference. — [arXiv 2408.02473](https://arxiv.org/pdf/2408.02473)
- **ESP32-S3.** A 4-bit, 14.9 MB TinyStories-type model runs at 9.88 tok/s end to end. No energy reported. — [slvDev/esp32-ai](https://github.com/slvDev/esp32-ai)
- **Hexagon (Snapdragon).** The HMX matrix unit supports INT4, INT8, INT16 **and FP16**, and state-of-the-art work deliberately computes in FP16. — [arXiv 2509.23324](https://arxiv.org/pdf/2509.23324)
- **RK3588 NPU.** RKLLM offers W8A8, W4A8 and W4A16 modes. How it executes softmax/norm is not stated there. — [rknn-llm benchmark](https://github.com/airockchip/rknn-llm/blob/main/benchmark.md)
- **Hailo-10H.** One study says Q4 weights go to INT8 compute units and that layers are split between NPU and the Pi's CPU. — [arXiv 2603.23640](https://arxiv.org/pdf/2603.23640)
- Hailo community posts report trouble compiling 16-bit softmax for transformer encoders **[UNVERIFIED: snippet only]** — [Hailo community](https://community.hailo.ai/t/hailo-10h-dfc-v5-3-0-a16-w16-on-a-transformer-encoder-is-not-a-blanket-allocator-wall-its-a-3-stage-cascade-attention-crash-a16-conv-nan-exponent-needs-super-defuse-what-is-the-intended-16-bit-path/19530)

### Inferences
- Integer-only is a *requirement* on Ethos-U class NPUs (float operators fall back to the host) and only an *option* on Pi 5 and Hexagon.
- Ethos-U85's INT16 support fits an INT16 operator strategy better than the A76 does.
- Most useful positioning: use the Pi 5 as an accessible, bit-exact validation and measurement platform, and an integer-only target (Ethos-U85, or an MCU without FPU) for the performance argument.

### Gaps
- No LLM energy/token measurement found on Ethos-U85 silicon, nor on an FPU-less Cortex-M.
- Hailo's official operator documentation was not found in public sources.
