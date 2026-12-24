# Evaluation methodology for quantized small LLMs, venues, and three candidate extensions

Research date: 23-24 December 2026. Unless marked otherwise, each number was read in the primary source: the PDF text, the arXiv abstract page, the official repository or the official event site. "[abstract]" means only the abstract was read. "[UNVERIFIED]" means it was seen only in a search snippet.

## 1. What evaluation would reviewers demand?

### Takeaway
Perplexity on one ~100-token passage is not a defensible quality claim. The minimum is full WikiText-2 test perplexity (2048-token windows), KL divergence against the FP model, and 5-6 lm-eval tasks with confidence intervals and flips. Calibration data must be disjoint from evaluation data. The closest published comparator, IntAttention, already reports this kind of table for Llama-3.2-1B on Arm CPUs.

### Cited Findings

**Perplexity protocol**
- GPTQ's reference code joins the whole WikiText-2 raw *test* split with "\n\n", tokenizes it and scores it. Calibration samples come from the *train* split. It also has C4 (train shard for calibration, 256 validation segments for evaluation) and PTB loaders. — [GPTQ datautils.py](https://raw.githubusercontent.com/IST-DASLab/gptq/main/datautils.py)
- The same code sets `seqlen = 2048`, uses non-overlapping windows (`i*seqlen : (i+1)*seqlen`), and defaults to 128 calibration samples. — [GPTQ llama.py](https://raw.githubusercontent.com/IST-DASLab/gptq/main/llama.py)
- Stride changes the number a lot. GPT-2 large on WikiText-2 gives PPL 19.44 with stride 1024 (no overlap) and 16.44 with stride 512. — [Hugging Face perplexity doc](https://raw.githubusercontent.com/huggingface/transformers/main/docs/source/en/perplexity.md)
- lm-evaluation-harness has a `wikitext` task based on WikiText-2, using rolling log-likelihoods. — [task README](https://raw.githubusercontent.com/EleutherAI/lm-evaluation-harness/main/lm_eval/tasks/wikitext/README.md)
- That task reports `word_perplexity` (normalized by words in the original document), `byte_perplexity` and `bits_per_byte`. These are not the token-level PPL of the GPTQ protocol. — [preprocess_wikitext.py](https://raw.githubusercontent.com/EleutherAI/lm-evaluation-harness/main/lm_eval/tasks/wikitext/preprocess_wikitext.py)
- The lm-eval authors warn that non-overlapping windows skew results in favour of models with longer context. They ask that perplexity hyperparameters be fully described, and lm-eval reports bootstrapped standard errors by default. — [Lessons from the Trenches](https://arxiv.org/abs/2405.14782)

**KL divergence and flips**
- "Accuracy is Not All You Need" (Dutta et al.): several quantization schemes stay within 0-2% of 16-bit accuracy, yet flips reach 13.6%. The exception is GPTQ W8A16 (8-bit weights, 16-bit activations), which has negligible flips. — [arXiv 2407.09141](https://arxiv.org/pdf/2407.09141)
- Same paper: KL divergence and % flips are well correlated (Spearman 0.981 on MMLU). For Bitsandbytes W4A4, flips are 8-16% on MMLU and 3-6% on PIQA. — [arXiv 2407.09141](https://arxiv.org/pdf/2407.09141)
- Same paper, on perplexity: it is an inverse geometric mean, so losses on some tokens cancel gains on others. Symmetric noise on log-probabilities leaves PPL unchanged while generation gets worse. The authors ask for KL divergence to be reported alongside PPL. They say it is "not clear" that Gaussian noise accurately represents compression, but call it a good analogy. — [arXiv 2407.09141](https://arxiv.org/pdf/2407.09141)
- "Compressing LLMs: The Truth is Rarely Pure and Never Simple" (ICLR 2024): perplexity fails to capture subtle capability changes. Its strongest failures are for *pruning* (degradation at 25-30% sparsity despite negligible PPL change); quantization did better. — [arXiv 2310.01382](https://arxiv.org/abs/2310.01382)
- "Accuracy is Not Enough" (Sept 2026): 120 runs over 5 models and 4 reasoning benchmarks, BF16 down to Q2_K, motivated by edge devices. Accuracy can move non-monotonically under stronger quantization; Jensen-Shannon and total variation distances generally increase with it. — [arXiv 2609.07664](https://arxiv.org/abs/2609.07664)
- llama.cpp ships the recipe: save FP16 logits on the WikiText-2 test set, then compute mean KL divergence with uncertainty, the PPL ratio with uncertainty, percentiles of token-probability change, and top-token agreement. The FP16 logit file is 11 GiB for LLaMA 2 and 37 GiB for LLaMA 3. — [llama.cpp perplexity README](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/perplexity/README.md)
- The same README warns that its PPL values are not directly comparable with other projects' values. — [llama.cpp perplexity README](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/perplexity/README.md)

**Damage that perplexity hides**
- KV-cache quantization (NeurIPS 2026; 11 instruction-tuned models, 1,894 prompts): Mistral-7B loses 15.2% of its refusals at only 1.03x perplexity. The paper reports no bit-width that is safe for every model. — [arXiv 2606.09864](https://arxiv.org/abs/2606.09864)

**What the closest comparator reports**
- IntAttention (integer softmax by lookup table, Armv8 CPUs) evaluates WikiText PPL plus HellaSwag, LAMBADA, PIQA, WinoGrande, ARC-Challenge and ARC-Easy. — [arXiv 2511.21513](https://arxiv.org/pdf/2511.21513)
- Its Llama-3.2-1B WikiText row reads FP16 12.663, Quant-Only 13.701, IntAttention 13.070. (Row order comes from extracted table text; check it in the PDF before quoting.) — [arXiv 2511.21513](https://arxiv.org/pdf/2511.21513)
- It claims up to 3.7x speedup and 61% energy reduction over FP16, up to 2.0x over conventional INT8 attention, and says the softmax detour can take up to 65% of attention latency. — [arXiv 2511.21513](https://arxiv.org/abs/2511.21513)

**Calibration practice**
- GPTQ calibrates on 128 random 2048-token segments of C4. The authors stress it sees no task-specific data, so results stay "zero-shot". — [arXiv 2210.17323](https://arxiv.org/pdf/2210.17323)
- Williams & Aletras (ACL 2024) find that calibration data can substantially change downstream results while PPL looks stable. SparseGPT on Vicuna-7B with CNN-DM calibration sets gives PPL 12.72±0.18, but BoolQ 66.7%±4.7, ranging from 57.0% to 71.6%. (This is a pruning example.) — [arXiv 2311.09755](https://arxiv.org/pdf/2311.09755)
- Their recommendations: release the calibration data itself, evaluate across several calibration sets, and inspect the samples. — [arXiv 2311.09755](https://arxiv.org/pdf/2311.09755)
- Counterpoint: OPT is very sensitive to outliers and calibration sets, while Llama-2 7B, Llama-3 8B, Command-R 35B and Mistral 7B are robust. — [arXiv 2405.20835](https://arxiv.org/abs/2405.20835)

### Inferences
- **Why statistics from the evaluated batch are a problem.** Taking static scales, clipping ranges or smoothing factors from the text being scored is test-set leakage: ranges fit that text exactly, so clipping on unseen outliers never appears. The result is an optimistic bound, not a deployable configuration. There are two valid alternatives: (a) static scales from a disjoint split, frozen before evaluation, or (b) truly *dynamic* quantization computed causally at run time, described as such and with its cost included in latency. Per-batch max over a full sequence also lets future tokens affect past tokens' scales, which cannot happen in token-by-token decoding.
- **Why ~100 tokens is too few.** Illustration, not a sourced figure: if per-token NLL has a standard deviation of 2-3 nats, the standard error over 100 tokens is 0.2-0.3 nats, so a 95% interval on absolute PPL is roughly ±50-80%. The paired FP-vs-INT difference is much tighter, but one passage still says nothing about variation across texts. A 1.02 perplexity-ratio target cannot be supported this way.
- **Cosine and relative L2 per layer** are good diagnostics (where the error enters, how it grows) but are not evidence of quality. A useful contribution would be to show how well they predict KL divergence and flips.
- **Dutta et al.'s W8A16 result supports the INT16-activation direction**: it is the one scheme there with negligible flips. It does not cover integer nonlinearities.
- **Recommended minimum table:**
  1. Token PPL on full WikiText-2 test, seqlen 2048, non-overlapping, plus a C4 validation subset. State tokenizer, BOS handling, window and stride. If the model's context or compute forces a shorter window, use the same one for all rows.
  2. Mean, median and tail (95th/99th percentile) KL(FP||INT) per token, plus top-1 agreement, on the same tokens.
  3. lm-eval: HellaSwag, PIQA, WinoGrande, ARC-Easy, ARC-Challenge, LAMBADA (IntAttention's set), with bootstrap confidence intervals and % flips. MMLU is optional; small models may sit near chance, which makes flips noisy.
  4. Paired bootstrap over documents or windows, 3-5 calibration sets, at least 2-3 model families.
  5. Ablation: FP → INT8 linear layers only → + integer softmax → + integer norm → + integer SiLU → all integer. This isolates the cost of integer nonlinearities, which is the project's distinctive claim.
  6. Baselines: FP16/FP32, INT8 with FP nonlinearities, llama.cpp Q8_0 and Q4_K_M, and IntAttention/IndexSoftmax (public code).
  7. For instruction-tuned models, a small refusal check.
- **Practical order:** a slow NumPy/PyTorch simulation can do items 1-2 on a subset first (e.g. 20-50 windows of 2048 tokens), stated as a subset with intervals.

### Gaps
- No written reviewer checklist for quantization papers was found. "Reviewers would demand" is inferred from published practice.
- No study was found measuring how per-layer cosine predicts flips or KL divergence in integer-only LLMs. The search was not exhaustive.

## 2. Reproducibility expectations and realistic 2027 venues

### Takeaway
**EuroMLSys 2027 is the best fit and its deadline is close: 10 February 2027.** It explicitly invites measurement studies and lists reproducibility and energy efficiency. MLSys 2027 and the main SenSys 2027 paper deadlines have passed.

### Cited Findings

**Venues (official pages unless marked)**

| Venue | Submission | Event | Status |
|---|---|---|---|
| EMC2, 12th ed. (AAAI 2027) | 25 Dec 2026 | 22-23 Feb 2027, Montréal | Not realistic — [CFP](https://easychair.org/cfp/emc2-12) |
| HAISys 2027 (ASPLOS) | 29 Jan 2027 | 11 or 12 Apr 2027, Heraklion | Dates labelled provisional; portability focus — [CFP](https://easychair.org/cfp/haisys-2027) |
| **EuroMLSys 2027 (EuroSys)** | **10 Feb 2027 AoE** | 19 Apr 2027, Rabat | Notification 2 Mar, final 20 Mar — [official site](https://euromlsys.eu/) |
| MLArchSys 2027 (ISCA) | Not found | Not found | 2026 edition: due 1 May, held 28 Jun — [SIGARCH 2026 post](https://www.sigarch.org/call-contributions/mlarchsys-isca-2026/) |
| Edge AI Research Symposium 2027 (ex-tinyML) | Not found | Not found | 2026 edition: due 15 Dec 2025, extended to 22 Dec; held 24-26 Mar 2026 — [2026 CFP](https://easychair.org/cfp/EdgeAI2026) |
| SenSys 2027, main track | 5 Nov 2026 (passed) | 17-20 May 2027, Boulder | Demo/poster dates of 13 and 20 Feb 2027 appear in the page text, but the markup is messy: re-check — [official site](https://sensys.acm.org/2027/) |
| MLSys 2027 | 30 Oct 2026 (passed) [UNVERIFIED] | 21-25 Jun 2027, Bellevue [UNVERIFIED] | Official page did not render — [mlsys.org](https://mlsys.org/), [aggregator](https://mldeadlines.com/conference/mlsys-2027/) |
| FLoRes 2027 (COLING; efficient NLP for low-resource languages) | 19 Jan 2027 [UNVERIFIED] | Macau [UNVERIFIED] | Fits only with a low-resource-language angle — [CFP PDF](https://www.aclweb.org/portal/sites/default/files/FLoRes2027_First_Call_for_Papers.pdf) |

- EuroMLSys 2027 invites "measurement studies, and practical experience". Topics include "Benchmarking, workload characterisation, traces and reproducibility" and "Performance, cost, energy efficiency". — [euromlsys.eu](https://euromlsys.eu/)
- Accepted papers go in the ACM Digital Library (authors may opt out), one author must attend, and any use of AI tools in preparing the manuscript must be disclosed. — [euromlsys.eu](https://euromlsys.eu/)
- EuroSys states that no online or hybrid workshops will be held in 2027, so budget travel to Rabat. — [EuroSys 2027 call for workshops](https://2027.eurosys.org/workshop.html)
- MLArchSys 2026 accepted short papers, position papers and early work. — [SIGARCH](https://www.sigarch.org/call-contributions/mlarchsys-isca-2026/)
- Edge AI 2026 topics included quantisation, profiling tools for performance and power, and tools for reproducible measurement of latency and power. Full papers were to appear in IEEE Pervasive Computing. — [2026 CFP](https://easychair.org/cfp/EdgeAI2026)

**Artifact evaluation**
- EuroSys 2027 has an optional artifact evaluation for accepted papers. Badges: Artifacts Available, Artifacts Evaluated: Functional, Results Reproduced. — [EuroSys 2027](https://2027.eurosys.org/)
- Its process is single-blind: a "kick the tires" phase, then the main evaluation, then a permanent archive (e.g. Zenodo) with a DOI. — [EuroSys 2027 AE](https://sysartifacts.github.io/eurosys2027/)
- NSDI '27 spells out the criteria. *Available*: permanently and publicly retrievable. *Functional*: documented, complete, exercisable. *Reproduced*: evaluators obtain the main results within an acceptable tolerance, not exactly. — [NSDI '27 call](https://www.usenix.org/conference/nsdi27/call-for-artifacts)
- MobiSys 2026 uses the three ACM badges, lets authors seek them independently, and asks for an appendix with install/run steps and full hardware and software requirements. — [MobiSys 2026 AE](https://sigmobile.org/mobisys/2026/artifact_evaluation/)
- MLSys 2026 offered Availability, Functional and Reproducible badges and the outcome did not affect acceptance. [UNVERIFIED: search snippet; the page did not render] — [MLSys 2026 AE](https://mlsys.org/Conferences/2026/CallForAEs)

### Inferences
- An artifact for this project needs: pinned environment and model revision hashes, released calibration samples (not only the seed), one command per table, raw JSON outputs, expected values with tolerances, and an archived DOI. Integer arithmetic allows a stronger claim than usual: *bit-exact* outputs across x86 and Arm. Test it, then advertise it.
- For energy, evaluators will lack the same power meter. Release raw traces and describe the instrument, sampling rate and idle subtraction.
- **What is feasible for 10 February (about 7 weeks):** a measurement paper on a few small models with the section 1 table, the operator ablation, and measured latency/energy on one device. If device measurements will not be ready, MLArchSys 2027 (if it repeats its spring schedule) is the natural fallback.
- Artifact evaluation at EuroSys is for accepted conference papers. No statement was found that EuroMLSys workshop papers are eligible.

### Gaps
- The EuroMLSys 2027 page as fetched gave no page limit.
- The ACM badging policy page blocked automated access; definitions above come from venues that apply it.
- No SustaiNLP 2027 call was found (latest edition found: 2023). ICML/NeurIPS 2027 workshop lists were not checked.

## 3. KAN quantization: what exists, what gap remains?

### Takeaway
Generic "quantize a KAN" and "KAN as lookup tables" are crowded (at least 10 papers since late 2024). A measured study on real embedded hardware (Aug 2026) finds KANs slower, more energy-hungry and more fragile at INT8 than matched MLPs. KAN-in-an-LLM with integer-only arithmetic looks unexplored, but the evidence suggests a weak payoff.

### Cited Findings
- **QuantKAN**: unified QAT and PTQ across EfficientKAN, FastKAN, PyKAN and KAGN on MNIST, CIFAR-10/100, TinyImageNet and ImageNet. Reports a residual "basis-evaluation tax". Its stated limitation: vision only, non-vision domains left to future work, FPGA figures are HLS estimates. — [arXiv 2511.18689](https://arxiv.org/abs/2511.18689)
- **KANtize**: B-splines quantize to 2-3 bits with negligible accuracy loss, but the learnable parameters are more sensitive. Precomputed low-bit tables give up to 2.9x GPU speedup and up to 36% FPGA resource reduction (8→3-bit table). — [arXiv 2603.17230](https://arxiv.org/pdf/2603.17230)
- **KANELÉ** (FPGA 2026): describes itself as the first systematic design flow for KANs on FPGAs; up to 2700x speedup over prior KAN-on-FPGA work. Lists transformer-style KANs ("KAN-GPT") as a possible extension. — [arXiv 2512.12850](https://arxiv.org/pdf/2512.12850)
- **LUT-KAN**: per-segment int8/uint8 tables with linear interpolation for CPU. Proposes an "honest baseline" rule: compare spline and LUT under the same backend (NumPy vs NumPy, Numba vs Numba). Case study is DoS detection. — [arXiv 2601.03332](https://arxiv.org/abs/2601.03332)
- **LUT-compiled KAN for IoT DoS detection**: 50K parameters, 99.0% → 98.96% accuracy after LUT compilation; claims 68x speedup at batch 256 and over 5000x at batch 1. [abstract] — [arXiv 2601.08044](https://arxiv.org/abs/2601.08044)
- **SHARe-KAN**: codebook compression plus Int8 with an ExecuTorch runtime; 9.3x storage compression at a 2.0-point mAP cost. [abstract] — [arXiv 2512.15742](https://arxiv.org/abs/2512.15742)
- **FuncCode** (Sept 2026) and **SparseKAN** (Aug 2026): codebook/bit-packed compression, and joint compression over basis, neurons and bits. [abstracts] — [arXiv 2609.26067](https://arxiv.org/abs/2609.26067), [arXiv 2608.00859](https://arxiv.org/abs/2608.00859)
- Earlier hardware work: KAN hardware-aware quantization with analog compute-in-memory for edge inference. [abstract] — [arXiv 2409.11418](https://arxiv.org/abs/2409.11418)
- **Negative result, measured** (RISC-V StarFive VisionFive 2, scalar cores): for the two accuracy-comparable pairs, KAN was 13.5x and 8.0x slower and used 11.3x and 5.6x more energy per step than the MLP. — [arXiv 2608.00737](https://arxiv.org/abs/2608.00737)
- Same study: under INT8, KAN trajectories diverged up to 43x earlier than matched MLPs, traced to weight quantization. Scope: small recurrent physics-informed models, per-tensor scaling, no KAN-specific co-design. Integer runs were assessed for accuracy only, so latency and energy are FP32. — [arXiv 2608.00737](https://arxiv.org/pdf/2608.00737)

### Inferences
- **Remaining gaps, best first:**
  1. *Measured* integer-only KAN execution (latency and energy, not FP32 or HLS estimates) on Arm CPU or microcontroller against an accuracy-matched MLP. The RISC-V paper explicitly leaves integer speed and energy unmeasured.
  2. Per-channel or branch-aware scaling as a fix for the reported INT8 collapse. Close to the project's per-channel smoothing expertise.
  3. KAN blocks in language models under integer arithmetic. arXiv title/abstract queries combining KAN with "language model" or with "transformer" and "perplexity" found no quantization paper. It also requires *training* such models, which is costly and may not beat an MLP.
- A technical bridge does exist: an integer spline/LUT evaluator is the same primitive as LUT-based exp or SiLU. "One integer 1-D function engine" is a better framing than "KANs for LLMs".
- **Verdict: crowded as quantization research, low priority.** Treat it as a separate small paper on gaps 1-2, not as an extension of the LLM paper.

### Gaps
- No paper named exactly "KANQuant" was found. The name may refer to KANtize or QuantKAN.
- arXiv searches cover titles and abstracts only. "Unexplored" means "not found".

## 4. Security of quantized LLMs: does integer-only nonlinearity change anything?

### Takeaway
Quantization-conditioned backdoors, bit-flip attacks and safety-after-quantization are all crowded, with work as recent as November-December 2026. No paper was found on security effects of *integer-only nonlinear operators* in LLMs. A December 2026 result makes this gap concrete: bit-flip damage concentrates in the few high-precision tensors that quantized models keep.

### Cited Findings

**Quantization-conditioned backdoors (crowded)**
- Egashira et al. 2024 introduced the attack: a model benign in full precision and harmful once quantized, built with projected gradient descent inside the region that maps to the same quantized weights. — [arXiv 2405.18137](https://arxiv.org/abs/2405.18137)
- GGUF attack (ICML 2025): three LLMs, nine GGUF types; insecure code Δ=88.7%, content injection Δ=85.0%, benign refusal Δ=30.1%. Gaussian noise on weights is tested as a defence, and the best noise level is model-dependent. — [arXiv 2505.23786](https://arxiv.org/pdf/2505.23786)
- "Widening the Gap" (May 2026): extends the attack to AWQ, GPTQ and GGUF I-quants by injecting outliers that force other weights to round to zero. [abstract] — [arXiv 2605.15152](https://arxiv.org/abs/2605.15152)
- AGENTQ (EMNLP 2026): the same class of attack on LLM agents, up to 100% success after NF4/FP4/INT8 quantization. [abstract] — [arXiv 2609.14060](https://arxiv.org/abs/2609.14060)
- ReQOR (Nov 2026): training-free defence that repairs differences between FP and quantized modules evaluated on identical states. [abstract] — [arXiv 2611.32755](https://arxiv.org/abs/2611.32755)
- Q-Misalign (ICLR 2025): safety misalignment dormant in full precision and exploitable after quantization. [abstract] — [ICLR 2025 PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/376b1b131609e764f687afca832e62b3-Paper-Conference.pdf)

**Bit-flip attacks (crowded)**
- **CoarseHammer** (v2, 3 Dec 2026): quantized networks keep small high-precision tensors (biases, normalization weights), and damage concentrates there. Under ideal fault placement it takes six CNNs and four LLMs to random-guess accuracy in 81.5-100% of runs, with a median of at most 24 flips. — [arXiv 2611.32128](https://arxiv.org/pdf/2611.32128)
- In its ResNet18 test, one random flip in a high-precision tensor costs a median 75 points of accuracy, against 0 for a flip in a quantized tensor. LLMs show the same direction. — [arXiv 2611.32128](https://arxiv.org/pdf/2611.32128)
- It mentions integer-only transformers in passing: softmax, GELU and LayerNorm "approximated in int32" (citing I-BERT and I-ViT) are listed among the high-precision exceptions. — [arXiv 2611.32128](https://arxiv.org/pdf/2611.32128)
- SBFA claims LLM collapse from a single bit flip. [abstract] — [arXiv 2509.21843](https://arxiv.org/abs/2509.21843)
- SilentStriker targets degradation while keeping output natural. [abstract] — [arXiv 2509.17371](https://arxiv.org/abs/2509.17371)
- Rotated Robustness (TIFS 2026) is a defence. It ties failures to corrupted weights coupled to high-sensitivity activation channels. [abstract] — [arXiv 2603.16382](https://arxiv.org/abs/2603.16382)
- Fault-injection jailbreaks: within 25 perturbations, success is >80% on FP16 but below 20% on FP8 and below 50% on INT8. [abstract] — [arXiv 2507.03236](https://arxiv.org/abs/2507.03236)

**Safety alignment after quantization (crowded, mixed results)**
- 66 quantized variants of four LLMs: both PTQ and QAT can degrade safety, and no method wins everywhere. [abstract] — [arXiv 2502.15799](https://arxiv.org/abs/2502.15799)
- Quantization has "variable effects" on jailbreak success. [abstract] — [arXiv 2404.04392](https://arxiv.org/abs/2404.04392)
- KV-cache quantization can remove refusals silently at near-constant PPL (section 1). One failure mode is safety channels damaged by outlier-driven scale factors. — [arXiv 2606.09864](https://arxiv.org/abs/2606.09864)

**Integer-only and security**
- An arXiv abstract query for "integer-only" with backdoor / bit-flip / adversarial / security returned only four papers, none on LLM nonlinearities. The closest is integer-only *certified robustness* by randomized smoothing for image classifiers. — [arXiv 2108.09413](https://arxiv.org/abs/2108.09413)

### Inferences
- **Integer-only nonlinearity plausibly changes the threat model in three testable ways** (hypotheses, not findings):
  1. *Bit-flips*: it adds a small set of critical integers (multipliers, shifts, LUT entries, norm weights). A flip in one could corrupt a whole layer. On the other side, there are no NaN/Inf exponents and saturation bounds the damage. The net effect is unknown.
  2. *Conditioned behaviour*: known attacks condition on weight rounding. Approximate softmax/norm/SiLU is another FP-vs-deployed discrepancy, so behaviour could in principle be conditioned on operator approximation even with unchanged weights.
  3. *Safety drift*: outlier-driven scales can damage safety channels while PPL stays flat, and INT8 under outliers is the project's known weak regime.
- **Best security extension:** fault sensitivity of an integer-only LLM by parameter class (weights vs scales/shifts vs LUT vs norm weights), plus cheap mitigations such as checksums or redundancy on the small critical set. It is defensive, runs in simulation, and reuses existing operators. Position it directly against CoarseHammer.
- **Low-cost addition to the main paper:** refusal rate and FP-vs-INT behavioural comparison on one instruction-tuned model.
- The project's determinism helps defenders: bit-exact outputs make FP-vs-deployed audits and corruption checks simpler.
- **Verdict: crowded overall, with one open and well-timed niche.** The niche may close quickly given the publication rate.

### Gaps
- "Nobody has studied it" rests on abstract-level searches plus one web search. Papers that discuss it only in the body text could be missed.
- Attack success against integer-only runtimes is untested in everything found.

## 5. Formal error bounds and verification: what exists?

### Takeaway
There are rigorous bounds for *floating-point* transformer inference and sound verifiers for *small quantized feed-forward ReLU* networks. No sound worst-case bound was found for integer softmax, RMSNorm or SiLU in LLMs. This is the most open extension and the best match for the project's existing operators.

### Cited Findings

**Transformers, floating-point**
- "Numerical stability analysis of large language models" (v2, major revision): mixed-precision forward-error bounds for the building blocks and for full transformer inference. It compares LayerNorm and RMSNorm under massive outliers, tightens the softmax bound with attention sinks, and gives sequence-length-independent local Lipschitz bounds for self-attention. — [arXiv 2503.10251](https://arxiv.org/abs/2503.10251)
- Its worst-case bound suggests stability depends on weight magnitude together with residual-stream growth. It assumes deterministic rounding and says its worst-case bounds are conservative; it covers pre-norm, GELU or SwiGLU, and RoPE. Experiments use GPT-2. — [arXiv 2503.10251](https://arxiv.org/pdf/2503.10251)
- In that paper's text, "quantiz*" and "fixed-point" matched only in the reference list in the passages checked, consistent with an analysis of floating-point rounding only. — [arXiv 2503.10251](https://arxiv.org/pdf/2503.10251)
- "Numerical Fragility in Transformers" (AISTATS 2026): a first-order layer-wise decomposition into attention, LayerNorm and residual-transport terms, used as a risk estimator. On GPT-2 the predictor correlates positively with FP32 mismatch in all 18 runs; mean Spearman for layer ordering is only 0.362. First-order, so not a sound worst-case bound. [abstract] — [arXiv 2510.21770](https://arxiv.org/abs/2510.21770)
- One-layer softmax transformers have a tight "one-bit" precision threshold for equality testing: computable with p bits, not with p-1. [abstract] — [arXiv 2602.02707](https://arxiv.org/abs/2602.02707)

**Quantized networks, not transformers**
- QEBVerif: sound and complete verification of the DNN-vs-quantized error bound, with weights and activations quantized (reachability analysis plus MILP). [abstract] — [arXiv 2212.02781](https://arxiv.org/abs/2212.02781)
- Zonotopic Analysis (18 Nov 2026): sound round-clamp abstraction for quantized ReLU feed-forward networks. On ACAS Xu it cuts average bound widths by about 70-85% against QEBVerif's symbolic propagation at the two smallest radii; symbolic DRA is tighter at larger radii. [abstract] — [arXiv 2611.24648](https://arxiv.org/abs/2611.24648)
- Semi-automatic rigorous precision analysis of DNN inference with interval and affine arithmetic (2020), for floating-point. [abstract] — [arXiv 2002.03869](https://arxiv.org/abs/2002.03869)

**Integer operators today: approximation error only**
- I-BERT reports a largest gap of 1.9e-3 for i-exp and maximum error 1.8e-2 for i-GELU. It argues i-exp error is absorbed by 8-bit quantization error (1/256 = 3.9e-3). This is a per-function gap, not an end-to-end integer bound that includes scale rounding, division and requantization. — [arXiv 2101.01321](https://arxiv.org/pdf/2101.01321)

### Inferences
- **Open contribution, by increasing difficulty:**
  1. *Per-operator certified bounds.* For fixed-width inputs, a scalar operator (exp, SiLU) can be checked **exhaustively**: 2^8 or 2^16 inputs per scale. That is a complete proof for that implementation and scale, with no theorem prover. Softmax and RMSNorm take vectors, so they need analysis (error of the sum, division, and square root) on top of the scalar bound.
  2. *Overflow-freedom proofs* for accumulators as a function of dimension and sequence length. Simple interval arithmetic, directly useful to implementers.
  3. *Compositional bound over layers*, adapting 2503.10251 from relative floating-point error to absolute fixed-point error plus clipping. Hard, and likely far too loose at 32 layers.
- **The gap to explain is itself interesting:** the project reports drift growing roughly like the square root of depth in synthetic tests, whereas worst-case bounds usually compound across layers. A probabilistic model (independent, zero-mean rounding errors) could explain this. Test the independence assumption on real models.
- RMSNorm divides by the input norm, so clipping under massive outliers is the critical case. The LayerNorm/RMSNorm analysis in 2503.10251 is the starting point.
- **Verdict: most open and most coherent.** Items 1-2 are small enough to include as a section of the main paper and would set it apart from IntAttention and I-BERT. Item 3 is a separate, riskier project.

### Gaps
- No machine-checked (Lean, Coq, Isabelle) proof for quantized transformer operators was found; only a light search was done.
- Numerical-analysis journals and the fixed-point hardware literature on softmax units were not searched. Component-level bounds may exist there. Check before claiming novelty.

## 6. Overall ranking of extensions (synthesis)

### Takeaway
Order: (1) fix evaluation, (2) add per-operator bounds to the main paper, (3) security niche on fault sensitivity, (4) KAN last.

### Cited Findings
- All supporting citations are in sections 1-5.

### Inferences

| Extension | Crowding | Open niche | Fit with project | Suggested use |
|---|---|---|---|---|
| Formal bounds | Low for integer transformer operators | Exhaustive scalar proofs; softmax/RMSNorm bounds; no-overflow proofs | High | Section of first paper |
| Security | High overall | Fault sensitivity of scales, shifts and LUTs in integer-only LLMs | Medium-high | Second paper |
| KAN | High | Measured integer-only KAN vs MLP; fix for INT8 collapse | Low-medium | Separate side project |

- **Novelty warning for the main paper:** IntAttention already claims the "first fully integer attention pipeline" with Arm measurements and Llama-3.2-1B results. Room left: *whole-model* integer inference (norm and SiLU included), an ablation per nonlinearity, KL/flips evaluation, certified operator bounds, and energy on very cheap hardware.

### Gaps
- Crowding is judged from paper counts and dates in searches run on 23-24 December 2026, not from a systematic review.
