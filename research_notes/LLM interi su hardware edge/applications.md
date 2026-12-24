# Applications where integer-only LLM inference has an advantage beyond speed (as of 23 December 2026)

Verification key. **[P]** = read in the primary source (paper abstract/full text, official page, repository README). **[S]** = seen only in a search summary or secondary article: treat as unverified. "Primary" does not mean independently reproduced: most items are self-reported preprints from the last few months.

## Ranking of application directions

### Takeaway
The best-supported advantage is bit-exact reproducibility, but the basic claim "integer-only makes LLM inference bit-identical across devices" was already demonstrated in 2026 by several projects. The open space is narrower: cheap-hardware measurement (Pi plus microcontroller), schedule-invariance, fidelity cost, and operator precision useful to proof systems.

### Cited Findings
| Rank | Direction | Evidence | Feasible for one developer with cheap hardware | Competition |
|---|---|---|---|---|
| 1 | Bit-exact, auditable inference across Pi / PC / microcontroller, with measured cost in quality, latency and energy | Strong for the property; weak for market demand | High | High on PC/GPU, lower on low-cost edge with energy data |
| 2 | Open integer reference and conformance suite (golden vectors, operator specs) for other runtimes, FPGA or proof systems | Moderate: concrete failures of host-vs-device parity are published | High | Moderate (DetLLM, tritify, int-llm) |
| 3 | Operator-precision study for zero-knowledge proofs (RMSNorm, Softmax, SiLU lookup tables) | Strong: proof systems do use integers and RMSNorm is a known bottleneck | Medium for precision/fidelity; low for building a prover | Very high on provers, lower on operator studies |
| 4 | Narrow offline tasks on Pi class (function calling, constrained classification, voice commands) | Moderate to strong for the tasks; integer-only gives no demonstrated task advantage | High | High |
| 5 | Microcontroller language models | Strong that they run; weak that they are useful | Medium | High and fast-moving |
| 6 | FPGA/ASIC pipelines | Strong for efficiency | Low to medium (KV260-class board, hardware design skills) | High, academic groups |
| 7 | Safety-certified use (avionics, automotive, medical) | Weak to moderate; no rule found that asks for integer arithmetic | Low as a product, medium as a research argument | Low, but the barrier is process, not arithmetic |
| 8 | Homomorphic encryption / multi-party computation | Strong that MPC uses fixed-point; FHE demos need 8 datacentre GPUs | Low | Very high |

The evidence behind each row is cited in the sections below; the ranking itself is this researcher's judgement.

### Inferences
- Combining rows 1 and 2 is the most defensible route: publish integer operator specs plus golden hashes, show the same hash on x86, Pi and one microcontroller, and report perplexity, latency and joules.
- "First integer-only deterministic LLM" is not a claimable novelty any more (see next section).

### Gaps
- No market-size or paying-customer evidence was found for deterministic edge inference.

## Bit-exact determinism and reproducibility

### Takeaway
Nondeterminism is real and measured, and full-integer inference does remove it across hardware. Two caveats matter: integer *storage* (ordinary INT8) is not enough, and integer arithmetic is not the only solution, since 2026 systems also get bit-identical floating-point results.

### Cited Findings
**How serious it is**
- Qwen3-235B, 1,000 completions at temperature 0 gave 80 unique completions, identical for the first 102 tokens. The cause identified is varying batch size plus kernels that are not batch-invariant. Unoptimised deterministic vLLM took 55 s versus 26 s, 42 s with an improved attention kernel [P] — [Thinking Machines](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)
- With weights, decoding parameters and hardware fixed, changing only the inference backend (five engines, including llama.cpp) shifted benchmark scores by up to 16.6 percentage points. The drivers include engine defaults and logit processing, not only rounding [P] — [arXiv 2605.19537](https://arxiv.org/abs/2605.19537)
- Fourteen commercial LLM deployments, given repeated identical requests for medical-device document assessment, all returned differing assessments for at least one request; in twelve the label itself changed. A fully deterministic pipeline was achievable, but outputs changed with GPU model and scheduling settings [P] — [arXiv 2610.21300](https://arxiv.org/abs/2610.21300)

**Ordinary INT8 does not solve it**
- Swapping only the INT8 kernel (CUTLASS vs Triton) in vLLM gave zero matching sequences (0/8, 0/16, 0/64), although INT32 accumulation is exact. The divergence comes from scale application and output rounding [P] — [arXiv 2608.13756](https://arxiv.org/abs/2608.13756)
- Power-of-two scales restored byte-identical tokens at 1.7B, 8B and 14B, with perplexity changes of +0.32%, -0.28% and +0.48% [P] — [arXiv 2609.00363](https://arxiv.org/abs/2609.00363)

**Integer-only systems that already show cross-hardware bit identity (direct prior art)**
- **DetLLM** (NeurIPS 2026 listing): full Qwen3-0.6B forward pass in integers, including Softmax, RMSNorm, SwiGLU and rotary embedding. Nine 512-token runs across A100, H100 and AMD, Intel and Apple CPUs gave one hash; nine fp16 runs gave nine. WikiText2 perplexity 20.72 vs 20.95 for fp16. Decode 106 tok/s on A100 (3.6x an *unoptimised* fp16 baseline); prefill 0.13x fp16 [P] — [NeurIPS](https://neurips.cc/virtual/2026/170003), [code](https://github.com/nathanrs/detllm)
- DetLLM's README says it builds on I-LLM's dyadic-scale operators and that I-LLM, I-BERT and I-ViT target efficiency and never examine determinism [P] — [DetLLM README](https://github.com/nathanrs/detllm)
- **tritify**: integer run-time path for dense models of 0.5B–1.5B, OLMoE-1B-7B and GLM-4.5-Air (106B). Qwen2.5-0.5B logits are byte-identical on Apple M3 (NEON) and EPYC (AVX-512). A six-machine OLMoE run included two Raspberry Pis [P] — [arXiv 2611.13730](https://arxiv.org/html/2611.13730v1)
- tritify's stated limits: no speed gain over float; footprint 1.25x fp16; not schedule-invariant, because dynamic per-tensor activation scales change with batch or prefill/decode split; guarantee against a dishonest server is future work [P] — [arXiv 2611.13730](https://arxiv.org/html/2611.13730v1)
- **int-llm**: TinyLlama-1.1B in pure-integer C (Q16.48). Greedy output matched the float reference on 80/80 tested tokens. The *arithmetic test* (not the LLM) gives the same hash from x86-64 down to 8-bit AVR [P] — [GitHub](https://github.com/nmicic/int-llm)
- A 99,000-line Rust integer engine reports zero hash mismatches in 82 ARM/x86 tests up to 6.7B parameters, with 356 on-chain attestations. The paper's broader claim that determinism is "necessary and sufficient for trustworthy AI" is advocacy [P, abstract] — [arXiv 2603.24904](https://arxiv.org/abs/2603.24904)
- **BitExact LLM**: BF16 weights split into integer limbs, 0-bit divergence across H100 and x86 CPU with signed receipts, but only 2.57–7.14 tok/s on an H100 [P] — [arXiv 2612.14014](https://arxiv.org/abs/2612.14014)

**Floating-point alternatives that also work (counter-evidence)**
- **SamePath**: bit-identical BF16 across NVIDIA and AMD GPUs, keeping 60–81% of default throughput within a GPU family and up to 55% across vendors [P] — [arXiv 2612.11575](https://arxiv.org/abs/2612.11575)
- **Certunda**: Llama-3.1-8B gives the same bits on H100 and MI300X through certified rounding; 1.6–2.2x cost in small-batch decoding [P] — [arXiv 2612.12468](https://arxiv.org/abs/2612.12468)

**Verifiable or auditable use**
- EigenAI describes a platform that re-executes deterministic inference and checks byte equality, tied to a *fixed GPU architecture* [P, abstract] — [arXiv 2602.00182](https://arxiv.org/abs/2602.00182)
- DiFR verifies inference *despite* nondeterminism: it detects 4-bit quantization with AUC > 0.999 within 300 output tokens. Bit-exactness is therefore not strictly required for auditing [P, abstract] — [arXiv 2511.20621](https://arxiv.org/abs/2511.20621)
- Edge example: on a Raspberry Pi 5 with Hailo-8L, INT8 embeddings were bit-identical across repetitions, batch sizes and processes, enabling exact integrity checks of offline retrieval packs at a cost of 1.3% of LLM decoding speed (vs 23–31% on CPU). Tolerance-based checks were attackable [P, abstract] — [arXiv 2611.37400](https://arxiv.org/abs/2611.37400)

**Integer code still needs conformance tests**
- On an ESP32-S3, INT8 outputs matched TensorFlow Lite reference kernels only after a memory overrun in a vendor kernel was patched. On an RP2040, neither the board nor the host interpreter reproduced the reference arithmetic (image classifier, not an LLM) [P, abstract] — [arXiv 2611.19931](https://arxiv.org/abs/2611.19931)

### Inferences
- Integer-only is the simplest route to identical bits on *heterogeneous low-cost* devices, where certified rounding or pinned GPU kernels are unavailable. That is the most credible edge-specific argument.
- Conditions for real bit-exactness: fixed rounding rules, defined overflow and shift behaviour, no float in scale handling, and static or per-token activation scales. A dynamic per-tensor scale breaks prefill/decode invariance.
- Determinism proves sameness, not correctness. A deterministic model can be reliably wrong.

### Gaps
- No integer-only LLM result was found that reports the *same model hash on a Pi and a microcontroller* together with energy per token. Absence in this search is not proof of absence.
- No measurement of llama.cpp output divergence between ARM and x86 was found.
- No regulated production deployment of integer-only deterministic LLM inference was found.

## Zero-knowledge proofs, homomorphic encryption and MPC

### Takeaway
Most zero-knowledge systems prove an integer-quantized version of the model, so there is a real technical fit. The field moved very fast in late 2026 and is not a place for a solo developer to compete on prover speed; precision of non-linear operators is a better opening.

### Cited Findings
| System | Model and representation | Reported cost | Source |
|---|---|---|---|
| zkLLM (CCS 2024) | 13B parameters | Whole inference proof under 15 min; proof under 200 kB [P, abstract] | [arXiv 2404.16109](https://arxiv.org/abs/2404.16109) |
| zkGPT | GPT-2 | About 0.05 tokens/s as quoted by DeepProve, a competitor; primary not read | [DeepProve README](https://github.com/Lagrange-Labs/deep-prove) |
| DeepProve, paper (CCS 2026) | GPT-2, Gemma 3 | About 174 and 86 tokens/min; verification 1–3.7 s; 1,855 tokens/min distributed [P, abstract] | [ePrint 2026/1112](https://eprint.iacr.org/2026/1112) |
| DeepProve, README | GPT-2, Gemma 3 at 512 tokens, 24-core / 504 GB CPU server; 12-bit cited for GPT-2 | 67 and 27 tokens/min; proofs 10.7 and 27 MiB; at least 99.6% cosine vs float (GPT-2) [P] | [GitHub](https://github.com/Lagrange-Labs/deep-prove) |
| zk-Sable | Integer-quantized Qwen2.5-32B, Qwen3-32B, Qwen3-30B-A3B | Main proof 99–713 s on one RTX PRO 6000, recursion adds a median 17–32%; about 0.8 MiB per client [P, abstract] | [arXiv 2612.01392](https://arxiv.org/abs/2612.01392) |
| FlashProve, Nov 2026 | Llama 4 Maverick (400B MoE), 4-bit weights, integer prefill | About 110 tokens/s on one H100, about 70–95x vLLM GPU time, about 19 MB proof [P] | [Anthropic](https://www.anthropic.com/research/provable-inference) |
| FlashProve, 17 Dec 2026 | Same model, 10-bit and 12-bit integers; bf16 prototype | 3,680 tok/s (10-bit), 2,900 (12-bit), 852 (bf16) per H100 at 1k tokens; 3–5x, 4–7x, 12–22x vLLM prefill [P] | [Anthropic](https://www.anthropic.com/research/progress-on-flashprove) |
| Spot-check proof | 1.1B integer model, one random token position | 0.68 s on two CPU cores; 379 KB proof; 7.6 ms to check; unaudited forum prototype [P] | [ethresear.ch](https://ethresear.ch/t/spot-check-proofs-for-llm-inference-one-random-token-position-proven-whole-checked-on-chain/26523) |

- The two DeepProve sources disagree on throughput (174 vs 67 tokens/min for GPT-2). The hardware behind the paper's figure was not checked, so they should not be mixed.
- FlashProve's own post gives the November overhead as 70–95x, while its December table lists the previous release at 94–170x; the comparison bases differ [P].
- Accuracy cost: zk-Sable's proved integer function has WikiText-2 perplexity 1.9–8.3% above BF16 and MMLU 1.4–1.6 points lower [P, abstract] — [arXiv 2612.01392](https://arxiv.org/abs/2612.01392)
- **Most relevant for operator work:** a study of nine models finds activation precision more sensitive than weight precision, non-linear lookup tables potentially the dominant source of quality loss, and the *RMSNorm inverse-square-root lookup* a recurring bottleneck. Raising precision only there recovers near-baseline quality. Lower bit-width does not proportionally cut proving cost [P] — [arXiv 2609.36437](https://arxiv.org/abs/2609.36437)
- That study keeps attention scores, RoPE, masking and reductions in floating point in its quality evaluator, so it is not a full-integer evaluation [P] — [arXiv 2609.36437](https://arxiv.org/pdf/2609.36437)
- FlashProve's authors state that exact agreement with served output "would need deterministic inference and proofs that match it bit for bit"; today it proves only closeness to the committed model [P] — [Anthropic](https://www.anthropic.com/research/progress-on-flashprove)

**Homomorphic encryption**
- Cachemir: under 100 s per output token for Llama-3-8B on GPU, using CKKS [P] — [arXiv 2602.11470](https://arxiv.org/abs/2602.11470)
- Belfort demo: nearly 2 tokens/s for Llama-3-8B on 8 NVIDIA B200 GPUs, about 45 GiB of key material, 500-token limit, one user at a time. Method not public [P for the blog report; vendor whitepaper not read] — [Math ∩ Programming](https://www.jeremykun.com/2026/11/30/belfort-fhe-llama/)

**Multi-party computation**
- SIGMA: Llama 2 13B in 44 s and GPT-2 in 1.6 s, with dedicated protocols for Softmax, GeLU and SiLU [P, abstract] — [ePrint 2023/1269](https://eprint.iacr.org/2023/1269)
- PermLLM: ChatGLM-6B at about 3 s/token (10 ms round trip, 1 Gbps) [P, abstract] — [arXiv 2405.18744](https://arxiv.org/abs/2405.18744)
- A December 2026 three-party scheme works over a 64-bit integer ring with 16 fractional bits [S for the ring detail] — [arXiv 2612.16294](https://arxiv.org/abs/2612.16294)

### Inferences
- "Integers are required" is too strong. Proof systems work over finite fields, so integers are the natural and cheaper fit; in FlashProve's table the 10-bit prover is about 4.3x faster than the bf16 prototype (3,680 / 852 tok/s), and bf16 is already feasible.
- CKKS is approximate arithmetic on encoded reals, so integer-only LLM operators give FHE less direct benefit. What transfers to FHE and MPC is low-degree or lookup-friendly approximation of non-linear functions.
- A 10–16-bit activation regime matches proof-system practice better than INT8. This makes an INT16-lossless operator set relevant rather than a weakness.

### Gaps
- ZKTorch, Jolt Atlas and the zkGPT primary paper were not verified; no numbers are given for the first two.
- No proof of a sub-2B model generated *on* Pi-class hardware was found.

## Microcontrollers

### Takeaway
Language models of roughly 15–33M parameters do run on cheap chips, at about 3.5–10 tokens/s. They write simple stories or answer a memorised domain; nothing found shows general usefulness at this size.

### Cited Findings
| Hardware | Model | Speed / energy | Notes |
|---|---|---|---|
| ESP32-S3 (512 KB SRAM, 8 MB PSRAM, 16 MB flash) | 28.9M parameters, 25M of them in a flash lookup table; 14.9 MB at 4-bit | 9.88 tok/s [P] | Author: "will not answer questions, follow instructions, write code, or know facts" — [slvDev/esp32-ai](https://github.com/slvDev/esp32-ai) |
| RP2350 at 504 MHz (overclock) | Athena: 33.3M stored, 11M active, int4 weights with **fp16 scales**, int8 activations | About 3.5 tok/s, first token 2–4 s [P] | On-board logits bit-identical to the Mac runner; 97% on a 66-question set; 78.4% on untrained wordings, 97.3% on trained wordings — [rh1tech/athena](https://github.com/rh1tech/athena) |
| Siracusa RISC-V multicore + NPU (research chip) | TinyStories model, no external memory | 340 tok/s, 490 µJ/token [P, abstract] | [Deeploy, arXiv 2408.04413](https://arxiv.org/abs/2408.04413) |
| Arm Ethos-U85 on FPGA at 32 MHz, 512 MACs | 15M-parameter Tiny Llama2, *fully integer* int8 / int8x16 | 7.5–8 tok/s [P, vendor] | Silicon "up to ten times faster" is a projection — [Arm](https://newsroom.arm.com/blog/small-language-model-generative-ai-edge) |
| Alif Ensemble E4 (Cortex-M55 + Ethos-U85) | Unspecified small language model | 36 mW, vendor claim via press; no token rate found [secondary] | [CNX Software](https://www.cnx-software.com/2025/08/13/alif-ensemble-e4-e6-and-e8-cortex-m55-a32-mcus-and-mpus-feature-ethos-u85-npu-for-small-language-models-slm/) |

- Arm says a fully integer model avoids floating-point units, costly in silicon area and energy, and used mixed int8/int16 [P, vendor] — [Arm](https://newsroom.arm.com/blog/small-language-model-generative-ai-edge)

### Inferences
- Integer-only has its clearest *hardware* justification on NPUs without floating point. ESP32-S3, Cortex-M55 and RP2350 cores have some floating-point support, so there the case rests on speed, energy or reproducibility and must be measured.
- Athena shows bit-exact host/board parity is possible *with* fp16 scales, so parity alone does not prove the need for integer-only.
- On these chips memory bandwidth and SRAM limit the model more than arithmetic does.
- Realistic use at this scale: fixed-domain question answering, command parsing, templated text. A classifier may do the same job with less.

### Gaps
- Energy per token was not found for the ESP32-S3 or RP2350 language models: a cheap, publishable measurement.
- No language-model result on Cortex-M85 was found.
- No study establishing a minimum useful model size was found.

## Low-cost FPGA, ASIC and NPU pipelines

### Takeaway
Ternary-weight accelerators on the AMD KV260 reach about 25–27 tokens/s at around 5 W. They are efficient but not always integer-only, and the engineering effort is high.

### Cited Findings
- **TeLLMe v2** (KV260): 1.58-bit weights, 8-bit activations, up to 25 tok/s decode, 0.45–0.96 s to first token for 64–128-token prompts, 5 W budget. It *fuses floating-point element-wise operations* with the linear engine, so it is not integer-only [P, abstract] — [arXiv 2510.15926](https://arxiv.org/abs/2510.15926)
- **PD-Swap**: up to 27 tok/s decode, 1.3–2.1x over prior work, by swapping prefill and decode logic at run time [P, abstract] — [arXiv 2512.11550](https://arxiv.org/abs/2512.11550)
- **Qwen2.5-0.5B on KV260**: 5.1 tok/s vs a 2.8 tok/s baseline, with 4-bit-style AWQ compression [P, abstract] — [arXiv 2504.17376](https://arxiv.org/abs/2504.17376)
- **TerEffic**: 370M model at 16,300 tok/s and 455 tok/s/W fully on-chip; 2.7B model at 727 tok/s and 46 W with HBM. These are not low-cost boards. Search summaries of another version give different figures (12,700 and 521 tok/s) [P for the abstract figures] — [arXiv 2502.16473](https://arxiv.org/abs/2502.16473)
- **CHIMERA**: 22 nm RISC-V microcontroller with transformer accelerator, peak 3.1 TOPS/W; a research chip, not purchasable hardware [P, abstract] — [arXiv 2606.02358](https://arxiv.org/abs/2606.02358)

### Inferences
- An integer Softmax/RMSNorm/SiLU block that removes the remaining floating-point units from a TeLLMe-style design is a plausible contribution. A bit-accurate software reference would be directly reusable as its test bench.
- This suits a collaboration better than a solo start.

### Gaps
- Area or energy saved by replacing floating-point non-linear units in such designs was not quantified in the sources read.
- Current KV260 price was not checked.

## What sub-2B on-device models are good at

### Takeaway
Evidence is good for narrow, fine-tuned, constrained-output tasks, above all function calling. It is weak for open conversation, zero-shot extraction and healthcare text. No source shows that integer-only execution improves task quality.

### Cited Findings
**Function calling**
- FunctionGemma 270M: 58% before and 85% after fine-tuning on Mobile Actions [P, vendor] — [Google](https://blog.google/innovation-and-ai/technology/developers-tools/functiongemma/)
- EMNLP 2026 study: on a broader 15-category set, accuracy went from 29.3% (base) and 17.2% (Google's specialist) to 76.5% after fine-tuning. The combined model fell from 90.3% to 82.3% on Google's set. Fine-tuned skills do not transfer to new action catalogues [P, abstract] — [arXiv 2609.25373](https://arxiv.org/abs/2609.25373)
- Google's specialist is reported at 85% by Google and 90.3% in this study; the evaluations are not the same.
- A 0.5B Qwen-based model beats FunctionGemma on Mobile Actions in accuracy and latency consistency, per its authors [P, abstract] — [arXiv 2603.00030](https://arxiv.org/abs/2603.00030)

**Extraction and classification**
- IoT entity-to-data-model matching (21 models, 0.5B–4B): best model 0.875 vs 0.479 for TF-IDF. Accuracy is not monotonic in size; output-format failures depend on model and prompt; the authors call results an upper bound for real vendor data [P] — [arXiv 2612.07299](https://arxiv.org/abs/2612.07299)
- Clinical entity recognition (Japanese, 113 categories): best *zero-shot* relaxed F1 was 0.337 vs 0.836–0.841 for fine-tuned BERT. Fine-tuned LLMs beat BERT only at 13B or more [P, abstract]. One 1.8B model reached 0.833, below BERT [S] — [arXiv 2611.22219](https://arxiv.org/abs/2611.22219)

**Speed and voice on Raspberry Pi 5**
- 25 quantized models tested: up to 1.5B parameters run at 5–15 tok/s, 3B at 2–5 tok/s, sub-360M above 20 tok/s [P] — [arXiv 2511.07425](https://arxiv.org/abs/2511.07425)
- LUMO, a fully offline voice assistant on Pi 5 8 GB (4-bit TinyLlama): 6.8% word error rate on *short English utterances in low noise*, 2–4 s response, about 9 W peak, 12.3 tok/s for the language model. The passages read evaluate latency, power and speech recognition, not answer quality [P, partial read] — [arXiv 2609.30692](https://arxiv.org/abs/2609.30692)
- Among tested small models on edge boards, TinyLlama suits low-power settings "at the cost of reduced accuracy" [P, abstract] — [arXiv 2511.11624](https://arxiv.org/abs/2511.11624)

### Inferences
- The best demonstration task is an offline function-calling or command model of 270M–0.6B: fine-tuning is cheap, scoring is exact, and "same input gives the same action on every device" is a visible benefit.
- For plain classification or entity extraction, a fine-tuned BERT-class encoder must be the baseline.
- Healthcare should be a later, partnered direction, not a first application.

### Gaps
- No independent evidence was found on industrial maintenance text with sub-2B models.
- No task-level comparison of integer-only vs float for function calling was found: a clear opening.

## Safety and certification

### Takeaway
No guideline found favours integer arithmetic explicitly. Some favour deterministic output, documented quantization impact, and preserved model semantics, which integer-only inference helps to demonstrate but does not satisfy alone.

### Cited Findings
**Aviation**
- EASA's Level 1 concept paper (Issue 01) defines determinism as identical inputs producing identical outputs. Objective LM-06 requires documenting optimisations "e.g. pruning, quantisation" and assessing their impact. It notes GPUs can have "non-deterministic pipelining" not covered by existing guidance [P] — [EASA](https://www.easa.europa.eu/en/downloads/136368/en)
- ED-324 / ARP6983 was still unpublished at the September 2026 EASA AI Days: consensus reached 24 August 2026, publication listed for Q4 2026 [P] — [EUROCAE slides at EASA](https://www.easa.europa.eu/en/downloads/144162/en). Issue 1 is limited to non-adaptive supervised machine learning up to IDAL C / AL 3 / SWAL 2, so generative LLMs look out of place in it (inference) [P for the scope].
- An aerospace paper on "semantics preservation" treats number representation, operation order and rounding as separate specification levels, and compares FP64 to BF16 and INT16 to INT10 implementations. Error grows as precision falls, yet its models could still satisfy the same required properties at reduced precision or on an embedded platform [P] — [arXiv 2509.18681](https://arxiv.org/abs/2509.18681)
- A paper on certified neural-network inference argues that floating-point non-associativity is a certification problem and that fixed-point has advantages and hardware efficiencies. This is a research position, not a rule [P, abstract] — [arXiv 2401.08225](https://arxiv.org/abs/2401.08225)

**Pharmaceutical manufacturing (the most explicit text found)**
- The 2025 consultation draft of EU GMP Annex 22 covers only static models "with a deterministic output which, when given identical inputs, provide identical outputs". It then says it does not apply to generative AI and LLMs, which "should not be used in critical GMP applications" [P] — [PIC/S draft](https://picscheme.org/docview/9715)
- Final status is unconfirmed: revision was under way in 2026 with a risk-based approach to generative AI under discussion and a Q4 2026 target [S] — [EMA workshop page](https://www.ema.europa.eu/fi/events/good-manufacturing-practice-multistakeholder-workshop-expert-contributions-artificial-intelligence-guidance-development-annex-22)

**Medical devices**
- According to a 2026 preprint's review, regulations do not require byte-level reproducibility [S], while FDA and PMDA 2026 papers on generative-AI devices list reproducibility across repeated runs among properties to evaluate [P for the preprint, FDA text not read] — [arXiv 2610.21300](https://arxiv.org/abs/2610.21300)

### Inferences
- Do not claim "integer-only makes an LLM certifiable" or "Annex 22 compliant": the draft excludes LLMs by name even when deterministic.
- Defensible wording: integer-only inference removes one source of variability, makes the deployed function exactly specifiable, and makes target-vs-reference verification a byte comparison.
- The integer model must still be validated against the trained float model; bit-exactness between devices does not cover that error.

### Gaps
- ISO/PAS 8800 (automotive) content was not accessible; no claim is made about it.
- ED-324/ARP6983 text is not public in the sources read, and publication by 23 December 2026 was not confirmed.
- EASA's Issue 02 concept paper was not read; quotations are from Issue 01.
