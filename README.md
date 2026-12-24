# Efficient On-Device AI

Inferenza LLM **a soli interi**, dal token ai logit, per hardware economico. Il motore è in [`engine/`](engine/README.md); il resto del repo è il percorso di ricerca che ci ha portato lì.

**Tesi:** quanto si può abbassare la precisione mantenendo il modello utile, e quanto costa in latenza/energia. La risposta, in breve: i matmul (calcolo dominante) possono stare in INT8; la precisione più alta serve solo sulle RMSNorm e su pochi canali outlier delle attivazioni.

## Il motore (dicembre 2026)

Un decoder in C senza virgola mobile a runtime, che dà **gli stessi logit bit per bit** su x86, ARM e Windows, con qualunque numero di thread.

Rapporto di perplexity rispetto al modello FP32 (1 = identico; tra parentesi l'intervallo al 95%). Pesi a 8 bit, 8192 token di WikiText-2 test, generazione su 4 core ARM Neoverse-N2.

| Modello | Tutto a 8 bit | **Misto, scelto in automatico** | Ingressi a 15 bit | Tutto a 15 bit | Token/s (misto) |
|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | 1,024 [1,018; 1,030] | **1,009 [1,005; 1,013]** | 39, +46% calcolo | 1,005 [1,003; 1,007] | 70 |
| Qwen2.5-1.5B-Instruct | 1,039 [1,032; 1,047] | **1,006 [1,003; 1,009]** | 113, +100% calcolo | 1,003 [1,001; 1,005] | 32 |
| Qwen3-0.6B | 1,017 [1,013; 1,021] | **1,010 [1,007; 1,014]** | 35, +20% calcolo | 1,004 [1,002; 1,006] | 66 |
| Qwen3-1.7B | 1,032 [1,026; 1,039] | **1,009 [1,004; 1,013]** | 83, +73% calcolo | 1,003 [1,000; 1,006] | 30 |
| SmolLM2-1.7B-Instruct | 1,132 [1,111; 1,151] | **1,011 [1,007; 1,014]** | 50, +56% calcolo | 1,005 [1,003; 1,008] | 36 |
| LFM2.5-350M-Base | 1,017 [1,012; 1,022] | **1,011 [1,006; 1,016]** | 3, +3% calcolo | 1,004 [1,002; 1,006] | 118 |
| LFM2.5-1.2B-Base | 1,012 [1,009; 1,016] | **1,009 [1,005; 1,013]** | 8, +6% calcolo | 1,000 [0,999; 1,002] | 51 |

L'obiettivo del progetto era ≤ 1,02. Vale anche per SmolLM2-1.7B, che a giugno era rimasto a 1,1–1,4. Dettagli in `docs/findings_validazione.md` §12.

**Limiti:** nessuna misura su Raspberry Pi né di energia. L'ARM provato è un server (Neoverse-N2, 4 core), più veloce di un Pi. La qualità è misurata solo su WikiText-2, 8192 token per modello.

## Il percorso: diagnosi e ricetta di giugno 2026

*Questa parte descrive la versione PyTorch in `validation/`. Il motore ne eredita la diagnosi, ma non ha bisogno di canali tenuti in FP.*


- **INT16 è lossless** (perplexity ratio ~1.0038 su Qwen2.5-0.5B) ed è la **rete sicura** del progetto.
- **L'INT8 naive collassa** perché la quantizzazione **per-tensor INT8 delle RMSNorm** non regge i **canali outlier** delle attivazioni (massive activations) — *non* per il cambio di base di un singolo blocco, come ipotizzato inizialmente. La severità del collasso scala con quanto l'outlier è concentrato.
- **La ricetta:** RMSNorm in alta precisione (**INT16**) + isolamento di **pochi canali outlier per Linear** (indici congelati in calibrazione, statici). I matmul restano INT8 per ≥99% del calcolo.
- **Generalizzazione (in corso):**
  - **lossless pulito** su Qwen2.5-0.5B (K≈4 canali) e Qwen2.5-1.5B (K≈8) — il numero di canali scala col modello;
  - su un modello **cross-famiglia a coda di outlier più grassa** (SmolLM2-1.7B) la ricetta recupera dal collasso ma **resta un gap residuo** (~1.1–1.4), tuttora in fase di diagnosi;
  - una regola automatica semplice per scegliere il numero di canali (`mag > T·mediana`) **non trasferisce bene** tra modelli.

> Stato: generalizzazione multi-modello **in corso**. L'INT16-lossless è acquisito; la ricetta INT8 è solida su Qwen e in caratterizzazione cross-famiglia.

## Riprodurre i numeri chiave

```bash
# INT16 lossless (rete del progetto)
python -m validation.error_vs_depth --model qwen2.5-0.5b --nbits 16

# Collasso INT8 naive
python -m validation.error_vs_depth --model qwen2.5-0.5b --nbits 8

# Ricetta deployable + sweep (norme INT16 + isolamento canali, statico vs dinamico)
# il driver `validation/static_recipe_calib.py` non è mai stato caricato nel repo: i suoi numeri non sono riproducibili da qui
```

## Struttura del repo

```
engine/                       # motore C a soli interi, convertitore, misure, applicazioni
tests/                        # conformità, invarianza, modelli di riferimento
validation/
  integer_torch.py            # operatori interi Torch (QuantLinear, QuantRMSNorm, ...)
  integer_patch.py            # patcher HF: parametri skip_modules, outlier_k, outlier_idx_map
  load_model.py               # caricamento modelli + fallback cross-famiglia
  error_vs_depth.py           # driver base: errore per strato + perplexity
  ...                         # altri driver di sweep e diagnosi
results/raw/                  # JSON dei risultati (evidenza numerica)
docs/                         # documenti di progetto, handoff, findings
```

## Documentazione

Per il percorso completo, la diagnosi dettagliata e il piano, vedi `docs/` — in particolare il file di handoff più recente.

## Caveat

In `validation/` la softmax dell'attention resta in FP; nel motore è intera. In `validation/` i matmul interi sono valutati via float64 degli operandi interi (esatti per le magnitudini in gioco).
