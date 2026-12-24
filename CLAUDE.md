# CLAUDE.md — contesto per Claude Code

## Cos'è questo progetto
Programma di ricerca **Efficient On-Device AI**: inferenza LLM *interamente intera* (operatori non-lineari inclusi) su hardware edge economico, con validazione rigorosa e misure reali, finalizzato a un paper systems/measurement. Tesi: *quanto si può abbassare la precisione mantenendo il modello utile, e quanto costa davvero in latenza/energia su un dispositivo da pochi euro?*

## Struttura
- `engine/` — **motore C a soli interi** (LLaMA, Qwen2/3, LFM2), convertitore, misure di qualità, applicazioni. Leggere `engine/README.md`. Qualunque modifica all'aritmetica cambia le impronte in `tests/golden/`: si rigenerano solo se il cambiamento è voluto.
- `tests/` — `test_golden.py` e `test_ops.py` (solo NumPy + gcc), `test_engine.py` (serve torch).
- `intops/` — operatori interi validati (NumPy): `quantize`, `int_softmax`, `int_rmsnorm`, `int_silu`, `int_linear`, più lo stack LLaMA-style sintetico. **Codice di riferimento, non modificare la logica senza rieseguire gli esperimenti.**
- `experiments/` — i quattro esperimenti sintetici già validati (spike, accumulation, realistic_stress, smoothing).
- `validation/` — harness PyTorch per modelli reali (HF). Eseguito a giugno 2026; superato dal motore per i risultati finali.
- `bench/` — scheletro per le misure su edge (Pi). Si completa sul dispositivo.
- `docs/` — roadmap, piano operativo Fase 0-1, posizionamento del paper, nota dei findings.
- `prompts/` — prompt numerati per eseguire le fasi di test.
- `results/raw/` — output JSON degli esperimenti.

## Cosa è GIÀ validato (sintetico, NumPy)
- Operatori interi: parità vs FP a INT16 anche sotto outlier; degradazione INT8 sotto outlier diagnosticata e quantificata.
- Accumulo end-to-end: **sub-lineare (~radice della profondità), non esplode**. INT16 lossless a 32 layer (cosine 1.0).
- Rimedio INT8: **smoothing per-canale** (SmoothQuant-style) recupera la parità sul regime outlier realistico (post-norm FFN); il per-token da solo non basta.
- Numeri precisi in `docs/findings_validazione.md`.

## Cosa è APERTO (richiede modelli reali / hardware)
1. ~~Validazione su modello reale~~: fatta, vedi `docs/findings_validazione.md` §12.
2. **Misure su Raspberry Pi** (latenza ed energia, contro llama.cpp): nessuna finora.
3. Valutazione su compiti, oltre alla perplexity.

## Caveat noti (da rispettare e dichiarare)
- In `validation/` softmax, SiLU e attention sono in FP; nel motore sono intere.
- **Mai un cosine calcolato sull'intero tensore**: il primo token può contenere oltre il 99% dell'energia e nascondere la distruzione degli altri. Usare il cosine per token, posizione 0 a parte.
- Ogni finestra di valutazione deve iniziare con BOS se il tokenizer lo aggiunge; controllare sempre che la perplexity FP sia sensata prima di leggere un rapporto.
- I pattern sintetici non sostituiscono le attivazioni emergenti reali: per questo serve il prompt 02.
- `relL2` non è confrontabile *tra* regimi con norme diverse del residual stream; confrontare *dentro* lo stesso regime.

## Convenzioni
- Esperimenti sintetici: zero dipendenze oltre NumPy; eseguibili con `python experiments/<nome>.py`.
- Validazione reale: `python -m validation.<modulo> --args` dalla root.
- Lezioni metodologiche già incorporate (NON reintrodurre i bug): RMSNorm in forma "dividi grande per grande"; scala ad alta precisione (2^30) per gli operatori basati su exp; mascheramento causale applicato DOPO l'exp.
- Ogni nuovo risultato va salvato in `results/raw/` e riassunto in `docs/findings_validazione.md`.

## Criteri di successo (validazione reale)
INT16: cosine finale ≥ 0.9999 e perplexity_ratio ≈ 1.00. INT8: cosine ≥ 0.98 con deriva caratterizzata; obiettivo del rimedio: perplexity_ratio ≤ ~1.02.

## Come iniziare
Leggi `prompts/00_master.md`, poi esegui in ordine `prompts/01` (sanity), `prompts/02` (l'esperimento chiave). Prima di scrivere codice nuovo, leggi `docs/paper_positioning.md`.
