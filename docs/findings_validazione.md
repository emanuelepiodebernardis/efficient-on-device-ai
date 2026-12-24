# Findings — validazione sperimentale della premessa

Nota di accompagnamento al posizionamento del paper. Consolida i risultati degli esperimenti eseguiti finora: spike degli operatori, accumulo end-to-end, stress test realistici. Tutti gli esperimenti usano un riferimento FP in float64 e operatori interamente interi (al runtime solo add/mul/shift/divisione/radice intere) su uno stack LLaMA-style (RMSNorm pre-norm + attention con Softmax + FFN SwiGLU con SiLU).

> **Come leggere questo documento.** Le sezioni 1-11 sono i risultati sintetici originali. Tre conclusioni sono smentite dai modelli veri: "rischio ritirato" (§1), "il per-token quasi non aiuta" (§4) e lo smoothing come rimedio principale (§11). Il collasso viene dal primo token, che i dati sintetici non contenevano. Vale il §12.

---

## 1. Sintesi in una riga

Su tutta la batteria di test, **l'errore di quantizzazione intera non esplode con la profondità**: cresce sub-linearmente (~radice della profondità) o va in plateau, perché la struttura residuo + RMSNorm fa da stabilizzatore. **INT16 è lossless end-to-end; INT8 naïve resta limitato e direzionalmente fedele.** La premessa del progetto è confermata; il rischio di accumulo end-to-end è sostanzialmente ritirato.

---

## 2. Spike — operatori in isolamento

Implementazioni interamente intere di Softmax e RMSNorm, parità misurata vs FP, inclusi input con outlier (regime difficile per gli LLM).

**Softmax intera** (input tipo punteggi di attention):

| dist | bit | argmax-match | cosine | KL |
|---|---|---|---|---|
| gaussiano | INT8 | 97.4% | 0.99994 | 1.0e-3 |
| gaussiano | INT16 | 99.99% | 0.999998 | 9.8e-4 |
| heavy-tail | INT8 | 89.6% | 0.996 | 7.3e-3 |
| heavy-tail | INT16 | 99.98% | 0.999999 | 2.2e-3 |

**RMSNorm intera** (hidden states):

| dist | bit | relL2 | cosine |
|---|---|---|---|
| gaussiano | INT8 | 1.1e-2 | 0.99994 |
| gaussiano | INT16 | 4.4e-5 | 1.0 |
| heavy-tail | INT8 | 7.5e-2 | 0.997 |
| heavy-tail | INT16 | 2.9e-4 | 1.0 |

Esito: a INT16 parità praticamente perfetta anche sotto outlier; a INT8 buona su gaussiano, degrada sotto outlier (il bersaglio del rimedio).

---

## 3. Accumulo end-to-end (depth 1 → 32)

Errore del residual stream vs FP, stack di profondità crescente:

| Config | d1 | d8 | d16 | d32 | cosine @32 |
|---|---|---|---|---|---|
| INT16 gaussiano | 0.0006 | 0.0016 | 0.0021 | 0.0029 | 1.0000 |
| INT16 heavy-tail | 0.0003 | 0.0009 | 0.0013 | 0.0018 | 1.0000 |
| INT8 gaussiano | 0.029 | 0.074 | 0.098 | 0.128 | 0.9919 |
| INT8 heavy-tail | 0.032 | 0.088 | 0.120 | 0.155 | 0.9880 |

Crescita ~depth^0.45 (sub-lineare, tipo radice): firma di accumulo in quadratura con ri-normalizzazione che impedisce l'amplificazione. 32 layer coprono la profondità dei modelli sub-2B reali (Llama 3.2 1B ~16, Qwen2.5 1.5B ~28).

---

## 4. Stress test realistici — massive activations

Pochi canali fissi con valori enormi e persistenti su tutti i token (struttura documentata da Sun et al. e dalla letteratura outlier-feature). Depth 32:

| Config | relL2 @32 | cosine @32 |
|---|---|---|
| INT16 per-tensor | 0.0004 | 1.0000 |
| INT8 per-tensor (naïve) | 0.064 | 0.998 |
| INT8 per-token (anteprima rimedio) | 0.060 | 0.998 |

Multi-seed (3 semi), endpoint depth-32: INT16 0.0004 ± 0.0000; INT8 per-tensor 0.0583 ± 0.0059; INT8 per-token 0.0558 ± 0.0047.

Due risultati chiave:
- La **pre-norm neutralizza** gli outlier del residual stream prima di ogni quantizzazione → l'INT8 sotto massive activations va perfino *meglio* del rumore sparso.
- Il **per-token quasi non aiuta** (0.060 vs 0.064): gli outlier sono per-canale, non per-token → il rimedio corretto è per-canale/smoothing, non per-token.

---

## 5. Caso peggiore — outlier post-normalizzazione nella FFN

Outlier iniettati (identici in entrambi i percorsi) nell'intermedio della FFN, la dimensione *non* ri-normalizzata prima della down-projection: il punto in cui gli outlier reali mordono di più. Depth 32:

| Config | relL2 @32 | cosine @32 |
|---|---|---|
| INT16 (post-norm outliers) | 0.0002 | 1.0000 |
| INT8 per-tensor (post-norm outliers) | 0.033 | 0.9995 |

L'INT8 va in **plateau** (0.033 già a depth 8, stabile a depth 32): i canali outlier, essendo grandi, dominano l'output del matmul e sono ben rappresentati vicino a qmax, mentre i canali piccoli contribuiscono poco. Errore limitato e non crescente.

---

## 6. Risultato controintuitivo da evidenziare

Il caso più duro per l'INT8 **non** sono gli outlier strutturati "realistici" (0.064 / 0.033), ma il **rumore sparso** (0.155) — perché gli outlier strutturati e persistenti vengono normalizzati o dominano in modo *prevedibile*, mentre il rumore sparso inietta errore fresco e non strutturato ovunque a ogni strato. Implicazione: la robustezza dipende dalla *struttura* degli outlier, non solo dalla loro magnitudine.

---

## 7. Due lezioni metodologiche (per evitare artefatti)

1. **Underflow della scala in virgola fissa ai bit alti.** Rappresentare una scala `s` piccola come `round(s·2^B)` perde bit a INT16. Soluzioni adottate: per la RMSNorm la forma "dividi grande per grande" (divisione per `sqrt(denom)` invece di rappresentare il rsqrt minuscolo); per gli operatori basati su exp (Softmax, SiLU) il trasporto della scala a precisione più alta (2^30) prima di ridurla a 2^B. Senza questi accorgimenti, l'errore a INT16 risultava *peggiore* che a INT8 — un artefatto, non un limite dell'operatore.
2. **Il mascheramento causale va applicato dopo l'exp.** Aggiungere `-1e9` ai punteggi *prima* della quantizzazione per-tensore fissa la scala su quel valore e azzera tutti i punteggi reali. Corretto: mascherare moltiplicando per 0 *dopo* l'exp. Questo da solo spiegava un errore spurio del 30%+ per blocco.

Entrambe vanno documentate nel paper come scelte di design.

---

## 8. Caveat residui (da dichiarare, non chiusi)

1. **Pattern di attivazione sintetici.** I test riproducono fedelmente i *meccanismi* documentati (massive activations, outlier-feature, rumore heavy-tail), ma non i pattern *emergenti* di uno specifico modello addestrato. La verifica definitiva richiede pesi reali.
2. **Matmul dei punteggi di attention in FP.** Nei test, q·k e a·v sono in FP in entrambi i percorsi; una attention interamente intera aggiungerebbe errore lì. Va incluso quando la pipeline è completa.

---

## 9. Protocollo di validazione su modello reale (Fase 0)

Da eseguire nell'ambiente di build (dove Hugging Face è raggiungibile), per chiudere il caveat #1.

1. Scaricare un piccolo LLM addestrato (Llama 3.2 1B e/o Qwen2.5 1.5B).
2. Eseguire un forward FP (riferimento) e un forward con gli operatori interi, su prompt di calibrazione reali (per attivazioni realistiche, non sintetiche).
3. Catturare l'errore del residual stream vs FP **a ogni layer**: relL2 e cosine, esattamente come qui.
4. Misurare le statistiche reali di outlier (rapporto max/mediana per canale, per layer) e confrontarle con le assunzioni sintetiche — verifica se il regime testato copre quello reale.
5. Confermare che INT16 resti lossless end-to-end; caratterizzare l'INT8 sotto outlier reali.
6. Solo se l'INT8 conferma la deriva: progettare il rimedio di smoothing/per-canale e rimisurare.

Criterio di successo: INT16 cosine ≥ 0.9999 a fine modello; INT8 cosine ≥ 0.98 con deriva caratterizzata.

---

## 10. Implicazioni per il progetto

- **Via sicura (paper minimo):** la pipeline INT16 fully-integer non ha rischi residui di accumulo. Procedere al deployment e alla misura su edge.
- **Via forte (paper ambizioso):** il problema INT8 è circoscritto e diagnosticato (outlier per-canale → smoothing). Il per-token è già escluso come rimedio sufficiente.
- **Prossimo controllo prima dell'hardware:** il protocollo di §9 su un modello reale. È l'unico passo che resta tra "validato in sintetico" e "validato".

---

## 11. Il rimedio INT8 — smoothing per-canale (prototipo)

Prototipo di smoothing stile SmoothQuant nei layer lineari: si migra la scala per-canale dalle attivazioni ai pesi (`x' = x/s`, `W' = W·s`, prodotto invariato), con `s_j = max|x_j|^α / max|W_j|^(1-α)`, α=0.5. Confronto a profondità 32, relL2 (cosine):

| Regime | INT16 | INT8 naïve | INT8 per-token | INT8 smoothing | INT8 smooth+token |
|---|---|---|---|---|---|
| gaussiano | 0.0027 (1.0000) | 0.143 (0.9899) | 0.110 (0.9940) | 0.107 (0.9943) | 0.096 (0.9954) |
| heavy-tail sparso | 0.0016 (1.0000) | 0.158 (0.9875) | 0.133 (0.9912) | 0.128 (0.9919) | 0.122 (0.9926) |
| massive activations | 0.0004 (1.0000) | 0.065 (0.9979) | 0.061 (0.9982) | 0.060 (0.9982) | 0.060 (0.9982) |
| outlier FFN post-norm | 0.0002 (1.0000) | 0.033 (0.9995) | 0.032 (0.9995) | **0.0098 (1.0000)** | **0.0093 (1.0000)** |

Esiti:
- **Lo smoothing recupera la parità dove deve.** Sul caso outlier post-normalizzazione (bersaglio genuino: feature strutturate per-canale nell'intermedio non normalizzato) l'errore cala di 3.3× e il cosine torna a 1.0000 — qualità INT16. Meccanismo validato.
- **Aiuta poco altrove, per ragioni comprese.** Sul rumore sparso non c'è struttura per-canale da lisciare (regime sintetico poco realistico). Sul gaussiano l'errore residuo (~0.10) è il pavimento irriducibile di arrotondamento INT8 su ~200 matmul, non un problema di outlier.
- **Ricetta INT8 consigliata:** smoothing + per-token (sistematicamente la migliore).

**Caveat metodologico:** la relL2 non è confrontabile *tra* regimi diversi (i casi con outlier hanno residual stream di norma maggiore che deflaziona l'errore relativo). Il confronto valido è *dentro* lo stesso regime.

**Prossimo passo per il rimedio:** la calibrazione di `s` qui usa le statistiche del batch corrente (oracolo). In Fase 0/1 va sostituita con una calibrazione su prompt reali, e va misurato il costo su edge del rimedio (RQ4 del posizionamento). Su modello reale, verificare se la deriva gaussiana ~0.10 a INT8 si traduce o no in perdita di perplexity/accuratezza sul task — è ciò che conta davvero, non la relL2 del residual stream.

---

## 12. Modelli veri, motore interamente intero (24 dicembre 2026)

Motore C in `engine/`, nessuna virgola mobile a runtime. Qualità su WikiText-2 test, 16 finestre da 512 token (8192 in tutto), contro PyTorch FP32; intervallo al 95% da bootstrap sulle finestre. Calibrazione e scelta dei bit usano solo testo di training. Dati grezzi, con KL e accordo top-1: `results/raw/engine/`.

| Modello | Tutto a 8 bit | **Misto, scelto in automatico** | Ingressi a 15 bit | Tutto a 15 bit | Token/s (misto) |
|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | 1,024 [1,018; 1,030] | **1,009 [1,005; 1,013]** | 39, +46% calcolo | 1,005 [1,003; 1,007] | 70 |
| Qwen2.5-1.5B-Instruct | 1,039 [1,032; 1,047] | **1,006 [1,003; 1,009]** | 113, +100% calcolo | 1,003 [1,001; 1,005] | 32 |
| Qwen3-0.6B | 1,017 [1,013; 1,021] | **1,010 [1,007; 1,014]** | 35, +20% calcolo | 1,004 [1,002; 1,006] | 66 |
| Qwen3-1.7B | 1,032 [1,026; 1,039] | **1,009 [1,004; 1,013]** | 83, +73% calcolo | 1,003 [1,000; 1,006] | 30 |
| SmolLM2-1.7B-Instruct | 1,132 [1,111; 1,151] | **1,011 [1,007; 1,014]** | 50, +56% calcolo | 1,005 [1,003; 1,008] | 36 |
| LFM2.5-350M-Base | 1,017 [1,012; 1,022] | **1,011 [1,006; 1,016]** | 3, +3% calcolo | 1,004 [1,002; 1,006] | 118 |
| LFM2.5-1.2B-Base | 1,012 [1,009; 1,016] | **1,009 [1,005; 1,013]** | 8, +6% calcolo | 1,000 [0,999; 1,002] | 51 |

**Che cosa si vede**

- Con la precisione mista tutti e sette i modelli restano entro l'1,1% dal modello FP, e ogni intervallo sta sotto 1,02.
- **SmolLM2-1.7B**, il gap aperto da giugno: 1,132 tutto a 8 bit, 1,011 misto. L'errore stava nella risoluzione delle attivazioni nei primi strati, non nei pesi.
- La maschera automatica non è sempre parsimoniosa. LFM2.5 si accontenta di 3-8 ingressi (+3-6% di calcolo). Su Qwen2.5-1.5B la soglia (KL 0,01 su testo di training) non è raggiungibile nemmeno con tutto a 15 bit, quindi lo strumento li accende tutti.

**Calibrazione e pesi a 4 bit** (rapporto di perplexity)

| Modello | 8 bit, senza calibrazione | 8 bit, calibrato | 4 bit GPTQ, attivazioni a 8 | 4 bit GPTQ, attivazioni a 15 |
|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | 1,026 [1,019; 1,034] | 1,022 [1,016; 1,029] | 1,114 [1,095; 1,135] | 1,089 [1,074; 1,107] |
| Qwen2.5-1.5B-Instruct | 1,045 [1,039; 1,052] | 1,035 [1,027; 1,042] | 1,098 [1,082; 1,116] | 1,062 [1,047; 1,077] |
| Qwen3-0.6B | 1,025 [1,015; 1,035] | 1,014 [1,009; 1,019] | 1,062 [1,044; 1,081] | 1,054 [1,036; 1,072] |
| Qwen3-1.7B | 1,010 [0,997; 1,027] | 1,029 [1,016; 1,043] | 1,072 [1,049; 1,096] | 1,047 [1,028; 1,067] |
| SmolLM2-1.7B-Instruct | 5,467 [1,343; 82,624] | 1,145 [1,123; 1,163] | 1,305 [1,264; 1,342] | 1,095 [1,079; 1,113] |
| LFM2.5-350M-Base | 1,021 [1,015; 1,027] | 1,018 [1,012; 1,023] | 1,141 [1,117; 1,164] | 1,129 [1,109; 1,149] |
| LFM2.5-1.2B-Base | 1,011 [1,007; 1,014] | 1,011 [1,007; 1,016] | 1,062 [1,051; 1,073] | 1,052 [1,044; 1,061] |

- L'equalizzazione dei canali non costa nulla a runtime. È decisiva su SmolLM2 e aiuta su altri, ma non sempre: su Qwen3-1.7B e LFM2.5-1.2B il rapporto non migliora, mentre la KL sì.
- I 4 bit perdono dal 5 al 14%, e il 30% su SmolLM2 con attivazioni a 8. **Su ARM in pratica non sono più veloci** degli 8 bit: servono solo a risparmiare memoria.

**Esattezza.** I modelli di riferimento in `tests/golden/` danno gli stessi logit su x86 Linux, ARM Linux (Neoverse-N2) e Windows, con kernel SIMD e scalare. Per Qwen2.5-0.5B intero, l'impronta ottenuta su un portatile Windows coincide con quella su ARM. Nessun undefined behaviour rilevato da UBSan sui modelli di riferimento.

**Che cosa abbiamo imparato**

- Le chiavi di Qwen2.5 hanno un bias costante fino a 214: a 8 bit costavano da sole circa il 4%. A 12 bit il costo sparisce.
- Un modello molto rifinito per la chat può avere una perplexity assurda su testo grezzo: LFM2.5-350M arriva a 1470 su WikiText, contro 6 su prosa normale. Qualunque rapporto su quel numero è privo di senso, perciò per LFM2.5 si usano le versioni *Base*.

**Limiti**

- Nessuna misura su Raspberry Pi e nessuna di energia. Neoverse-N2 è un core da server.
- Nessun confronto di velocità con llama.cpp.
- Solo perplexity, KL e top-1 su un corpus. Nessun compito, nessun contesto oltre 512 token.
- La perplexity di modelli con tokenizer diversi non è confrontabile: la tabella dice quanto si perde rispetto all'originale, non quale modello sia migliore.
- `validation/static_recipe_calib.py`, da cui vengono i numeri di giugno citati nel README, non è nel repository.

## 13. Modelli più recenti

| Modello | Stato | Giudizio |
|---|---|---|
| Qwen3 0.6B e 1.7B | Funziona | Il passaggio più naturale da Qwen2.5 |
| **LFM2.5 350M e 1.2B** | Funziona (convoluzioni causali, tutte intere) | **Il più adatto a questo motore**: perde pochissimo già a 8 bit e il 350M genera a 118 token/s su 4 core |
| SmolLM3, OLMo | Non provati | Fattibili: cambiano RoPE per strato, o la posizione delle norme |
| Gemma 3 e 4 | Non provati | Servono GELU, norme aggiuntive e attention a finestra |
| Qwen3.5 | Non provato | Attention lineare ricorrente: lo stato accumula gli errori di arrotondamento. È la domanda di ricerca più interessante, e la più rischiosa |
