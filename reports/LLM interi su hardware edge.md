# Il primato è preso, la misura manca

**Verdetto.** Progetti simili esistono, e alcuni sono più avanti del nostro. "Prima pipeline LLM interamente intera su hardware edge economico" non è più sostenibile: un LLM da 1,1 miliardi di parametri gira già in C a soli interi su un Raspberry Pi 5 ([log int-llm](https://raw.githubusercontent.com/nmicic/int-llm/main/validation/cpu/PI_5_MODEL_B_16GB/results/2026-07-30-pi5-tinyllama.txt)). Gli altri hanno incontrato gli stessi nostri problemi e in buona parte li hanno risolti. Oggi il nostro approccio non risolve ancora un limite altrui: è una simulazione su PC, copre solo parte del modello e non ha alcuna misura su edge. Resta però uno spazio che non abbiamo trovato occupato: **misurare un modello intero a bassa precisione su un Pi 5, contro llama.cpp sullo stesso dispositivo**. Il vantaggio più credibile non è la velocità, ma ottenere gli stessi bit su macchine diverse. Il progetto può diventare una base scientifica solo dopo aver corretto metrica, documenti e perimetro.

*Come leggere le fonti: i numeri esterni sono dichiarati dagli autori e non li abbiamo riprodotti. "[solo abstract]" indica che è stato letto solo il riassunto. Numeri di setup diversi non vanno messi in classifica tra loro. "Non trovato" non significa "non esiste": la ricerca era mirata, non sistematica.*

> **Aggiornamento, 24 dicembre 2026.** Due cose in questo rapporto non valgono più.
> 1. *Errore nostro:* il rapporto fu scritto da una copia locale vecchia. Il repository conteneva già da giugno la diagnosi del collasso (RMSNorm a 8 bit con una scala per tensore) e una ricetta funzionante (norme INT16 più pochi canali isolati).
> 2. *Superato:* "simulazione parziale" descrive `validation/`. Ora esiste un motore C interamente intero (passi 2, 3, 4 e 6 del piano), vedi `engine/README.md` e `docs/findings_validazione.md` §12. Restano aperti i passi 1, 5 e 7: nessuna misura su Pi, né di energia.

## Il progetto oggi è una simulazione parziale

**Cosa è intero davvero.** Sul modello reale il codice sostituisce solo i prodotti di matrice dei layer lineari e la RMSNorm (la normalizzazione che precede ogni blocco). Restano in virgola mobile (FP):

- SiLU, softmax e i prodotti dell'attention;
- rotary embedding, somme residue, prodotto del gate e lm_head.

Inoltre ogni operatore riconverte l'uscita in float, e le scale (i fattori che mappano i reali sugli interi) sono calcolate in float. `int_silu_t` e `int_softmax_t` esistono ma non sono collegati.

**Nessuna misura su edge esiste.** `bench/` è uno scheletro: non abbiamo un solo numero di latenza o energia.

**Misure nostre su modello reale.** Qwen2.5-0.5B-Instruct, CPU x86, 23 dicembre 2026. Il valore è il rapporto di perplexity (quanto il modello è "sorpreso" dal testo) rispetto a FP; 1,00 è la parità.

| Configurazione | Brano breve (~100 token) | WikiText-2 (512 token) |
|---|---|---|
| INT8 come nel progetto (una scala per tensore) | 61.190 | 47.510 |
| INT8 con per-token nei lineari + smoothing, come nel progetto | 49.990 | 100.300 |
| INT8, solo RMSNorm per-token | 4,46 | 4,42 |
| Come sopra, `down_proj` 2, 3 e 21 a INT16 | 1,28 | 1,45 |
| **INT8 per-token ovunque** | **1,027** | **1,051** |
| INT8 per-token ovunque + smoothing | 1,062 | 1,070 |
| INT16 come nel progetto | 1,004 | 1,021 |

*Fonte: `research_notes/LLM interi su hardware edge/local_diagnostic.md`. Campione piccolo (2 finestre da 256 token), senza barre d'errore: differenze dell'1-3% non sono significative. "Ovunque" vale solo per lineari e RMSNorm, gli unici operatori sostituiti.*

Ne seguono quattro correzioni ai nostri documenti:

1. **L'INT8 come implementato non resta "limitato e fedele": collassa.** Il rischio end-to-end non è "ritirato".
2. **Il per-token non "aiuta quasi niente": è il rimedio decisivo**, soprattutto nella RMSNorm. Lo smoothing, una volta che tutto è per-token, non dà un beneficio misurabile.
3. **La nostra metrica ci ha ingannato.** Tra gli stati 3 e 21 il primo token contiene il 98,8-99,95% dell'energia del residual stream (il flusso che attraversa i layer). Allo stato 7 il cosine senza quel token è già 0,38, mentre quello globale segna 0,999. Il "crollo al layer 22" è solo il punto in cui il primo token smette di coprire il danno.
4. **L'INT16 non supera il nostro criterio.** Il cosine finale è 0,99964 contro la soglia di 0,9999. La perplexity è vicina alla parità, ma "lossless" è troppo.

I test sintetici non lo mostravano perché mettevano le attivazioni enormi in canali fissi su *tutti* i token. Nel modello reale stanno sul primo.

## I lavori più vicini coprono già ogni pezzo

| Lavoro | Cosa fa | Cosa ha misurato | Cosa prendere | Licenza |
|---|---|---|---|---|
| [int-llm](https://github.com/nmicic/int-llm) | TinyLlama-1.1B in C intero a 64 bit | [Pi 5](https://raw.githubusercontent.com/nmicic/int-llm/main/validation/cpu/PI_5_MODEL_B_16GB/results/2026-07-30-pi5-tinyllama.txt): 0,26-0,27 tok/s, 80/80 token uguali al float; nessuna energia nel log | Riferimento di correttezza, formato dei log | Apache-2.0 |
| [IntAttention](https://arxiv.org/pdf/2511.21513) (MLSys 2026) | Solo attention, softmax con tabella di 32 voci | Scheda RK3588S2: fino a 3,7x su FP16 e 2,0x su INT8 con softmax float; energia per iterazione di attention al 39% di FP16 | IndexSoftmax, la baseline più diretta | [Codice](https://github.com/WanliZhong/IntAttention) senza file LICENSE trovato: chiedere prima di riusarlo |
| [LLM Inference in a Flash!](https://arxiv.org/pdf/2609.16161) | Pipeline W8A8 (pesi e attivazioni a 8 bit) tutta intera, SiLU e RMSNorm incluse | Llama-3.1-8B: perplexity 7,5803 contro 7,5454 FP16; hardware solo *proiettato* | INT16 per-token in ingresso a softmax e RMSNorm | Codice non esaminato |
| [DetLLM](https://nathan.rs/posts/detllm/) | Qwen3-0.6B intero dagli id ai logit | Stessi bit su 2 GPU e 3 CPU; velocità solo su GPU | Probabilità di attention a 15 bit, riscalatura delle chiavi | [Codice](https://github.com/nathanrs/detllm), licenza da verificare |
| [tritify](https://arxiv.org/html/2611.13730v1) | Runtime intero, anche Qwen2.5-0.5B | Logit identici tra Apple M3 ed EPYC; nessun guadagno sul float | Test di identità tra architetture | Da verificare |
| [I-LLM](https://arxiv.org/pdf/2405.17849) | Operatori interi con scale diadiche (moltiplicatore + shift) | Solo accuratezza; nessuna latenza su dispositivo | Scale dinamiche calcolate in interi | Da verificare |
| [Quant.npu](https://arxiv.org/pdf/2605.20295) | LLM 1,7-3B interi su NPU Snapdragon | Fino al 15,1% più veloce di ExecuTorch W4A16; ha profilato energia e memoria | 16 bit solo dove servono | Nessun codice trovato |
| [Deeploy](https://arxiv.org/pdf/2408.04413) (2024) | Piccolo Llama TinyStories su chip di ricerca | 340 tok/s, 490 µJ/token | Precedente di energia per token su silicio edge | [MIT](https://github.com/pulp-platform/Deeploy) |

La frase "gli integer-only validano solo su GPU da datacenter" è quindi **falsa**. IntAttention ha misurato su una scheda Arm. I-BERT ha usato una T4, I-ViT una RTX 2080 Ti, e I-LLM non ha pubblicato alcuna latenza.

Cade anche la premessa sull'energia. Arm pubblica un [tutorial con i joule per token di Qwen2.5-0.5B su Pi 5](https://learn.arm.com/learning-paths/cross-platform/rpi5-energy-per-token/clock-and-threads/). Misurare J/token su un Pi 5, da solo, non è un contributo.

## Gli altri hanno incontrato i nostri stessi problemi

| Problema | Chi l'ha visto | Soluzione |
|---|---|---|
| Collasso INT8 per tensore | [CushionCache](https://arxiv.org/html/2406.12016): LLaMA2-7B da 5,47 a 9.250 | Scala per-token: 5,47, pari a FP |
| Picchi nei `down_proj` 2, 3 e 21 | [Un profilo indipendente](https://mlblueprints.substack.com/p/weight-space-programming-on-real) dello stesso modello (blog, non peer reviewed) | [Quant.npu](https://arxiv.org/html/2605.20295): 3 `down_proj` su 28 a 16 bit recuperano quasi tutta la perdita |
| Norma o residuo a 8 bit rompono tutto | [TWEO](https://arxiv.org/html/2511.23225): GPT-2 XL da 14,81 a 1.876,70 quantizzando anche il residuo | INT16 o per-token in ingresso alla norma |
| Lo smoothing non basta | [CushionCache](https://arxiv.org/html/2406.12016): per tensore statico peggiora | Agisce per canale; il picco sta su un token |
| Picco sul primo token | [PrefixQuant](https://arxiv.org/html/2410.05265), su Qwen-2-7B | Un token di prefisso fisso con KV precalcolata |
| Metriche globali fuorvianti | [Studio 2026](https://arxiv.org/html/2609.23125v2): somiglianza CKA 0,916 con modello distrutto | Escludere la posizione 0 dalle statistiche |
| Risultati diversi tra prefill e decode | [tritify](https://arxiv.org/html/2611.13730v1), per le scale dinamiche per tensore | Scale statiche o per-token |

La buona notizia: il collasso è una proprietà nota di questi modelli, non un bug solo nostro. La cattiva: "INT16 salva l'INT8" è già pratica industriale. La [ricetta Qualcomm in ExecuTorch](https://github.com/pytorch/executorch/blob/main/examples/qualcomm/oss_scripts/llama/static_llm_quant_recipe.py) per Qwen2.5-0.5B usa di default attivazioni a 16 bit.

**Ricetta da adottare come ipotesi di lavoro:**

- lineari INT8 con scala per-token;
- ingressi di RMSNorm e softmax a INT16 per-token;
- probabilità di attention a 15-16 bit;
- chiavi e valori scalati con cura.

La scala per-token nella RMSNorm costa poco, perché la normalizzazione la cancella (deduzione matematica, non misura). Lo smoothing passa da "rimedio" a semplice confronto.

## La velocità è il punto debole della tesi

Su schede RK3588, che hanno core grandi dello stesso tipo del Pi 5, **oltre il 97% del tempo di llama.cpp va nei prodotti di matrice** ([ProfInfer](https://arxiv.org/pdf/2601.20755)). Se softmax, RMSNorm e SiLU costassero zero, il guadagno massimo sarebbe circa 1,03x (calcolo nostro). La generazione sul Pi 5 è inoltre limitata dalla memoria: lavora all'84-86% della banda, e secondo [Arm](https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/diagnose/) una CPU più veloce non cambierebbe nulla.

IntAttention non contraddice questo dato. Il suo 57-65% di tempo speso attorno alla softmax riguarda il solo blocco di attention, con matmul già INT8 e sequenze da 2K in su ([paper](https://arxiv.org/pdf/2511.21513)). Il guadagno può quindi esistere in prefill (lettura del prompt) o con contesti lunghi. In decode è improbabile.

Due conseguenze pratiche:

- **L'INT16 può essere più lento dell'INT8.** Il Cortex-A76 ha istruzioni DotProd per gli 8 bit, non per INT16×INT8. Inoltre l'accumulatore a 32 bit può andare in overflow: 32767 × 127 × 4864 ≈ 2,0×10¹⁰.
- **llama.cpp non è "weight-only".** Sul backend CPU converte le attivazioni in blocchi INT8 a runtime e calcola prodotti interi ([codice](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/ggml-cpu.c)). In float restano softmax, norma, SiLU e residuo. È quindi una baseline più forte di quanto scriviamo.

## Cosa potremmo aggiungere che agli altri manca

Non abbiamo trovato nessuno dei punti seguenti. Vanno ricontrollati prima di inviare un paper, perché l'area si è mossa molto nella seconda metà del 2026.

| Limite altrui | Nostro possibile contributo | Stato |
|---|---|---|
| int-llm è a 64 bit e lento; IntAttention copre solo l'attention | Modello intero W8 ottimizzato NEON, con tok/s e J/token | Da costruire |
| Nessun confronto sullo stesso Pi tra tutto-intero, llama.cpp Q8/Q4 e FP16 | Il confronto, anche se l'esito è negativo | Da misurare |
| tritify dipende da come si divide prefill/decode | Scale per-token, causali per costruzione | Plausibile; provata solo la qualità, in simulazione |
| Mappe 8/16 bit sparse in più lavori | Budget minimo di INT16 per operatore, legato al costo reale | Primi dati nostri |
| Nessun lavoro trovato che dimostri il cosine gonfiato dal primo token | Piccolo studio metodologico | Primi dati nostri |
| I-BERT dà solo l'errore di approssimazione | Limiti certificati: test esaustivo su 2⁸ o 2¹⁶ ingressi per exp e SiLU, prova di assenza di overflow | Fattibile su PC |

**Claim rivisto, da usare solo quando le misure esisteranno:**

> A nostra conoscenza, la prima caratterizzazione di latenza, energia e qualità di un LLM sotto i 2 miliardi di parametri *interamente intero* (operatori non lineari inclusi), a bassa precisione e ottimizzato SIMD, su una CPU di classe Raspberry Pi 5, confrontato sullo stesso dispositivo con llama.cpp e FP16.

Se la velocità risulta neutra o negativa, il titolo si sposta su "quanto costa la riproducibilità bit per bit su hardware economico". È un risultato onesto e pubblicabile, non un ripiego da nascondere.

## Applicazioni: la riproducibilità regge, il resto meno

1. **Inferenza identica e verificabile su Pi, PC e microcontrollore.** È la direzione più solida. L'INT8 ordinario non basta: cambiando solo il kernel in vLLM, [nessuna sequenza coincideva](https://arxiv.org/abs/2608.13756). La proprietà in sé è già dimostrata da DetLLM e tritify. Lo spazio è l'hardware economico con energia misurata. Due cautele: esistono anche soluzioni in virgola mobile ([SamePath](https://arxiv.org/abs/2612.11575)), e non abbiamo trovato prove di domanda commerciale.
2. **Implementazione di riferimento con vettori di test**, per altri runtime o FPGA. Il bisogno è concreto: su [microcontrollori reali](https://arxiv.org/abs/2611.19931) le uscite INT8 non coincidevano con il riferimento [solo abstract; classificatore di immagini, non LLM].
3. **Precisione degli operatori per le prove a conoscenza zero** (dimostrare un calcolo senza rifarlo). Uno [studio su nove modelli](https://arxiv.org/abs/2609.36437) indica l'inverso della radice nella RMSNorm come collo di bottiglia ricorrente. Possiamo studiare gli operatori, non competere sui sistemi di prova.
4. **Comandi offline e function calling con modelli da 270M-0,6B.** È la demo migliore: FunctionGemma 270M passa dal 58% all'85% con il fine-tuning ([Google](https://blog.google/innovation-and-ai/technology/developers-tools/functiongemma/), dato del produttore). Però le abilità non si trasferiscono a cataloghi nuovi ([EMNLP 2026](https://arxiv.org/abs/2609.25373), solo abstract), e nessuna fonte mostra che gli interi migliorino il compito.
5. **NPU e microcontrollori senza float.** Qui l'intero è un *requisito*: Ethos-U85 [accetta solo tipi interi e booleani](https://gitlab.arm.com/artificial-intelligence/ethos-u/ethos-u-vela/-/blob/main/SUPPORTED_OPS.md). I modelli sono però minuscoli. L'autore di una demo su ESP32-S3 scrive che il suo [non risponde a domande e non segue istruzioni](https://github.com/slvDev/esp32-ai).

**Da non promettere:** certificabilità medica o avionica, sanità, crittografia omomorfica. La bozza 2025 dell'Annex 22 farmaceutico [esclude gli LLM dagli usi critici](https://picscheme.org/docview/9715), anche se deterministici.

## Piano: prima i controlli che possono smentirci

Le soglie sono proposte nostre, da fissare *prima* di guardare i risultati. I passi 1 e 2 sono indipendenti e possono procedere in parallelo.

| # | Passo | Passa se | Se fallisce |
|---|---|---|---|
| 0 | Correggere documenti e metrica: cosine per token (mediana e 5° percentile), posizione 0 a parte | La nuova metrica segnala il collasso INT8 già ai layer 3-7 | Non usare il cosine come criterio |
| 1 | **Profilare llama.cpp per operatore su Pi 5** (o RK3588), prefill e decode separati, contesto corto e lungo, 1/2/4 thread | Gli operatori non-matmul superano il 5% del tempo in almeno un regime utile | Abbandonare la tesi di velocità; puntare su riproducibilità e costo |
| 2 | Rifare la qualità su PC: WikiText-2 test con finestre da 2048 token (anche un sottoinsieme dichiarato), divergenza KL da FP, intervalli di confidenza, scale mai prese dal testo futuro | Rapporto di perplexity ≤ 1,02 con l'intervallo di confidenza sotto soglia | INT16 mirato o prefisso fisso; altrimenti dichiarare il costo |
| 3 | Completare la pipeline: softmax, SiLU, attention, RoPE, residui e riscalature intere; ablazione un operatore alla volta | Nessun float tra embedding e logit; ogni operatore ha il suo costo in KL | Restringere il claim agli operatori davvero interi |
| 4 | Test esaustivi di exp e SiLU, prova di assenza di overflow | Errore massimo documentato, zero overflow | Allargare gli accumulatori |
| 5 | Microbenchmark NEON: INT16×INT8 contro INT8 DotProd; IndexSoftmax e RMSNorm intera contro float *vettorizzato* | Il kernel intero pareggia o batte il float, oltre il rumore | Usare INT16 solo in norma e softmax; riportare il costo |
| 6 | Runtime C di un solo modello (Qwen2.5-0.5B), stesso hash dei logit su x86 e Pi | Hash identici, anche cambiando la divisione prefill/decode | Cercare float residui o arrotondamenti non definiti |
| 7 | Energia e latenza contro FP16, Q8_0 e Q4_0 | Differenze oltre la variabilità tra ripetizioni | Pubblicare l'esito neutro |
| 8 | Secondo e terzo modello, 5-6 task standard, poi demo di function calling | Le conclusioni reggono su più famiglie | Limitare il claim a Qwen |

**Protocollo energetico (passo 7).** Contatore esterno sull'ingresso a 5 V, per esempio un INA228 come in [questo studio](https://arxiv.org/pdf/2610.20136). Il sensore interno del Pi [non vede alimentatore, ventola e USB](https://learn.arm.com/learning-paths/cross-platform/rpi5-energy-per-token/read-the-pmic/). Servono almeno cinque ripetizioni alternate, e i thread vanno variati: a 2,4 GHz quattro thread costano il [61% di energia per token in più](https://learn.arm.com/learning-paths/cross-platform/rpi5-energy-per-token/clock-and-threads/) di uno solo. Una baseline solo a 4 thread gonfierebbe i nostri guadagni.

**Da rinviare o tagliare:**

- **KAN: fuori dal programma principale.** Il campo non è "quasi vergine", e uno [studio su RISC-V](https://arxiv.org/abs/2608.00737) le trova 8-13,5 volte più lente di MLP comparabili.
- **Kernel ternari ARM: tagliare.** [T-MAC](https://github.com/microsoft/T-MAC/blob/main/docs/profiling_data.md) ha già numeri su Pi 5 e [bitnet.cpp](https://github.com/microsoft/BitNet) ha già kernel ARM.
- **Rotazioni:** solo se si scende a 4 bit di attivazione.
- **Fine-tuning on-device, speculative decoding, NPU:** dopo il primo paper.

**Scadenza.** [EuroMLSys 2027](https://euromlsys.eu/) è la sede più adatta: invita esplicitamente studi di misura. Chiude il **10 febbraio 2027**, 48 giorni dopo la data di questo rapporto. Richiede la presenza a Rabat e la dichiarazione dell'uso di strumenti di IA nel manoscritto. Con zero misure su edge, la scadenza è a rischio. Regola proposta: si invia solo se i passi 1, 2 e 7 sono chiusi per almeno un modello; altrimenti si punta a una sede successiva. MLArchSys è un'opzione, ma non abbiamo trovato la data 2027.

## Sì, può essere una base scientifica, a tre condizioni

Le condizioni sono: operatori specificati al bit, artefatto riproducibile (versioni fissate, dati di calibrazione, JSON grezzi) e valutazione standard. Su quella base, in ordine di solidità:

1. **Limiti formali d'errore.** È l'estensione più aperta e coerente. Esistono limiti per i [transformer in virgola mobile](https://arxiv.org/abs/2503.10251); per softmax, RMSNorm e SiLU interi non ne abbiamo trovati.
2. **Sensibilità ai guasti.** [CoarseHammer](https://arxiv.org/pdf/2611.32128) mostra che i danni da bit-flip si concentrano nei pochi tensori ad alta precisione. In un LLM intero andrebbero studiati moltiplicatori, shift e tabelle. È un buon secondo paper.
3. **Operatori per prove crittografiche o FPGA**, meglio in collaborazione.

## Documenti da correggere

| Documento | Da correggere |
|---|---|
| `docs/paper_positioning.md` §1, §4, §10 | Togliere "solo su GPU da datacenter" e "prima pipeline"; aggiungere IntAttention, int-llm, DetLLM, tritify |
| Stesso, §2 e §3 | "Parità garantita" a INT16 non dimostrata; la RQ2 sulla softmax ha già una risposta parziale |
| Stesso, §5 | B1 e B2 non sono "weight-only"; aggiungere IndexSoftmax e il confronto per thread |
| `docs/findings_validazione.md` §1, §4, §10, §11 | Ritirare "rischio ritirato", "per-token quasi non aiuta" e la ricetta basata sullo smoothing; inserire i tre run reali del 29 giugno già in `results/raw/` |
| `CLAUDE.md` | La validazione reale non è più solo "aperta"; aggiornare i criteri sul cosine e la lista delle parti ancora in FP |
| `docs/roadmap.md` | Fase 1 ("nessuno ha mostrato"), Fase 0 (energia "quasi nessuno la riporta"), Fase 5 (kernel ternari) e Fase 6 (KAN) |
| `docs/piano_operativo_fase0_fase1.md` | "Nessuno ha mostrato" e la descrizione di llama.cpp |

## Incertezze ancora aperte

- **Generalità:** i nostri numeri vengono da un solo modello e 512 token. Il per-token ovunque a 1,051 non raggiunge l'obiettivo di 1,02, e il campione non permette di dire se la distanza sia reale.
- **Effetto degli operatori mancanti:** softmax, SiLU e attention intere possono peggiorare la qualità. In DetLLM la fonte d'errore maggiore era proprio il [prodotto query-chiave a INT8](https://nathan.rs/posts/detllm/).
- **Quota di tempo sul Pi 5:** il 97% viene da RK3588 e la fonte non chiarisce la lunghezza di contesto. Il passo 1 serve a questo.
- **Costo di INT16 su Cortex-A76:** nessuna misura pubblicata trovata; la penalità è un ragionamento sull'architettura.
- **Prefisso fisso su Qwen2.5-0.5B:** promettente, ma non verificato su questo modello.
- **Novità:** va ripetuta la ricerca subito prima dell'invio.
