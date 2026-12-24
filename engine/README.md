# Motore di inferenza a soli interi

Token in ingresso, logit Q16 in uscita. Tra i due nessuna operazione in virgola mobile: softmax, RMSNorm, SiLU, RoPE, scale di quantizzazione e residuo compresi. La build Linux e quella ARM compilano il modello con `-mgeneral-regs-only`, che rifiuta il codice se tocca un registro float.

La conseguenza utile è l'**esattezza**: gli stessi byte del modello danno gli stessi logit, bit per bit, su CPU diverse, con qualunque numero di thread e comunque si divida il testo in blocchi.

## Uso

```bash
pip install numpy torch transformers datasets safetensors
python engine/build.py                                        # serve gcc
python engine/convert.py Qwen/Qwen2.5-0.5B-Instruct q.ioai --calibrate
python engine/budget.py q.ioai Qwen/Qwen2.5-0.5B-Instruct    # sceglie gli ingressi a 15 bit e li salva nel file
python engine/quality.py q.ioai Qwen/Qwen2.5-0.5B-Instruct --masks=-1,0,31
./engine/ioai q.ioai ids.txt 64                               # genera e stampa l'impronta dei logit
```

`convert.py` è l'unico passo che usa float, una volta sola e fuori linea.

- `--calibrate`: equalizzazione dei canali su testo di *training*; con `--wbits 4` anche GPTQ. Minuti od ore di CPU, secondo il modello.
- `--wbits 4`: pesi dei layer a 4 bit, gruppi da 32. Gli embedding restano a 8.
- `--abits N`: quali ingressi usano 15 bit invece di 8. Somma di 1 = q/k/v, 2 = uscita dell'attention, 4 = gate/up, 8 = down_proj, 16 = lm_head. 0 = tutto a 8, 31 = tutto a 15. Si cambia anche a runtime. `budget.py` lo decide strato per strato.

Architetture: LLaMA (compresa la RoPE di Llama 3), Qwen2, Qwen3, LFM2 / LFM2.5.

## Applicazioni già funzionanti

- **`receipt.py`**: ricevuta verificabile. Una macchina genera, un'altra controlla bit per bit che quel testo sia l'uscita greedy di quel file di modello. Non è una firma: non dice chi l'ha eseguito, né se il testo è vero.
- **`textzip.py`**: compressione di testo senza perdita, con il modello come predittore. Il decoder deve riprodurre le probabilità esatte dell'encoder: con i float, tra CPU diverse, non è garantito. È una dimostrazione, lenta quanto il modello.

## Come funziona

| Problema | Scelta |
|---|---|
| Un token anomalo (il primo) distrugge la scala di tutti gli altri | Una scala per token, sempre. Dipende solo dal token stesso, quindi il risultato non cambia con il batching |
| Radice inversa nella RMSNorm | Non si applica ai dati: entra nella scala del vettore. Una radice intera per token |
| Exp della softmax | `2^-x` con due tabelle da 256 valori, Q30 |
| SiLU | `max(x,0) - h(\|x\|)`, con `h` limitata e in tabella; errore sotto un passo Q16, verificato in modo esaustivo |
| Attivazioni a 15 bit senza istruzioni a 16 bit | Due cifre da 8 bit, stesso kernel INT8 passato due volte |
| Le chiavi di Qwen2.5 hanno un bias costante enorme (fino a 214) | Chiavi a 12 bit nella cache; valori a 8 |
| Canali anomali nei layer lineari | Equalizzazione assorbita nei guadagni della RMSNorm e nelle scale di riga di `up_proj`: costo a runtime zero |

`spec.py` è una seconda implementazione degli operatori, in Python puro a precisione arbitraria. I test confrontano il C con quella.

## Test

```bash
python -m pytest tests/test_golden.py tests/test_ops.py    # solo NumPy e gcc: il test da lanciare su una scheda nuova
python -m pytest tests/test_engine.py                      # serve torch
```

La CI li esegue su x86, ARM (Neoverse-N2) e Windows, più un controllo di undefined behaviour.
