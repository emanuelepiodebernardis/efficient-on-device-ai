"""Quality vs the FP32 reference: perplexity ratio, KL, top-1 agreement, with a bootstrap interval.

    python engine/quality.py models/qwen0.5b.ioai Qwen/Qwen2.5-0.5B-Instruct [--windows 8 --len 256]

FP log-probabilities are cached next to the model, so repeated runs only pay for the engine.
"""
import argparse, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ioai import Engine


def windows(name, n, length):
    from transformers import AutoTokenizer
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    t = AutoTokenizer.from_pretrained(name)
    ids = t("\n\n".join(ds["text"][:1200]), return_tensors="np").input_ids[0]
    return cut(ids, n, length, t.bos_token_id).astype(np.int32)


def cut(ids, n, length, bos):
    """n windows spread over the text. If the tokenizer starts texts with BOS, every window must: LFM2.5
    has a perplexity in the thousands without it, and any ratio to that number is meaningless."""
    head = ids[:1] if ids[0] == bos else ids[:0]
    ids = ids[len(head):]; step, k = len(ids) // n, length - len(head)
    assert step >= k, "text too short"
    return np.stack([np.concatenate([head, ids[i * step:i * step + k]]) for i in range(n)])


def fp_reference(name, W, cache, dtype="float32"):
    """top-256 FP log-probs plus the NLL of the true token (float16 would lose the tail)"""
    if os.path.exists(cache):
        z = np.load(cache)
        if np.array_equal(z["W"], W):
            return z["idx"], z["lp"], z["nll"]
    import torch
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(name, dtype=getattr(torch, dtype)).eval()
    I, P, N = [], [], []
    with torch.inference_mode():
        for w in W:
            lp = m(torch.from_numpy(w[None].astype(np.int64))).logits[0, :-1].float().log_softmax(-1)
            N.append(-lp.gather(1, torch.from_numpy(w[1:, None].astype(np.int64)))[:, 0].numpy())
            t = lp.topk(256); I.append(t.indices.numpy().astype(np.int32)); P.append(t.values.numpy())
    r = np.stack(I), np.stack(P), np.stack(N)
    np.savez(cache, W=W, idx=r[0], lp=r[1], nll=r[2])
    return r


def score(e, W, ref):
    idx, lp, nll = ref
    dn, kl, top = [], [], []
    for k, w in enumerate(W):
        e.seek(0)
        x = e.forward(w, "all")[:-1].astype(np.float32) / 65536
        x -= x.max(1, keepdims=True); x -= np.log(np.exp(x).sum(1, keepdims=True))
        r = np.arange(len(x))
        dn.append(-x[r, w[1:]] - nll[k])
        p = np.exp(lp[k]); q = np.take_along_axis(x, idx[k], 1)
        rp, rq = np.maximum(1 - p.sum(1), 1e-9), np.maximum(1 - np.exp(q).sum(1), 1e-9)   # lumped tail
        kl.append((p * (lp[k] - q)).sum(1) + rp * np.log(rp / rq)); top.append(x.argmax(1) == idx[k][:, 0])
    dn, kl, top = map(np.stack, (dn, kl, top))
    b = np.random.default_rng(0).integers(0, len(W), (2000, len(W)))
    lo, hi = np.exp(np.percentile(dn.mean(1)[b].mean(1), [2.5, 97.5]))
    return dict(ratio=float(np.exp(dn.mean())), lo=float(lo), hi=float(hi), kl=float(kl.mean()), top1=float(top.mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("hf"); ap.add_argument("--windows", type=int, default=8)
    ap.add_argument("--len", type=int, default=256); ap.add_argument("--masks", default="0,8,10,31")
    ap.add_argument("--dtype", default="float32"); ap.add_argument("--json")
    a = ap.parse_args()
    W = windows(a.hf, a.windows, a.len)
    ref = fp_reference(a.hf, W, f"{a.model}.fp{a.windows}x{a.len}.npz", a.dtype)
    e = Engine(a.model); out = {"fp_ppl": float(np.exp(ref[2].mean())), "tokens": int(W.size), "runs": {}}
    print(f"FP ppl {out['fp_ppl']:.3f} on {W.size} tokens | kernel {e.kernel}")
    for m in map(int, a.masks.split(",")):
        if m >= 0: e.abits(m)                   # -1: the mask stored in the file, so it must come first
        t = time.time(); r = score(e, W, ref); out["runs"][m] = r
        print(f"A15 mask {m:2d}: ppl ratio {r['ratio']:.4f} [{r['lo']:.4f}, {r['hi']:.4f}]  KL {r['kl']:.4f}  top1 {r['top1']:.3f}"
              f"  peak|residual| {e.peak_residual:.0f}  {time.time() - t:.1f}s", flush=True)
    if a.json:
        import json; json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
