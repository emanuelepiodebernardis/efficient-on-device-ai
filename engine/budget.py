"""Find the few inputs that need 15 bits, and store the choice in the model file.

    python engine/budget.py model.ioai <hf model> [--target 0.01]

Each (layer, matrix group) is switched to 15 bits alone and ranked by how much KL to the FP model it
removes per extra multiply-accumulate; then the shortest prefix of that ranking that reaches the target
is kept. All decisions use WikiText *train* text: measure the result with quality.py, which uses test.
"""
import argparse, json, os, struct, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ioai import Engine
from quality import cut, fp_reference, score

NAMES = {1: "qkv", 2: "out", 4: "gate/up", 8: "down", 16: "head"}
OFFSET = 88                                     # hdr_t.lab_on, followed by one byte per layer, then the head


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("hf")
    ap.add_argument("--target", type=float, default=0.01, help="KL to the FP model, nats per token")
    ap.add_argument("--windows", type=int, default=4); ap.add_argument("--len", type=int, default=256); ap.add_argument("--json")
    a = ap.parse_args()
    from datasets import load_dataset
    from transformers import AutoTokenizer
    t = AutoTokenizer.from_pretrained(a.hf)
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"][8000:12000])
    W = cut(t(text, return_tensors="np").input_ids[0], a.windows, a.len, t.bos_token_id).astype(np.int32)
    ref = fp_reference(a.hf, W, f"{a.model}.budget.npz")
    e = Engine(a.model); L = e.layers; dim = e.dim
    h = struct.unpack("<8s12i", open(a.model, "rb").read(56)); H, K, D, F, V = h[4], h[5], h[6], h[7], h[1]
    macs = {1: dim * D * (H + 2 * K), 2: dim * D * H, 4: 2 * dim * F, 8: dim * F, 16: dim * V}
    sites = [(l, b) for l in range(L) for b in (1, 2, 4, 8)] + [(L, 16)]
    total = sum(macs[b] for _, b in sites)

    def kl(on):
        m = [0] * (L + 1)
        for l, b in on:
            m[l] |= b
        for l, v in enumerate(m):
            e.abits(v, l)
        return score(e, W, ref)["kl"], m
    base, top = kl([])[0], kl(sites)[0]
    print(f"train KL: all 8 bit {base:.4f}, all 15 bit {top:.4f}", flush=True)
    # measured from both ends: a lone fix is invisible while a bigger error dominates
    gain = {s: max(base - kl([s])[0], 0) + max(kl([x for x in sites if x != s])[0] - top, 0) for s in sites}
    order = sorted(sites, key=lambda s: -gain[s] / macs[s[1]])
    lo, hi = 0, len(order)                      # KL falls along the prefix, up to noise: bisect
    while lo < hi:
        mid = (lo + hi) // 2
        if kl(order[:mid])[0] <= a.target: hi = mid
        else: lo = mid + 1
    k, m = kl(order[:lo]); extra = sum(macs[b] for _, b in order[:lo]) / total
    print(f"{lo} of {len(sites)} inputs at 15 bits, +{100 * extra:.1f}% multiply-accumulates, train KL {k:.4f}")
    print("  " + ", ".join(f"{l}:{NAMES[b]}" for l, b in sorted(order[:lo])))
    e.close()
    with open(a.model, "r+b") as f:
        f.seek(OFFSET); f.write(struct.pack("<i", 1) + bytes(m))
    if a.json:
        json.dump(dict(sites=sorted(order[:lo]), extra_macs=extra, train_kl=k, base_kl=base, all15_kl=top), open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
