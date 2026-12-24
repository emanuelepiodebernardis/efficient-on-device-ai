"""Verifiable generation: a receipt that any other machine can check bit for bit.

    python engine/receipt.py make   model.ioai Qwen/Qwen2.5-0.5B-Instruct "prompt" receipt.json [-n 32]
    python engine/receipt.py verify model.ioai receipt.json

The receipt holds the model fingerprint, the token ids, and a hash chain over the full logits of every
generation step. Verification feeds prompt and output as one batch (results do not depend on batching),
so it needs no sequential decoding. It proves that these tokens are the greedy output of this model
file. It does not sign anything and says nothing about who ran it, or whether the text is true.
"""
import argparse, hashlib, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ioai import Engine, file_sha256

H = lambda b: hashlib.sha256(b).digest()


def make(e, ids, n, stop=()):
    chain, out = b"\0" * 32, []
    lg = e.forward(ids)
    while True:
        chain = H(chain + H(lg.astype("<i4").tobytes()))
        if len(out) == n or (out and out[-1] in stop):
            return out, chain.hex()
        out.append(int(lg.argmax())); lg = e.forward(out[-1:])


def verify(e, ids, out, chain):
    seq, c, p = ids + out, b"\0" * 32, len(ids) - 1
    if p:
        e.forward(seq[:p], "none")
    while p < len(seq):
        lg = e.forward(seq[p:p + 16], "all")
        for i, row in enumerate(lg):
            k = p + i - len(ids) + 1                    # this row predicts out[k]
            if k < len(out) and int(row.argmax()) != out[k]:
                return f"token {k} is not what this model produces"
            c = H(c + H(row.astype("<i4").tobytes()))
        p += len(lg)
    return None if c.hex() == chain else "logits differ from the receipt"


def main():
    ap = argparse.ArgumentParser(); s = ap.add_subparsers(dest="cmd", required=True)
    m = s.add_parser("make"); [m.add_argument(x) for x in ("model", "tokenizer", "prompt", "out")]
    m.add_argument("-n", type=int, default=32); m.add_argument("--abits", type=int, default=8)
    v = s.add_parser("verify"); v.add_argument("model"); v.add_argument("receipt")
    a = ap.parse_args(); e = Engine(a.model)
    if a.cmd == "make":
        from transformers import AutoTokenizer
        t = AutoTokenizer.from_pretrained(a.tokenizer); e.abits(a.abits)
        ids = t.apply_chat_template([{"role": "user", "content": a.prompt}], add_generation_prompt=True, tokenize=True, return_dict=True)["input_ids"]
        out, chain = make(e, ids, a.n, {t.eos_token_id})
        text = t.decode(out, skip_special_tokens=True)
        json.dump(dict(version=1, model_sha256=file_sha256(a.model), abits=a.abits, prompt_ids=ids, output_ids=out,
                       chain=chain, text=text), open(a.out, "w"), indent=1)
        print(text)
    else:
        r = json.load(open(a.receipt)); e.abits(r["abits"])
        err = "different model file" if file_sha256(a.model) != r["model_sha256"] else verify(e, r["prompt_ids"], r["output_ids"], r["chain"])
        print("INVALID: " + err if err else "VALID"); sys.exit(bool(err))


if __name__ == "__main__":
    main()
