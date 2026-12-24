"""Lossless text compression with an LLM as the predictor.

    python engine/textzip.py c model.ioai tokenizer in.txt out.itz
    python engine/textzip.py d model.ioai tokenizer in.itz out.txt

A decoder must reproduce the encoder's probabilities exactly: one different bit garbles the rest. With
floating point that breaks across CPUs, thread counts and batch sizes (the encoder batches, the decoder
cannot). Here both sides compute the same integers, so a file made on a PC decodes on an ARM board.
This is a demonstration of exactness, not a practical compressor: it runs at the speed of the model.
"""
import hashlib, os, struct, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ioai import Engine, file_sha256

TOP, HALF, QUARTER = 1 << 62, 1 << 61, 1 << 60
LOG2E = 94548                                   # log2(e) in Q16
BLOCK = 512                                     # tokens per independent context


def cumfreq(e, logits):
    z = logits.astype(np.int64)
    d = np.minimum(((z.max() - z) * LOG2E) >> 16, 2**31 - 1).astype(np.uint32)
    return np.concatenate([[0], np.cumsum((e.op_exp2(d).astype(np.int64) >> 8) + 1)])      # < 2^40, never zero


class Encoder:
    def __init__(self):
        self.lo, self.hi, self.pend, self.bits = 0, TOP - 1, 0, []

    def _bit(self, b):
        self.bits += [b] + [1 - b] * self.pend; self.pend = 0

    def put(self, a, b, tot):
        r = self.hi - self.lo + 1
        self.lo, self.hi = self.lo + r * a // tot, self.lo + r * b // tot - 1
        while True:
            if self.hi < HALF: self._bit(0)
            elif self.lo >= HALF: self._bit(1); self.lo -= HALF; self.hi -= HALF
            elif self.lo >= QUARTER and self.hi < HALF + QUARTER: self.pend += 1; self.lo -= QUARTER; self.hi -= QUARTER
            else: break
            self.lo, self.hi = 2 * self.lo, 2 * self.hi + 1

    def finish(self):
        self.pend += 1; self._bit(int(self.lo >= QUARTER))
        return np.packbits(np.array(self.bits, np.uint8)).tobytes()


class Decoder:
    def __init__(self, data):
        self.bits = np.unpackbits(np.frombuffer(data, np.uint8)).tolist(); self.i = 62
        self.lo, self.hi = 0, TOP - 1
        self.v = int("".join(map(str, (self.bits + [0] * 62)[:62])), 2)

    def get(self, cum):
        tot, r = int(cum[-1]), self.hi - self.lo + 1
        s = int(np.searchsorted(cum, ((self.v - self.lo + 1) * tot - 1) // r, "right")) - 1
        self.lo, self.hi = self.lo + r * int(cum[s]) // tot, self.lo + r * int(cum[s + 1]) // tot - 1
        while True:
            if self.hi < HALF: k = 0
            elif self.lo >= HALF: k = HALF
            elif self.lo >= QUARTER and self.hi < HALF + QUARTER: k = QUARTER
            else: return s
            self.lo, self.hi = 2 * (self.lo - k), 2 * (self.hi - k) + 1
            self.v = 2 * (self.v - k) + (self.bits[self.i] if self.i < len(self.bits) else 0); self.i += 1


def compress(e, ids, start):
    c = Encoder()
    for b in range(0, len(ids), BLOCK):
        seq = [start] + ids[b:b + BLOCK]; e.seek(0)
        for i in range(0, len(seq) - 1, 32):
            part = seq[i:min(i + 32, len(seq) - 1)]
            for j, row in enumerate(e.forward(part, "all")):
                cum = cumfreq(e, row); t = seq[i + j + 1]
                c.put(int(cum[t]), int(cum[t + 1]), int(cum[-1]))
    return c.finish()


def decompress(e, data, n, start):
    d, out = Decoder(data), []
    for k in range(n):
        if k % BLOCK == 0:
            e.seek(0); prev = start
        prev = d.get(cumfreq(e, e.forward([prev]))); out.append(prev)
    return out


def main():
    if len(sys.argv) != 6 or sys.argv[1] not in "cd":
        sys.exit(__doc__)
    _, op, model, tok, src, dst = sys.argv
    from transformers import AutoTokenizer
    t = AutoTokenizer.from_pretrained(tok); e = Engine(model); e.abits(8)
    start = t.bos_token_id if t.bos_token_id is not None else t.eos_token_id
    fp, raw = bytes.fromhex(file_sha256(model)), open(src, "rb").read()
    if op == "c":
        text = raw.decode("utf-8"); ids = t(text, add_special_tokens=False).input_ids
        if t.decode(ids, clean_up_tokenization_spaces=False).encode() != raw:
            sys.exit("this tokenizer does not round-trip the text")
        z = b"ITZ1" + fp + struct.pack("<I", len(ids)) + hashlib.sha256(raw).digest()[:8] + compress(e, ids, start)
        open(dst, "wb").write(z); print(f"{len(raw)} -> {len(z)} bytes, of which 48 header")
    else:
        if raw[:4] != b"ITZ1" or raw[4:36] != fp:
            sys.exit("made with a different model file")
        n, = struct.unpack("<I", raw[36:40])
        out = t.decode(decompress(e, raw[48:], n, start), clean_up_tokenization_spaces=False).encode()
        if hashlib.sha256(out).digest()[:8] != raw[40:48]:
            sys.exit("corrupt file")
        open(dst, "wb").write(out); print(f"{len(raw)} -> {len(out)} bytes")


if __name__ == "__main__":
    main()
