"""The same model files must give the same logits, bit for bit, on every machine.

    python tests/test_golden.py --write      regenerate (only when the format or the arithmetic changes on purpose)
Needs only NumPy and a C compiler, so it is the test to run on a new board."""
import hashlib, json, os, sys, tempfile
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "engine"), os.path.join(ROOT, "tests")]
from ioai import Engine
G = os.path.join(ROOT, "tests", "golden")
CASES = [("qwen2", 8), ("qwen3", 4), ("llama", 4), ("lfm2", 8)]
IDS = [(i * i * 7 + 3 * i + 1) % 300 for i in range(90)]


def prints(f, lib):
    e, r = Engine(f, lib), {}
    for mask in (0, 8, 31):
        e.seek(0); e.abits(mask)
        out = np.concatenate([e.forward(IDS[:41], "all"), e.forward(IDS[41:42], "all"), e.forward(IDS[42:], "all")])
        r[str(mask)] = hashlib.sha256(out.astype("<i4").tobytes()).hexdigest()
    e.close()
    return r


def test_golden():
    want = json.load(open(os.path.join(G, "expected.json")))
    assert len(want) == len(CASES)
    for name, w in want.items():
        for lib in ("ioai", "ioai_scalar"):
            assert prints(os.path.join(G, name), lib) == w, (name, lib)


if __name__ == "__main__" and "--write" in sys.argv:
    from tiny import make
    want = {}
    for a, b in CASES:
        f = f"{a}-w{b}.ioai"
        with tempfile.TemporaryDirectory() as d:
            make(a, b, d, os.path.join(G, f), 96)
        want[f] = prints(os.path.join(G, f), "ioai_scalar")
    json.dump(want, open(os.path.join(G, "expected.json"), "w"), indent=1)
