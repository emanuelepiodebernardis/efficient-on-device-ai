"""Whole-model invariants on a small random model, so no download is needed: the logits must not depend on
batching, thread count or kernel, for every architecture variant and weight format."""
import copy, json, os, subprocess, sys
import numpy as np
import pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "engine"), os.path.join(ROOT, "tests")]
torch = pytest.importorskip("torch"); pytest.importorskip("transformers")
from ioai import Engine
import receipt, textzip
from tiny import make


@pytest.fixture(scope="module", params=[(a, b) for a in ("qwen2", "qwen3", "llama", "lfm2") for b in (8, 4)], ids=lambda p: f"{p[0]}-w{p[1]}")
def model(request, tmp_path_factory):
    arch, bits = request.param; d = tmp_path_factory.mktemp(arch); f = str(d / "m.ioai")
    m = make(arch, bits, d, f)
    return m, f, bits


IDS = np.random.default_rng(0).integers(0, 300, 100).tolist()


def run(e, ids, sizes):
    e.seek(0); out, i, k = [], 0, 0
    while i < len(ids):
        n = sizes[k % len(sizes)]; out.append(e.forward(ids[i:i + n], "all")); i += n; k += 1
    return np.concatenate(out)


@pytest.mark.parametrize("mask", [0, 8, 31])
def test_invariance(model, mask):
    e, s = Engine(model[1]), Engine(model[1], "ioai_scalar"); e.abits(mask); s.abits(mask)
    ref = run(e, IDS, [100])
    for sizes in ([1], [7], [33, 1, 5]):
        assert np.array_equal(ref, run(e, IDS, sizes)), "depends on batching"
    assert np.array_equal(ref, run(s, IDS, [100])), "SIMD and scalar kernels disagree"
    e.seek(40)                                          # rewinding the cache must be exact too
    assert np.array_equal(ref[40:], e.forward(IDS[40:], "all"))
    e.close(); s.close()


def test_tracks_float_model(model):
    """against the float model holding the same quantized weights, so what is left is the engine's own error"""
    from convert import quant4
    m, f, bits = model; e = Engine(f); e.abits(31); m = copy.deepcopy(m)
    with torch.inference_mode():
        for n, p in m.model.layers.named_parameters() if bits == 4 else ():
            if p.dim() == 2:
                u, g, q = quant4(p.numpy())
                p.copy_(torch.from_numpy((q * (g * u[:, None])[..., None]).reshape(p.shape)))
        r = m(torch.tensor([IDS])).logits[0].double().numpy()
    x = e.forward(IDS, "all") / 65536
    cos = (x * r).sum(1) / np.linalg.norm(x, axis=1) / np.linalg.norm(r, axis=1)     # per token, never pooled
    assert cos.min() > 0.99, cos.min()
    e.close()


def test_stored_mask(model, tmp_path):
    f = tmp_path / "x.ioai"; raw = bytearray(open(model[1], "rb").read())
    raw[88:96] = b"\1\0\0\0" + bytes([8, 0, 5, 16]); f.write_bytes(raw)          # three layers, then the head
    a, b = Engine(str(f)), Engine(model[1]); b.abits(0); b.abits(8, 0); b.abits(5, 2); b.abits(16, 3)
    assert np.array_equal(a.forward(IDS, "all"), b.forward(IDS, "all"))
    a.close(); b.close()


def test_thread_count(model):
    code = ("import sys,hashlib,json;sys.path.insert(0,sys.argv[1]);from ioai import Engine;e=Engine(sys.argv[2]);"
            "print(hashlib.sha256(e.forward(json.loads(sys.argv[3]),'all').tobytes()).hexdigest())")
    h = {subprocess.run([sys.executable, "-c", code, os.path.join(ROOT, "engine"), model[1], json.dumps(IDS)], capture_output=True,
                        text=True, check=True, env={**os.environ, "OMP_NUM_THREADS": t}).stdout for t in ("1", "3")}
    assert len(h) == 1


def test_receipt(model):
    e = Engine(model[1]); out, chain = receipt.make(e, IDS[:10], 40)
    e.seek(0); assert receipt.verify(e, IDS[:10], out, chain) is None
    bad = out.copy(); bad[20] = (bad[20] + 1) % 300
    e.seek(0); assert receipt.verify(e, IDS[:10], bad, chain)
    e.seek(0); assert receipt.verify(e, IDS[:10], out, "00" * 32)
    e.close()


def test_textzip_decodes_on_another_kernel(model, monkeypatch):
    monkeypatch.setattr(textzip, "BLOCK", 45)
    e, s = Engine(model[1]), Engine(model[1], "ioai_scalar")
    z = textzip.compress(e, IDS, 0)
    assert textzip.decompress(s, z, len(IDS), 0) == IDS
    e.close(); s.close()


def test_rejects_bad_input(model, tmp_path):
    e = Engine(model[1])
    for ids in ([300], [-1], [0] * 129):
        with pytest.raises(ValueError):
            e.forward(ids)
    e.close()
    raw = open(model[1], "rb").read(); f = tmp_path / "cut.ioai"
    for data in (raw[: len(raw) // 2], b"garbage" * 100, b""):
        f.write_bytes(data)
        with pytest.raises(OSError):
            Engine(str(f))
