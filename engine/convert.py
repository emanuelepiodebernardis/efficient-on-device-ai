"""Convert a Hugging Face LLaMA / Qwen2 / Qwen3 / LFM2 checkpoint to the integer engine format.

    python engine/convert.py Qwen/Qwen2.5-0.5B-Instruct models/qwen0.5b.ioai [--ctx 2048]

Float arithmetic is used only here, offline. The file it writes is the model: everything the
runtime does afterwards is a deterministic function of these bytes.
"""
import argparse, glob, json, math, os, struct
import numpy as np
import torch
from safetensors import safe_open


def resolve(name):
    if os.path.isdir(name):
        return name
    from huggingface_hub import snapshot_download
    return snapshot_download(name, allow_patterns=["*.json", "*.safetensors", "*.txt"])


def mant(v, bits=31):
    """positive array -> integer mantissas < 2^bits sharing one exponent"""
    e = math.frexp(float(v.max()))[1] - bits
    return np.minimum(np.rint(np.ldexp(v, -e)), 2**bits - 1).astype(np.int64), e


def pack8(W):
    s = np.maximum(np.abs(W).max(1), 1e-12).astype(np.float64) / 127
    q = np.clip(np.rint(W / s[:, None].astype(np.float32)), -127, 127).astype(np.int8)
    r, c = q.shape                              # interleave 8 rows x 4 columns, see kernels.h
    q = np.pad(q, ((0, -r % 8), (0, 0))).reshape(-1, 8, c // 4, 4)
    return s, np.ascontiguousarray(q.transpose(0, 2, 1, 3)).tobytes()


def quant4(W):
    """groups of 32 columns; the clipping point of each group minimizes its squared error"""
    r, c = W.shape
    v = W.reshape(r, c // 32, 32)
    mx = np.maximum(np.abs(v).max(2), 1e-12)
    best, bs = np.full(mx.shape, np.inf, np.float32), mx / 7
    for f in (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7):
        s = mx * f / 7
        e = ((np.clip(np.rint(v / s[..., None]), -7, 7) * s[..., None] - v) ** 2).sum(2)
        m = e < best; best[m] = e[m]; bs[m] = s[m]
    unit = bs.max(1).astype(np.float64) / 255
    g = np.clip(np.rint(bs / unit[:, None]), 1, 255)
    q = np.clip(np.rint(v / (g * unit[:, None])[..., None]), -7, 7)
    return unit, g.astype(np.uint8), q.astype(np.int8)


def pack4(unit, g, q):
    q = q.reshape(len(q), -1, 32)
    p = -len(q) % 8
    q = np.pad(q, ((0, p), (0, 0), (0, 0))) + 8
    g = np.pad(g, ((0, p), (0, 0))).reshape(-1, 8, g.shape[1]).transpose(0, 2, 1)          # block, group, row
    q = q.reshape(-1, 8, q.shape[1], 4, 2, 4).transpose(0, 2, 3, 4, 1, 5).astype(np.uint8)  # block, group, u, nibble, row, 4
    b = (q[:, :, :, 0] | q[:, :, :, 1] << 4).reshape(*g.shape[:2], 128)
    return unit, np.concatenate([g, b], 2).tobytes()


def inv_freq(cfg):
    hd = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
    rp = cfg.get("rope_scaling") or cfg.get("rope_parameters") or {}
    base = cfg.get("rope_theta") or rp.get("rope_theta", 10000.0)
    f = 1.0 / base ** (np.arange(0, hd, 2, dtype=np.float64) / hd)
    kind = rp.get("rope_type", rp.get("type", "default"))
    if kind == "llama3":
        old, fac = rp["original_max_position_embeddings"], rp["factor"]
        lo, hi = rp["low_freq_factor"], rp["high_freq_factor"]
        wl = 2 * math.pi / f
        s = (old / wl - lo) / (hi - lo)
        f = np.where(wl > old / lo, f / fac, np.where(wl < old / hi, f, (1 - s) * f / fac + s * f))
    elif kind != "default":
        raise SystemExit(f"rope type {kind!r} is not supported")
    return f


# LFM2 names -> the names used below
LFM2 = {"operator_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm", "self_attn.out_proj": "self_attn.o_proj",
        "self_attn.q_layernorm": "self_attn.q_norm", "self_attn.k_layernorm": "self_attn.k_norm", "feed_forward.w1": "mlp.gate_proj",
        "feed_forward.w3": "mlp.up_proj", "feed_forward.w2": "mlp.down_proj", "model.embedding_norm": "model.norm"}


def canon(n):
    for a, b in LFM2.items():
        n = n.replace(a, b)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("out")
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--wbits", type=int, default=8, choices=(4, 8), help="layer weights; embeddings stay 8 bit")
    ap.add_argument("--calibrate", action="store_true",
                    help="channel equalization, plus GPTQ with --wbits 4 (minutes of CPU, needs transformers and datasets)")
    ap.add_argument("--abits", type=int, default=0, help="default activation mask, see ioai.h")
    a = ap.parse_args()
    d = resolve(a.model)
    cfg = json.load(open(os.path.join(d, "config.json")))
    if cfg["model_type"] not in ("qwen2", "qwen3", "llama", "lfm2"):
        raise SystemExit(f"architecture {cfg['model_type']!r} is not supported")
    if cfg.get("mlp_bias") or cfg.get("conv_bias") or (cfg["model_type"] != "qwen2" and cfg.get("attention_bias")):
        raise SystemExit("bias layout not supported")
    where = {}
    for f in glob.glob(os.path.join(d, "*.safetensors")):
        h = safe_open(f, "pt")
        where.update({canon(k): (h, k) for k in h.keys()})
    over, packed = {}, {}                                   # tensors rewritten by equalization
    T = lambda n: over[n] if n in over else where[n][0].get_tensor(where[n][1]).to(torch.float32).numpy()
    dim, H, L = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_hidden_layers"]
    hd = cfg.get("head_dim") or dim // H
    bias, tied, RF = cfg["model_type"] == "qwen2", "lm_head.weight" not in where, 16

    if a.calibrate:
        from calibrate import calibrate
        o, packed = calibrate(d, a.wbits, a.abits)
        over.update({canon(k): v for k, v in o.items()})
        packed = {canon(k): v for k, v in packed.items()}

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "wb") as f:
        def align():
            f.write(b"\0" * (-f.tell() % 64))

        def lin(name, with_bias=False, bits=8):
            W = T(name + ".weight")
            s, data = pack4(*(packed.get(name) or quant4(W))) if bits == 4 else pack8(W)
            m, e = mant(s)
            align(); f.write(struct.pack("<ii", e, bits) + b"\0" * 56)
            f.write(m.astype("<u4").tobytes()); align()
            if with_bias:
                f.write(np.rint(T(name + ".bias").astype(np.float64) * 65536).astype("<i4").tobytes()); align()
            f.write(data)

        def norm(name):
            g = T(name + ".weight").astype(np.float64).ravel()
            _, e = mant(np.abs(g), 23)
            align(); f.write(struct.pack("<i", e) + b"\0" * 60)
            f.write(np.clip(np.rint(np.ldexp(g, -e)), -(2**23) + 1, 2**23 - 1).astype("<i4").tobytes())

        def eps(n, frac):                       # eps * n in squared raw units, as mantissa and exponent
            v = cfg.get("rms_norm_eps", cfg.get("norm_eps")) * n * 2.0 ** (2 * frac)
            e = math.frexp(v)[1] - 31
            return int(v * 2.0**-e), e
        lfm = cfg["model_type"] == "lfm2"
        qk = lfm or cfg["model_type"] == "qwen3"
        conv = [lfm and t == "conv" for t in cfg.get("layer_types") or [""] * L]
        mask = sum(1 << i for i, c in enumerate(conv) if c)
        ffn = T("model.layers.0.mlp.gate_proj.weight").shape[0]             # LFM2 derives it, so read the tensor
        f.write(struct.pack("<8s12iIiiIiiII42i", b"IOAI0003", cfg["vocab_size"], dim, L, H,
                            cfg.get("num_key_value_heads", H), hd, ffn, a.ctx, RF,
                            int(bias), int(tied), a.abits, *eps(dim, RF), int(qk), *eps(hd, 16),
                            cfg["conv_L_cache"] if mask else 0, mask & 0xFFFFFFFF, mask >> 32, *[0] * 42))
        ang = np.outer(np.arange(a.ctx, dtype=np.float64), inv_freq(cfg))
        for t in (np.cos(ang), np.sin(ang)):
            align(); f.write(np.rint(t * 2.0**30).astype("<i4").tobytes())
        lin("model.embed_tokens")
        for i in range(L):
            p = f"model.layers.{i}."
            norm(p + "input_layernorm"); norm(p + "post_attention_layernorm")
            if conv[i]:
                norm(p + "conv.conv"); lin(p + "conv.in_proj", bits=a.wbits); lin(p + "conv.out_proj", bits=a.wbits)
            elif qk:
                norm(p + "self_attn.q_norm"); norm(p + "self_attn.k_norm")
            if not conv[i]:
                for n in "qkv":
                    lin(p + f"self_attn.{n}_proj", bias, a.wbits)
                lin(p + "self_attn.o_proj", bits=a.wbits)
            for n in ("gate", "up", "down"):
                lin(p + f"mlp.{n}_proj", bits=a.wbits)
        norm("model.norm")
        if not tied:
            lin("lm_head")
        print(f"{a.out}: {f.tell() / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
