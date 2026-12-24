"""Offline calibration: free channel equalization and, for 4-bit weights, GPTQ (Frantar et al., 2210.17323).

Both only change which integers go into the model file. Layers are processed in order, one at a time, on
WikiText *train* text; each layer sees the output of the already quantized ones. Peak extra memory is a
single Hessian. Nothing here is needed, or used, at run time.
"""
import numpy as np
import torch
from equalize import choose
from quality import cut



def sites(layer):
    """({first consumer of an input: all its consumers}, [(consumer, absorber of its scale, 'norm'|'rows', activation bit)])"""
    if hasattr(layer, "feed_forward"):                              # LFM2
        g, u, w, n1, n2 = "feed_forward.w1", "feed_forward.w3", "feed_forward.w2", "operator_norm", "ffn_norm"
        mix, out = (["conv.in_proj"], "conv.out_proj") if hasattr(layer, "conv") else ([f"self_attn.{c}_proj" for c in "qkv"], "self_attn.out_proj")
    else:
        g, u, w, n1, n2 = "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "input_layernorm", "post_attention_layernorm"
        mix, out = [f"self_attn.{c}_proj" for c in "qkv"], "self_attn.o_proj"
    return {mix[0]: mix, out: [out], g: [g, u], w: [w]}, [(mix[0], n1, "norm", 1), (g, n2, "norm", 4), (w, u, "rows", 8)]


def gptq(W, H, damp=0.02):
    """W: (rows, cols), H: X^T X. Returns (unit, group scales, integers) in the engine's 4-bit format."""
    W, H = W.clone(), H.clone(); r, c = W.shape
    dead = H.diagonal() == 0; H.diagonal()[dead] = 1; W[:, dead] = 0
    H.diagonal().add_(damp * H.diagonal().mean())
    U = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    unit = W.reshape(r, -1, 32).abs().amax((1, 2)).clamp_min(1e-12) * 1.15 / 7 / 255
    G, Q = torch.empty(r, c // 32), torch.empty(r, c)
    for g in range(c // 32):
        a, b = 32 * g, 32 * g + 32
        v = W[:, a:b].clone(); mx = v.abs().amax(1); best = torch.full((r,), torch.inf); sg = torch.ones(r)
        for f in (1.0, .95, .9, .85, .8, .75, .7):                 # clipping search on the representable grid
            s = (mx * f / 7 / unit).round().clamp(1, 255); st = (s * unit)[:, None]
            e = (((v / st).round().clamp(-7, 7) * st - v) ** 2).sum(1); m = e < best
            best[m] = e[m]; sg[m] = s[m]
        G[:, g] = sg; st = sg * unit; E = torch.empty(r, 32)
        for j in range(32):
            q = (v[:, j] / st).round().clamp(-7, 7); Q[:, a + j] = q
            E[:, j] = (v[:, j] - q * st) / U[a + j, a + j]
            v[:, j:] -= torch.outer(E[:, j], U[a + j, a + j:b])
        W[:, b:] -= E @ U[a:b, b:]
    return unit, G, Q


@torch.inference_mode()
def calibrate(path, wbits, abits, equalize=True, windows=16, length=512, log=print):
    """returns (rewritten tensors, {name: (unit, scales, integers)}) as numpy arrays"""
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"][:6000])
    tok = AutoTokenizer.from_pretrained(path); ids = tok(text, return_tensors="np").input_ids[0]
    batch = torch.from_numpy(cut(ids, windows, length, tok.bos_token_id).astype(np.int64))
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    first = {}

    class Stop(Exception):
        pass

    def grab(_, a, k):
        first.update(h=a[0] if a else k.pop("hidden_states"), k=k); raise Stop
    hk = model.model.layers[0].register_forward_pre_hook(grab, with_kwargs=True)
    try:
        model.model(batch[:1], use_cache=False)
    except Stop:
        pass
    hk.remove(); hs = [model.model.embed_tokens(b[None]) for b in batch]; kw = first["k"]
    assert kw.get("attention_mask") is None, "layers would need different masks"
    pick = torch.cat([torch.tensor([0]), torch.randperm(length - 1, generator=torch.Generator().manual_seed(0))[:47] + 1])
    over, packed, gains = {}, {}, []

    def sweep(layer, fn):
        """run the layer on all windows, passing every feed input to fn(name, x)"""
        hooks = [layer.get_submodule(n).register_forward_pre_hook(lambda _, a, n=n: fn(n, a[0][0])) for n in feeds]
        out = []
        for h in hs:
            o = layer(h, **kw); out.append(o[0] if isinstance(o, tuple) else o)
        for x in hooks:
            x.remove()
        return out

    for i, layer in enumerate(model.model.layers):
        p = f"model.layers.{i}."; feeds, eq = sites(layer)
        if equalize:
            X = {}
            sweep(layer, lambda n, x: X.setdefault(n, []).append(x[pick].numpy().copy()))
            for n, src, kind, bit in eq:
                src = layer.get_submodule(src)
                mods = [layer.get_submodule(m) for m in feeds[n]]
                s, g = choose(np.concatenate(X[n]), [m.weight.numpy() for m in mods], wbits, abits & bit); gains.append(g)
                s = torch.from_numpy(s.astype(np.float32))
                src.weight.data = src.weight / (s[:, None] if kind == "rows" else s)
                for m in mods:
                    m.weight.data = m.weight * s
        if wbits == 4:
            for n, names in feeds.items():                          # in data-flow order, each on updated inputs
                H = [None]

                def acc(m, x):
                    if m == n:
                        H[0] = x.T @ x if H[0] is None else H[0].add_(x.T @ x)
                sweep(layer, acc)
                for m in names:
                    mod = layer.get_submodule(m); u, G, Q = gptq(mod.weight.data, H[0])
                    mod.weight.data = (Q.reshape(len(Q), -1, 32) * (G * u[:, None])[..., None]).reshape(Q.shape)
                    packed[p + m] = (u.double().numpy(), G.byte().numpy(), Q.char().numpy())
        hs = sweep(layer, lambda n, x: None)
        for n, t in layer.state_dict().items():
            over[p + n] = t.numpy()
        log(f"layer {i + 1}/{len(model.model.layers)}", flush=True)
    if gains:
        log(f"equalization: predicted noise x{np.exp(np.mean(np.log(gains))):.2f} (geometric mean, {len(gains)} sites)")
    return over, packed
