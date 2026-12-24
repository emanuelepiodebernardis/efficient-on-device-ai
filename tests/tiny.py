"""Small random models in every architecture the engine supports."""
import os, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def make(arch, bits, d, out, ctx=128):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    torch.manual_seed(0)
    extra = dict(layer_types=["conv", "full_attention", "conv"], block_auto_adjust_ff_dim=False) if arch == "lfm2" else {}
    cfg = AutoConfig.for_model(arch, **extra, vocab_size=300, hidden_size=64, intermediate_size=160, num_hidden_layers=3, num_attention_heads=4,
                               num_key_value_heads=2, head_dim=16, max_position_embeddings=128, tie_word_embeddings=arch != "llama")
    m = AutoModelForCausalLM.from_config(cfg).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.mul_(4 if p.dim() == 2 else 1)            # init is tiny; give the non-linearities something to do
    m.save_pretrained(d)
    subprocess.run([sys.executable, os.path.join(ROOT, "engine", "convert.py"), str(d), str(out), "--ctx", str(ctx), "--wbits", str(bits)], check=True)
    return m
