"""C3 token encoders against the libraries' own preprocessing and forward (needs the weights, HF_HOME on the server):
    PYTHONPATH=src HF_HOME=$HOME/deepvision_cache/hf python tests/test_c3_encoder.py vit_b16 clip_b16
c3_protocol §7: normalisation from timm resolve_data_config / CLIP preprocessor_config (never typed in), tokens =
final-LayerNorm patch tokens pooled 2 x 2, frozen encoder, bf16 tokens close to fp32 ones.
"""
from __future__ import annotations

import sys

import numpy as np
import torch

from deepvision.c3.model import SPECS, build_encoder, param_hash

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def frames(b=2, t=3):
    return torch.from_numpy(np.random.default_rng(0).integers(0, 256, (b, t, 3, 224, 224), dtype=np.uint8))


def library_inputs(name: str, x: torch.Tensor, model) -> torch.Tensor:
    flat = x.flatten(0, 1)
    if name == "vit_b16":
        import timm.data

        cfg = timm.data.resolve_data_config({}, model=model)
        assert tuple(cfg["input_size"]) == (3, 224, 224)
        mean, std = torch.tensor(cfg["mean"]).view(1, 3, 1, 1), torch.tensor(cfg["std"]).view(1, 3, 1, 1)
        return (flat.float() / 255 - mean) / std
    from transformers import AutoImageProcessor

    proc = AutoImageProcessor.from_pretrained(SPECS[name]["model_id"], revision=SPECS[name]["revision"])
    imgs = [f.permute(1, 2, 0).numpy() for f in flat]
    return proc(images=imgs, do_resize=False, do_center_crop=False, return_tensors="pt")["pixel_values"]


def check(name: str) -> None:
    enc = build_encoder(name).to(DEVICE)
    assert not any(p.requires_grad for p in enc.parameters()) and not enc.training
    x = frames()
    ours = enc.norm(x.flatten(0, 1).to(DEVICE)).cpu()
    ref = library_inputs(name, x, enc.model)
    d_norm = float((ours - ref).abs().max())
    assert d_norm < 1e-5, (name, "normalisation", d_norm)
    with torch.no_grad():
        tok = enc(x.to(DEVICE)).float().cpu()
        if name == "vit_b16":
            full = enc.model.forward_features(ref.to(DEVICE))[:, 1:]
        else:
            full = enc.model.post_layernorm(enc.model(pixel_values=ref.to(DEVICE)).last_hidden_state[:, 1:])
        full = full.float().cpu().view(-1, 7, 2, 7, 2, 768).mean((2, 4)).reshape(2, 3, 49, 768)
        with torch.autocast(DEVICE.type, dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
            tok_bf = enc(x.to(DEVICE)).float().cpu()
    with torch.no_grad():  # the CLS of branch G = the feature of the frozen probe (timm model(x) / CLIP pooler_output)
        both = enc(x.to(DEVICE), with_cls=True).float().cpu()
        ref_in = ref.to(DEVICE)
        cls = enc.model(ref_in) if name == "vit_b16" else enc.model(pixel_values=ref_in).pooler_output
    assert both.shape == (2, 3, 50, 768) and torch.equal(both[:, :, :49], tok)
    d_cls = float((both[:, :, 49].flatten(0, 1) - cls.float().cpu()).abs().max())
    assert d_cls < 1e-4, (name, "cls", d_cls)
    d_tok = float((tok - full).abs().max())
    assert d_tok < 1e-4, (name, "tokens", d_tok)
    rel = float((tok_bf - tok).norm() / tok.norm())
    assert rel < 0.02, (name, "bf16 relative error", rel)
    h = param_hash(enc)
    enc.train()
    assert not enc.training and param_hash(enc) == h
    print(f"PASS {name}: norm diff {d_norm:.2e}, token diff {d_tok:.2e}, bf16 rel {rel:.4f}, "
          f"mean {enc.info['mean']} std {enc.info['std']}")


def test_vit_b16():
    check("vit_b16")


def test_clip_b16():
    check("clip_b16")


if __name__ == "__main__":
    for n in sys.argv[1:] or list(SPECS):
        check(n)
