"""The four pretrained encoders: normalisation, forward against the library's own model, trainable parameters,
gradient checkpointing. Needs the weights (HF_HOME) and a GPU for reasonable speed; run on the server:
  flock ~/deepvision_runs/.gpu.lock env PYTHONPATH=src HF_HOME=$HOME/deepvision_cache/hf python scripts/run_tests.py tests/test_encsel_models.py
"""
from __future__ import annotations

import gc

import numpy as np
import torch

from deepvision.encsel.models import SPECS, EncoderClassifier, build_backbone, param_groups, set_trainable

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLIP_STATS = ([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711])
IMAGENET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
EXPECTED = {"clip_b16": CLIP_STATS, "xclip_b16": IMAGENET, "dinov2_b14": IMAGENET, "vit_b16": ([0.5] * 3, [0.5] * 3)}
UNUSED = {"clip_b16": set(), "xclip_b16": set(), "dinov2_b14": {"backbone.model.embeddings.mask_token"},
          "vit_b16": set()}


def _clip(b: int = 2) -> torch.Tensor:
    return torch.from_numpy(np.random.default_rng(0).integers(0, 256, (b, 8, 3, 224, 224), dtype=np.uint8))


def _own_preprocessing(name: str, frames: torch.Tensor) -> torch.Tensor:
    """(N, 3, H, W) normalised by the library's own preprocessing, without resize or crop."""
    spec = SPECS[name]
    flat = frames.flatten(0, 1)
    if name == "vit_b16":
        import timm

        model = timm.create_model(spec["model_id"], pretrained=False)
        cfg = timm.data.resolve_data_config({}, model=model)
        mean, std = torch.tensor(cfg["mean"]).view(1, 3, 1, 1), torch.tensor(cfg["std"]).view(1, 3, 1, 1)
        assert tuple(cfg["input_size"]) == (3, 224, 224)
        return (flat.float() / 255 - mean) / std
    from transformers import AutoImageProcessor

    processor = AutoImageProcessor.from_pretrained(spec["model_id"], revision=spec["revision"])
    images = [f.permute(1, 2, 0).numpy() for f in flat]
    return processor(images=images, do_resize=False, do_center_crop=False, return_tensors="pt")["pixel_values"]


def _reference(name: str, x: torch.Tensor, b: int) -> torch.Tensor:
    """Video feature from the library's own model, x = (B*8, 3, H, W) already normalised."""
    spec = SPECS[name]
    if name == "vit_b16":
        import timm

        model = timm.create_model(spec["model_id"], pretrained=True).eval().to(DEVICE)
        return model.forward_features(x)[:, 0].view(b, 8, -1).mean(1)
    from transformers import CLIPModel, Dinov2Model, XCLIPModel

    cls = {"clip_b16": CLIPModel, "xclip_b16": XCLIPModel, "dinov2_b14": Dinov2Model}[name]
    model = cls.from_pretrained(spec["model_id"], revision=spec["revision"], dtype=torch.float32).eval().to(DEVICE)
    if name == "clip_b16":
        tokens = model.vision_model(pixel_values=x).last_hidden_state
        return model.vision_model.post_layernorm(tokens[:, 0]).view(b, 8, -1).mean(1)
    if name == "dinov2_b14":
        return model(pixel_values=x).last_hidden_state[:, 0].view(b, 8, -1).mean(1)
    out = model.get_video_features(pixel_values=x.view(b, 8, *x.shape[1:]))
    return out.pooler_output if hasattr(out, "pooler_output") else out


def _check(name: str) -> None:
    frames = _clip()
    b = len(frames)
    backbone = build_backbone(name).eval().to(DEVICE)
    # normalisation: the checkpoint's own statistics, same tensor as the library's preprocessing
    mean, std = backbone.norm.mean.flatten().tolist(), backbone.norm.std.flatten().tolist()
    assert np.allclose(mean, EXPECTED[name][0], atol=1e-6) and np.allclose(std, EXPECTED[name][1], atol=1e-6), (mean, std)
    own = _own_preprocessing(name, frames).to(DEVICE)
    ours = backbone.norm(frames.flatten(0, 1).to(DEVICE))
    d_pre = float((own - ours).abs().max())
    assert d_pre < 1e-5, d_pre
    # forward
    with torch.no_grad():
        feat = backbone(frames.to(DEVICE))
        ref = _reference(name, ours, b)
    d_fwd = float((feat - ref).abs().max())
    print(f"{name}: preprocessing maxdiff {d_pre:.2e}, forward maxdiff {d_fwd:.2e}, feature {tuple(feat.shape)}")
    assert feat.shape == (b, SPECS[name]["dim"]) and d_fwd < 1e-4, d_fwd
    with torch.no_grad():  # clips are independent of each other
        assert float((backbone(frames[:1].to(DEVICE)) - feat[:1]).abs().max()) < 1e-3
    try:
        backbone(frames[:, :4].to(DEVICE))
    except ValueError:
        pass
    else:
        raise AssertionError("4 frames were accepted")
    del backbone, ref, own, ours, feat
    gc.collect()
    torch.cuda.empty_cache()
    _check_training(name)


def _grads(name: str, grad_checkpointing: bool):
    torch.manual_seed(0)
    backbone = build_backbone(name, grad_checkpointing)
    torch.manual_seed(1)
    model = EncoderClassifier(backbone).to(DEVICE).train()
    x = _clip().to(DEVICE)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    logits = model(x)
    torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.tensor([0.0, 1.0], device=DEVICE)).backward()
    peak = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0
    grads = {n: p.grad.detach().cpu() for n, p in model.named_parameters() if p.grad is not None}
    unused = {n for n, p in model.named_parameters() if p.grad is None}
    return model, logits.detach().cpu(), grads, unused, peak


def _grad_diffs(a: dict, b: dict) -> dict:
    """parameter name -> (relative max difference, max |a|, max |a - b|)."""
    out = {}
    for n in a:
        scale, diff = float(a[n].abs().max()), float((a[n] - b[n]).abs().max())
        out[n] = (diff / (scale + 1e-12), scale, diff)
    return out


def _check_training(name: str) -> None:
    model, logits, grads, unused, peak = _grads(name, False)
    assert unused == UNUSED[name], unused
    assert sum(1 for g in grads.values() if g.abs().any()) >= len(grads) - 2
    set_trainable(model, True)
    groups = param_groups(model, 1e-5, 1e-3, 0.05)
    assert sum(len(g["params"]) for g in groups) == len(list(model.parameters()))
    assert {n for n, _ in model.head.named_parameters()} == {"0.weight", "0.bias", "1.weight", "1.bias"}
    set_trainable(model, False)
    assert not any(p.requires_grad for p in model.backbone.parameters())
    assert all(p.requires_grad for p in model.head.parameters())
    del model
    gc.collect()
    torch.cuda.empty_cache()
    model2, logits2, grads2, unused2, peak2 = _grads(name, True)
    # The key bias adds the same amount to all attention scores of one query, so softmax ignores it and its gradient is
    # zero in exact arithmetic: what is left is rounding noise, which a relative comparison cannot judge. Require it to
    # stay at noise level and compare every other parameter.
    key_bias = {n for n in grads if n.endswith((".key.bias", ".k_proj.bias"))}
    noise = max((float(g[n].abs().max()) for n in key_bias for g in (grads, grads2)), default=0.0)
    print(f"{name}: {len(key_bias)} key-bias parameters, largest |grad| {noise:.2e}")
    assert noise < 1e-6, noise
    diffs = _grad_diffs({n: g for n, g in grads.items() if n not in key_bias}, grads2)
    worst = max(d[0] for d in diffs.values())
    print(f"{name}: checkpointing on/off logit diff {float((logits - logits2).abs().max()):.2e}, max relative grad "
          f"diff {worst:.2e}, peak VRAM {peak:.0f} -> {peak2:.0f} MiB")
    if worst >= 1e-2:  # say which parameters, how large their gradient is, and whether a plain rerun differs too
        _, _, repeat, _, _ = _grads(name, False)
        again = _grad_diffs(grads, repeat)
        for n, (rel, scale, diff) in sorted(diffs.items(), key=lambda kv: -kv[1][0])[:5]:
            print(f"  {n}: |grad| {scale:.2e}, on/off diff {diff:.2e} (rel {rel:.2e}), rerun without rel {again[n][0]:.2e}")
        print(f"  parameters above 1e-2: {sum(d[0] >= 1e-2 for d in diffs.values())} of {len(diffs)}; "
              f"rerun without checkpointing, max rel {max(d[0] for d in again.values()):.2e}")
    assert unused2 == unused and float((logits - logits2).abs().max()) < 1e-4 and worst < 1e-2
    if torch.cuda.is_available():
        assert peak2 < 0.9 * peak, "gradient checkpointing did not reduce the peak memory"
    del model2
    gc.collect()
    torch.cuda.empty_cache()


def test_clip_b16():
    _check("clip_b16")


def test_xclip_b16():
    _check("xclip_b16")


def test_dinov2_b14():
    _check("dinov2_b14")


def test_vit_b16():
    _check("vit_b16")


if __name__ == "__main__":  # python tests/test_encsel_models.py vit_b16 ...   (only these encoders)
    import sys

    for encoder in sys.argv[1:]:
        _check(encoder)
        print("PASS", encoder)
