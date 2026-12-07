"""The four base encoders behind one interface (PROTOCOL §7.3).

    backbone = build_backbone("clip_b16")          # frames uint8 (B, 8, 3, 224, 224) RGB -> (B, D) video feature
    model = EncoderClassifier(backbone)            # LayerNorm(D) -> Linear(D, 1), logit of "fake"

Video feature: CLS of every frame (after the encoder's own final LayerNorm, before any projection) averaged over the
8 frames; X-CLIP gives its video embedding after the multi-frame integration transformer (MIT) instead, as in
features.encoders.XClipEncoder. Frames are already 224 x 224 (C2 v3 clips): no resize or crop, only the mean / std
of each checkpoint's own preprocessor config.
"""
from __future__ import annotations

import json

import torch
from torch import nn

from ..features.encoders import Normalize, _pooled

NUM_FRAMES = 8
SPECS = {
    "clip_b16": {"model_id": "openai/clip-vit-base-patch16", "revision": "57c216476eefef5ab752ec549e440a49ae4ae5f3",
                 "dim": 768, "output": "CLS after post_layernorm, mean over 8 frames"},
    "xclip_b16": {"model_id": "microsoft/xclip-base-patch16", "revision": "d6184e3fd8780d04c85d0f1eabe5f94bf44d98f6",
                  "dim": 512, "output": "video embedding after MIT"},
    "dinov2_b14": {"model_id": "facebook/dinov2-base", "revision": "f9e44c814b77203eaa57a6bdbbd535f21ede1415",
                   "dim": 768, "output": "CLS after final LayerNorm, mean over 8 frames"},
    "vit_b16": {"model_id": "vit_base_patch16_224.augreg_in21k_ft_in1k", "revision": None,
                "dim": 768, "output": "CLS after final LayerNorm, mean over 8 frames"},
}


def preprocessor_stats(model_id: str, revision: str | None) -> tuple[list[float], list[float]]:
    from huggingface_hub import hf_hub_download

    with open(hf_hub_download(model_id, "preprocessor_config.json", revision=revision), encoding="utf-8") as f:
        pre = json.load(f)
    return pre["image_mean"], pre["image_std"]


class Backbone(nn.Module):
    """frames uint8 (B, 8, 3, H, W) -> float (B, dim)."""

    def __init__(self, mean, std, dim: int):
        super().__init__()
        self.norm = Normalize(mean, std)
        self.dim = dim
        self.info: dict = {}

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        if frames.ndim != 5 or frames.shape[1] != NUM_FRAMES:
            raise ValueError(f"expected (B, {NUM_FRAMES}, 3, H, W), got {tuple(frames.shape)}")
        b, t = frames.shape[:2]
        return self.encode(self.norm(frames.flatten(0, 1)), b, t)

    def encode(self, x: torch.Tensor, b: int, t: int) -> torch.Tensor:
        raise NotImplementedError


class FrameMean(Backbone):
    """Image encoder applied to each frame; the CLS vectors are averaged. kind: "hf" | "timm"."""

    def __init__(self, model: nn.Module, kind: str, mean, std, dim: int):
        super().__init__(mean, std, dim)
        self.model, self.kind = model, kind

    def frame_cls(self, x: torch.Tensor) -> torch.Tensor:
        return _pooled(self.model(pixel_values=x)) if self.kind == "hf" else self.model(x)

    def encode(self, x, b, t):
        return self.frame_cls(x).view(b, t, -1).float().mean(1)


class XClipVideo(Backbone):
    def __init__(self, vision: nn.Module, projection: nn.Module, mit: nn.Module, mean, std, dim: int):
        super().__init__(mean, std, dim)
        self.vision, self.projection, self.mit = vision, projection, mit

    def encode(self, x, b, t):
        per_frame = self.projection(_pooled(self.vision(pixel_values=x))).view(b, t, -1)
        return _pooled(self.mit(per_frame)).float()


def build_backbone(name: str, grad_checkpointing: bool = False) -> Backbone:
    spec = SPECS[name]
    model_id, revision = spec["model_id"], spec["revision"]
    if name == "vit_b16":
        import timm

        model = timm.create_model(model_id, pretrained=True, num_classes=0)
        if grad_checkpointing:
            model.set_grad_checkpointing(True)
        cfg = model.pretrained_cfg
        mean, std = cfg["mean"], cfg["std"]
        backbone = FrameMean(model, "timm", mean, std, model.num_features)
        library = f"timm {timm.__version__}"
    else:
        import transformers
        from transformers import CLIPModel, Dinov2Model, XCLIPModel

        cls = {"clip_b16": CLIPModel, "xclip_b16": XCLIPModel, "dinov2_b14": Dinov2Model}[name]
        full = cls.from_pretrained(model_id, revision=revision, dtype=torch.float32)
        if grad_checkpointing:
            full.gradient_checkpointing_enable()  # active in train() mode only; the flags stay on the sub-modules
        mean, std = preprocessor_stats(model_id, revision)
        if name == "clip_b16":
            backbone = FrameMean(full.vision_model, "hf", mean, std, full.config.vision_config.hidden_size)
        elif name == "dinov2_b14":
            backbone = FrameMean(full, "hf", mean, std, full.config.hidden_size)
        else:
            if full.config.vision_config.num_frames != NUM_FRAMES:
                raise ValueError(f"{model_id} expects {full.config.vision_config.num_frames} frames")
            backbone = XClipVideo(full.vision_model, full.visual_projection, full.mit, mean, std,
                                  full.config.projection_dim)
        library = f"transformers {transformers.__version__}"
    if backbone.dim != spec["dim"]:
        raise ValueError(f"{name}: feature dimension {backbone.dim}, expected {spec['dim']}")
    backbone.float()
    backbone.info = {"encoder": name, "library": library, "model_id": model_id, "revision": revision,
                     "mean": [float(m) for m in mean], "std": [float(s) for s in std], "dim": backbone.dim,
                     "output": spec["output"], "grad_checkpointing": grad_checkpointing}
    return backbone


class EncoderClassifier(nn.Module):
    """backbone -> LayerNorm -> Linear(1); the same head for all four encoders."""

    def __init__(self, backbone: Backbone):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Sequential(nn.LayerNorm(backbone.dim), nn.Linear(backbone.dim, 1))

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(frames)).flatten()


def set_trainable(model: EncoderClassifier, backbone: bool) -> None:
    for p in model.backbone.parameters():
        p.requires_grad_(backbone)
    for p in model.head.parameters():
        p.requires_grad_(True)


def param_groups(model: EncoderClassifier, lr_backbone: float, lr_head: float, weight_decay: float) -> list[dict]:
    """Two groups (pretrained weights, new head); the same weight decay on every parameter."""
    groups = [("backbone", model.backbone, lr_backbone), ("head", model.head, lr_head)]
    return [{"name": n, "params": [p for p in m.parameters() if p.requires_grad], "lr": lr, "base_lr": lr,
             "weight_decay": weight_decay} for n, m, lr in groups if any(p.requires_grad for p in m.parameters())]


def count_params(module: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only)


def hflip_where(frames: torch.Tensor, flips) -> torch.Tensor:
    """Mirror left-right the clips (B, T, 3, H, W) whose flag is True: the same flip for all frames of a clip."""
    mask = torch.as_tensor(flips, device=frames.device, dtype=torch.bool).view(-1, 1, 1, 1, 1)
    return torch.where(mask, frames.flip(-1), frames)
