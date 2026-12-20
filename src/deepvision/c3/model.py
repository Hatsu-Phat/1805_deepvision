"""Frozen token encoder and the C3 head (c3_protocol §2; ablation flags §5).

TokenEncoder: uint8 frames (B, T, 3, 224, 224) RGB -> patch tokens of every frame after the encoder's final LayerNorm
(timm ViT: forward_features, which ends with `norm`; CLIP: last_hidden_state passed through `post_layernorm`, the
LayerNorm CLIP applies to its CLS), prefix tokens dropped, 14 x 14 grid averaged 2 x 2 -> (B, T, 49, 768). Mean / std
come from the checkpoint's own config (timm resolve_data_config / CLIP preprocessor_config.json); frames are already
224 x 224 (C2 v3), so there is no resize or crop.

C3Head(tok (B, T, 49, 768), dct (B, T, 49, 126)) -> {"logit": (B,), "branch": {r: (B,)}}:
  stem   Linear 768 -> 256 + LayerNorm, then x + DWConv3x3(LN(x)) on the 7 x 7 grid       (shared by S and T)
  S      per frame [CLS_S + 49 tokens] + learned 2D pos -> 2 pre-LN blocks -> CLS, mean over frames
  T      per grid cell [CLS_T + T tokens] + learned time pos (T <= 16) -> 2 blocks -> CLS, mean over 49 cells
  F      Linear 126 -> 256 + LN -> own residual DWConv -> per frame like S (own weights) -> mean over frames
  G      (approved 20/12) encoder CLS, mean over frames -> the frozen probe's head: standardise with training statistics
         -> Linear 768 -> 512, GELU, dropout 0.5 -> Linear 512 -> 1. Its input travels as the 50th token of tok.
  logit_r = Linear(LN(z_r)) (S, T, F); logit = sum_r softmax(w)_r logit_r, w in R^|branches| initialised to 0
Blocks: 4 heads, FFN 512 (GELU), dropout 0.1 after attention and in the FFN, attention-weight dropout 0.
Flags: branches (A1-A6, B0-B4), mixer "dw" | "conv" | "none" (A10). A11 (DCT shift) is a property of the DCT input.
"""
from __future__ import annotations

import json

import torch
import torch.nn.functional as F
from torch import nn

from ..features.encoders import Normalize
from ..features.heads import Standardize

GRID_IN, GRID = 14, 7
TOKENS = GRID * GRID
MAX_FRAMES = 16
SPECS = {
    "vit_b16": {"model_id": "vit_base_patch16_224.augreg_in21k_ft_in1k", "revision": None, "dim": 768},
    "clip_b16": {"model_id": "openai/clip-vit-base-patch16", "revision": "57c216476eefef5ab752ec549e440a49ae4ae5f3",
                 "dim": 768},
}
DEFAULTS = {"dim": 256, "layers": 2, "heads": 4, "ffn": 512, "dropout": 0.1, "attn_dropout": 0.0,
            "branches": ["S", "T", "F"], "mixer": "dw", "in_dim": 768, "dct_dim": 126}
G_DEFAULTS = {"g_hidden": 512, "g_dropout": 0.5}  # = encsel.probe CFG; stored in the config of heads with G only


# ------------------------------------------------------------------------------------------------ encoder
def pool_tokens(tokens: torch.Tensor) -> torch.Tensor:
    """(N, 196, D) patch tokens in row-major 14 x 14 order -> (N, 49, D), 2 x 2 average."""
    n, l, d = tokens.shape
    if l != GRID_IN * GRID_IN:
        raise ValueError(f"expected {GRID_IN * GRID_IN} patch tokens, got {l}")
    x = tokens.transpose(1, 2).reshape(n, d, GRID_IN, GRID_IN)
    return F.avg_pool2d(x, 2).flatten(2).transpose(1, 2)


def encoder_stats(name: str, model=None) -> tuple[list[float], list[float]]:
    """Mean / std read from the checkpoint's own configuration (never typed in)."""
    if name == "vit_b16":
        import timm.data

        cfg = timm.data.resolve_data_config({}, model=model)
        return list(cfg["mean"]), list(cfg["std"])
    from ..encsel.models import preprocessor_stats

    return preprocessor_stats(SPECS[name]["model_id"], SPECS[name]["revision"])


class TokenEncoder(nn.Module):
    """Frozen encoder in eval mode; no parameter requires grad."""

    def __init__(self, name: str, model: nn.Module, mean, std):
        super().__init__()
        self.name, self.model = name, model
        self.norm = Normalize(mean, std)
        self.dim = SPECS[name]["dim"]
        self.info = {"encoder": name, **SPECS[name], "mean": [float(m) for m in mean], "std": [float(s) for s in std],
                     "tokens": "patch tokens after the final LayerNorm, prefix dropped, 2x2 avg -> 49"}
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):  # stays in eval mode whatever the caller asks
        return super().train(False)

    def all_tokens(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """normalised (N, 3, 224, 224) -> patch tokens (N, 196, D), CLS (N, D); both after the final LayerNorm."""
        if self.name == "vit_b16":
            out = self.model.forward_features(x)
            return out[:, self.model.num_prefix_tokens:], out[:, 0]
        out = self.model.post_layernorm(self.model(pixel_values=x).last_hidden_state)
        return out[:, 1:], out[:, 0]

    def patch_tokens(self, x: torch.Tensor) -> torch.Tensor:
        return self.all_tokens(x)[0]

    @torch.no_grad()
    def forward(self, frames: torch.Tensor, with_cls: bool = False) -> torch.Tensor:
        """uint8 (B, T, 3, 224, 224) -> (B, T, 49, D), or (B, T, 50, D) with the CLS last; encoder's compute dtype."""
        b, t = frames.shape[:2]
        patch, cls = self.all_tokens(self.norm(frames.flatten(0, 1)))
        tok = pool_tokens(patch)
        if with_cls:
            tok = torch.cat([tok, cls[:, None].to(tok.dtype)], 1)
        return tok.view(b, t, tok.shape[1], -1)


PRECISIONS = ("fp32", "bf16")


def encode(enc: "TokenEncoder", x: torch.Tensor, precision: str, with_cls: bool = False) -> torch.Tensor:
    """Frozen tokens in fp32 compute or bf16 autocast (R0 GPU 17/12: bf16 vs fp32 tokens rel. L2 0.026, worst token
    cosine 0.896 -> fp32 is the default; caching is bound by Drive streaming and JPEG decoding, not the encoder)."""
    if precision not in PRECISIONS:
        raise ValueError(f"precision {precision!r}")
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=precision == "bf16" and x.device.type == "cuda"):
        return (enc(x, with_cls=True) if with_cls else enc(x)).float()


def cache_precision(cache_dir) -> str:
    """Encoder precision of a token cache (<cache>/<encoder>/encoder.json); caches of before 18/12 were bf16."""
    from pathlib import Path

    f = Path(cache_dir) / "encoder.json"
    if not f.exists():
        return "unknown"
    info = json.loads(f.read_text(encoding="utf-8"))
    return info.get("precision") or ("bf16" if info.get("amp") == "bf16" else "fp32")


def build_encoder(name: str) -> TokenEncoder:
    if name == "vit_b16":
        import timm

        model = timm.create_model(SPECS[name]["model_id"], pretrained=True, num_classes=0)
        mean, std = encoder_stats(name, model)
        enc = TokenEncoder(name, model, mean, std)
        enc.info["library"] = f"timm {timm.__version__}"
    elif name == "clip_b16":
        import transformers
        from transformers import CLIPVisionModel

        full = CLIPVisionModel.from_pretrained(SPECS[name]["model_id"], revision=SPECS[name]["revision"],
                                               dtype=torch.float32)
        mean, std = encoder_stats(name)
        # transformers 5.8 (server) wraps the tower in .vision_model; newer releases (5.27, laptop) flatten it
        enc = TokenEncoder(name, getattr(full, "vision_model", full), mean, std)
        enc.info["library"] = f"transformers {transformers.__version__}"
    else:
        raise ValueError(f"unknown encoder {name!r}")
    return enc


def param_hash(module: nn.Module) -> str:
    import hashlib

    h = hashlib.sha1()
    for k, v in sorted(module.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().float().numpy().tobytes())
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ head
class Block(nn.Module):
    """Pre-LN transformer block."""

    def __init__(self, d: int, heads: int, ffn: int, dropout: float, attn_dropout: float):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=attn_dropout, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(d, ffn), nn.GELU(), nn.Dropout(dropout), nn.Linear(ffn, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.ln1(x)
        x = x + self.drop(self.attn(h, h, h, need_weights=False)[0])
        return x + self.drop(self.ffn(self.ln2(x)))


class Mixer(nn.Module):
    """x + Conv3x3(LN(x)) on the 7 x 7 grid of every frame; "dw" depthwise, "conv" full, "none" identity (A10)."""

    def __init__(self, d: int, kind: str):
        super().__init__()
        if kind not in ("dw", "conv", "none"):
            raise ValueError(f"mixer {kind!r}")
        self.kind = kind
        if kind != "none":
            self.ln = nn.LayerNorm(d)
            self.conv = nn.Conv2d(d, d, 3, padding=1, groups=d if kind == "dw" else 1)

    def forward(self, x):  # (N, 49, d)
        if self.kind == "none":
            return x
        n, l, d = x.shape
        h = self.ln(x).transpose(1, 2).reshape(n, d, GRID, GRID)
        return x + self.conv(h).flatten(2).transpose(1, 2)


class SeqBranch(nn.Module):
    """[CLS + L tokens] + learned positions -> blocks -> CLS."""

    def __init__(self, cfg: dict, max_len: int):
        super().__init__()
        d = cfg["dim"]
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.zeros(1, max_len + 1, d))
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList(Block(d, cfg["heads"], cfg["ffn"], cfg["dropout"], cfg["attn_dropout"])
                                    for _ in range(cfg["layers"]))

    def forward(self, x):  # (N, L, d) -> (N, d)
        n, l, _ = x.shape
        x = torch.cat([self.cls.expand(n, -1, -1), x], 1) + self.pos[:, :l + 1]
        for blk in self.blocks:
            x = blk(x)
        return x[:, 0]


class Stem(nn.Module):
    def __init__(self, in_dim: int, d: int, mixer: str):
        super().__init__()
        self.proj, self.ln, self.mix = nn.Linear(in_dim, d), nn.LayerNorm(d), Mixer(d, mixer)

    def forward(self, x):  # (B, T, 49, in) -> (B, T, 49, d)
        b, t = x.shape[:2]
        return self.mix(self.ln(self.proj(x.flatten(0, 1)))).view(b, t, TOKENS, -1)


class C3Head(nn.Module):
    def __init__(self, **overrides):
        super().__init__()
        cfg = DEFAULTS | overrides
        self.branches = list(cfg["branches"])
        if "G" in self.branches:
            cfg = G_DEFAULTS | cfg
        self.cfg = cfg
        if not self.branches or set(self.branches) - {"S", "T", "F", "G"}:
            raise ValueError(f"branches {self.branches}")
        d = cfg["dim"]
        if {"S", "T"} & set(self.branches):
            self.stem = Stem(cfg["in_dim"], d, cfg["mixer"])
        if "S" in self.branches:
            self.s = SeqBranch(cfg, TOKENS)
        if "T" in self.branches:
            self.t = SeqBranch(cfg, MAX_FRAMES)
        if "F" in self.branches:
            self.f_stem = Stem(cfg["dct_dim"], d, cfg["mixer"])
            self.f = SeqBranch(cfg, TOKENS)
        if "G" in self.branches:
            self.g_std = Standardize(torch.zeros(cfg["in_dim"]), torch.ones(cfg["in_dim"]))
            self.g = nn.Sequential(nn.Linear(cfg["in_dim"], cfg["g_hidden"]), nn.GELU(), nn.Dropout(cfg["g_dropout"]))
        self.out = nn.ModuleDict({r: nn.Linear(cfg["g_hidden"], 1) if r == "G" else
                                  nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1)) for r in self.branches})
        self.w = nn.Parameter(torch.zeros(len(self.branches)))

    # per-unit outputs (used by the mask tests)
    def s_frames(self, h):  # (B, T, 49, d) -> (B, T, d)
        b, t = h.shape[:2]
        return self.s(h.flatten(0, 1)).view(b, t, -1)

    def t_cells(self, h):  # (B, T, 49, d) -> (B, 49, d)
        b, t = h.shape[:2]
        if t > MAX_FRAMES:
            raise ValueError(f"at most {MAX_FRAMES} frames")
        return self.t(h.permute(0, 2, 1, 3).reshape(b * TOKENS, t, -1)).view(b, TOKENS, -1)

    def f_frames(self, dct):
        g = self.f_stem(dct)
        b, t = g.shape[:2]
        return self.f(g.flatten(0, 1)).view(b, t, -1)

    def set_g_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        """Mean / std of the video-level CLS over the training videos (buffers: saved with the head)."""
        self.g_std = Standardize(mean, std).to(self.w.device)

    def forward(self, tok: torch.Tensor | None, dct: torch.Tensor | None, only=None) -> dict:
        """only: compute just these branches (pair term of one branch: its pair needs nothing else); the fused
        logit is then None. Same values as the full forward for the branches computed."""
        todo = list(self.branches) if only is None else [r for r in self.branches if r in set(only)]
        if only is not None and set(only) - set(self.branches):
            raise ValueError(f"branches {sorted(set(only) - set(self.branches))} not in the head")
        z = {}
        if "G" in todo:
            if tok.shape[2] != TOKENS + 1:
                raise ValueError(f"branch G needs {TOKENS + 1} tokens (CLS last), got {tok.shape[2]}")
            z["G"] = self.g(self.g_std(tok[:, :, TOKENS].float().mean(1)))
        if tok is not None:
            tok = tok[:, :, :TOKENS]  # S and T never see the CLS
        if {"S", "T"} & set(todo):
            h = self.stem(tok.float())
            if "S" in todo:
                z["S"] = self.s_frames(h).mean(1)
            if "T" in todo:
                z["T"] = self.t_cells(h).mean(1)
        if "F" in todo:
            z["F"] = self.f_frames(dct.float()).mean(1)
        branch = {r: self.out[r](z[r]).squeeze(-1) for r in todo}
        if len(todo) < len(self.branches):
            return {"logit": None, "branch": branch}
        weights = torch.softmax(self.w, 0)
        logit = sum(weights[i] * branch[r] for i, r in enumerate(self.branches))
        return {"logit": logit, "branch": branch}


def block_params(head: C3Head) -> dict[str, int]:
    """Parameter count of every block (R0 table)."""
    out = {}
    for name, mod in head.named_children():
        out[name] = sum(p.numel() for p in mod.parameters())
    out["w"] = head.w.numel()
    out["total"] = sum(p.numel() for p in head.parameters())
    return out


def describe(head: C3Head, t: int = 16) -> str:
    """Shapes of every stage for one clip, printed from the built model (R0 §7.1)."""
    tok, dct = torch.zeros(1, t, TOKENS + ("G" in head.branches), head.cfg["in_dim"]), torch.zeros(1, t, TOKENS, head.cfg["dct_dim"])
    lines = [f"config {json.dumps(head.cfg)}", f"input tok {tuple(tok.shape)} dct {tuple(dct.shape)}"]
    head.eval()
    with torch.no_grad():
        if hasattr(head, "stem"):
            h = head.stem(tok[:, :, :TOKENS])
            lines.append(f"stem -> {tuple(h.shape)}")
            if "S" in head.branches:
                lines.append(f"S per frame CLS {tuple(head.s_frames(h).shape)} -> mean over frames")
            if "T" in head.branches:
                lines.append(f"T per cell CLS {tuple(head.t_cells(h).shape)} -> mean over 49 cells")
        if "F" in head.branches:
            lines.append(f"F stem -> {tuple(head.f_stem(dct).shape)}, per frame CLS {tuple(head.f_frames(dct).shape)}")
        if "G" in head.branches:
            lines.append(f"G mean CLS (1, {head.cfg['in_dim']}) -> {tuple(head.g(head.g_std(tok[:, :, TOKENS].mean(1))).shape)}")
        out = head(tok, dct)
    lines.append(f"logit {tuple(out['logit'].shape)}; branch logits {list(out['branch'])}; "
                 f"weights softmax({head.w.detach().tolist()})")
    lines.append(f"parameters per block {json.dumps(block_params(head))}")
    return "\n".join(lines)
