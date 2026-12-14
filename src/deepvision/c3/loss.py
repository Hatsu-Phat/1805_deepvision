"""C3 loss (c3_protocol §3):

    L = BCE(logit, y) + beta * mean_r BCE(logit_r, y) + sum_r lambda * MSE(logit_r(orig), logit_r(variant_r))

inv = "branch" (A0): branch r is compared on its own pair (variant drawn from the pool of r, see data.PAIR_POOLS);
inv = "fused"  (A8): one pair per clip (variant from the union of the pools), MSE on the fused logit only;
inv = "none"   (A7, lambda = 0): no pair term.
The MSE is averaged over the clips of the batch that have a pair (mask); both sides receive gradient.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

DEFAULTS = {"beta": 0.5, "lam": 0.3, "inv": "branch"}


def masked_mse(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if not bool(mask.any()):
        return a.sum() * 0.0
    return ((a - b)[mask] ** 2).mean()


def c3_loss(head, tok, dct, y, pairs: dict | None, cfg: dict) -> tuple[torch.Tensor, dict]:
    """pairs: {branch r or "fused": (tok_v, dct_v, mask)} with tok_v / dct_v aligned to the batch (rows without a pair
    hold anything, mask False). Returns (loss, parts as floats)."""
    cfg = DEFAULTS | cfg
    out = head(tok, dct)
    y = y.float()
    bce = F.binary_cross_entropy_with_logits(out["logit"].float(), y)
    branch = torch.stack([F.binary_cross_entropy_with_logits(v.float(), y) for v in out["branch"].values()]).mean()
    loss = bce + cfg["beta"] * branch
    parts = {"bce": float(bce.detach()), "bce_branch": float(branch.detach())}
    if cfg["inv"] != "none" and cfg["lam"] > 0 and pairs:
        if cfg["inv"] == "branch":
            for r in head.branches:
                if r not in pairs:
                    continue
                tv, dv, mask = pairs[r]
                ov = head(tv, dv)
                mse = masked_mse(out["branch"][r].float(), ov["branch"][r].float(), mask)
                loss = loss + cfg["lam"] * mse
                parts[f"mse_{r}"] = float(mse.detach())
        elif cfg["inv"] == "fused":
            tv, dv, mask = pairs["fused"]
            ov = head(tv, dv)
            mse = masked_mse(out["logit"].float(), ov["logit"].float(), mask)
            loss = loss + cfg["lam"] * mse
            parts["mse_fused"] = float(mse.detach())
        else:
            raise ValueError(f"inv {cfg['inv']!r}")
    parts["loss"] = float(loss.detach())
    return loss, parts
