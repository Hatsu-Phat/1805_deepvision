"""C3 loss (c3_protocol §3):

    L = BCE(logit, y) + beta * mean_r BCE(logit_r, y) + sum_r lambda * MSE(logit_r(orig), logit_r(variant_r))

inv = "branch" (A0): branch r is compared on its own pair (variant drawn from the pool of r, see data.PAIR_POOLS);
inv = "fused"  (A8): one pair per clip (variant from the union of the pools), MSE on the fused logit only;
inv = "none"   (A7, lambda = 0): no pair term.
The MSE is averaged over the clips of the batch that have a pair (mask); both sides receive gradient, unless
pair_stopgrad (extended ablation, off by default: the original side is a constant target).
Pair balance (R0-C1 review 16/12, on by default): a pair tuple may carry row weights w (4th element, from
data.PairSampler: generator weights among fakes); the MSE is then the mean over the labels present in the pairs of the
batch of sum(w * se) / sum(w) within the label, so real and fake pairs count one half each.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

DEFAULTS = {"beta": 0.5, "lam": 0.3, "inv": "branch", "pair_balance": True, "pair_stopgrad": False}


def masked_mse(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if not bool(mask.any()):
        return a.sum() * 0.0
    return ((a - b)[mask] ** 2).mean()


def pair_mse(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor, w: torch.Tensor | None, y: torch.Tensor,
             balance: bool) -> torch.Tensor:
    """Pair term of one pool: plain masked mean, or (balance) label-balanced weighted mean."""
    if not balance:
        return masked_mse(a, b, mask)
    if not bool(mask.any()):
        return a.sum() * 0.0
    w = mask.float() if w is None else w.float() * mask.float()
    se = (a - b) ** 2
    terms = [(w[m] * se[m]).sum() / w[m].sum() for m in (mask & (y < 0.5), mask & (y > 0.5)) if float(w[m].sum()) > 0]
    if not terms:
        return a.sum() * 0.0
    return torch.stack(terms).mean()


def _unpack(pair: tuple) -> tuple:
    return (*pair, None) if len(pair) == 3 else tuple(pair)


def _side(logit: torch.Tensor, cfg: dict) -> torch.Tensor:
    """Original side of the pair: a constant target under pair_stopgrad."""
    return logit.float().detach() if cfg["pair_stopgrad"] else logit.float()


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
                tv, dv, mask, w = _unpack(pairs[r])
                ov = head(tv, dv, only=[r])  # the pair of branch r needs only branch r (3x less activation memory)
                mse = pair_mse(_side(out["branch"][r], cfg), ov["branch"][r].float(), mask, w, y, cfg["pair_balance"])
                loss = loss + cfg["lam"] * mse
                parts[f"mse_{r}"] = float(mse.detach())
        elif cfg["inv"] == "fused":
            tv, dv, mask, w = _unpack(pairs["fused"])
            ov = head(tv, dv)
            mse = pair_mse(_side(out["logit"], cfg), ov["logit"].float(), mask, w, y, cfg["pair_balance"])
            loss = loss + cfg["lam"] * mse
            parts["mse_fused"] = float(mse.detach())
        else:
            raise ValueError(f"inv {cfg['inv']!r}")
    parts["loss"] = float(loss.detach())
    return loss, parts
