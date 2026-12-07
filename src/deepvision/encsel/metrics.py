"""Metrics of the encoder selection (no torch).

mAUROC (main number) = unweighted mean over fake generators of AUROC(that generator vs all reals of the set).
The other numbers follow reports/baselines_c2v3/metrics_ext.py in the workspace: TPR at 5 % FPR (threshold = 95th
percentile of the set's real scores), balanced accuracy at the validation threshold, normalised AP and the
"balanced" per-generator metrics (n = min(fakes, reals), picked by sha1 of "<generator>/<key>").
bacc_threshold, intervention_gate and epoch_control are the rules of the baseline runs (ported from
baselines/bl_common.py, branch feature/bl-tscnet-restrav, commit 4add17b).
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import pandas as pd

from ..eval.metrics import auroc, average_precision, bootstrap_auroc_ci

GATE_AUROC = 0.05
GATE_DFPR = 0.05


def per_generator_auroc(df: pd.DataFrame) -> dict[str, float]:
    """df: generator, label (1 = fake), score. Every fake generator against all reals of the table."""
    real = df.loc[df["label"] == 0, "score"].to_numpy()
    out = {}
    for gen, part in df[df["label"] == 1].groupby("generator"):
        s = part["score"].to_numpy()
        out[str(gen)] = auroc(np.r_[np.ones(len(s)), np.zeros(len(real))], np.r_[s, real])
    return out


def mauroc(df: pd.DataFrame) -> float:
    per = per_generator_auroc(df)
    return float(np.mean(list(per.values()))) if per else float("nan")


def bacc_threshold(y, s, grid: int = 201) -> float:
    """Score threshold maximizing balanced accuracy on the validation videos (ties -> the middle one)."""
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=np.float64)
    cand = np.unique(np.quantile(s, np.linspace(0, 1, grid)))
    best, ts = -1.0, []
    for t in cand:
        p = s >= t
        b = 0.5 * (p[y == 1].mean() + (~p[y == 0]).mean())
        if b > best + 1e-12:
            best, ts = b, [t]
        elif abs(b - best) <= 1e-12:
            ts.append(t)
    return float(ts[len(ts) // 2])


def at_threshold(y, s, t: float) -> dict:
    y = np.asarray(y)
    pred = np.asarray(s, float) >= t
    tp, fp = (pred & (y == 1)).sum(), (pred & (y == 0)).sum()
    fn, tn = (~pred & (y == 1)).sum(), (~pred & (y == 0)).sum()
    rec, tnr = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    return {"rec": float(rec), "tnr": float(tnr), "f1": float(2 * prec * rec / max(prec + rec, 1e-12)),
            "acc": float((tp + tn) / len(y)), "bacc": float((rec + tnr) / 2)}


def _rank(gen: str, key: str) -> str:
    return hashlib.sha1(f"{gen}/{key}".encode()).hexdigest()


def summary(df: pd.DataFrame, threshold: float, n_boot: int = 0) -> dict:
    """df: key, generator, label, score (fake probability). threshold: chosen on the validation videos."""
    y, s = df["label"].to_numpy(), df["score"].to_numpy(np.float64)
    real = df[df["label"] == 0]
    rs = real["score"].to_numpy(np.float64)
    per = per_generator_auroc(df)
    if not per or not len(rs):
        raise ValueError("both real and fake videos are needed")
    pi = float(y.mean())
    ap = average_precision(y, s)
    t95 = float(np.quantile(rs, 0.95))
    out = {"n": int(len(df)), "n_real": int(len(rs)), "n_gen": len(per), "auroc": auroc(y, s),
           "mauroc": float(np.mean(list(per.values()))), "worst": float(min(per.values())),
           "worst_gen": min(per, key=per.get), "n_below_0.5": int(sum(v < 0.5 for v in per.values())),
           "tpr_at_fpr5": float((s[y == 1] > t95).mean()), "threshold": float(threshold),
           "bacc": at_threshold(y, s, threshold)["bacc"], "ap": ap, "pi_fake": pi,
           "ap_norm": float((ap - pi) / (1 - pi)), "per_generator": per}
    keys = df["key"].astype(str)
    real_keys = real["key"].astype(str).tolist()
    bal: dict[str, list[float]] = {k: [] for k in ("ap", "f1", "rec", "acc", "acc05")}
    for gen in per:
        mask = (df["label"] == 1) & (df["generator"] == gen)
        fake = sorted(zip(keys[mask], df.loc[mask, "score"]), key=lambda r: _rank(gen, r[0]))
        reals = sorted(zip(real_keys, rs), key=lambda r: _rank(gen, r[0]))
        n = min(len(fake), len(reals))
        yy = np.r_[np.ones(n), np.zeros(n)]
        ss = np.r_[[r[1] for r in fake[:n]], [r[1] for r in reals[:n]]]
        m = at_threshold(yy, ss, threshold)
        bal["ap"].append(average_precision(yy, ss))
        bal["f1"].append(m["f1"])
        bal["rec"].append(m["rec"])
        bal["acc"].append(m["acc"])
        bal["acc05"].append(at_threshold(yy, ss, 0.5)["acc"])
    out |= {f"bal_{k}": float(np.mean(v)) for k, v in bal.items()}
    if n_boot:
        out["auroc_ci"] = list(bootstrap_auroc_ci(y, s, n_boot=n_boot))
    return out


def intervention_gate(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """df: video_id, generator "<source>@<variant>", score, all real. For every variant, over the videos present in
    both: AUROC(variant = positive vs @orig) and FPR(variant) - FPR(@orig). PASS when |AUROC - 0.5| <= 0.05 and
    |dFPR| <= 0.05 (c2_protocol §4)."""
    variant = df["generator"].str.split("@").str[-1]
    base = df[variant == "orig"].set_index("video_id")["score"]
    rows = []
    for v in sorted(set(variant) - {"orig"}):
        part = df[variant == v].set_index("video_id")["score"]
        ids = base.index.intersection(part.index)
        a, b = base.loc[ids].to_numpy(), part.loc[ids].to_numpy()
        au = auroc(np.r_[np.zeros(len(a)), np.ones(len(b))], np.r_[a, b])
        d_fpr = float((b >= threshold).mean() - (a >= threshold).mean())
        rows.append({"variant": v, "n_pairs": len(ids), "auroc_vs_orig": au, "delta_fpr": d_fpr,
                     "pass": bool(abs(au - 0.5) <= GATE_AUROC and abs(d_fpr) <= GATE_DFPR)})
    return pd.DataFrame(rows)


def evaluate_set(name: str, df: pd.DataFrame, threshold: float, n_boot: int = 1000) -> dict:
    """Metrics of one scored set; the intervention set gives the gate table instead."""
    if name.endswith("_int"):
        g = intervention_gate(df, threshold)
        return {"threshold": float(threshold), "gate": g.to_dict("records"), "gate_pass": bool(g["pass"].all())}
    return summary(df, threshold, n_boot)


def dump_json(obj, path) -> None:
    def default(o):
        if isinstance(o, (np.floating, np.integer, np.bool_)):
            return o.item()
        raise TypeError(type(o))

    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=default), encoding="utf-8")
    os.replace(tmp, path)


def epoch_control(epoch: int, best_epoch: int, max_epochs: int, patience: int = 5,
                  min_epochs: int = 10) -> tuple[bool, int]:
    """PROTOCOL §3b, called after the validation of `epoch` (1-based). Returns (stop, max_epochs).
    Stop when `patience` epochs passed without any gain and at least `min_epochs` ran. A run that reaches
    max_epochs while it still gained within the last `patience` epochs is extended by 50 %."""
    stale = epoch - best_epoch
    if epoch >= min_epochs and stale >= patience:
        return True, max_epochs
    if epoch < max_epochs:
        return False, max_epochs
    if stale < patience and max_epochs >= min_epochs:
        return False, max_epochs + max(max_epochs // 2, 1)
    return True, max_epochs
