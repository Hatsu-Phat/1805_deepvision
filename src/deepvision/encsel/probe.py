"""Step 1: heads on the frozen features of extract.py (Phase 2 heads of features/heads.py).

Heads: "linear" (logistic regression) and "mlp" (Linear(D, 512) - GELU - Dropout(0.5) - Linear), inputs
standardized with train statistics. Training as in Phase 2 on ViF (AdamW lr 1e-3, wd 1e-4, batch 256, 100 warmup
steps, class-balanced draws, no AMP), but the checkpoint is picked on the VALIDATION videos of the training set
(never on test) and the number of epochs follows PROTOCOL §3b (max 100, min 10, patience 5, +50 % if still gaining).
train "vif":   vif_train minus the 10 % name-hash split, validated on that split
train "aigvd": aigvd_train, validated on aigvd_val

    python -m deepvision.encsel.probe --train-on vif
Runs <runs>/encsel_probe_<train>_<encoder>_<head>_s<seed>/{head.pt, final.json, predictions_<set>.csv}.
A finished run only scores the sets that were not available before (no retraining).
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..features.heads import build_head, feature_stats
from ..train.loop import EpochSampler, cosine_schedule
from ..train.run import set_seed
from . import ENCODERS
from .data import VAL_FRAC, set_index
from .extract import check_complete, load_features
from .metrics import auroc, bacc_threshold, dump_json, epoch_control, evaluate_set, mauroc

LOG = logging.getLogger("deepvision.encsel")
CFG = {"batch": 256, "lr": 1e-3, "weight_decay": 1e-4, "warmup_steps": 100, "max_epochs": 100, "min_epochs": 10,
       "patience": 5, "hidden": 512, "dropout": 0.5, "sampler": "balanced"}
EVAL_SETS = ("vif_val", "aigvd_val", "vif_test", "aigvd_full_t2", "aigvd_full_t1", "aigvd_int")
HEADS = ("linear", "mlp")


@torch.no_grad()
def predict(model, X: torch.Tensor, batch: int = 8192) -> np.ndarray:
    model.eval()
    return torch.cat([torch.sigmoid(model(X[i:i + batch])) for i in range(0, len(X), batch)]).float().cpu().numpy()


def train_head(Xtr: torch.Tensor, ytr: np.ndarray, Xva: torch.Tensor, yva: np.ndarray, kind: str, seed: int,
               cfg: dict = CFG) -> tuple[torch.nn.Module, dict]:
    device = Xtr.device
    mean, std = feature_stats(Xtr)
    set_seed(seed)
    model = build_head(kind, Xtr.shape[1], mean, std, hidden=cfg["hidden"], dropout=cfg["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sampler = EpochSampler(ytr, cfg["sampler"], seed)
    spe = -(-len(ytr) // cfg["batch"])
    y_t = torch.as_tensor(ytr, device=device, dtype=torch.float32)
    max_epochs, step, best, best_epoch, best_state = cfg["max_epochs"], 0, None, 0, None
    epoch, history = 0, []
    while True:
        epoch += 1
        sampler.set_epoch(epoch)
        order = torch.as_tensor(sampler.order(), device=device)
        factor = cosine_schedule(spe * max_epochs, cfg["warmup_steps"])
        model.train()
        total = 0.0
        for i in range(0, len(order), cfg["batch"]):
            idx = order[i:i + cfg["batch"]]
            for g in opt.param_groups:
                g["lr"] = cfg["lr"] * factor(step)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(Xtr[idx]), y_t[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            total += float(loss.detach()) * len(idx)
        if not np.isfinite(total):
            raise RuntimeError(f"epoch {epoch}: loss is not finite")
        score = auroc(yva, predict(model, Xva))
        history.append({"epoch": epoch, "loss": total / len(order), "val_auroc": score})
        if best is None or score > best:
            best, best_epoch = score, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        stop, max_epochs = epoch_control(epoch, best_epoch, max_epochs, cfg["patience"], cfg["min_epochs"])
        if stop:
            break
    model.load_state_dict(best_state)
    return model.eval(), {"best_epoch": best_epoch, "epochs": epoch, "max_epochs": max_epochs, "val_auroc": best,
                          "history": history}


def split_train_val(train_on: str, feats: Path, encoder: str):
    """((X, meta) train, (X, meta) val, validation set name)."""
    if train_on == "vif":
        from ..features.scout import split_val

        X, meta = load_features(feats, "vif_train", encoder)
        val = split_val(meta, VAL_FRAC)
        return ((X[~val], meta[~val].reset_index(drop=True)), (X[val], meta[val].reset_index(drop=True)), "vif_val")
    if train_on == "aigvd":
        return load_features(feats, "aigvd_train", encoder), load_features(feats, "aigvd_val", encoder), "aigvd_val"
    raise ValueError(f"unknown training set {train_on!r}")


def eval_features(feats: Path, name: str, encoder: str):
    if name == "vif_val":
        from ..features.scout import split_val

        X, meta = load_features(feats, "vif_train", encoder)
        val = split_val(meta, VAL_FRAC)
        return X[val], meta[val].reset_index(drop=True)
    return load_features(feats, name, encoder)


def available_sets(feats: Path, encoder: str, rclone: str = "rclone") -> list[str]:
    """Evaluation sets whose features of this encoder are complete."""
    out = []
    for name in EVAL_SETS:
        source = "vif_train" if name == "vif_val" else name
        if not any((feats / source).glob("*.csv")):
            continue
        try:
            check_complete(feats, source, set_index(source, rclone), (encoder,))
        except RuntimeError as e:  # extraction still running: scored by a later call
            LOG.warning("skip %s: %s", name, e)
            continue
        out.append(name)
    return out


def run_probe(train_on: str, encoder: str, kind: str, seed: int, feats: Path, runs: Path, sets: list[str], device,
              cfg: dict = CFG, n_boot: int = 1000) -> dict:
    run = runs / f"encsel_probe_{train_on}_{encoder}_{kind}_s{seed}"
    run.mkdir(parents=True, exist_ok=True)
    path = run / "final.json"
    (Xtr, mtr), (Xva, mva), val_name = split_train_val(train_on, feats, encoder)
    to = lambda a: torch.from_numpy(a).to(device)
    if path.exists():
        final = json.loads(path.read_text(encoding="utf-8"))
        state = torch.load(run / "head.pt", map_location=device, weights_only=True)
        hidden = state["1.0.weight"].shape[0] if kind == "mlp" else cfg["hidden"]
        model = build_head(kind, len(state["0.mean"]), state["0.mean"], state["0.std"], hidden=hidden)
        model.load_state_dict(state)
        model.to(device).eval()
    else:
        t0 = time.time()
        model, info = train_head(to(Xtr), mtr["label"].to_numpy(np.int64), to(Xva), mva["label"].to_numpy(), kind,
                                 seed, cfg)
        torch.save(model.state_dict(), run / "head.pt")
        pva = predict(model, to(Xva))
        final = {"run": run.name, "stage": "probe", "train_on": train_on, "encoder": encoder, "head": kind,
                 "seed": seed, "config": cfg, "train_videos": len(mtr), "val_videos": len(mva), "val_set": val_name,
                 "threshold": bacc_threshold(mva["label"], pva), "seconds": round(time.time() - t0, 1),
                 "params": sum(p.numel() for p in model.parameters()), **info, "sets": {}}
    for name in sets:
        if name in final["sets"]:
            continue
        X, meta = eval_features(feats, name, encoder)
        df = meta[["key", "video_id", "generator", "label"]].assign(score=predict(model, to(X)))
        df.to_csv(run / f"predictions_{name}.csv", index=False)
        final["sets"][name] = evaluate_set(name, df, final["threshold"], n_boot)
    dump_json(final, path)
    vals = {n: round(mauroc(pd.read_csv(run / f"predictions_{n}.csv")), 4) for n in ("vif_val", "aigvd_val")
            if n in final["sets"]}
    LOG.info("%s: best epoch %d/%d, val mAUROC %s", run.name, final["best_epoch"], final["epochs"], vals)
    return final


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-on", required=True, choices=["vif", "aigvd"])
    ap.add_argument("--encoders", nargs="+", default=list(ENCODERS), choices=ENCODERS)
    ap.add_argument("--heads", nargs="+", default=list(HEADS), choices=HEADS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--features", default="~/deepvision_features/encsel")
    ap.add_argument("--runs", default="~/deepvision_runs")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--gpu-fraction", type=float, default=0.3)
    ap.add_argument("--rclone", default="rclone")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    from ..train.run import setup_device

    device = setup_device(a.gpu_fraction)
    feats, runs = Path(a.features).expanduser(), Path(a.runs).expanduser()
    for encoder in a.encoders:
        sets = available_sets(feats, encoder, a.rclone)
        LOG.info("%s: evaluation sets with complete features: %s", encoder, sets)
        for kind in a.heads:
            for seed in a.seeds:
                run_probe(a.train_on, encoder, kind, seed, feats, runs, sets, device, n_boot=a.boot)


if __name__ == "__main__":
    main()
