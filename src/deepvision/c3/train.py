"""Train a C3 head on the token cache (c3_protocol §3; PROTOCOL §3b epochs).

    AdamW lr 3e-4 (grid {1e-4, 3e-4} at C3), weight decay 0.05, betas (0.9, 0.999); batch 32 clips; linear warm-up 1
    epoch then cosine to 1 % of the peak at max_epochs (100); epochs past max_epochs (+50 % rule) stay at that floor
    and the schedule never restarts; gradient clipping at norm 1.0; fp32 head (tokens: encoder in fp32 by
    default, stored fp16; the cache's precision is recorded as data.encoder_precision in final.json);
    no augmentation (tokens are cached, a flip would need its own cache);
    loss.py: beta 0.5, lambda 0.3 (grid {0.1, 0.3, 1.0} at C3), pairs drawn by data.PairSampler;
    early stopping: patience 5 on validation AUROC, at least 10 epochs; checkpoint = best validation AUROC.
    Validation: ViF 10 % name-hash split of vif_train (as the baselines); AIGVD aigvd_val sub-sample.
    A non-finite loss / gradient stops the run and leaves <run>/NONFINITE.

    flock ~/deepvision_runs/.gpu.lock python -m deepvision.c3.train --encoder vit_b16 --train-on vif --ablation A0 --seeds 0 1 2
    ... --grid      (C3 step: A0 seed 0 over lambda x lr, selection.json = best validation AUROC)
Runs: <runs>/c3_<encoder>_<train>_<ablation>_lam<l>_lr<lr>_s<seed>/{config.yaml, train.log, metrics.jsonl,
ckpt/best.pt, final.json, predictions_<val>.csv}; ckpt/last.pt (resume) removed when the run has finished.
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..encsel.metrics import bacc_threshold, dump_json, epoch_control, mauroc
from ..eval.metrics import auroc
from ..features.heads import feature_stats
from ..train.checkpoint import atomic_save
from ..train.loop import cosine_schedule
from ..train.run import prepare_run, set_seed
from .data import ABLATIONS, CacheSet, PairSampler, TRAIN_VARIANTS, ablation_config, pair_pools, training_keys
from .loss import c3_loss
from .model import C3Head, block_params, cache_precision

LOG = logging.getLogger("deepvision")
OPT = {"lr": 3e-4, "weight_decay": 0.05, "batch": 32, "max_epochs": 100, "min_epochs": 10, "patience": 5,
       "warmup_epochs": 1, "clip": 1.0, "lr_floor": 0.01}
BASE = {"head": {}, "loss": {"beta": 0.5, "lam": 0.3, "inv": "branch", "pair_balance": True, "pair_stopgrad": False},
        "role_swap": False, "dct_shift": 0, "opt": OPT}
GRID = {"lam": (0.1, 0.3, 1.0), "lr": (1e-4, 3e-4)}


class NonFiniteError(RuntimeError):
    pass


def run_config(ablation: str, lam: float | None = None, lr: float | None = None, pair_stopgrad: bool = False,
               pair_balance: bool = True) -> dict:
    base = {k: (dict(v) if isinstance(v, dict) else v) for k, v in BASE.items()}
    base["loss"]["pair_stopgrad"], base["loss"]["pair_balance"] = pair_stopgrad, pair_balance
    if lam is not None:
        base["loss"]["lam"] = lam
    if lr is not None:
        base["opt"]["lr"] = lr
    return ablation_config(ablation, base)


def run_name(encoder: str, train_on: str, cfg: dict, seed: int) -> str:
    tag = ("_sg" if cfg["loss"].get("pair_stopgrad") else "") + ("" if cfg["loss"].get("pair_balance", True) else "_nobal")
    return (f"c3_{encoder}_{train_on}_{cfg['ablation']}_lam{cfg['loss']['lam']:g}_lr{cfg['opt']['lr']:g}{tag}"
            f"_s{seed}")


def to_dev(a: np.ndarray, device) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(a)).to(device).float()


class Data:
    """Training sampler + validation arrays from <cache>/<encoder>/<set> directories."""

    def __init__(self, cache: Path, train_on: str, cfg: dict):
        orig_name = "vif_train" if train_on == "vif" else "aigvd_train"
        self.dct_field = "dct4" if cfg.get("dct_shift") else "dct"
        self.with_cls = "G" in cfg["head"].get("branches", [])
        orig = CacheSet(cache / orig_name)
        if self.dct_field not in orig.arrays[0]:
            raise RuntimeError(f"{orig_name}: no cached {self.dct_field}; cache it with --dct4 for A11")
        variants = {v: CacheSet(cache / f"{orig_name}_{v}") for v in TRAIN_VARIANTS
                    if (cache / f"{orig_name}_{v}").is_dir() and any((cache / f"{orig_name}_{v}").glob("*.csv"))}
        train_keys, val_keys = training_keys(orig, train_on)
        val_set = orig if train_on == "vif" else CacheSet(cache / "aigvd_val")
        if self.with_cls:
            for n, c in {orig_name: orig, "val": val_set, **variants}.items():
                if any("cls" not in a for a in c.arrays):
                    raise RuntimeError(f"{n}: no cached CLS for branch G; run deepvision.c3.cache again to add it")
            self.g_stats = cls_stats(orig, train_keys)
        if train_on != "vif":
            val_keys = list(val_set.meta["key"])
        overlap = set(train_keys) & set(val_keys)
        if overlap:
            raise RuntimeError(f"{len(overlap)} keys both in train and val")
        pools = pair_pools(cfg.get("role_swap", False), cfg["loss"]["inv"], self.with_cls)
        if cfg["loss"]["inv"] == "none":
            pools = {}
        self.sampler = PairSampler(orig, variants, train_keys, pools, self.dct_field,
                                   gen_balance=cfg["loss"].get("pair_balance", True),
                                   with_cls=self.with_cls)
        self.val_meta = val_set.meta.set_index("key").loc[val_keys].reset_index()[["key", "video_id", "label", "generator"]]
        self.val_set, self.val_keys = val_set, val_keys
        self.info = {"train_set": orig_name, "train_videos": len(train_keys), "val_videos": len(val_keys),
                     "variants_cached": sorted(variants), "pair_pools": {k: list(v) for k, v in pools.items()},
                     "pair_coverage": self.sampler.coverage, "pair_gen_weight": self.sampler.gen_weight,
                     "encoder_precision": cache_precision(cache),
                     "dct_field": self.dct_field}


def cls_stats(orig: CacheSet, keys: list[str], chunk: int = 512) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean / std of the video-level CLS (mean over frames) over the training videos, as encsel.probe."""
    x = [orig.get(keys[i:i + chunk], "cls").astype(np.float32).mean(1) for i in range(0, len(keys), chunk)]
    return feature_stats(torch.from_numpy(np.concatenate(x)))


@torch.no_grad()
def predict(head, store: CacheSet, keys: list[str], dct_field: str, device, batch: int = 128) -> dict[str, np.ndarray]:
    head.eval()
    out = {"logit": []} | {r: [] for r in head.branches}
    for i in range(0, len(keys), batch):
        k = keys[i:i + batch]
        o = head(to_dev(store.tokens(k, "G" in head.branches), device), to_dev(store.get(k, dct_field), device))
        out["logit"].append(o["logit"].float().cpu())
        for r in head.branches:
            out[r].append(o["branch"][r].float().cpu())
    return {n: torch.sigmoid(torch.cat(v)).numpy() for n, v in out.items()}


def train_epoch(head, opt, data: Data, cfg: dict, seed: int, epoch: int, step: int, max_epochs: int, device,
                max_steps: int | None = None) -> tuple[dict, int]:
    o = cfg["opt"]
    spe = math.ceil(len(data.sampler) / o["batch"])
    sched = cosine_schedule(spe * max_epochs, spe * o["warmup_epochs"], o["lr_floor"])
    head.train()
    sums, n, norms, t0 = {}, 0, [], time.time()
    for done, b in enumerate(data.sampler.epoch(o["batch"], seed, epoch), 1):
        for g in opt.param_groups:
            g["lr"] = o["lr"] * sched(step)
        pairs = {p: (to_dev(t, device), to_dev(d, device), torch.from_numpy(m).to(device), torch.from_numpy(w).to(device))
                 for p, (t, d, m, w) in b["pairs"].items()}
        loss, parts = c3_loss(head, to_dev(b["tok"], device), to_dev(b["dct"], device),
                              torch.from_numpy(b["y"]).to(device), pairs, cfg["loss"])
        if not torch.isfinite(loss):
            raise NonFiniteError(f"epoch {epoch}, step {step}: loss is not finite")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(head.parameters(), o["clip"]))
        if not math.isfinite(norm):
            raise NonFiniteError(f"epoch {epoch}, step {step}: gradient norm is not finite")
        opt.step()
        step += 1
        norms.append(norm)
        for k, v in parts.items():
            sums[k] = sums.get(k, 0.0) + v * len(b["keys"])
        n += len(b["keys"])
        if done % 100 == 0:
            LOG.info("epoch %d: %d/%d steps, loss %.4f, %.0f clip/s", epoch, done, spe, sums["loss"] / n,
                     n / (time.time() - t0))
        if max_steps and done >= max_steps:
            break
    rec = {k: v / max(n, 1) for k, v in sums.items()}
    rec |= {"grad_norm_mean": float(np.mean(norms)) if norms else 0.0, "grad_norm_max": float(max(norms, default=0)),
            "lr": opt.param_groups[0]["lr"], "train_seconds": round(time.time() - t0, 1)}
    return rec, step


def fit(head, data: Data, cfg: dict, seed: int, run_dir: Path, device, stop_after_epoch: int | None = None,
        max_steps: int | None = None) -> dict:
    head.to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=cfg["opt"]["lr"], weight_decay=cfg["opt"]["weight_decay"])
    last, best_path = run_dir / "ckpt" / "last.pt", run_dir / "ckpt" / "best.pt"
    progress = {"epoch": 0, "step": 0, "best": None, "best_epoch": 0, "max_epochs": cfg["opt"]["max_epochs"],
                "stopped": False}
    if last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=False)
        head.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        progress = saved["progress"]
        torch.set_rng_state(saved["rng"])
        LOG.info("resumed after epoch %d", progress["epoch"])
    y = data.val_meta["label"].to_numpy()
    while not progress["stopped"]:
        epoch = progress["epoch"] + 1
        rec, progress["step"] = train_epoch(head, opt, data, cfg, seed, epoch, progress["step"],
                                            cfg["opt"]["max_epochs"], device, max_steps)
        p = predict(head, data.val_set, data.val_keys, data.dct_field, device)
        score = auroc(y, p["logit"])
        rec |= {"epoch": epoch, "val_auroc": score, "val_mauroc": mauroc(data.val_meta.assign(score=p["logit"])),
                **{f"val_auroc_{r}": auroc(y, p[r]) for r in head.branches},
                "w": torch.softmax(head.w.detach(), 0).tolist()}
        if progress["best"] is None or score > progress["best"]:
            progress["best"], progress["best_epoch"] = score, epoch
            atomic_save({"model": head.state_dict(), "epoch": epoch, "val_auroc": score, "head_cfg": head.cfg}, best_path)
        progress["epoch"] = epoch
        progress["stopped"], progress["max_epochs"] = epoch_control(
            epoch, progress["best_epoch"], progress["max_epochs"], cfg["opt"]["patience"], cfg["opt"]["min_epochs"])
        atomic_save({"model": head.state_dict(), "optimizer": opt.state_dict(), "progress": progress,
                     "rng": torch.get_rng_state()}, last)
        with open(run_dir / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        LOG.info("epoch %d/%d: %s (best %.4f at %d)", epoch, progress["max_epochs"], json.dumps(rec),
                 progress["best"], progress["best_epoch"])
        if stop_after_epoch and epoch >= stop_after_epoch:
            break
    return progress


def build_head(cfg: dict, seed: int, in_dim: int = 768) -> C3Head:
    set_seed(seed)
    return C3Head(**(cfg["head"] | {"in_dim": in_dim}))


def run_one(encoder: str, train_on: str, cfg: dict, seed: int, cache: Path, runs: Path, device,
            data: Data | None = None) -> dict:
    run_id = run_name(encoder, train_on, cfg, seed)
    run_dir = runs / run_id
    if (run_dir / "final.json").exists():
        return json.loads((run_dir / "final.json").read_text(encoding="utf-8"))
    if (run_dir / "NONFINITE").exists():
        raise NonFiniteError(f"{run_id}: remove {run_dir / 'NONFINITE'} to retry")
    full = {"runs_root": str(runs), "stage": "c3", "encoder": encoder, "train_on": train_on, "seed": seed, **cfg}
    run_dir, _ = prepare_run(full, run_id, resume=(run_dir / "config.yaml").exists())
    data = data or Data(cache / encoder, train_on, cfg)
    LOG.info("data %s", json.dumps(data.info))
    head = build_head(cfg, seed)
    if data.with_cls:
        head.set_g_stats(*data.g_stats)
    t0 = time.time()
    try:
        progress = fit(head, data, cfg, seed, run_dir, device)
    except NonFiniteError as e:
        (run_dir / "NONFINITE").write_text(str(e), encoding="utf-8")
        raise
    best = torch.load(run_dir / "ckpt" / "best.pt", map_location="cpu", weights_only=False)
    head.load_state_dict(best["model"])
    p = predict(head, data.val_set, data.val_keys, data.dct_field, device)
    val_name = "vif_val" if train_on == "vif" else "aigvd_val"
    df = data.val_meta.assign(score=p["logit"], **{f"score_{r}": p[r] for r in head.branches})
    df.to_csv(run_dir / f"predictions_{val_name}.csv", index=False)
    final = {"run": run_id, "stage": "c3", "encoder": encoder, "train_on": train_on, "seed": seed, "config": cfg,
             "head_cfg": head.cfg, "params": block_params(head), "data": data.info, "val_set": val_name,
             "best_epoch": progress["best_epoch"], "epochs": progress["epoch"], "max_epochs": progress["max_epochs"],
             "val_auroc": progress["best"], "val_auroc_reload": auroc(df["label"], df["score"]),
             "val_mauroc": mauroc(df), "threshold": bacc_threshold(df["label"], df["score"]),
             "seconds_this_process": round(time.time() - t0, 1),
             "max_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20) if device.type == "cuda" else 0,
             "sets": {}}
    dump_json(final, run_dir / "final.json")
    (run_dir / "ckpt" / "last.pt").unlink(missing_ok=True)
    LOG.info("%s finished: best epoch %d/%d, val AUROC %.4f", run_id, final["best_epoch"], final["epochs"],
             final["val_auroc"])
    del head
    gc.collect()
    return final


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", required=True, choices=["vit_b16", "clip_b16"])
    ap.add_argument("--train-on", required=True, choices=["vif", "aigvd"])
    ap.add_argument("--ablation", nargs="+", default=["A0"], choices=sorted(ABLATIONS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--lam", type=float, help="fixed after C3 (selection.json)")
    ap.add_argument("--lr", type=float)
    ap.add_argument("--pair-stopgrad", action="store_true", help="extended ablation: no gradient through the original side")
    ap.add_argument("--no-pair-balance", action="store_true", help="plain pair mean (no label / generator balance)")
    ap.add_argument("--grid", action="store_true", help="C3 step: A0, seed 0, lambda x lr grid on validation")
    ap.add_argument("--cache", default="~/deepvision_cache/c3")
    ap.add_argument("--runs", default="~/deepvision_runs")
    ap.add_argument("--gpu-fraction", type=float, default=0.5)
    a = ap.parse_args(argv)
    from ..train.run import setup_device

    device = setup_device(a.gpu_fraction)
    cache, runs = Path(a.cache).expanduser(), Path(a.runs).expanduser()
    if a.grid:
        res = []
        for lam in GRID["lam"]:
            for lr in GRID["lr"]:
                f = run_one(a.encoder, a.train_on, run_config("A0", lam, lr), 0, cache, runs, device)
                res.append({"lam": lam, "lr": lr, "val_auroc": f["val_auroc"], "run": f["run"]})
        best = max(res, key=lambda r: r["val_auroc"])
        dump_json({"grid": res, "chosen": best, "rule": "highest validation AUROC, A0 seed 0"},
                  runs / f"c3_{a.encoder}_{a.train_on}_selection.json")
        return
    for abl in a.ablation:
        for seed in a.seeds:
            run_one(a.encoder, a.train_on, run_config(abl, a.lam, a.lr, a.pair_stopgrad, not a.no_pair_balance), seed,
                    cache, runs, device)


if __name__ == "__main__":
    main()
