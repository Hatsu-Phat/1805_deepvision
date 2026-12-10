"""Step 2 / 3: full fine-tuning, one recipe for the four encoders (PROTOCOL §7.3).

    AdamW lr 1e-5 (pretrained weights) / 1e-3 (new head), weight decay 0.05 on every parameter, betas (0.9, 0.999)
    linear warm-up for 1 epoch, then cosine down to 1 % of the peak lr at max_epochs (60); extended epochs (§3b) stay
    at that floor, the schedule never restarts
    batch 16 videos x 8 frames, bf16 autocast, gradient checkpointing, no gradient clipping (the gradient norm is logged;
    a non-finite loss or gradient stops the run and leaves <run>/NONFINITE)
    augmentation: horizontal flip of a whole clip with p = 0.5, nothing else
    loss: BCE; pos_weight = reals / fakes of the training videos on ViF (≈ 1), none on AIGVD (§3b: no rebalancing)
    epochs: max 60, min 10, stop after 5 epochs without a gain of validation AUROC, +50 % if still gaining (§3b)
    checkpoint: the epoch with the best validation AUROC of the training set (ViF: 10 % name-hash split)

    flock ~/deepvision_runs/.gpu.lock python -m deepvision.encsel.finetune --train-on vif --encoders clip_b16 --seeds 0
Runs <runs>/encsel_ft_<train>_<encoder>_s<seed>/{config.yaml, env.txt, train.log, metrics.jsonl, ckpt/best.pt,
final.json, predictions_<val>.csv}; ckpt/last.pt (resume) is removed when the run has finished.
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

from ..train.checkpoint import atomic_save
from ..train.loop import cosine_schedule
from ..train.run import prepare_run, set_seed
from . import ENCODERS
from .data import RamData, StreamData, load_ram, set_index, val_ids
from .metrics import auroc, bacc_threshold, dump_json, epoch_control, mauroc
from .models import EncoderClassifier, build_backbone, count_params, hflip_where, param_groups

LOG = logging.getLogger("deepvision")  # the logger prepare_run writes to train.log
CFG = {"batch": 16, "lr_backbone": 1e-5, "lr_head": 1e-3, "weight_decay": 0.05, "warmup_epochs": 1,
       "max_epochs": 60, "min_epochs": 10, "patience": 5, "flip": 0.5, "amp": "bf16", "grad_checkpointing": True, "lr_floor": 0.01, "pos_weight": True}


def decode(clips: list, device) -> torch.Tensor:
    from ..data.stream import decode_jpeg_batch

    return decode_jpeg_batch(clips, device)


def autocast(device, cfg: dict):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg["amp"] == "bf16")


class NonFiniteError(RuntimeError):
    """The loss or the gradient became NaN or Inf."""


def lr_factor(step: int, steps_per_epoch: int, max_epochs: int, warmup_epochs: int,
              floor: float = CFG["lr_floor"]) -> float:
    """Share of the peak lr; stays at `floor` after steps_per_epoch * max_epochs."""
    return cosine_schedule(steps_per_epoch * max_epochs, steps_per_epoch * warmup_epochs, floor)(step)


def memory_mib() -> dict:
    """Resident memory of this process (now, peak) and anonymous memory of the container; {} where unavailable."""
    out = {}
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            key, _, value = line.partition(":")
            if key in ("VmRSS", "VmHWM"):
                out["rss_mib" if key == "VmRSS" else "rss_peak_mib"] = int(value.split()[0]) // 1024
        for line in Path("/sys/fs/cgroup/memory.stat").read_text().splitlines():
            if line.startswith("anon "):
                out["cgroup_anon_mib"] = int(line.split()[1]) // 2**20
    except OSError:
        pass
    return out


def make_optimizer(model: EncoderClassifier, cfg: dict) -> torch.optim.Optimizer:
    return torch.optim.AdamW(param_groups(model, cfg["lr_backbone"], cfg["lr_head"], cfg["weight_decay"]))


def pos_weight_of(labels: np.ndarray) -> float:
    n_fake = int((labels == 1).sum())
    n_real = int((labels == 0).sum())
    if not n_fake or not n_real:
        raise ValueError("the training videos hold only one class")
    return n_real / n_fake


@torch.no_grad()
def predict(model, frames: list, device, cfg: dict, batch: int = 32, decode_fn=decode) -> np.ndarray:
    """Probability of fake for every clip, in order (no flip)."""
    model.eval()
    out = []
    for i in range(0, len(frames), batch):
        x = decode_fn(frames[i:i + batch], device)
        with autocast(device, cfg):
            logits = model(x)
        out.append(torch.sigmoid(logits.float()).cpu())
    return torch.cat(out).numpy()


def train_epoch(model, opt, data, cfg: dict, seed: int, epoch: int, step: int, max_epochs: int, pos_weight: float,
                device, decode_fn=decode, max_steps: int | None = None, stats: dict | None = None) -> tuple[float, int]:
    """One pass over the training videos; returns (mean loss, global step after it). max_epochs is the length of
    the lr schedule; `stats` receives the mean and max gradient norm."""
    spe = math.ceil(len(data) / cfg["batch"])
    weight = torch.tensor(pos_weight, device=device)
    model.train()
    total, seen, done, norms = 0.0, 0, 0, []
    t0 = time.time()
    for clips, labels, flips in data.epoch(cfg["batch"], seed, epoch, cfg["flip"]):
        factor = lr_factor(step, spe, max_epochs, cfg["warmup_epochs"], cfg["lr_floor"])
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * factor
        x = hflip_where(decode_fn(clips, device), flips)
        y = torch.as_tensor(labels, device=device, dtype=torch.float32)
        with autocast(device, cfg):
            logits = model(x)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), y, pos_weight=weight)
        if not torch.isfinite(loss):
            raise NonFiniteError(f"epoch {epoch}, step {step}: loss is not finite")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = float(torch.nn.utils.get_total_norm([p.grad for p in model.parameters() if p.grad is not None]))
        if not math.isfinite(norm):
            raise NonFiniteError(f"epoch {epoch}, step {step}: gradient norm is not finite")
        norms.append(norm)
        opt.step()
        step += 1
        done += 1
        total += float(loss.detach()) * len(y)
        seen += len(y)
        if done % 100 == 0:
            LOG.info("epoch %d: %d/%d steps, loss %.4f, grad norm %.3g (max %.3g, last 100), %.1f video/s", epoch,
                     done, spe, total / seen, float(np.mean(norms[-100:])), max(norms[-100:]),
                     seen / (time.time() - t0))
        if max_steps and done >= max_steps:
            break
    if stats is not None and norms:
        stats.update(grad_norm_mean=float(np.mean(norms)), grad_norm_max=float(max(norms)))
    return total / max(seen, 1), step


def fit(model, data, val_meta: pd.DataFrame, val_frames: list, cfg: dict, seed: int, run_dir: Path, device,
        decode_fn=decode, stop_after_epoch: int | None = None) -> dict:
    """Train until PROTOCOL §3b stops; resumes from ckpt/last.pt. stop_after_epoch ends early (tests)."""
    model.to(device)
    opt = make_optimizer(model, cfg)
    ratio = pos_weight_of(data.labels)  # also refuses one-class data
    pos_weight = ratio if cfg["pos_weight"] else 1.0
    last, best_path = run_dir / "ckpt" / "last.pt", run_dir / "ckpt" / "best.pt"
    progress = {"epoch": 0, "step": 0, "best": None, "best_epoch": 0, "max_epochs": cfg["max_epochs"], "stopped": False}
    if last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=False, mmap=True)  # file-backed: little RAM
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        progress = saved["progress"]
        LOG.info("resumed after epoch %d (best %.4f at epoch %d)", progress["epoch"], progress["best"],
                 progress["best_epoch"])
    val_y = val_meta["label"].to_numpy()
    while not progress["stopped"]:
        epoch = progress["epoch"] + 1
        t0, stats = time.time(), {}
        loss, progress["step"] = train_epoch(model, opt, data, cfg, seed, epoch, progress["step"], cfg["max_epochs"],
                                             pos_weight, device, decode_fn, stats=stats)
        t_train = time.time() - t0
        scores = predict(model, val_frames, device, cfg, decode_fn=decode_fn)
        score = auroc(val_y, scores)
        record = {"epoch": epoch, "loss": loss, "val_auroc": score,
                  "val_mauroc": mauroc(val_meta[["generator", "label"]].assign(score=scores)),
                  "lr_backbone": opt.param_groups[0]["lr"], **stats, **memory_mib(), "train_seconds": round(t_train, 1),
                  "val_seconds": round(time.time() - t0 - t_train, 1)}
        if progress["best"] is None or score > progress["best"]:
            progress["best"], progress["best_epoch"] = score, epoch
            atomic_save({"model": model.state_dict(), "epoch": epoch, "val_auroc": score}, best_path)
        progress["epoch"] = epoch
        progress["stopped"], progress["max_epochs"] = epoch_control(
            epoch, progress["best_epoch"], progress["max_epochs"], cfg["patience"], cfg["min_epochs"])
        atomic_save({"model": model.state_dict(), "optimizer": opt.state_dict(), "progress": progress}, last)
        with open(run_dir / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        LOG.info("epoch %d/%d: %s (best %.4f at %d)", epoch, progress["max_epochs"], json.dumps(record),
                 progress["best"], progress["best_epoch"])
        if stop_after_epoch and epoch >= stop_after_epoch:
            break
    return progress


def build_model(encoder: str, seed: int, grad_checkpointing: bool) -> EncoderClassifier:
    """Pretrained backbone; the head initialisation depends only on the seed."""
    backbone = build_backbone(encoder, grad_checkpointing)
    set_seed(seed)
    return EncoderClassifier(backbone)


def run_one(train_on: str, encoder: str, seed: int, data, val_meta, val_frames, runs: Path, device, cfg: dict = CFG) -> dict:
    run_id = f"encsel_ft_{train_on}_{encoder}_s{seed}"
    run_dir = runs / run_id
    if (run_dir / "final.json").exists():
        LOG.info("%s already finished", run_id)
        return json.loads((run_dir / "final.json").read_text(encoding="utf-8"))
    if (run_dir / "NONFINITE").exists():
        raise NonFiniteError(f"{run_id} stopped on a non-finite value; remove {run_dir / 'NONFINITE'} to retry")
    cfg = cfg | {"pos_weight": cfg["pos_weight"] and train_on == "vif"}
    full = {"runs_root": str(runs), "stage": "ft", "train_on": train_on, "encoder": encoder, "seed": seed,
            "train": cfg}
    run_dir, _ = prepare_run(full, run_id, resume=(run_dir / "config.yaml").exists())
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model = build_model(encoder, seed, cfg["grad_checkpointing"])
    t0 = time.time()
    try:
        progress = fit(model, data, val_meta, val_frames, cfg, seed, run_dir, device)
    except NonFiniteError as e:
        (run_dir / "NONFINITE").write_text(str(e), encoding="utf-8")
        raise
    best = torch.load(run_dir / "ckpt" / "best.pt", map_location="cpu", weights_only=False, mmap=True)
    model.load_state_dict(best["model"])
    scores = predict(model, val_frames, device, cfg)
    val_name = "vif_val" if train_on == "vif" else "aigvd_val"
    df = val_meta[["key", "video_id", "generator", "label"]].assign(score=scores)
    df.to_csv(run_dir / f"predictions_{val_name}.csv", index=False)
    final = {"run": run_id, "stage": "ft", "train_on": train_on, "encoder": encoder, "seed": seed, "config": cfg,
             "backbone": model.backbone.info, "params": count_params(model), "train_videos": len(data),
             "pos_weight": pos_weight_of(data.labels) if cfg["pos_weight"] else 1.0, "val_videos": len(val_meta), "val_set": val_name,
             "best_epoch": progress["best_epoch"], "epochs": progress["epoch"], "max_epochs": progress["max_epochs"],
             "val_auroc": progress["best"], "val_auroc_reload": auroc(df["label"], df["score"]),
             "val_mauroc": mauroc(df), "threshold": bacc_threshold(df["label"], df["score"]),
             "seconds_this_process": round(time.time() - t0, 1),
             "max_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20) if device.type == "cuda" else 0,
             "sets": {}}
    dump_json(final, run_dir / "final.json")
    (run_dir / "ckpt" / "last.pt").unlink(missing_ok=True)
    LOG.info("%s finished: best epoch %d/%d, val AUROC %.4f, mAUROC %.4f", run_id, final["best_epoch"],
             final["epochs"], final["val_auroc"], final["val_mauroc"])
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return final


def load_training(train_on: str, rclone: str = "rclone"):
    """(training data, validation meta, validation clips)."""
    if train_on == "vif":
        meta, frames = load_ram("vif_train", rclone=rclone)
        ids = val_ids(set_index("vif_train", rclone))
        val = meta["video_id"].isin(ids).to_numpy()
        data = RamData(meta[~val], [f for f, v in zip(frames, val) if not v])
        return data, meta[val].reset_index(drop=True), [f for f, v in zip(frames, val) if v]
    if train_on == "aigvd":
        val_meta, val_frames = load_ram("aigvd_val", rclone=rclone)
        return StreamData("aigvd_train", rclone=rclone), val_meta, val_frames
    raise ValueError(f"unknown training set {train_on!r}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-on", required=True, choices=["vif", "aigvd"])
    ap.add_argument("--encoders", nargs="+", required=True, choices=ENCODERS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--runs", default="~/deepvision_runs")
    ap.add_argument("--gpu-fraction", type=float, default=0.7)
    ap.add_argument("--rclone", default="rclone")
    a = ap.parse_args(argv)
    os.environ.setdefault("HF_HOME", os.path.expanduser("~/deepvision_cache/hf"))

    from ..data.io import setup_logging
    from ..train.run import setup_device

    setup_logging()
    device = setup_device(a.gpu_fraction)
    if device.type != "cuda":
        raise RuntimeError("fine-tuning needs a GPU")
    data, val_meta, val_frames = load_training(a.train_on, a.rclone)
    LOG.info("train %d videos (%d fake), val %d", len(data), int(data.labels.sum()), len(val_meta))
    for encoder in a.encoders:
        for seed in a.seeds:
            run_one(a.train_on, encoder, seed, data, val_meta, val_frames, Path(a.runs).expanduser(), device)


if __name__ == "__main__":
    main()
