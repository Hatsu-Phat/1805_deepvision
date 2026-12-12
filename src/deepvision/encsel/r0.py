"""Pre-run record (gate R0, c3_protocol §7) of the fine-tuning: everything is read from the built objects.

    --stages config   built model: blocks, parameter counts, optimizer groups, unused parameters, dropout, schedule
    --stages data     split sizes, validation split, train / val / test overlap
    --stages smoke    same seed -> same losses; overfit 64 training videos to AUROC ~ 1
    --stages epoch    one real ViF epoch + validation: seconds, video/s, peak VRAM (weights are thrown away)
    --stages cost     parameters, GMACs per clip, ms per clip, peak VRAM of inference

--train-on aigvd writes the step-3 record (config, data, epoch) to r0_step3_<encoder>.json / r0_step3_data.json.

    flock ~/deepvision_runs/.gpu.lock python -m deepvision.encsel.r0 --stages config data smoke epoch cost
Output: <out>/r0_<encoder>.json (stages merge) and r0_data.json.
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import re
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..train.run import git_commit, set_seed, setup_device
from . import ENCODERS
from .data import RamData, SETS, StreamData, set_index
from .finetune import CFG, autocast, build_model, decode, load_training, lr_factor, make_optimizer, memory_mib, \
    pos_weight_of, predict, train_epoch
from .metrics import auroc, dump_json, mauroc
from .models import count_params

LOG = logging.getLogger("deepvision")


def block_params(module: nn.Module) -> dict[str, int]:
    """Parameters per block: one entry per transformer layer, one per other part."""
    out: dict[str, int] = {}
    for name, p in module.named_parameters():
        m = re.match(r"^(.*?(?:layers?|blocks)\.\d+)\.", name)
        if m:
            key = m.group(1)
        else:
            parts = name.split(".")
            key = ".".join(parts[:-1][:3]) or name
        out[key] = out.get(key, 0) + p.numel()
    return out


def regularizers(module: nn.Module) -> dict:
    drop = {n: m.p for n, m in module.named_modules() if isinstance(m, nn.Dropout) and m.p > 0}
    paths = {n: float(getattr(m, "drop_prob", 0.0) or 0.0) for n, m in module.named_modules()
             if type(m).__name__.endswith("DropPath")}
    configs = {}
    for n, m in module.named_modules():
        c = getattr(m, "config", None)
        for key in ("attention_dropout", "attention_probs_dropout_prob", "dropout", "hidden_dropout_prob",
                    "drop_path_rate"):
            if c is not None and getattr(c, key, 0):
                configs[f"{n or 'backbone'}.{key}"] = getattr(c, key)
    return {"nn.Dropout p>0": drop, "DropPath p>0": {k: v for k, v in paths.items() if v},
            "config values > 0": configs}


def attention_implementation(module: nn.Module) -> list[str]:
    found = set()
    for m in module.modules():
        c = getattr(m, "config", None)
        if c is not None and getattr(c, "_attn_implementation", None):
            found.add(c._attn_implementation)
        if hasattr(m, "fused_attn"):
            found.add("timm fused sdpa" if m.fused_attn else "timm eager")
    return sorted(found)


def checkpointing_state(module: nn.Module) -> dict:
    flags = [n for n, m in module.named_modules() if getattr(m, "gradient_checkpointing", False) is True]
    timm_flags = [n or "model" for n, m in module.named_modules() if getattr(m, "grad_checkpointing", False) is True]
    return {"hf modules with gradient_checkpointing": len(flags), "timm modules with grad_checkpointing": timm_flags,
            "examples": flags[:3]}


def stage_config(encoder: str, device, n_train: int, cfg: dict = CFG) -> dict:
    model = build_model(encoder, 0, CFG["grad_checkpointing"]).to(device)
    opt = make_optimizer(model, CFG)
    spe = math.ceil(n_train / CFG["batch"])
    model.train()
    set_seed(0)
    x = torch.randint(0, 256, (2, 8, 3, 224, 224), dtype=torch.uint8, device=device)
    with autocast(device, CFG):
        feat = model.backbone(x)
        logit = model(x)
    logit.float().sum().backward()
    unused = [n for n, p in model.named_parameters() if p.grad is None]
    zero = [n for n, p in model.named_parameters() if p.grad is not None and not p.grad.abs().any()]
    schedule = {str(s): [CFG["lr_backbone"] * lr_factor(s, spe, CFG["max_epochs"], CFG["warmup_epochs"]),
                         CFG["lr_head"] * lr_factor(s, spe, CFG["max_epochs"], CFG["warmup_epochs"])]
                for s in (0, spe - 1, spe, 10 * spe, 30 * spe, 60 * spe - 1)}
    return {"info": model.backbone.info, "norm_mean": model.backbone.norm.mean.flatten().tolist(),
            "norm_std": model.backbone.norm.std.flatten().tolist(), "feature_shape": list(feat.shape),
            "logit_shape": list(logit.shape), "head": str(model.head).replace("\n", " "),
            "params_backbone": count_params(model.backbone), "params_head": count_params(model.head),
            "params_trainable": count_params(model, True), "blocks": block_params(model.backbone),
            "optimizer": [{"name": g["name"], "tensors": len(g["params"]),
                           "params": sum(p.numel() for p in g["params"]), "lr": g["base_lr"],
                           "weight_decay": g["weight_decay"], "betas": list(g["betas"]), "eps": g["eps"]}
                          for g in opt.param_groups],
            "unused_params": unused, "zero_grad_params": zero, "regularizers": regularizers(model.backbone),
            "attention": attention_implementation(model.backbone), "checkpointing": checkpointing_state(model.backbone),
            "steps_per_epoch": spe, "lr_at_step [backbone, head]": schedule, "recipe": cfg}


def stage_data(data, val_meta, rclone: str) -> dict:
    train_meta = data.meta
    test = set_index("vif_test", rclone)
    out = {"vif_train_videos": len(data), "vif_train_real_fake": [int((data.labels == 0).sum()), int(data.labels.sum())],
           "vif_val_videos": len(val_meta),
           "vif_val_real_fake": [int((val_meta.label == 0).sum()), int((val_meta.label == 1).sum())],
           "vif_val_per_generator": val_meta.groupby("generator").size().to_dict(),
           "pos_weight": pos_weight_of(data.labels), "vif_test_videos": len(test),
           "overlap_train_val_video_id": len(set(train_meta.video_id) & set(val_meta.video_id)),
           "overlap_train_val_key": len(set(train_meta.key) & set(val_meta.key)),
           "overlap_trainval_test_key": len((set(train_meta.key) | set(val_meta.key)) & set(test.key)),
           "overlap_trainval_test_video_id": len((set(train_meta.video_id) | set(val_meta.video_id)) & set(test.video_id)),
           "short_clips": int((train_meta.n_valid < 8).sum() + (val_meta.n_valid < 8).sum())}
    for name in ("aigvd_train", "aigvd_val"):
        try:
            idx = set_index(name, rclone)
            out[name] = {"videos": len(idx), "real": int((idx.label == 0).sum()), "fake": int((idx.label == 1).sum())}
        except Exception as e:  # not delivered yet
            out[name] = f"not available ({type(e).__name__})"
    out["sets"] = {k: list(v) for k, v in SETS.items()}
    return out


def pairs(meta) -> set:
    return set(zip(meta.generator, meta.video_id.astype(str)))


def batch_digest(data, batch: int, n: int) -> list[tuple]:
    """(labels, size of the first JPEG of each clip) of the first n batches of epoch 1."""
    out = []
    for clips, labels, _ in data.epoch(batch, 0, 1):
        out.append((tuple(int(v) for v in labels), tuple(len(c[0]) for c in clips)))
        if len(out) == n:
            break
    return out


def stage_data_aigvd(data: StreamData, val_meta, rclone: str) -> dict:
    train = data.index
    out = {"aigvd_train_videos": len(train),
           "aigvd_train_real_fake": [int((train.label == 0).sum()), int((train.label == 1).sum())],
           "aigvd_train_per_generator": train.groupby("generator").size().to_dict(),
           "aigvd_val_videos": len(val_meta),
           "aigvd_val_real_fake": [int((val_meta.label == 0).sum()), int((val_meta.label == 1).sum())],
           "fake_share_train": float((train.label == 1).mean()), "pos_weight_used": 1.0,
           "overlap_train_val_key": len(set(train.key) & set(val_meta.key)),
           "overlap_train_val_generator_video": len(pairs(train) & pairs(val_meta))}
    for name in ("vif_test", "aigvd_full_t2", "aigvd_full_t1"):
        test = set_index(name, rclone)
        out[f"overlap_trainval_{name}_key"] = len((set(train.key) | set(val_meta.key)) & set(test.key))
        out[f"overlap_trainval_{name}_generator_video"] = len((pairs(train) | pairs(val_meta)) & pairs(test))
    first = batch_digest(data, CFG["batch"], 100)
    share = [np.mean(labels) for labels, _ in first]
    out["first_100_batches_fake_share_mean_min_max"] = [float(np.mean(share)), float(min(share)), float(max(share))]
    out["same_seed_same_first_100_batches"] = batch_digest(data, CFG["batch"], 100) == first
    out["sets"] = {k: list(v) for k, v in SETS.items()}
    return out


def stage_smoke(encoder: str, data: RamData, device, max_epochs: int = 40) -> dict:
    keys = data.meta.sort_values("key")
    pick = np.r_[keys[keys.label == 0].index[:32], keys[keys.label == 1].index[:32]]
    small = RamData(data.meta.loc[pick].reset_index(drop=True), [data.frames[i] for i in pick])
    repeats = []
    for _ in range(2):
        model = build_model(encoder, 0, CFG["grad_checkpointing"]).to(device)
        opt = make_optimizer(model, CFG)
        losses, step = [], 0
        for epoch in range(1, 4):
            loss, step = train_epoch(model, opt, small, CFG, 0, epoch, step, max_epochs, 1.0, device)
            losses.append(loss)
        repeats.append(losses)
    history, hit = [], None
    t0 = time.time()
    for epoch in range(4, max_epochs + 1):
        loss, step = train_epoch(model, opt, small, CFG, 0, epoch, step, max_epochs, 1.0, device)
        if epoch % 5 == 0 or epoch == max_epochs:
            a = auroc(small.labels, predict(model, small.frames, device, CFG))
            history.append({"epoch": epoch, "loss": loss, "train_auroc": a})
            LOG.info("overfit %s epoch %d loss %.4f train AUROC %.4f", encoder, epoch, loss, a)
            if a >= 0.999 and loss < 0.1:
                hit = epoch
                break
    return {"videos": len(small), "same_seed_losses": repeats,
            "same_seed_max_abs_diff": float(np.max(np.abs(np.subtract(*repeats)))), "history": history,
            "overfit_epoch": hit, "passed": bool(history and history[-1]["train_auroc"] >= 0.99),
            "seconds": round(time.time() - t0, 1)}


def stage_epoch(encoder: str, data, val_meta, val_frames, device, cfg: dict = CFG) -> dict:
    model = build_model(encoder, 0, cfg["grad_checkpointing"]).to(device)
    opt = make_optimizer(model, cfg)
    torch.cuda.reset_peak_memory_stats()
    pos_weight = pos_weight_of(data.labels) if cfg["pos_weight"] else 1.0
    stats: dict = {}
    t0 = time.time()
    loss, step = train_epoch(model, opt, data, cfg, 0, 1, 0, cfg["max_epochs"], pos_weight, device, stats=stats)
    after_train = memory_mib()
    torch.cuda.synchronize()
    t_train = time.time() - t0
    peak_train = torch.cuda.max_memory_allocated() / 2**20
    reserved = torch.cuda.max_memory_reserved() / 2**20
    scores = predict(model, val_frames, device, cfg)
    t_val = time.time() - t0 - t_train
    return {"steps": step, "loss": loss, "train_seconds": round(t_train, 1),
            "train_video_per_s": round(len(data) / t_train, 1), "val_seconds": round(t_val, 1),
            "val_auroc_after_1_epoch": auroc(val_meta.label, scores), "train_peak_vram_mib": round(peak_train),
            "val_mauroc_after_1_epoch": mauroc(val_meta[["generator", "label"]].assign(score=scores)),
            "pos_weight": pos_weight, **stats, "memory_after_train": after_train, "memory_after_val": memory_mib(),
            "train_peak_reserved_mib": round(reserved),
            "cgroup_mib": round(int(Path("/sys/fs/cgroup/memory.current").read_text()) / 2**20)
            if Path("/sys/fs/cgroup/memory.current").exists() else None}


def stage_cost(encoder: str, val_frames, device, batch: int = 8, iters: int = 10) -> dict:
    from torch.utils.flop_counter import FlopCounterMode

    model = build_model(encoder, 0, False).to(device).eval()
    one = torch.randint(0, 256, (1, 8, 3, 224, 224), dtype=torch.uint8, device=device)
    counter = FlopCounterMode(display=False)
    with torch.no_grad(), counter:
        model(one)
    x = decode(val_frames[:batch], device)
    with torch.no_grad(), autocast(device, CFG):
        for _ in range(3):
            model(x)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(iters):
            model(x)
        torch.cuda.synchronize()
    return {"params_total": count_params(model), "gmacs_per_clip": round(counter.get_total_flops() / 2 / 1e9, 2),
            "ms_per_clip_bf16": round((time.perf_counter() - t0) / iters / batch * 1000, 2), "batch": batch,
            "infer_peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20)}


def merge(path: Path, key: str, value: dict) -> None:
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    old[key] = value
    old["commit"] = git_commit()
    old["time"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    dump_json(old, path)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", nargs="+", default=["config", "data", "smoke", "epoch", "cost"],
                    choices=["config", "data", "smoke", "epoch", "cost"])
    ap.add_argument("--encoders", nargs="+", default=list(ENCODERS), choices=ENCODERS)
    ap.add_argument("--train-on", default="vif", choices=["vif", "aigvd"])
    ap.add_argument("--out", default="~/deepvision_runs/encsel_r0")
    ap.add_argument("--gpu-fraction", type=float, default=0.7)
    ap.add_argument("--rclone", default="rclone")
    a = ap.parse_args(argv)
    os.environ.setdefault("HF_HOME", os.path.expanduser("~/deepvision_cache/hf"))

    from ..data.io import setup_logging

    setup_logging()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    aigvd = a.train_on == "aigvd"
    if aigvd and {"smoke", "cost"} & set(a.stages):
        ap.error("--train-on aigvd has the stages config, data and epoch")
    cfg = CFG | {"pos_weight": not aigvd}
    tag = "step3_" if aigvd else ""
    device = setup_device(a.gpu_fraction)
    data, val_meta, val_frames = load_training(a.train_on, a.rclone)
    if "data" in a.stages:
        stage = stage_data_aigvd if aigvd else stage_data
        merge(out / f"r0_{tag}data.json", "data", stage(data, val_meta, a.rclone))
    stages = {"config": lambda e: stage_config(e, device, len(data), cfg),
              "smoke": lambda e: stage_smoke(e, data, device),
              "epoch": lambda e: stage_epoch(e, data, val_meta, val_frames, device, cfg),
              "cost": lambda e: stage_cost(e, val_frames, device)}
    failed = []
    for encoder in a.encoders:
        for name, fn in stages.items():
            if name not in a.stages:
                continue
            LOG.info("R0 %s: %s", encoder, name)
            try:
                result = fn(encoder)
            except Exception as e:  # keep going so one failure does not hide the others
                LOG.exception("R0 %s %s failed", encoder, name)
                failed.append(f"{encoder}/{name}: {type(e).__name__}: {e}")
                continue
            finally:
                gc.collect()
                torch.cuda.empty_cache()
            merge(out / f"r0_{tag}{encoder}.json", name, result)
            LOG.info("R0 %s %s: %s", encoder, name,
                     json.dumps({k: v for k, v in result.items() if k not in ("blocks", "recipe", "history")},
                                default=str)[:1500])
    LOG.info("R0 finished, %d failures %s", len(failed), failed)


if __name__ == "__main__":
    main()
