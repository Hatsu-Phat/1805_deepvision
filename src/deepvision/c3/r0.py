"""R0 record of C3 (c3_protocol §7). Prints to stdout and writes <out>/c3_r0_<part>.json.

    python -m deepvision.c3.r0 model                 §7.1 head of every ablation: shapes, parameters per block, optimiser
    python -m deepvision.c3.r0 data                  §7.3 pairs (key + label), val split = baselines, train/test overlap
    python -m deepvision.c3.r0 cache --encoder vit_b16 [--n 32]
                                                     §7.3 cached tokens / DCT vs recomputed on the first clips of every
                                                     cached set; normalisation vs timm / CLIP config (GPU or CPU)
    python -m deepvision.c3.r0 overfit --encoder vit_b16    §7.4 64 cached ViF clips (32 real, 32 fake), A0 head without
                                                     dropout, full batch, 300 steps: train AUROC must reach ~1
    python -m deepvision.c3.r0 smoke --encoder vit_b16 --train-on vif [--epochs 1]
                                                     §7.4 one epoch of A0 from the cache: finite loss, VRAM, time
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .data import ABLATIONS, CACHE_SETS, SETS, TRAIN_VARIANTS, CacheSet, is_val, set_index


def part_model() -> dict:
    from .model import C3Head, block_params, describe
    from .train import BASE, run_config

    out = {"optimiser": BASE["opt"], "loss": BASE["loss"], "ablations": {}}
    print(describe(C3Head()))
    for name in ABLATIONS:
        cfg = run_config(name)
        head = C3Head(**cfg["head"])
        out["ablations"][name] = {"head": head.cfg, "loss": cfg["loss"], "role_swap": cfg["role_swap"],
                                  "dct_shift": cfg["dct_shift"], "params": block_params(head)}
        print(name, json.dumps(out["ablations"][name]["params"]))
    return out


def part_data(rclone: str = "rclone") -> dict:
    """Every check reads the shard indexes (no clip)."""
    out = {}
    for train in ("vif_train", "aigvd_train"):
        orig = set_index(train, rclone).set_index("key")
        for v in TRAIN_VARIANTS:
            name = f"{train}_{v}"
            try:
                var = set_index(name, rclone)
            except Exception as e:  # noqa: BLE001  (variant set not on Drive yet)
                out[name] = {"error": str(e)[:200]}
                continue
            missing = ~var["key"].isin(orig.index)
            lab_ok = bool((orig.loc[var.loc[~missing, "key"], "label"].to_numpy() == var.loc[~missing, "label"].to_numpy()).all())
            out[name] = {"videos": len(var), "keys_not_in_original": int(missing.sum()), "labels_match": lab_ok,
                         "in_vif_val": int(is_val(var["video_id"]).sum()) if train == "vif_train" else None}
    from ..encsel.data import set_index as encsel_index
    from ..encsel.data import val_ids

    vif = set_index("vif_train", rclone)
    ours = set(vif.loc[is_val(vif["video_id"]), "video_id"])
    out["vif_val_equals_baselines"] = ours == val_ids(encsel_index("vif_train", rclone))
    test = set_index("vif_test", rclone)
    out["vif_train_test_shared_video_ids"] = len(set(vif["video_id"]) & set(test["video_id"]))
    tr = set_index("aigvd_train", rclone)
    for name in ("aigvd_val", "aigvd_full_t2", "aigvd_full_t1"):
        other = set_index(name, rclone)
        out[f"aigvd_train_{name}_shared_keys"] = len(set(tr["key"]) & set(other["key"]))
    for name in ("eval_orig",):
        try:
            ev = set_index(name, rclone)
            out["eval_youku_in_train_sets"] = len(set(ev["video_id"]) & (set(vif["video_id"]) | set(tr["video_id"])))
        except Exception as e:  # noqa: BLE001
            out["eval_orig"] = {"error": str(e)[:200]}
    print(json.dumps(out, indent=1))
    return out


def part_cache(encoder: str, cache: Path, n: int, rclone: str = "rclone") -> dict:
    import torch

    from ..data.stream import decode_jpeg_batch
    from .dct import dct_tokens
    from .model import build_encoder, cache_precision, encode, encoder_stats

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    precision = cache_precision(cache / encoder)
    enc = build_encoder(encoder).to(device)
    mean, std = encoder_stats(encoder, enc.model if encoder == "vit_b16" else None)
    out = {"normalisation": {"used_mean": enc.info["mean"], "used_std": enc.info["std"], "config_mean": mean,
                             "config_std": std, "equal": bool(np.allclose(enc.info["mean"], mean) and
                                                               np.allclose(enc.info["std"], std))},
           "cache_precision": precision}
    from .data import videos

    for name in sum(CACHE_SETS.values(), []):
        d = cache / encoder / name
        if not d.is_dir() or not any(d.glob("*.csv")):
            continue
        store = CacheSet(d)
        got = []
        for v in videos(name, streams=1, rclone=rclone):
            if v["key"] in store:
                got.append(v)
            if len(got) >= n:
                break
        x = decode_jpeg_batch([v["frames"] for v in got], device)
        with torch.no_grad():
            tokb = encode(enc, x, "bf16").cpu().numpy()
            tok32 = encode(enc, x, "fp32").cpu().numpy()
        tok = tok32 if precision == "fp32" else tokb  # recomputed as the cache was made
        keys = [v["key"] for v in got]
        dct = dct_tokens(x).cpu().numpy()
        a, b = tokb.reshape(-1, tokb.shape[-1]), tok32.reshape(-1, tok32.shape[-1])
        cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
        out[name] = {"n": len(keys), "cache_precision": precision,
                     "tok_max_abs_diff": float(np.abs(store.get(keys, "tok").astype(np.float32) - tok).max()),
                     "tok_max_abs": float(np.abs(tok).max()),
                     "bf16_vs_fp32_max_abs_diff": float(np.abs(tokb - tok32).max()),
                     "bf16_vs_fp32_rel_l2": float(np.linalg.norm(tokb - tok32) / np.linalg.norm(tok32)),
                     "bf16_vs_fp32_token_cos": {"min": float(cos.min()), "p01": float(np.quantile(cos, 0.01)),
                                                "median": float(np.median(cos))},
                     "dct_max_abs_diff": float(np.abs(store.get(keys, "dct").astype(np.float32) - dct).max())}
        print(name, json.dumps(out[name]))
    return out


def part_overfit(encoder: str, cache: Path, steps: int = 300) -> dict:
    import torch

    from ..eval.metrics import auroc
    from ..train.run import setup_device, set_seed
    from .loss import c3_loss
    from .model import C3Head

    device = setup_device(0.5)
    store = CacheSet(cache / encoder / "vif_train")
    m = store.meta.sort_values("key")
    keys = list(m[m["label"] == 0]["key"][:32]) + list(m[m["label"] == 1]["key"][:32])
    y = torch.tensor([0] * 32 + [1] * 32, device=device)
    tok = torch.from_numpy(store.get(keys, "tok")).float().to(device)
    dct = torch.from_numpy(store.get(keys, "dct")).float().to(device)
    set_seed(0)
    head = C3Head(dropout=0.0).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=0.05)
    curve = []
    for step in range(steps):
        loss, parts = c3_loss(head.train(), tok, dct, y, None, {})
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 50 == 49 or step == steps - 1:
            with torch.no_grad():
                s = head.eval()(tok, dct)["logit"].float().cpu().numpy()
            curve.append({"step": step + 1, "loss": parts["loss"], "train_auroc": auroc(y.cpu().numpy(), s)})
    out = {"videos": len(keys), "curve": curve, "pass": curve[-1]["train_auroc"] > 0.99}
    print(json.dumps(out, indent=1))
    return out


def part_smoke(encoder: str, train_on: str, cache: Path, epochs: int) -> dict:
    import torch

    from ..train.run import setup_device
    from .train import Data, build_head, fit, run_config

    device = setup_device(0.5)
    cfg = run_config("A0")
    cfg["opt"] = cfg["opt"] | {"max_epochs": epochs, "min_epochs": 1}
    data = Data(cache / encoder, train_on, cfg)
    head = build_head(cfg, 0)
    run_dir = Path(os.path.expanduser("~/deepvision_runs")) / f"c3_r0_smoke_{encoder}_{train_on}"
    (run_dir / "ckpt").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    prog = fit(head, data, cfg, 0, run_dir, device, stop_after_epoch=epochs)
    rec = [json.loads(l) for l in open(run_dir / "metrics.jsonl", encoding="utf-8")]
    out = {"data": data.info, "progress": prog, "metrics": rec, "seconds": round(time.time() - t0, 1),
           "max_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20) if device.type == "cuda" else 0}
    print(json.dumps(out, indent=1, default=str))
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["model", "data", "cache", "overfit", "smoke"])
    ap.add_argument("--encoder", default="vit_b16")
    ap.add_argument("--train-on", default="vif")
    ap.add_argument("--cache", default="~/deepvision_cache/c3")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--out", default="~/deepvision_runs")
    ap.add_argument("--rclone", default="rclone")
    a = ap.parse_args(argv)
    os.environ.setdefault("HF_HOME", os.path.expanduser("~/deepvision_cache/hf"))
    cache = Path(a.cache).expanduser()
    res = {"model": part_model, "data": lambda: part_data(a.rclone),
           "cache": lambda: part_cache(a.encoder, cache, a.n, a.rclone),
           "overfit": lambda: part_overfit(a.encoder, cache),
           "smoke": lambda: part_smoke(a.encoder, a.train_on, cache, a.epochs)}[a.part]()
    from ..encsel.metrics import dump_json

    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    dump_json(res, out / f"c3_r0_{a.part}.json")


if __name__ == "__main__":
    main()
