"""Score fine-tuned checkpoints: every set is streamed once and all runs score it.

    <runs>/encsel_scores/<set>/<shard>.csv   key, video_id, label, generator, n_valid, one column per run
A shard is read again only for the runs it does not hold yet, so an interrupted run continues and a checkpoint added
later (e.g. trained on AIGVD) scores only itself. When a set is complete, each run gets predictions_<set>.csv and
final.json["sets"][set] (threshold = the run's own validation threshold).

    flock ~/deepvision_runs/.gpu.lock python -m deepvision.encsel.score --sets vif_test aigvd_full_t2
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .data import META, set_index, set_spec, val_ids, videos
from .metrics import dump_json, evaluate_set

LOG = logging.getLogger("deepvision.encsel")
SCORE_SETS = ("vif_val", "vif_test", "aigvd_val", "aigvd_full_t2", "aigvd_full_t1", "aigvd_int")


def shard_columns(path: Path, keys: set) -> list[str]:
    """Run columns already held by a shard result; [] unless it holds exactly `keys`."""
    if not path.exists():
        return []
    t = pd.read_csv(path)
    if len(t) != len(keys) or set(t["key"]) != keys:
        return []
    return [c for c in t.columns if c not in META]


def merge_shard(path: Path, rows: list[dict], keys: set) -> None:
    new = pd.DataFrame(rows)
    if len(new) != len(keys) or set(new["key"]) != keys:
        raise RuntimeError(f"{path.name}: read {len(new)} videos, index lists {len(keys)}")
    if path.exists() and shard_columns(path, keys):
        old = pd.read_csv(path)
        extra = [c for c in new.columns if c not in META]
        new = old.drop(columns=[c for c in extra if c in old]).merge(new[["key", *extra]], on="key", validate="1:1")
    tmp = path.with_name(path.name + ".tmp")
    new.to_csv(tmp, index=False)
    os.replace(tmp, path)


def score_set(name: str, runs: list[str], out: Path, batch_fn_for, batch: int = 8, rclone: str = "rclone") -> pd.DataFrame:
    """batch_fn_for(list of run names) -> fn(list of clips) -> {run: scores}. Returns the complete table of the set."""
    source = "vif_train" if name == "vif_val" else name
    index = set_index(source, rclone)
    _, split, _ = set_spec(source)
    keep = val_ids(index) if name == "vif_val" else None
    wanted = index if keep is None else index[index["video_id"].isin(keep)]
    keys = {s.removesuffix(".tar"): set(g["key"]) for s, g in wanted.groupby("shard")}
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    have = {s: shard_columns(d / f"{s}.csv", k) for s, k in keys.items()}
    need = [r for r in runs if any(r not in have[s] for s in keys)]
    todo = [s for s in sorted(keys) if any(r not in have[s] for r in need)]
    LOG.info("%s: %d videos, %d shards, %d to do for %d runs", name, len(wanted), len(keys), len(todo), len(need))
    if todo:
        batch_fn = batch_fn_for(need)
        stream = videos(source, shards=[f"shards/{split}/{s}.tar" for s in todo], keep=keep, streams=1,
                        rclone=rclone, index=index)
        cur, rows, buf, n, t0 = None, [], [], 0, time.time()

        def flush_batch():
            nonlocal buf, n
            if not buf:
                return
            res = batch_fn([v["frames"] for v in buf])
            for i, v in enumerate(buf):
                rows.append({**{k: v[k] for k in META}, **{r: float(res[r][i]) for r in need}})
            n += len(buf)
            buf = []

        def flush_shard():
            nonlocal rows
            flush_batch()
            if cur is not None:
                merge_shard(d / f"{cur}.csv", rows, keys[cur])
                LOG.info("%s/%s done (%d videos, %.1f video/s)", name, cur, n, n / max(time.time() - t0, 1e-9))
            rows = []

        for v in stream:
            shard = v["shard"].removesuffix(".tar")
            if shard != cur:
                flush_shard()
                cur = shard
            buf.append(v)
            if len(buf) == batch:
                flush_batch()
        flush_shard()
    table = pd.concat([pd.read_csv(d / f"{s}.csv") for s in sorted(keys)], ignore_index=True)
    if len(table) != len(wanted):
        raise RuntimeError(f"{name}: {len(table)} scored, index lists {len(wanted)}")
    missing = [r for r in runs if r not in table or table[r].isna().any()]
    if missing:
        raise RuntimeError(f"{name}: no scores for {missing}")
    return table


def finalize(name: str, table: pd.DataFrame, run_dirs: dict[str, Path], n_boot: int = 1000) -> None:
    for run, d in run_dirs.items():
        final = json.loads((d / "final.json").read_text(encoding="utf-8"))
        df = table[["key", "video_id", "generator", "label"]].assign(score=table[run])
        df.to_csv(d / f"predictions_{name}.csv", index=False)
        final["sets"][name] = evaluate_set(name, df, final["threshold"], n_boot)
        dump_json(final, d / "final.json")


def model_batch_fn(run_dirs: dict[str, Path], device, cfg: dict):
    """Factory for score_set: loads the best checkpoint of the asked runs once."""
    loaded: dict = {}

    def build(need: list[str]):
        import torch

        from .finetune import autocast, decode
        from .models import EncoderClassifier, build_backbone

        for run in need:
            if run in loaded:
                continue
            final = json.loads((run_dirs[run] / "final.json").read_text(encoding="utf-8"))
            model = EncoderClassifier(build_backbone(final["encoder"]))
            state = torch.load(run_dirs[run] / "ckpt" / "best.pt", map_location="cpu", weights_only=False,
                               mmap=True)
            model.load_state_dict(state["model"])
            loaded[run] = model.eval().to(device)

        @torch.no_grad()
        def fn(clips):
            x = decode(clips, device)
            res = {}
            for run in need:
                with autocast(device, cfg):
                    logits = loaded[run](x)
                res[run] = torch.sigmoid(logits.float()).cpu().numpy()
            return res

        return fn

    return build


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", required=True, choices=SCORE_SETS)
    ap.add_argument("--runs", default="~/deepvision_runs")
    ap.add_argument("--pattern", default="encsel_ft_*", help="run directories to score")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--gpu-fraction", type=float, default=0.6)
    ap.add_argument("--rclone", default="rclone")
    a = ap.parse_args(argv)
    os.environ.setdefault("HF_HOME", os.path.expanduser("~/deepvision_cache/hf"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    from ..train.run import setup_device
    from .finetune import CFG

    root = Path(a.runs).expanduser()
    run_dirs = {d.name: d for d in sorted(root.glob(a.pattern))
                if (d / "final.json").exists() and (d / "ckpt" / "best.pt").exists()}
    if not run_dirs:
        raise SystemExit(f"no finished run matches {a.pattern} in {root}")
    device = setup_device(a.gpu_fraction)
    factory = model_batch_fn(run_dirs, device, CFG)
    for name in a.sets:
        table = score_set(name, list(run_dirs), root / "encsel_scores", factory, a.batch, a.rclone)
        finalize(name, table, run_dirs, a.boot)
        LOG.info("%s scored for %s", name, ", ".join(run_dirs))


if __name__ == "__main__":
    main()
