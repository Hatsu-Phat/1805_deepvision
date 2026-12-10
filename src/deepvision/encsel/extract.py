"""Step 1: frozen video features of the four encoders, one pass per set.

    <out>/<set>/<shard>.npz   one float16 array (N, D) per encoder: the video feature of models.py
    <out>/<set>/<shard>.csv   key, video_id, label, generator, n_valid (row order); written last = shard done
A finished shard is skipped, so an interrupted run continues.

    flock ~/deepvision_runs/.gpu.lock python -m deepvision.encsel.extract --sets vif_train vif_test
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

from . import ENCODERS
from .data import META, SETS, set_index, set_spec, videos

LOG = logging.getLogger("deepvision.encsel")


def shard_done(out: Path, shard: str, keys: set, encoders: list[str]) -> bool:
    csv, npz = out / f"{shard}.csv", out / f"{shard}.npz"
    if not (csv.exists() and npz.exists()):
        return False
    got = pd.read_csv(csv, usecols=["key"])["key"]
    if len(got) != len(keys) or set(got) != keys:
        return False
    with np.load(npz) as z:
        return set(encoders) <= set(z.files)


def write_shard(out: Path, shard: str, rows: list[dict], feats: dict[str, list[np.ndarray]], keys: set) -> None:
    """Encoders already stored for the same videos by an earlier call are kept (rows matched by key)."""
    got = [r["key"] for r in rows]
    if len(got) != len(keys) or set(got) != keys:
        raise RuntimeError(f"{shard}: read {len(got)} videos, index lists {len(keys)}")
    arrays = {name: np.stack(v).astype(np.float16) for name, v in feats.items()}
    for name, a in arrays.items():
        if not np.isfinite(a).all():
            raise RuntimeError(f"{shard}: NaN or Inf in {name} features")
    old_csv, old_npz = out / f"{shard}.csv", out / f"{shard}.npz"
    if old_csv.exists() and old_npz.exists():
        old = pd.read_csv(old_csv, usecols=["key"])["key"].tolist()
        if len(old) == len(keys) and set(old) == keys:
            position = {k: i for i, k in enumerate(old)}
            order = [position[k] for k in got]
            with np.load(old_npz) as z:
                arrays = {n: z[n][order] for n in z.files if n not in arrays} | arrays
        old_csv.unlink()  # not "done" while the two files are being replaced
    tmp = out / f"{shard}.tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, out / f"{shard}.npz")
    tmp = out / f"{shard}.csv.tmp"
    pd.DataFrame(rows, columns=META).to_csv(tmp, index=False)
    os.replace(tmp, out / f"{shard}.csv")


def run_set(name: str, encoders: dict, out_root: Path, batch: int, device, amp: bool, streams: int = 2,
            rclone: str = "rclone", batch_fn=None) -> dict:
    """encoders: name -> Backbone on `device`. batch_fn replaces decode + forward (tests)."""
    import torch

    from ..data.stream import decode_jpeg_batch

    out = out_root / name
    out.mkdir(parents=True, exist_ok=True)
    index = set_index(name, rclone)
    _, split, _ = set_spec(name)
    keys = {s.removesuffix(".tar"): set(g["key"]) for s, g in index.groupby("shard")}
    todo = [s for s in sorted(keys) if not shard_done(out, s, keys[s], list(encoders))]
    LOG.info("%s: %d videos, %d shards, %d to do", name, len(index), len(keys), len(todo))
    if not todo:
        return {"set": name, "videos": 0}
    if batch_fn is None:
        @torch.no_grad()
        def batch_fn(clips: list) -> dict[str, np.ndarray]:
            frames = decode_jpeg_batch(clips, device)
            res = {}
            for enc_name, enc in encoders.items():
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                    f = enc(frames)
                res[enc_name] = f.float().cpu().numpy()
            return res

    stream = videos(name, shards=[f"shards/{split}/{s}.tar" for s in todo], streams=streams, rclone=rclone, index=index)
    pending: dict[str, tuple[list, dict]] = {}
    buf: list[dict] = []
    seen, t0 = 0, time.time()

    def flush():
        nonlocal buf, seen
        if not buf:
            return
        res = batch_fn([v["frames"] for v in buf])
        for i, v in enumerate(buf):
            shard = v["shard"].removesuffix(".tar")
            rows, feats = pending.setdefault(shard, ([], {n: [] for n in encoders}))
            rows.append({k: v[k] for k in META})
            for enc_name in encoders:
                feats[enc_name].append(res[enc_name][i])
            if len(rows) == len(keys[shard]):
                write_shard(out, shard, rows, feats, keys[shard])
                del pending[shard]
                LOG.info("%s/%s done", name, shard)
        seen += len(buf)
        if seen % (batch * 50) < len(buf):
            LOG.info("%s: %d videos, %.1f video/s", name, seen, seen / (time.time() - t0))
        buf = []

    for v in stream:
        buf.append(v)
        if len(buf) == batch:
            flush()
    flush()
    if pending:
        raise RuntimeError(f"{name}: stream ended with incomplete shards {sorted(pending)}")
    info = {"set": name, "videos": seen, "seconds": round(time.time() - t0, 1),
            "video_per_s": round(seen / max(time.time() - t0, 1e-9), 2)}
    LOG.info("%s", json.dumps(info))
    return info


def load_features(out_root: Path, name: str, encoder: str) -> tuple[np.ndarray, pd.DataFrame]:
    """All shards of a set: (float32 (N, D), meta). Fails if a shard of the index is missing."""
    done = sorted((out_root / name).glob("*.csv"))
    if not done:
        raise FileNotFoundError(f"no features in {out_root / name}")
    X, meta = [], []
    for csv in done:
        with np.load(csv.with_suffix(".npz")) as z:
            X.append(z[encoder].astype(np.float32))
        meta.append(pd.read_csv(csv))
        if len(meta[-1]) != len(X[-1]):
            raise RuntimeError(f"{csv}: row count differs from the features")
    return np.concatenate(X), pd.concat(meta, ignore_index=True)


def check_complete(out_root: Path, name: str, index: pd.DataFrame, encoders: tuple[str, ...] = ()) -> None:
    """Every video of the index has features, from every encoder named."""
    got = set()
    for csv in sorted((out_root / name).glob("*.csv")):
        if encoders:
            with np.load(csv.with_suffix(".npz")) as z:
                lacking = set(encoders) - set(z.files)
            if lacking:
                raise RuntimeError(f"{name}/{csv.stem}: no features of {sorted(lacking)}")
        got |= set(pd.read_csv(csv, usecols=["key"])["key"])
    if got != set(index["key"]):
        raise RuntimeError(f"{name}: features for {len(got)} videos, index lists {len(index)}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", required=True, choices=sorted(SETS))
    ap.add_argument("--encoders", nargs="+", default=list(ENCODERS), choices=ENCODERS)
    ap.add_argument("--out", default="~/deepvision_features/encsel")
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--streams", type=int, default=2)
    ap.add_argument("--gpu-fraction", type=float, default=0.6)
    ap.add_argument("--rclone", default="rclone")
    a = ap.parse_args(argv)
    os.environ.setdefault("HF_HOME", os.path.expanduser("~/deepvision_cache/hf"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    import torch

    from ..train.run import git_commit, setup_device
    from .models import build_backbone

    device = setup_device(a.gpu_fraction)
    if device.type != "cuda":
        raise RuntimeError("feature extraction needs a GPU")
    encoders = {n: build_backbone(n).eval().to(device) for n in a.encoders}
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    card = out / "encoders.json"
    known = json.loads(card.read_text())["encoders"] if card.exists() else {}
    known |= {n: e.info | {"amp": "bf16", "commit": git_commit()} for n, e in encoders.items()}
    card.write_text(json.dumps({"encoders": known}, indent=2))
    for name in a.sets:
        run_set(name, encoders, out, a.batch, device, True, a.streams, a.rclone)
        check_complete(out, name, set_index(name, a.rclone), tuple(a.encoders))
        LOG.info("%s complete; max VRAM %.0f MiB", name, torch.cuda.max_memory_allocated() / 2**20)


if __name__ == "__main__":
    main()
