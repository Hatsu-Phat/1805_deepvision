"""Token + DCT cache of the training sets (c3_protocol §0: training sets only; test tokens are never cached).

    <out>/<encoder>/<set>/<shard>.tok.npy    (n, T, 49, 768) fp16  frozen tokens (encoder in fp32; --precision bf16
                                                                   for autocast; recorded in <out>/<encoder>/encoder.json)
    <out>/<encoder>/<set>/<shard>.dct.npy    (n, T, 49, 126) fp16  F input, block grid on the JPEG grid
    <out>/<encoder>/<set>/<shard>.dct4.npy   (n, T, 49, 126) fp16  F input, grid moved by 4 px (A11; only with --dct4:
                                                                   +0.19 MiB / clip, A11 is an extension ablation)
    <out>/<encoder>/<set>/<shard>.cls.npy    (n, T, 768)     fp16  CLS after the final LayerNorm (branch G, 20/12). Shards
                                                                   cached before have none: running the same command
                                                                   again adds it and leaves their other files untouched
    <out>/<encoder>/<set>/<shard>.csv        key, video_id, label, generator, n_valid  (written LAST = shard done)
The arrays are written into memory maps as the shard streams in (a 3000-clip shard is 3.5 GiB of tokens, more than
the 4 GiB container RAM), so memory stays at one batch. A shard whose csv exists and lists the index keys is skipped:
an interrupted run continues with the next unfinished shard.

    flock ~/deepvision_runs/.gpu.lock python -m deepvision.c3.cache --encoder vit_b16 --sets vif_train vif_train_r480 ...
    python -m deepvision.c3.cache --encoder vit_b16 --group vif        (all cached sets of the ViF training)
    python -m deepvision.c3.cache --encoder vit_b16 --group vif --sample 500 --out ~/deepvision_cache/c3_r0
                                         (R0: the same label-balanced 500 ViF keys in the original and every variant set)
Disk (R0-C1 review 16/12): cache ONE training line at a time (vif, then aigvd after the ViF line is finished and its
cache removed); before every set the run stops if `du -s ~` + the size of the set would pass --max-home-gib (250).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .data import CACHE_SETS, SETS, set_index, set_spec, videos

LOG = logging.getLogger("deepvision.c3")
META = ["key", "video_id", "label", "generator", "n_valid"]
DCT_DIM, TOKENS = 126, 49


def shard_done(d: Path, shard: str, keys: set, fields=("tok", "dct")) -> bool:
    csv = d / f"{shard}.csv"
    if not csv.exists() or not all((d / f"{shard}.{f}.npy").exists() for f in fields):
        return False
    got = pd.read_csv(csv, usecols=["key"])["key"]
    return len(got) == len(keys) and set(got) == keys


class ShardWriter:
    def __init__(self, d: Path, shard: str, n: int, frames: int, dim: int, fields=("tok", "dct", "dct4")):
        from numpy.lib.format import open_memmap

        self.d, self.shard, self.n, self.rows = d, shard, n, []
        (d / f"{shard}.csv").unlink(missing_ok=True)
        self.tmp = {f: d / f"{shard}.{f}.tmp.npy" for f in fields}
        shape = {"tok": (n, frames, TOKENS, dim), "dct": (n, frames, TOKENS, DCT_DIM), "dct4": (n, frames, TOKENS, DCT_DIM),
                 "cls": (n, frames, dim)}
        self.arr = {f: open_memmap(self.tmp[f], mode="w+", dtype=np.float16, shape=shape[f]) for f in self.tmp}

    def add(self, metas: list[dict], arrays: dict[str, np.ndarray]) -> None:
        i = len(self.rows)
        for f, a in arrays.items():
            if f not in self.arr:
                continue
            if not np.isfinite(a).all():
                raise RuntimeError(f"{self.shard}: NaN or Inf in {f}")
            self.arr[f][i:i + len(a)] = a.astype(np.float16)
        self.rows += metas

    def close(self, keys: set) -> None:
        got = [r["key"] for r in self.rows]
        if len(got) != self.n or set(got) != keys:
            raise RuntimeError(f"{self.shard}: read {len(got)} videos, index lists {self.n}")
        for f, a in self.arr.items():
            a.flush()
            del a
        self.arr = {}
        for f, t in self.tmp.items():
            os.replace(t, self.d / f"{self.shard}.{f}.npy")
        tmp = self.d / f"{self.shard}.csv.tmp"
        pd.DataFrame(self.rows, columns=META).to_csv(tmp, index=False)
        os.replace(tmp, self.d / f"{self.shard}.csv")


def add_cls(d: Path, shard: str, stream, batch_fn, batch: int, max_diff: float = 0.02) -> int:
    """Write <shard>.cls.npy next to the finished tok / dct / csv of a shard, in the row order of its csv. The patch
    tokens computed again with the CLS must match the cached ones (mean absolute difference per clip), which proves
    that clip, row, encoder and precision are the same."""
    from numpy.lib.format import open_memmap

    meta = pd.read_csv(d / f"{shard}.csv")
    row = dict(zip(meta["key"], range(len(meta))))
    tok = np.load(d / f"{shard}.tok.npy", mmap_mode="r")
    tmp = d / f"{shard}.cls.tmp.npy"
    arr = open_memmap(tmp, mode="w+", dtype=np.float16, shape=(len(meta), tok.shape[1], tok.shape[-1]))
    done, buf = set(), []

    def flush():
        res = batch_fn([v["frames"] for v in buf])
        for i, v in enumerate(buf):
            r = row[v["key"]]
            diff = float(np.abs(tok[r].astype(np.float32) - res["tok"][i]).mean())
            if not diff <= max_diff:
                raise RuntimeError(f"{shard}: {v['key']} differs from the cached tokens (mean abs diff {diff:.4f})")
            if not np.isfinite(res["cls"][i]).all():
                raise RuntimeError(f"{shard}: NaN or Inf in cls")
            arr[r] = res["cls"][i]
            done.add(v["key"])
        buf.clear()

    for v in stream:
        buf.append(v)
        if len(buf) == batch:
            flush()
    if buf:
        flush()
    if done != set(row):
        raise RuntimeError(f"{shard}: CLS of {len(done)} videos, the csv lists {len(row)}")
    arr.flush()
    del arr
    os.replace(tmp, d / f"{shard}.cls.npy")
    return len(done)


def cache_set(name: str, out: Path, batch_fn, batch: int = 16, rclone: str = "rclone", streams: int = 1,
              limit_shards: int | None = None, fields=("tok", "dct"), keep: set | None = None) -> dict:
    """batch_fn(list of clips (JPEG bytes)) -> {"tok": (b, T, 49, D), "dct": ..., "dct4": ...} numpy.
    keep: cache only these keys (a sample; give its own `out`, a sampled shard is not the full shard)."""
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    index = set_index(name, rclone)
    if keep is not None:
        index = index[index["key"].isin(keep)]
    _, split, frames = set_spec(name)
    keys = {s.removesuffix(".tar"): set(g["key"]) for s, g in index.groupby("shard")}
    todo = [s for s in sorted(keys) if not shard_done(d, s, keys[s], fields)][:limit_shards]
    LOG.info("%s: %d videos, %d shards, %d to do", name, len(index), len(keys), len(todo))
    seen, t0 = 0, time.time()
    for shard in todo:
        writer, buf = None, []

        def flush():
            nonlocal buf, writer, seen
            if not buf:
                return
            res = batch_fn([v["frames"] for v in buf])
            if writer is None:
                writer = ShardWriter(d, shard, len(keys[shard]), frames, res["tok"].shape[-1], fields)
            writer.add([{k: v[k] for k in META} for v in buf], res)
            seen += len(buf)
            buf = []

        def stream():
            for v in videos(name, shards=[f"shards/{split}/{shard}.tar"], index=index, streams=streams, rclone=rclone,
                            keep=ids):
                if keep is None or v["key"] in keys[shard]:  # the stream filters by video_id only
                    yield v

        ids = None if keep is None else set(index.loc[index["key"].isin(keys[shard]), "video_id"].astype(str))
        if "cls" in fields and shard_done(d, shard, keys[shard], [f for f in fields if f != "cls"]):
            seen += add_cls(d, shard, stream(), batch_fn, batch)
            LOG.info("%s/%s CLS added: %d videos, %.1f video/s", name, shard, seen, seen / max(time.time() - t0, 1e-9))
            continue
        for v in stream():
            buf.append(v)
            if len(buf) == batch:
                flush()
        flush()
        writer.close(keys[shard])
        LOG.info("%s/%s done: %d videos, %.1f video/s", name, shard, seen, seen / max(time.time() - t0, 1e-9))
    return {"set": name, "videos": seen, "seconds": round(time.time() - t0, 1)}


def encoder_batch_fn(encoder, device, precision: str = "fp32", dct4: bool = False):
    import torch

    from ..data.stream import decode_jpeg_batch
    from .dct import dct_tokens
    from .model import encode

    @torch.no_grad()
    def fn(clips):
        x = decode_jpeg_batch(clips, device)
        tok = encode(encoder, x, precision, with_cls=True)
        out = {"tok": tok[:, :, :TOKENS].cpu().numpy(), "cls": tok[:, :, TOKENS].cpu().numpy(), "dct": dct_tokens(x).cpu().numpy()}
        if dct4:
            out["dct4"] = dct_tokens(x, shift=4).cpu().numpy()
        return out

    return fn


def sample_keys(index: pd.DataFrame, n: int) -> set:
    """n keys, half real / half fake, the first ones by sha1(key) (deterministic)."""
    idx = index.assign(h=[hashlib.sha1(k.encode()).hexdigest() for k in index["key"]]).sort_values("h")
    return set(pd.concat([g.head(n // 2) for _, g in idx.groupby("label")])["key"])


MIB_PER_VIDEO = {"cls": 16 * 768 * 2 / 2**20, "tok": 16 * 49 * 768 * 2 / 2**20,
                 "dct": 16 * 49 * 126 * 2 / 2**20, "dct4": 16 * 49 * 126 * 2 / 2**20}


def home_gib() -> float:
    r = subprocess.run(["du", "-s", "--block-size=1M", os.path.expanduser("~")], capture_output=True, text=True)
    return int(r.stdout.split()[0]) / 1024 if r.stdout.strip() else float("nan")


def cache_size(out: Path) -> float:
    return sum(f.stat().st_size for f in out.rglob("*.npy")) / 2**30


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", required=True, choices=["vit_b16", "clip_b16"])
    ap.add_argument("--sets", nargs="+", choices=sorted(SETS))
    ap.add_argument("--group", choices=sorted(CACHE_SETS))
    ap.add_argument("--out", default="~/deepvision_cache/c3")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--gpu-fraction", type=float, default=0.6)
    ap.add_argument("--limit-shards", type=int)
    ap.add_argument("--dct4", action="store_true", help="also cache the 4-px-shifted DCT (A11)")
    ap.add_argument("--rclone", default="rclone")
    ap.add_argument("--sample", type=int, help="cache only N label-balanced keys of --sample-from (R0), into --out")
    ap.add_argument("--sample-from", default="vif_train")
    ap.add_argument("--precision", default="fp32", choices=["fp32", "bf16"], help="encoder compute (cache is fp16)")
    ap.add_argument("--max-home-gib", type=float, default=250.0, help="stop before a set that would pass this `du ~`")
    a = ap.parse_args(argv)
    os.environ.setdefault("HF_HOME", os.path.expanduser("~/deepvision_cache/hf"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    sets = (a.sets or []) + (CACHE_SETS[a.group] if a.group else [])
    if not sets:
        ap.error("give --sets or --group")

    from ..train.run import git_commit, setup_device
    from .model import build_encoder, cache_precision

    device = setup_device(a.gpu_fraction)
    if device.type != "cuda":
        raise RuntimeError("token caching needs a GPU")
    enc = build_encoder(a.encoder).to(device)
    out = Path(a.out).expanduser() / a.encoder
    out.mkdir(parents=True, exist_ok=True)
    old = cache_precision(out)
    if old not in ("unknown", a.precision) and any(out.glob("*/*.csv")):
        raise RuntimeError(f"{out} holds {old} tokens; cache {a.precision} tokens into another --out")
    (out / "encoder.json").write_text(json.dumps(enc.info | {"precision": a.precision, "commit": git_commit()}, indent=1))
    fn = encoder_batch_fn(enc, device, a.precision, dct4=a.dct4)
    fields = ("tok", "dct", "cls", "dct4") if a.dct4 else ("tok", "dct", "cls")
    keep = sample_keys(set_index(a.sample_from, a.rclone), a.sample) if a.sample else None
    for name in sets:
        n = len(keep) if keep is not None else len(set_index(name, a.rclone))
        need, used = n * sum(MIB_PER_VIDEO[f] for f in fields) / 1024, home_gib()
        LOG.info("%s: %d videos, ~%.1f GiB to cache; du ~ = %.1f GiB (limit %.0f)", name, n, need, used, a.max_home_gib)
        if used + need > a.max_home_gib:
            raise RuntimeError(f"{name}: du ~ {used:.1f} GiB + {need:.1f} GiB would pass {a.max_home_gib:.0f} GiB")
        info = cache_set(name, out, fn, a.batch, a.rclone, limit_shards=a.limit_shards, fields=fields, keep=keep)
        LOG.info("%s; cache now %.1f GiB", json.dumps(info), cache_size(out))


if __name__ == "__main__":
    main()
