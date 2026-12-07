"""Sets of the encoder selection and how their clips are read (C2 v3 shards).

A set is (root, split, clip length). T2 clips hold 16 frames and the model sees 0,2,4,6,9,11,13,15; T1 clips hold
8 frames and the model sees all of them. A few AIGVDBench T2 clips are shorter than 16 frames: a missing index
repeats the last frame present (features.extract / stream.select_frames behaviour); `n_valid` records it.
vif_val is the 10 % of vif_train picked by name hash (features.scout.split_val, the split of the baselines).
"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.stream import ShardStream, is_remote, read_index, shard_paths
from ..features.extract import FRAME_INDICES

LOG = logging.getLogger("deepvision.encsel")
DRIVE = "gdrive:DeepVision"
TRSUB = "~/deepvision_cache/aigvd_trsub/aigvd_trsub_c2v3c23_v1"  # local copy of the PROTOCOL §3b sub-sample
CACHE = "~/deepvision_cache/c2v3"  # read-only copies of C2 v3 datasets (2026-12-07), used when complete
VAL_FRAC = 0.10

# name -> (root, split, frames per stored clip)
SETS = {
    "vif_train": (f"{DRIVE}/vif_c2v3c23_v1", "vif_train", 16),
    "vif_test": (f"{DRIVE}/vif_c2v3c23_v1", "vif_test", 16),
    "aigvd_full_t2": (f"{DRIVE}/aigvd_full_c2v3c23_v1", "aigvd_test", 16),
    "aigvd_full_t1": (f"{DRIVE}/aigvd_full_c2v3c23s_v1", "aigvd_test", 8),
    "aigvd_int": (f"{DRIVE}/aigvd_int_c2v3c23_v1", "aigvd_int", 16),
    "aigvd_train": (TRSUB, "aigvd_train_sub", 16),
    "aigvd_val": (TRSUB, "aigvd_val_sub", 16),
}
META = ["key", "video_id", "label", "generator", "n_valid"]


def view_indices(clip_frames: int) -> list[int]:
    if clip_frames == 16:
        return list(FRAME_INDICES)
    if clip_frames == 8:
        return list(range(8))
    raise ValueError(f"unknown clip length {clip_frames}")


def cached_root(root: str, split: str, cache: str = CACHE) -> str:
    """The read-only local copy <cache>/<dataset> of a Drive dataset when it holds the split's index and every shard
    the index lists (a copy still running does not count); otherwise `root` itself."""
    if not root.startswith(f"{DRIVE}/"):
        return root
    local = Path(os.path.expanduser(cache)) / root.rsplit("/", 1)[-1]
    index = local / "shards" / f"{split}_index.csv"
    if not index.is_file():
        return root
    shards = pd.read_csv(index, usecols=["shard"])["shard"].unique()
    if not all((local / "shards" / split / s).is_file() for s in shards):
        return root
    return str(local)


def set_spec(name: str) -> tuple[str, str, int]:
    root, split, frames = SETS[name]
    root = cached_root(root, split)
    return (root if is_remote(root) else os.path.expanduser(root)), split, frames


def set_index(name: str, rclone: str = "rclone") -> pd.DataFrame:
    root, split, frames = set_spec(name)
    index = read_index(root, split, rclone)
    LOG.info("%s: %d videos from %s", name, len(index), root)
    if index["key"].duplicated().any():
        raise RuntimeError(f"{name}: duplicate keys in the index")
    if "n_frames" in index and int(index["n_frames"].max()) != frames:
        raise RuntimeError(f"{name}: clips of {int(index['n_frames'].max())} frames, expected {frames}")
    return index


def val_ids(index: pd.DataFrame) -> set[str]:
    from ..features.scout import split_val  # imports torch

    return set(index.loc[split_val(index, VAL_FRAC), "video_id"])


def videos(name: str, shards: list[str] | None = None, keep: set[str] | None = None, streams: int = 2,
           rclone: str = "rclone", index: pd.DataFrame | None = None, **kwargs):
    """ShardStream over a set (JPEG bytes of the 8 frames the model sees)."""
    root, split, frames = set_spec(name)
    if shards is None:
        shards = shard_paths(set_index(name, rclone) if index is None else index, split)
    return ShardStream(root, shards, keep=keep, streams=streams, rclone=rclone, frame_indices=view_indices(frames),
                       **kwargs)


def load_ram(name: str, keep: set[str] | None = None, rclone: str = "rclone", streams: int = 2) -> tuple[pd.DataFrame, list]:
    """The 8 JPEGs of every video of a set (or of the videos in `keep`) held in memory, sorted by key.
    Returns (meta, frames) with frames[i] = list of 8 JPEG byte strings of row i of meta."""
    index = set_index(name, rclone)
    expected = index if keep is None else index[index["video_id"].isin(keep)]
    t0 = time.time()
    items = [(v["key"], v["video_id"], v["label"], v["generator"], v["n_valid"], v["frames"])
             for v in videos(name, keep=keep, streams=streams, rclone=rclone, index=index)]
    items.sort(key=lambda r: r[0])
    meta = pd.DataFrame([r[:5] for r in items], columns=META)
    if len(meta) != len(expected) or set(meta["key"]) != set(expected["key"]):
        raise RuntimeError(f"{name}: read {len(meta)} videos, index lists {len(expected)}")
    size = sum(len(b) for r in items for b in r[5]) / 2**20
    LOG.info("%s: %d videos in memory (%.0f MiB of JPEG), %.0f s", name, len(meta), size, time.time() - t0)
    return meta, [r[5] for r in items]


def flip_flags(n: int, seed: int, epoch: int, p: float = 0.5) -> np.ndarray:
    """Horizontal flip decision per sample position, fixed by (seed, epoch) so a resumed run repeats it."""
    return np.random.default_rng([seed, epoch, 1]).random(n) < p


class RamData:
    """Training videos held in memory; order and flips depend only on (seed, epoch)."""

    def __init__(self, meta: pd.DataFrame, frames: list):
        if len(meta) != len(frames):
            raise ValueError("meta and frames differ in length")
        self.meta, self.frames = meta.reset_index(drop=True), frames
        self.labels = self.meta["label"].to_numpy(np.int64)

    def __len__(self) -> int:
        return len(self.meta)

    def epoch(self, batch: int, seed: int, epoch: int, flip: float = 0.5):
        """Yields (frames: list[B][8] of bytes, labels (B,), flips (B,) bool), every video once."""
        order = np.random.default_rng([seed, epoch]).permutation(len(self))
        flips = flip_flags(len(self), seed, epoch, flip)
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            yield [self.frames[j] for j in idx], self.labels[idx], flips[i:i + len(idx)]


class StreamData:
    """Training videos streamed from class-mixed local shards (AIGVD sub-sample): shard order and a shuffle
    buffer depend on (seed, epoch). One stream, so the order is reproducible."""

    def __init__(self, name: str, buffer: int = 2000, rclone: str = "rclone"):
        self.name, self.buffer, self.rclone = name, buffer, rclone
        self.index = set_index(name, rclone)
        self.meta = self.index
        self.labels = self.index["label"].to_numpy(np.int64)

    def __len__(self) -> int:
        return len(self.index)

    def epoch(self, batch: int, seed: int, epoch: int, flip: float = 0.5):
        stream = videos(self.name, streams=1, rclone=self.rclone, index=self.index, shuffle_shards=True,
                        shuffle_buffer=self.buffer, seed=seed)
        stream.set_epoch(epoch)
        flips = flip_flags(len(self), seed, epoch, flip)
        buf, seen = [], 0
        for v in stream:
            buf.append((v["frames"], v["label"]))
            if len(buf) == batch:
                yield [b[0] for b in buf], np.array([b[1] for b in buf], np.int64), flips[seen:seen + batch]
                seen += batch
                buf = []
        if buf:
            yield [b[0] for b in buf], np.array([b[1] for b in buf], np.int64), flips[seen:seen + len(buf)]
            seen += len(buf)
        if seen != len(self):
            raise RuntimeError(f"{self.name}: epoch read {seen} videos, index lists {len(self)}")
