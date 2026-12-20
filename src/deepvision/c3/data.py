"""C3 sets, token cache reader, pair sampler and ablation configurations (no torch at import).

Sets are (root, split, frames per stored clip). C3 sees EVERY stored frame (T2: 16, T1: 8), unlike the encoder
selection which used 8 of 16. Variant sets come from the C1 variant datasets (scripts/c3/variants.py in the workspace):
split "<set>_<variant>", key "<generator>/<video_id>" = key of the original clip (the pairing key).
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.stream import ShardStream, is_remote, read_index, shard_paths
from ..encsel.data import CACHE, DRIVE, TRSUB, cached_root

VAR_T2 = f"{DRIVE}/c3var_c2v3c23_v1"
VAR_T1 = f"{DRIVE}/c3var_c2v3c23s_v1"
TRAIN_VARIANTS = ("r480", "r320", "fpsrep", "cut", "crf18")
EVAL_VARIANTS = ("orig", "reenc", "crf28", "crf33", "r240", "blur1", "jpeg60", "lanczos320")
PAIR_POOLS = {"S": ("r480", "r320"), "T": ("fpsrep", "cut"), "F": ("r480", "r320", "crf18")}
G_POOL = ("r480", "r320")  # branch G (CLS): same downscale pairs as S; only in the pools of heads with G
VAL_FRAC = 0.10

SETS = {
    "vif_train": (f"{DRIVE}/vif_c2v3c23_v1", "vif_train", 16),
    "vif_test": (f"{DRIVE}/vif_c2v3c23_v1", "vif_test", 16),
    "aigvd_train": (TRSUB, "aigvd_train_sub", 16),
    "aigvd_val": (TRSUB, "aigvd_val_sub", 16),
    "aigvd_full_t2": (f"{DRIVE}/aigvd_full_c2v3c23_v1", "aigvd_test", 16),
    "aigvd_full_t1": (f"{DRIVE}/aigvd_full_c2v3c23s_v1", "aigvd_test", 8),
    "aigvd_int": (f"{DRIVE}/aigvd_int_c2v3c23_v1", "aigvd_int", 16),
    "aigvd_int_t1": (f"{DRIVE}/aigvd_int_c2v3c23s_v1", "aigvd_int", 8),
}
for _v in TRAIN_VARIANTS:
    SETS[f"vif_train_{_v}"] = (VAR_T2, f"vif_train_{_v}", 16)
    SETS[f"aigvd_train_{_v}"] = (VAR_T2, f"aigvd_train_{_v}", 16)
for _v in EVAL_VARIANTS:
    SETS[f"eval_{_v}"] = (VAR_T2, f"eval_{_v}", 16)
    SETS[f"eval_{_v}_t1"] = (VAR_T1, f"eval_{_v}", 8)

# what is cached (training) and what is only streamed (test, c3_protocol §0: test tokens are never cached)
CACHE_SETS = {"vif": ["vif_train", *[f"vif_train_{v}" for v in TRAIN_VARIANTS]],
              "aigvd": ["aigvd_train", "aigvd_val", *[f"aigvd_train_{v}" for v in TRAIN_VARIANTS]]}

# ablations (c3_protocol §5); core first. Each entry overrides head / loss / pair settings of A0.
ABLATIONS = {
    "A0": {},
    "A1": {"head": {"branches": ["T", "F"]}},
    "A2": {"head": {"branches": ["S", "F"]}},
    "A3": {"head": {"branches": ["S", "T"]}},
    "A4": {"head": {"branches": ["S"]}},
    "A5": {"head": {"branches": ["T"]}},
    "A6": {"head": {"branches": ["F"]}},
    "A7": {"loss": {"inv": "none", "lam": 0.0}},
    "A8": {"loss": {"inv": "fused"}},
    "A9": {"role_swap": True},
    "A10a": {"head": {"mixer": "conv"}},
    "A10b": {"head": {"mixer": "none"}},
    "A11": {"dct_shift": 4},
    # with the global branch G (approved 20/12, c3_protocol "Nhánh G"); B0 = S + T + F + G, A0 = B0 without G
    "B0": {"head": {"branches": ["S", "T", "F", "G"]}},
    "B1": {"head": {"branches": ["G"]}},
    "B2": {"head": {"branches": ["T", "F", "G"]}},
    "B3": {"head": {"branches": ["S", "F", "G"]}},
    "B4": {"head": {"branches": ["S", "T", "G"]}},
    "B7": {"head": {"branches": ["S", "T", "F", "G"]}, "loss": {"inv": "none", "lam": 0.0}},
}
CORE = ("A0", "A1", "A2", "A3", "A7", "A8", "A9")


def ablation_config(name: str, base: dict) -> dict:
    """base: {"head": {...}, "loss": {...}, "role_swap": False, "dct_shift": 0, ...}; returns a new dict."""
    over = ABLATIONS[name]
    cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in base.items()}
    for k, v in over.items():
        cfg[k] = cfg.get(k, {}) | v if isinstance(v, dict) else v
    cfg["ablation"] = name
    return cfg


def pair_pools(role_swap: bool = False, inv: str = "branch", with_g: bool = False) -> dict[str, tuple[str, ...]]:
    if inv == "fused":
        return {"fused": TRAIN_VARIANTS}
    pools = dict(PAIR_POOLS)
    if role_swap:  # A9: S gets the frame-rate / length pairs, T the downscale pairs
        pools["S"], pools["T"] = PAIR_POOLS["T"], PAIR_POOLS["S"]
    if with_g:
        pools["G"] = G_POOL
    return pools


def name_bucket(video_id: str) -> float:
    """= features.scout.name_bucket (vif_val: first 10 % of the name hash, the split of the baselines)."""
    return int(hashlib.sha1(str(video_id).encode()).hexdigest()[:8], 16) / 2**32


def is_val(video_ids) -> np.ndarray:
    return np.array([name_bucket(v) < VAL_FRAC for v in video_ids])


def set_spec(name: str, cache: str = CACHE) -> tuple[str, str, int]:
    root, split, frames = SETS[name]
    root = cached_root(root, split, cache)
    return (root if is_remote(root) else os.path.expanduser(root)), split, frames


def set_index(name: str, rclone: str = "rclone") -> pd.DataFrame:
    root, split, frames = set_spec(name)
    index = read_index(root, split, rclone)
    if index["key"].duplicated().any():
        raise RuntimeError(f"{name}: duplicate keys in the index")
    if "n_frames" in index and int(index["n_frames"].max()) != frames:
        raise RuntimeError(f"{name}: clips of {int(index['n_frames'].max())} frames, expected {frames}")
    return index


def videos(name: str, shards: list[str] | None = None, index: pd.DataFrame | None = None, streams: int = 2,
           rclone: str = "rclone", keep: set | None = None) -> ShardStream:
    root, split, frames = set_spec(name)
    if shards is None:
        shards = shard_paths(set_index(name, rclone) if index is None else index, split)
    return ShardStream(root, shards, keep=keep, streams=streams, rclone=rclone, frame_indices=list(range(frames)))


# ------------------------------------------------------------------------------------------------ cache reader
class CacheSet:
    """Cached tokens of one set: <dir>/<shard>.csv (written last) + <shard>.tok.npy (n, T, 49, D) fp16 +
    <shard>.dct.npy / <shard>.dct4.npy (n, T, 49, 126) fp16 + <shard>.cls.npy (n, T, D) fp16, opened as memory maps."""

    FIELDS = ("tok", "dct", "dct4", "cls")

    def __init__(self, path: Path):
        self.path = Path(path)
        csvs = sorted(self.path.glob("*.csv"))
        if not csvs:
            raise FileNotFoundError(f"no cached shard in {self.path}")
        metas, self.arrays = [], []
        for i, c in enumerate(csvs):
            m = pd.read_csv(c)
            arr = {f: np.load(c.with_suffix(f".{f}.npy"), mmap_mode="r") for f in self.FIELDS
                   if c.with_suffix(f".{f}.npy").exists()}
            if any(len(a) != len(m) for a in arr.values()):
                raise RuntimeError(f"{c}: rows differ from the arrays")
            metas.append(m.assign(_shard=i, _row=np.arange(len(m))))
            self.arrays.append(arr)
        self.meta = pd.concat(metas, ignore_index=True)
        if self.meta["key"].duplicated().any():
            raise RuntimeError(f"{self.path}: duplicate keys")
        self.pos = dict(zip(self.meta["key"], zip(self.meta["_shard"], self.meta["_row"])))

    def __len__(self):
        return len(self.meta)

    def __contains__(self, key):
        return key in self.pos

    def get(self, keys: list[str], field: str) -> np.ndarray:
        """Rows of `keys` (all present) stacked, fp16."""
        return np.stack([self.arrays[s][field][r] for s, r in (self.pos[k] for k in keys)])

    def tokens(self, keys: list[str], with_cls: bool = False) -> np.ndarray:
        """(n, T, 49, D), or (n, T, 50, D) with the CLS as the last token (input of a head with branch G)."""
        tok = self.get(keys, "tok")
        return np.concatenate([tok, self.get(keys, "cls")[:, :, None]], 2) if with_cls else tok


GEN_WEIGHT_CAP = 3.0


def gen_weights(gens: np.ndarray, labels: np.ndarray, has_pair: np.ndarray, cap: float = GEN_WEIGHT_CAP) -> dict:
    """{fake generator: weight} for the generators with at least one pair: w_g = c / coverage_g, c such that the
    weights average 1 over the fake pairs, then min(w_g, cap). Generators without pairs are absent (no pair to weigh)."""
    fake = labels == 1
    cov = {}
    for g in np.unique(gens[fake]):
        m = fake & (gens == g)
        if has_pair[m].any():
            cov[g] = (float(has_pair[m].mean()), int(has_pair[m].sum()))
    if not cov:
        return {}
    n_pairs = sum(n for _, n in cov.values())
    # sum_g n_pairs_g * c / cov_g = n_pairs  ->  c = n_pairs / sum_g (n_pairs_g / cov_g)
    c = n_pairs / sum(n / f for f, n in cov.values())
    return {g: min(c / f, cap) for g, (f, _) in cov.items()}


class PairSampler:
    """Batches of original clips with, for every pair pool, one variant per clip drawn uniformly among the variants
    cached for that clip; order and draws depend only on (seed, epoch)."""

    def __init__(self, orig: CacheSet, variants: dict[str, CacheSet], keys: list[str], pools: dict, dct_field="dct",
                 gen_balance: bool = True, gen_cap: float = GEN_WEIGHT_CAP, with_cls: bool = False):
        self.with_cls = with_cls
        self.orig, self.variants, self.keys = orig, variants, list(keys)
        self.pools, self.dct_field = pools, dct_field
        meta = orig.meta.set_index("key").loc[self.keys]
        self.labels = meta["label"].to_numpy(np.int64)
        gens = meta["generator"].astype(str).to_numpy()
        has = {p: np.array([any(k in variants[v] for v in vs if v in variants) for k in self.keys], dtype=bool)
               for p, vs in pools.items()}
        self.coverage = {p: float(h.mean()) if len(h) else 0.0 for p, h in has.items()}
        # (ii) R0-C1 review 16/12: fake rows of a pool weighted by the inverse pair coverage of their generator, among
        # the generators that HAVE pairs in that pool, normalised to mean 1 over the fake pairs, capped at gen_cap.
        self.gen_weight = {p: (gen_weights(gens, self.labels, h, gen_cap) if gen_balance else {}) for p, h in has.items()}
        self.row_weight = {p: np.array([self.gen_weight[p].get(g, 1.0) if y == 1 else 1.0
                                        for g, y in zip(gens, self.labels)], dtype=np.float32) for p in pools}

    def __len__(self):
        return len(self.keys)

    def draw(self, keys: list[str], pool: tuple, rng) -> list[str | None]:
        out = []
        for k in keys:
            have = [v for v in pool if v in self.variants and k in self.variants[v]]
            out.append(have[rng.integers(len(have))] if have else None)
        return out

    def gather(self, keys: list[str], chosen: list[str | None]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(tok, dct, mask) of the chosen variants; rows without a pair hold the original clip."""
        tok = self.orig.tokens(keys, self.with_cls)
        dct = self.orig.get(keys, self.dct_field).copy()
        mask = np.array([c is not None for c in chosen])
        for v in {c for c in chosen if c}:
            rows = [i for i, c in enumerate(chosen) if c == v]
            sub = [keys[i] for i in rows]
            tok[rows] = self.variants[v].tokens(sub, self.with_cls)
            dct[rows] = self.variants[v].get(sub, self.dct_field)
        return tok, dct, mask

    def epoch(self, batch: int, seed: int, epoch: int):
        order = np.random.default_rng([seed, epoch]).permutation(len(self.keys))
        for step, i in enumerate(range(0, len(order), batch)):
            idx = order[i:i + batch]
            keys = [self.keys[j] for j in idx]
            pairs = {}
            for pi, (p, pool) in enumerate(sorted(self.pools.items(), key=lambda i: (i[0] == "G", i[0]))):
                # G last: the draws of S, T and F are the same with and without it
                rng = np.random.default_rng([seed, epoch, step, pi])
                tok, dct, mask = self.gather(keys, self.draw(keys, pool, rng))
                pairs[p] = (tok, dct, mask, np.where(mask, self.row_weight[p][idx], 0.0).astype(np.float32))
            yield {"keys": keys, "tok": self.orig.tokens(keys, self.with_cls), "dct": self.orig.get(keys, self.dct_field),
                   "y": self.labels[idx], "pairs": pairs}


def training_keys(orig: CacheSet, train_on: str) -> tuple[list[str], list[str]]:
    """(train keys, val keys). ViF: the 10 % name-hash split of the baselines; AIGVD: aigvd_val is its own set."""
    if train_on == "vif":
        v = is_val(orig.meta["video_id"])
        return list(orig.meta["key"][~v]), list(orig.meta["key"][v])
    return list(orig.meta["key"]), []
