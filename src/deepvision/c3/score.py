"""Score finished C3 runs on the test sets: every set is streamed ONCE, the frozen encoder runs once per batch and
every head scores the same tokens (c3_protocol §0: test tokens are never cached).

    <runs>/c3_scores/<encoder>/<set>/<shard>.csv   key, video_id, label, generator, n_valid,
                                                    <run> (probability of fake), <run>#<r> (raw logit of branch r)
A shard is read again only for runs it does not hold yet (resumable; later runs score only themselves). When a set
is complete every run gets predictions_<set>.csv and final.json["sets"][set] (threshold = the run's validation
threshold). The unseen-processing sets eval_<variant>[_t1] are also gathered into one gate table per source
(OpenVid-HD, Youku): final.json["sets"]["eval_gate_<view>_<source>"].

    flock ~/deepvision_runs/.gpu.lock python -m deepvision.c3.score --encoder vit_b16 --runs-glob 'c3_vit_b16_*'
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

from ..encsel.metrics import dump_json, evaluate_set, intervention_gate
from ..encsel.score import merge_shard, shard_columns
from .data import EVAL_VARIANTS, set_index, set_spec, videos

LOG = logging.getLogger("deepvision.c3")
META = ["key", "video_id", "label", "generator", "n_valid"]
TEST_SETS = ["vif_test", "aigvd_full_t2", "aigvd_full_t1", "aigvd_int", "aigvd_int_t1",
             *[f"eval_{v}" for v in EVAL_VARIANTS], *[f"eval_{v}_t1" for v in EVAL_VARIANTS]]


def columns_of(run: str, branches: list[str]) -> list[str]:
    return [run, *[f"{run}#{r}" for r in branches]]


def score_set(name: str, runs: dict[str, list[str]], out: Path, batch_fn_for, batch: int = 8,
              rclone: str = "rclone") -> pd.DataFrame:
    """runs: run -> its branches. batch_fn_for(list of runs) -> fn(clips) -> {column: values}."""
    index = set_index(name, rclone)
    _, split, _ = set_spec(name)
    keys = {s.removesuffix(".tar"): set(g["key"]) for s, g in index.groupby("shard")}
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    have = {s: shard_columns(d / f"{s}.csv", k) for s, k in keys.items()}
    need = [r for r in runs if any(r not in have[s] for s in keys)]
    todo = [s for s in sorted(keys) if any(r not in have[s] for r in need)]
    LOG.info("%s: %d videos, %d shards, %d to do for %d runs", name, len(index), len(keys), len(todo), len(need))
    if todo:
        fn = batch_fn_for(need)
        cur, rows, buf, n, t0 = None, [], [], 0, time.time()

        def flush_batch():
            nonlocal buf, n
            if buf:
                res = fn([v["frames"] for v in buf])
                for i, v in enumerate(buf):
                    rows.append({**{k: v[k] for k in META}, **{c: float(a[i]) for c, a in res.items()}})
                n += len(buf)
                buf = []

        def flush_shard():
            nonlocal rows
            flush_batch()
            if cur is not None:
                merge_shard(d / f"{cur}.csv", rows, keys[cur])
                LOG.info("%s/%s done (%d videos, %.1f video/s)", name, cur, n, n / max(time.time() - t0, 1e-9))
            rows = []

        for v in videos(name, shards=[f"shards/{split}/{s}.tar" for s in todo], index=index, streams=1, rclone=rclone):
            shard = v["shard"].removesuffix(".tar")
            if shard != cur:
                flush_shard()
                cur = shard
            buf.append(v)
            if len(buf) == batch:
                flush_batch()
        flush_shard()
    table = pd.concat([pd.read_csv(d / f"{s}.csv") for s in sorted(keys)], ignore_index=True)
    if len(table) != len(index):
        raise RuntimeError(f"{name}: {len(table)} scored, index lists {len(index)}")
    missing = [r for r in runs if r not in table or table[r].isna().any()]
    if missing:
        raise RuntimeError(f"{name}: no scores for {missing}")
    return table


def finalize(name: str, table: pd.DataFrame, run_dirs: dict[str, Path], branches: dict[str, list[str]],
             n_boot: int = 1000) -> None:
    for run, d in run_dirs.items():
        final = json.loads((d / "final.json").read_text(encoding="utf-8"))
        df = table[["key", "video_id", "generator", "label"]].assign(score=table[run])
        for r in branches[run]:
            df[f"logit_{r}"] = table[f"{run}#{r}"]
        df.to_csv(d / f"predictions_{name}.csv", index=False)
        kind = "aigvd_int" if name.startswith("aigvd_int") else name
        if not name.startswith("eval_"):
            final["sets"][name] = evaluate_set(kind, df, final["threshold"], n_boot)
        dump_json(final, d / "final.json")


def finalize_eval_gate(run_dirs: dict[str, Path], view: str) -> None:
    """eval_<variant>[_t1] -> gate per source: AUROC(variant vs orig) and dFPR at the run's threshold."""
    suffix = "_t1" if view == "t1" else ""
    for run, d in run_dirs.items():
        parts = []
        for v in EVAL_VARIANTS:
            f = d / f"predictions_eval_{v}{suffix}.csv"
            if not f.exists():
                return
            parts.append(pd.read_csv(f).assign(variant=v))
        allp = pd.concat(parts, ignore_index=True)
        final = json.loads((d / "final.json").read_text(encoding="utf-8"))
        for src, g in allp.groupby("generator"):
            g = g.assign(generator=g["generator"] + "@" + g["variant"])
            gate = intervention_gate(g, final["threshold"])
            final["sets"][f"eval_gate_{view}_{src}"] = {"gate": gate.to_dict("records"),
                                                       "gate_pass": bool(gate["pass"].all())}
        dump_json(final, d / "final.json")


def run_precision(run_dirs: dict[str, Path]) -> str:
    """Encoder precision the heads were trained on (their token cache); one encoder pass serves all, so it must agree."""
    got = {json.loads((d / "final.json").read_text(encoding="utf-8"))["data"].get("encoder_precision", "bf16")
           for d in run_dirs.values()}
    if len(got) != 1 or got & {"unknown"}:
        raise RuntimeError(f"runs trained on token caches of precision {sorted(got)}: score them separately")
    return got.pop()


def heads_batch_fn(run_dirs: dict[str, Path], encoder_name: str, device, precision: str = "fp32"):
    """Factory for score_set: one encoder, the best head of every asked run."""
    import torch

    from ..data.stream import decode_jpeg_batch
    from .dct import dct_tokens
    from .model import C3Head, build_encoder, encode

    enc = build_encoder(encoder_name).to(device)
    loaded: dict = {}

    def build(need: list[str]):
        for run in need:
            if run not in loaded:
                state = torch.load(run_dirs[run] / "ckpt" / "best.pt", map_location="cpu", weights_only=False)
                head = C3Head(**state["head_cfg"])
                head.load_state_dict(state["model"])
                cfg = json.loads((run_dirs[run] / "final.json").read_text(encoding="utf-8"))["config"]
                loaded[run] = (head.eval().to(device), int(cfg.get("dct_shift", 0)))

        @torch.no_grad()
        def fn(clips):
            x = decode_jpeg_batch(clips, device)
            tok = encode(enc, x, precision, with_cls=True).half().float()  # as the heads were trained (fp16 cache of these tokens)
            dct = {s: dct_tokens(x, s).half().float() for s in {sh for _, sh in loaded.values()}}
            res = {}
            for run in need:
                head, sh = loaded[run]
                o = head(tok, dct[sh])
                res[run] = torch.sigmoid(o["logit"]).cpu().numpy()
                for r, lg in o["branch"].items():
                    res[f"{run}#{r}"] = lg.cpu().numpy()
            return res

        return fn

    return build


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", required=True, choices=["vit_b16", "clip_b16"])
    ap.add_argument("--runs-glob", default=None, help="default c3_<encoder>_*")
    ap.add_argument("--sets", nargs="+", default=TEST_SETS)
    ap.add_argument("--runs", default="~/deepvision_runs")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--gpu-fraction", type=float, default=0.5)
    ap.add_argument("--rclone", default="rclone")
    a = ap.parse_args(argv)
    os.environ.setdefault("HF_HOME", os.path.expanduser("~/deepvision_cache/hf"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from ..train.run import setup_device

    device = setup_device(a.gpu_fraction)
    root = Path(a.runs).expanduser()
    run_dirs = {d.name: d for d in sorted(root.glob(a.runs_glob or f"c3_{a.encoder}_*"))
                if (d / "final.json").exists() and (d / "ckpt" / "best.pt").exists()}
    if not run_dirs:
        raise SystemExit("no finished run")
    branches = {r: json.loads((d / "final.json").read_text(encoding="utf-8"))["head_cfg"]["branches"]
                for r, d in run_dirs.items()}
    precision = run_precision(run_dirs)
    logging.getLogger("deepvision").info("encoder precision %s (from the training caches)", precision)
    build = heads_batch_fn(run_dirs, a.encoder, device, precision)
    out = root / "c3_scores" / a.encoder
    for name in a.sets:
        table = score_set(name, branches, out, build, a.batch, a.rclone)
        finalize(name, table, run_dirs, branches)
    for view in ("t2", "t1"):
        finalize_eval_gate(run_dirs, view)


if __name__ == "__main__":
    main()
