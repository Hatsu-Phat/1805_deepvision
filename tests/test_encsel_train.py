"""Torch tests of the encoder-selection data path, training loop, probe heads and shard files (no pretrained weights).
Run on the server:  flock ~/deepvision_runs/.gpu.lock env PYTHONPATH=src python scripts/run_tests.py tests/test_encsel_train.py
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from deepvision.encsel import data as D
from deepvision.encsel import extract as E
from deepvision.encsel import finetune as F
from deepvision.encsel import probe as P
from deepvision.encsel import score as S
from deepvision.encsel.models import Backbone, EncoderClassifier, hflip_where, param_groups, set_trainable

CPU = torch.device("cpu")


class Tiny(Backbone):
    def __init__(self):
        super().__init__([0.5] * 3, [0.5] * 3, 4)
        self.proj = torch.nn.Linear(3, 4)

    def encode(self, x, b, t):
        return self.proj(x.mean((2, 3))).view(b, t, -1).mean(1)


def toy_data(n: int = 48, seed: int = 0):
    rng = np.random.default_rng(seed)
    labels = np.arange(n) % 2
    frames = [rng.integers(0, 60, (8, 3, 8, 8), dtype=np.uint8) + np.uint8(150 * y) for y in labels]
    meta = pd.DataFrame({"key": [f"k{i:03d}" for i in range(n)], "video_id": [f"v{i}" for i in range(n)],
                         "label": labels, "generator": np.where(labels, "g", "real"), "n_valid": 8})
    return meta, frames


def toy_decode(clips, device):
    return torch.from_numpy(np.stack(clips)).to(device)


def toy_model(seed: int = 0):
    torch.manual_seed(seed)
    return EncoderClassifier(Tiny())


def test_view_indices():
    assert D.view_indices(16) == [0, 2, 4, 6, 9, 11, 13, 15]
    assert D.view_indices(8) == list(range(8))
    assert D.set_spec("aigvd_full_t1")[2] == 8 and D.set_spec("aigvd_full_t2")[2] == 16


def test_cache_is_used_only_when_complete():
    root = f"{D.DRIVE}/some_ds_v1"
    with tempfile.TemporaryDirectory() as tmp:
        assert D.cached_root(root, "s", tmp) == root
        shards = Path(tmp) / "some_ds_v1" / "shards"
        (shards / "s").mkdir(parents=True)
        pd.DataFrame({"shard": ["s-0.tar", "s-1.tar"]}).to_csv(shards / "s_index.csv", index=False)
        (shards / "s" / "s-0.tar").write_bytes(b"x")
        assert D.cached_root(root, "s", tmp) == root  # one shard still missing
        (shards / "s" / "s-1.tar").write_bytes(b"x")
        assert D.cached_root(root, "s", tmp) == str(Path(tmp) / "some_ds_v1")
        assert D.cached_root("/data/local", "s", tmp) == "/data/local"


def test_flips_are_deterministic_and_per_clip():
    a, b = D.flip_flags(1000, 1, 3), D.flip_flags(1000, 1, 3)
    assert (a == b).all() and not (a == D.flip_flags(1000, 1, 4)).all()
    assert 0.45 < a.mean() < 0.55 and not D.flip_flags(100, 0, 1, p=0.0).any()
    x = torch.arange(2 * 2 * 3 * 2 * 4).view(2, 2, 3, 2, 4)
    y = hflip_where(x, np.array([True, False]))
    assert torch.equal(y[0], x[0].flip(-1)) and torch.equal(y[1], x[1])


def test_epoch_yields_every_video_once():
    meta, frames = toy_data(22)
    data = D.RamData(meta, frames)
    seen, sizes = [], []
    for clips, labels, flips in data.epoch(8, 0, 1):
        sizes.append((len(clips), len(labels), len(flips)))
        seen += [int(np.flatnonzero([c is f for f in frames])[0]) for c in clips]
        assert list(labels) == [data.labels[i] for i in seen[-len(clips):]]
    assert sorted(seen) == list(range(22)) and sizes == [(8, 8, 8), (8, 8, 8), (6, 6, 6)]
    again = [lab for _, labs, _ in data.epoch(8, 0, 1) for lab in labs]
    assert again == [data.labels[i] for i in seen]


def test_learning_rate_schedule():
    spe, cap = 10, 6
    f = [F.lr_factor(s, spe, cap, 1) for s in range(spe * cap + 1)]
    assert abs(f[0] - 0.1) < 1e-12 and abs(f[9] - 1.0) < 1e-12 and abs(f[10] - 1.0) < 1e-12
    assert abs(f[35] - 0.505) < 1e-12 and abs(f[-1] - 0.01) < 1e-12  # floor: 1 % of the peak
    assert all(a >= b - 1e-12 for a, b in zip(f[10:], f[11:]))
    assert F.lr_factor(spe * cap + 25, spe, cap, 1) == f[-1]  # extended epochs: no restart


def test_extended_run_keeps_the_lr_floor_and_logs_norms():
    meta, frames = toy_data(48)
    data = D.RamData(meta.iloc[:32], frames[:32])
    cfg = _cfg() | {"max_epochs": 2, "min_epochs": 2, "patience": 3}
    with tempfile.TemporaryDirectory() as tmp:
        p = F.fit(toy_model(), data, meta.iloc[32:].reset_index(drop=True), frames[32:], cfg, 0, Path(tmp), CPU,
                  decode_fn=toy_decode)
        records = [json.loads(line) for line in (Path(tmp) / "metrics.jsonl").read_text().splitlines()]
    assert p["max_epochs"] > 2 and len(records) > 2
    lrs = [r["lr_backbone"] for r in records]
    assert all(a >= b for a, b in zip(lrs, lrs[1:])) and abs(lrs[-1] - 0.01 * cfg["lr_backbone"]) < 1e-12
    assert all(r["grad_norm_max"] >= r["grad_norm_mean"] > 0 for r in records)


def test_non_finite_gradient_stops_before_the_update():
    meta, frames = toy_data(16)
    model = toy_model()
    model.backbone.proj.weight.register_hook(lambda g: g * float("inf"))
    before = model.backbone.proj.weight.detach().clone()
    opt = F.make_optimizer(model, _cfg())
    try:
        F.train_epoch(model, opt, D.RamData(meta, frames), _cfg(), 0, 1, 0, 4, 1.0, CPU, decode_fn=toy_decode)
    except F.NonFiniteError:
        pass
    else:
        raise AssertionError("a non-finite gradient was accepted")
    assert torch.equal(before, model.backbone.proj.weight)


def test_param_groups_and_freezing():
    model = toy_model()
    set_trainable(model, True)
    groups = param_groups(model, 1e-5, 1e-3, 0.05)
    assert [(g["name"], g["lr"], g["weight_decay"]) for g in groups] == [("backbone", 1e-5, 0.05), ("head", 1e-3, 0.05)]
    assert sum(len(g["params"]) for g in groups) == len(list(model.parameters()))
    set_trainable(model, False)
    assert [g["name"] for g in param_groups(model, 1e-5, 1e-3, 0.05)] == ["head"]
    before = {k: v.clone() for k, v in model.backbone.state_dict().items()}
    opt = torch.optim.AdamW(param_groups(model, 1e-2, 1e-2, 0.05))
    meta, frames = toy_data(8)
    torch.nn.functional.binary_cross_entropy_with_logits(
        model(toy_decode(frames, CPU)), torch.as_tensor(meta.label.to_numpy(), dtype=torch.float32)).backward()
    assert all(p.grad is None for p in model.backbone.parameters())
    opt.step()
    assert all(torch.equal(v, before[k]) for k, v in model.backbone.state_dict().items())


def _cfg():
    return F.CFG | {"amp": "off", "batch": 8, "max_epochs": 12, "min_epochs": 4, "patience": 3,
                    "lr_backbone": 1e-2, "lr_head": 5e-2}


def test_fit_learns_and_resume_matches_uninterrupted():
    meta, frames = toy_data(48)
    data = D.RamData(meta.iloc[:32], frames[:32])
    vmeta, vframes = meta.iloc[32:].reset_index(drop=True), frames[32:]
    with tempfile.TemporaryDirectory() as tmp:
        a, b = Path(tmp) / "a", Path(tmp) / "b"
        a.mkdir()
        b.mkdir()
        m1 = toy_model()
        p1 = F.fit(m1, data, vmeta, vframes, _cfg(), 0, a, CPU, decode_fn=toy_decode)
        assert p1["stopped"] and p1["best"] == 1.0 and (a / "ckpt" / "best.pt").exists()
        assert p1["epoch"] == p1["best_epoch"] + 3 or p1["epoch"] == 4
        m2 = toy_model()
        F.fit(m2, data, vmeta, vframes, _cfg(), 0, b, CPU, decode_fn=toy_decode, stop_after_epoch=2)
        m3 = toy_model(123)  # different init: everything must come from the checkpoint
        p3 = F.fit(m3, data, vmeta, vframes, _cfg(), 0, b, CPU, decode_fn=toy_decode)
        assert (p3["epoch"], p3["best_epoch"], p3["step"]) == (p1["epoch"], p1["best_epoch"], p1["step"])
        for k, v in m1.state_dict().items():
            assert torch.allclose(v, m3.state_dict()[k], atol=1e-7), k


def test_one_class_training_is_refused():
    try:
        F.pos_weight_of(np.ones(5, np.int64))
    except ValueError:
        pass
    else:
        raise AssertionError("one class was accepted")
    assert F.pos_weight_of(np.array([0, 0, 1, 1, 1, 1])) == 0.5


def test_probe_head_learns_and_stops():
    rng = np.random.default_rng(0)
    y = np.arange(600) % 2
    X = torch.from_numpy((rng.normal(size=(600, 16)) + y[:, None] * 1.5).astype(np.float32))
    for kind in P.HEADS:
        model, info = P.train_head(X[:400], y[:400], X[400:], y[400:], kind, 0)
        assert info["val_auroc"] > 0.97, (kind, info["val_auroc"])
        assert 10 <= info["epochs"] <= info["max_epochs"] and info["best_epoch"] <= info["epochs"]
        assert P.predict(model, X[400:]).shape == (200,)


def test_feature_shards_round_trip_and_resume():
    rows = [{"key": f"k{i}", "video_id": f"v{i}", "label": i % 2, "generator": "g", "n_valid": 8} for i in range(5)]
    keys = {r["key"] for r in rows}
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "s"
        out.mkdir()
        feats = {"a": [np.full(3, i, np.float32) for i in range(5)]}
        assert not E.shard_done(out, "x-0", keys, ["a"])
        E.write_shard(out, "x-0", rows, feats, keys)
        assert E.shard_done(out, "x-0", keys, ["a"]) and not E.shard_done(out, "x-0", keys, ["a", "b"])
        assert not E.shard_done(out, "x-0", keys | {"k9"}, ["a"])
        X, meta = E.load_features(Path(tmp), "s", "a")
        assert X.shape == (5, 3) and X[4, 0] == 4 and list(meta.key) == [r["key"] for r in rows]
        E.check_complete(Path(tmp), "s", pd.DataFrame(rows), ("a",))
        try:  # a set extracted for another encoder only is not complete for this one
            E.check_complete(Path(tmp), "s", pd.DataFrame(rows), ("b",))
        except RuntimeError:
            pass
        else:
            raise AssertionError("missing encoder features were accepted")
        # a later pass with another encoder keeps the first one, also when the videos come in another order
        E.write_shard(out, "x-0", rows[::-1], {"b": [np.full(2, 10 + i, np.float32) for i in range(5)][::-1]}, keys)
        assert E.shard_done(out, "x-0", keys, ["a", "b"])
        Xa, meta = E.load_features(Path(tmp), "s", "a")
        Xb, _ = E.load_features(Path(tmp), "s", "b")
        assert all(Xa[i, 0] == int(k[1:]) and Xb[i, 0] == 10 + int(k[1:]) for i, k in enumerate(meta.key))
        try:
            E.write_shard(out, "x-1", rows[:4], {"a": feats["a"][:4]}, keys)
        except RuntimeError:
            pass
        else:
            raise AssertionError("an incomplete shard was written")


def test_score_shard_merge_adds_runs():
    rows = [{"key": f"k{i}", "video_id": f"v{i}", "label": i % 2, "generator": "g", "n_valid": 8, "r1": i / 10}
            for i in range(4)]
    keys = {r["key"] for r in rows}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "x.csv"
        S.merge_shard(path, rows, keys)
        assert S.shard_columns(path, keys) == ["r1"]
        second = [{k: v for k, v in r.items() if k != "r1"} | {"r2": 1 - r["r1"]} for r in rows[::-1]]
        S.merge_shard(path, second, keys)
        t = pd.read_csv(path).set_index("key")
        assert S.shard_columns(path, keys) == ["r1", "r2"]
        assert all(abs(t.loc[r["key"], "r1"] + t.loc[r["key"], "r2"] - 1) < 1e-12 for r in rows)
        assert S.shard_columns(path, keys | {"k9"}) == []
