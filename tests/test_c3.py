"""C3 head, DCT input, loss, cache, pair sampler and training loop on CPU (no pretrained weights, no data).
Fixture-free, so the server runner works:  PYTHONPATH=src python scripts/run_tests.py tests/test_c3.py
"""
from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from deepvision.c3 import cache as c3cache
from deepvision.c3.data import (ABLATIONS, CORE, PAIR_POOLS, CacheSet, PairSampler, ablation_config, gen_weights, is_val,
                                pair_pools, training_keys)
from deepvision.c3.dct import block_dct, dct_matrix, dct_tokens, inverse_block_dct, luma
from deepvision.c3.loss import c3_loss, pair_mse
from deepvision.c3.model import C3Head, Mixer, TokenEncoder, block_params, describe, param_hash, pool_tokens
from deepvision.c3.train import BASE, Data, build_head, cls_stats, fit, predict, run_config
from deepvision.eval.metrics import auroc

D_IN = 32  # small encoder width for speed; the real one is 768 (checked in test_param_counts)


def _head(**kw):
    torch.manual_seed(0)
    return C3Head(**({"in_dim": D_IN} | kw)).eval()


def _inputs(b=2, t=16, seed=0, d=D_IN):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, t, 49, d, generator=g), torch.randn(b, t, 49, 126, generator=g)


# ------------------------------------------------------------------------------------------------ shapes, params
def test_shapes_t2_t1():
    head = _head()
    for t in (16, 8):
        tok, dct = _inputs(t=t)
        out = head(tok, dct)
        assert out["logit"].shape == (2,)
        assert set(out["branch"]) == {"S", "T", "F"} and all(v.shape == (2,) for v in out["branch"].values())
    try:
        head(*_inputs(t=17))
    except ValueError:
        pass
    else:
        raise AssertionError("17 frames accepted")


def test_param_counts():
    head = C3Head()  # real widths
    p = block_params(head)
    d, ffn = 256, 512
    stem = (768 * d + d) + 2 * d + (2 * d) + (d * 9 + d)  # proj, LN, mixer LN, depthwise conv
    block = 2 * (2 * d) + (3 * d * d + 3 * d) + (d * d + d) + (d * ffn + ffn) + (ffn * d + d)
    assert p["stem"] == stem, (p["stem"], stem)
    assert p["s"] == 2 * block + d + 50 * d and p["t"] == 2 * block + d + 17 * d
    assert p["f_stem"] == (126 * d + d) + 2 * d + 2 * d + d * 9 + d
    assert p["f"] == p["s"] and p["out"] == 3 * (2 * d + d + 1) and p["w"] == 3
    assert 3.0e6 < p["total"] < 3.8e6, p["total"]  # c3_protocol §2: about 3.4 M [estimate]
    assert "parameters per block" in describe(head)
    conv = block_params(C3Head(mixer="conv"))
    assert conv["stem"] - p["stem"] == d * d * 9 - d * 9
    assert block_params(C3Head(mixer="none"))["stem"] == (768 * d + d) + 2 * d


def test_ablation_heads():
    for name in ABLATIONS:
        cfg = run_config(name)
        head = C3Head(**(cfg["head"] | {"in_dim": D_IN}))
        tok, dct = _inputs()
        if "G" in head.branches:
            tok = torch.cat([tok, tok[:, :, :1]], 2)
        out = head(tok, dct)
        assert set(out["branch"]) == set(head.branches)
    assert set(run_config("A1")["head"]["branches"]) == {"T", "F"}
    assert run_config("A7")["loss"]["lam"] == 0 and run_config("A7")["loss"]["inv"] == "none"
    assert run_config("A8")["loss"]["inv"] == "fused" and run_config("A9")["role_swap"] is True
    assert run_config("A11")["dct_shift"] == 4 and run_config("A0")["loss"] == BASE["loss"]
    assert set(CORE) <= set(ABLATIONS)
    assert pair_pools(True)["S"] == PAIR_POOLS["T"] and pair_pools(True)["T"] == PAIR_POOLS["S"]
    assert pair_pools(False, "fused") == {"fused": ("r480", "r320", "fpsrep", "cut", "crf18")}
    base = {"head": {"dim": 256}, "loss": {"lam": 0.3}}
    c = ablation_config("A1", base)
    assert base["head"] == {"dim": 256} and c["head"] == {"dim": 256, "branches": ["T", "F"]}


def test_single_branch_logit_is_branch_logit():
    for r in ("S", "T", "F"):
        head = _head(branches=[r])
        out = head(*_inputs())
        assert torch.allclose(out["logit"], out["branch"][r])


# ------------------------------------------------------------------------------------------------ masks
def test_s_branch_sees_only_its_frame():
    head = _head()
    tok, dct = _inputs()
    with torch.no_grad():
        a = head.s_frames(head.stem(tok))
        tok2 = tok.clone()
        tok2[:, 5] += 3.0  # change every token of frame 5
        b = head.s_frames(head.stem(tok2))
    other = [i for i in range(16) if i != 5]
    assert torch.allclose(a[:, other], b[:, other], atol=1e-6)
    assert not torch.allclose(a[:, 5], b[:, 5])
    with torch.no_grad():  # F branch: same rule on the DCT tokens
        fa = head.f_frames(dct)
        d2 = dct.clone()
        d2[:, 3] += 1.0
        fb = head.f_frames(d2)
    assert torch.allclose(fa[:, [i for i in range(16) if i != 3]], fb[:, [i for i in range(16) if i != 3]], atol=1e-6)


def test_t_branch_sees_only_its_cell():
    head = _head()
    tok, _ = _inputs()
    with torch.no_grad():
        h = head.stem(tok)
        a = head.t_cells(h)
        h2 = h.clone()
        h2[:, :, 0] += 3.0  # one grid cell, every frame, after the stem
        b = head.t_cells(h2)
    assert torch.allclose(a[:, 1:], b[:, 1:], atol=1e-6) and not torch.allclose(a[:, 0], b[:, 0])
    # end to end: the 3x3 mixer spreads a change of cell (0, 0) to its 8-neighbourhood only
    with torch.no_grad():
        tok2 = tok.clone()
        tok2[:, :, 0] += 3.0
        c = head.t_cells(head.stem(tok2))
    near = {0, 1, 7, 8}  # (0,0), (0,1), (1,0), (1,1) on the 7 x 7 grid
    far = [i for i in range(49) if i not in near]
    assert torch.allclose(a[:, far], c[:, far], atol=1e-6)
    assert not torch.allclose(a[:, 8], c[:, 8])


def test_mixer_kinds():
    x = torch.randn(3, 49, 16)
    assert torch.equal(Mixer(16, "none")(x), x)
    for k in ("dw", "conv"):
        m = Mixer(16, k)
        torch.nn.init.zeros_(m.conv.weight)
        torch.nn.init.zeros_(m.conv.bias)
        assert torch.allclose(m(x), x)  # residual
    try:
        Mixer(16, "other")
    except ValueError:
        pass
    else:
        raise AssertionError


def test_pool_tokens_row_major():
    t = torch.arange(196, dtype=torch.float32).view(1, 196, 1)  # value = 14 * row + col
    p = pool_tokens(t).view(7, 7)
    assert p[0, 0] == (0 + 1 + 14 + 15) / 4 and p[1, 2] == (14 * 2 + 4 + 14 * 2 + 5 + 14 * 3 + 4 + 14 * 3 + 5) / 4


# ------------------------------------------------------------------------------------------------ DCT
def test_dct_orthonormal_and_invertible():
    d = dct_matrix()
    assert torch.allclose(d @ d.T, torch.eye(8, dtype=d.dtype), atol=1e-12)
    y = torch.rand(2, 224, 224, dtype=torch.float64) * 255
    assert torch.allclose(inverse_block_dct(block_dct(y)), y, atol=1e-9)


def test_dct_known_coefficients():
    y = torch.full((1, 224, 224), 10.0, dtype=torch.float64)
    c = block_dct(y)
    assert torch.allclose(c[..., 0, 0], torch.full_like(c[..., 0, 0], 80.0))  # 8 * mean for an orthonormal 2D DCT
    c[..., 0, 0] = 0
    assert c.abs().max() < 1e-9
    # basis image (u=1, v=2) of every block gives exactly that coefficient
    d = dct_matrix()
    basis = torch.outer(d[1], d[2])
    y = basis.repeat(28, 28).unsqueeze(0)
    c = block_dct(y)
    assert torch.allclose(c[..., 1, 2], torch.ones_like(c[..., 1, 2]), atol=1e-9)
    c[..., 1, 2] = 0
    assert c.abs().max() < 1e-9


def test_dct_tokens_layout_and_shift():
    g = torch.Generator().manual_seed(0)
    frames = torch.randint(0, 256, (2, 3, 3, 224, 224), generator=g, dtype=torch.uint8)
    f = dct_tokens(frames)
    assert f.shape == (2, 3, 49, 126) and torch.isfinite(f).all()
    # cell 0 = mean / std over the 16 blocks of the top-left 32 x 32 pixels
    y = luma(frames[0, 0]).double()
    c = torch.log(block_dct(y.unsqueeze(0)).flatten(-2)[..., 1:].abs() + 1e-3)[0, :4, :4].reshape(16, 63)
    assert torch.allclose(f[0, 0, 0, :63].double(), c.mean(0), atol=5e-3)  # float32 vs float64 near log(1e-3)
    assert torch.allclose(f[0, 0, 0, 63:].double(), c.std(0, unbiased=False), atol=5e-3)
    assert torch.allclose(luma(torch.tensor([[[[255]], [[0]], [[0]]]])), torch.tensor([[[0.299 * 255]]]))
    # a picture made of whole 8 x 8 blocks: the JPEG-aligned grid sees flat blocks (all AC ~0), the moved grid not
    flat = torch.arange(28).repeat_interleave(8).float().view(1, 224) * 9
    img = (flat.T + flat).clamp(0, 255).to(torch.uint8).expand(3, 224, 224).reshape(1, 1, 3, 224, 224)
    a0, a4 = dct_tokens(img), dct_tokens(img, shift=4)
    assert a0[..., :63].max() < math.log(1e-2) and a4[..., :63].max() > 0


# ------------------------------------------------------------------------------------------------ loss / grads
def test_invariance_zero_when_variant_is_original():
    head = _head().train()
    torch.manual_seed(1)
    tok, dct = _inputs(b=4)
    y = torch.tensor([0, 1, 0, 1])
    head.eval()  # no dropout: the same input gives the same logit
    pairs = {r: (tok, dct, torch.ones(4, dtype=torch.bool)) for r in ("S", "T", "F")}
    _, parts = c3_loss(head, tok, dct, y, pairs, {"lam": 1.0})
    assert all(parts[f"mse_{r}"] == 0 for r in "STF")
    _, parts = c3_loss(head, tok, dct, y, {"fused": pairs["S"]}, {"lam": 1.0, "inv": "fused"})
    assert parts["mse_fused"] == 0
    tok2 = tok + 1
    _, parts = c3_loss(head, tok, dct, y, {r: (tok2, dct, torch.ones(4, dtype=torch.bool)) for r in "STF"}, {"lam": 1})
    assert parts["mse_S"] > 0 and parts["mse_T"] > 0 and parts["mse_F"] == 0  # F reads only the DCT input
    none = {r: (tok2, dct, torch.zeros(4, dtype=torch.bool)) for r in "STF"}
    _, parts = c3_loss(head, tok, dct, y, none, {"lam": 1})
    assert parts["mse_S"] == 0
    l0, p0 = c3_loss(head, tok, dct, y, pairs, {"lam": 0.0, "inv": "none"})
    assert "mse_S" not in p0 and abs(p0["loss"] - (p0["bce"] + 0.5 * p0["bce_branch"])) < 1e-6


def test_gradients_reach_every_branch_and_w():
    head = _head().train()
    tok, dct = _inputs(b=4)
    pairs = {r: (tok + 0.5, dct + 0.5, torch.ones(4, dtype=torch.bool)) for r in "STF"}
    loss, _ = c3_loss(head, tok, dct, torch.tensor([0, 1, 0, 1]), pairs, {"lam": 0.3})
    loss.backward()
    for name, mod in (("stem", head.stem), ("s", head.s), ("t", head.t), ("f_stem", head.f_stem), ("f", head.f)):
        g = sum(float(p.grad.abs().sum()) for p in mod.parameters() if p.grad is not None)
        assert g > 0, name
    assert head.w.grad is not None and head.w.grad.abs().sum() > 0


def test_frozen_encoder_unchanged_by_training_step():
    import timm

    vit = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=0)
    enc = TokenEncoder("vit_b16", vit, [0.5] * 3, [0.5] * 3)
    assert not any(p.requires_grad for p in enc.parameters())
    enc.train()
    assert not enc.training and not enc.model.training
    before = param_hash(enc)
    frames = torch.randint(0, 256, (2, 2, 3, 224, 224), dtype=torch.uint8)
    tok = enc(frames)
    assert tok.shape == (2, 2, 49, 192) and not tok.requires_grad
    head = _head(in_dim=192).train()
    opt = torch.optim.AdamW(head.parameters(), lr=1e-2)
    loss, _ = c3_loss(head, tok, dct_tokens(frames), torch.tensor([0, 1]), None, {})
    loss.backward()
    opt.step()
    assert param_hash(enc) == before
    # tokens = final-norm patch tokens of the library model, pooled 2 x 2
    x = (frames.flatten(0, 1).float() / 255 - 0.5) / 0.5
    with torch.no_grad():
        ref = vit.forward_features(x)[:, 1:].view(4, 14, 14, 192)
    ref = ref.view(4, 7, 2, 7, 2, 192).mean((2, 4)).reshape(2, 2, 49, 192)
    assert torch.allclose(tok, ref, atol=1e-5)


def test_same_seed_same_result():
    cfg = run_config("A0")
    a, b = build_head(cfg, 3, D_IN), build_head(cfg, 3, D_IN)
    assert param_hash(a) == param_hash(b) and param_hash(a) != param_hash(build_head(cfg, 4, D_IN))
    tok, dct = _inputs(b=4)
    y = torch.tensor([0, 1, 1, 0])
    losses = []
    for h in (a, b):
        h.train()
        torch.manual_seed(11)
        loss, _ = c3_loss(h, tok, dct, y, None, {})
        losses.append(float(loss.detach()))
    assert losses[0] == losses[1]


# ------------------------------------------------------------------------------------------------ cache + sampler
def _write_set(d: Path, keys, labels, t=4, dim=D_IN, marker=0.0, shard="x-00000"):
    """Cached set whose token values encode (marker + row of the key in `keys`)."""
    d.mkdir(parents=True, exist_ok=True)
    w = c3cache.ShardWriter(d, shard, len(keys), t, dim)
    for i in range(0, len(keys), 3):
        ks = keys[i:i + 3]
        vals = np.array([marker + int(k.split("_")[-1]) for k in ks], np.float32)
        tok = np.broadcast_to(vals[:, None, None, None], (len(ks), t, 49, dim)).copy()
        dct = np.broadcast_to(vals[:, None, None, None], (len(ks), t, 49, 126)).copy()
        w.add([{"key": k, "video_id": k.split("/")[1], "label": labels[k], "generator": k.split("/")[0], "n_valid": t}
               for k in ks], {"tok": tok, "dct": dct, "dct4": dct + 0.5})
    w.close(set(keys))


def _keys(n):
    keys = [f"{'gen' if i % 2 else 'real'}/v_{i}" for i in range(n)]
    return keys, {k: int(k.startswith("gen")) for k in keys}


def test_cache_roundtrip_and_resume():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "s"
        keys, lab = _keys(10)
        _write_set(d, keys, lab)
        assert c3cache.shard_done(d, "x-00000", set(keys)) and not c3cache.shard_done(d, "x-00000", set(keys[:5]))
        cs = CacheSet(d)
        assert len(cs) == 10 and cs.get(["real/v_4", "gen/v_7"], "tok")[:, 0, 0, 0].tolist() == [4, 7]
        assert cs.get(["gen/v_1"], "dct4")[0, 0, 0, 0] == 1.5
        w = c3cache.ShardWriter(d, "x-00001", 3, 4, D_IN)  # an unfinished shard is not "done" and not read
        assert not c3cache.shard_done(d, "x-00001", {"a"}) and len(CacheSet(d)) == 10
        del w
        assert c3cache.shard_done(d, "x-00000", set(keys), ("tok", "dct", "dct4"))
        w = c3cache.ShardWriter(d, "y-00000", 2, 4, D_IN, ("tok", "dct"))  # default cache: no dct4
        w.add([{"key": f"z/v_{i}", "video_id": f"v_{i}", "label": 0, "generator": "z", "n_valid": 4} for i in (98, 99)],
              {"tok": np.ones((2, 4, 49, D_IN)), "dct": np.ones((2, 4, 49, 126)), "dct4": np.ones((2, 4, 49, 126))})
        w.close({"z/v_98", "z/v_99"})
        assert not (d / "y-00000.dct4.npy").exists() and c3cache.shard_done(d, "y-00000", {"z/v_98", "z/v_99"})


def test_cache_set_with_fake_stream():
    keys, lab = _keys(7)
    index = pd.DataFrame({"key": keys, "video_id": [k.split("/")[1] for k in keys], "label": [lab[k] for k in keys],
                          "shard": ["vif_train-00000.tar"] * 4 + ["vif_train-00001.tar"] * 3, "n_frames": 16})
    calls = []

    def fake_videos(name, shards, index, streams, rclone, keep=None):  # ignores keep: cache_set must filter by key
        calls.append(shards)
        for s in shards:
            sname = s.rsplit("/", 1)[-1]
            for k in index.loc[index["shard"] == sname, "key"]:
                yield {"key": k, "video_id": k.split("/")[1], "label": lab[k], "generator": k.split("/")[0],
                       "n_valid": 16, "frames": [int(k.split("_")[-1])] * 16, "shard": sname}

    def fn(clips):
        v = np.array([c[0] for c in clips], np.float32)
        tok = np.broadcast_to(v[:, None, None, None], (len(v), 16, 49, 8)).copy()
        return {"tok": tok, "dct": np.zeros((len(v), 16, 49, 126), np.float32)}

    saved = (c3cache.set_index, c3cache.set_spec, c3cache.videos)
    c3cache.set_index = lambda name, rclone="rclone": index
    c3cache.set_spec = lambda name: ("root", "vif_train", 16)
    c3cache.videos = fake_videos
    try:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            c3cache.cache_set("vif_train", out, fn, batch=3, limit_shards=1)
            assert len(calls) == 1 and len(CacheSet(out / "vif_train")) == 4
            c3cache.cache_set("vif_train", out, fn, batch=3)  # resume: only the second shard
            assert len(calls) == 2 and calls[1] == ["shards/vif_train/vif_train-00001.tar"]
            cs = CacheSet(out / "vif_train")
            assert len(cs) == 7 and cs.get(["gen/v_5"], "tok")[0, 15, 48, 7] == 5
        with tempfile.TemporaryDirectory() as tmp:  # R0 sample: only the kept keys, from the shards holding them
            out, keep = Path(tmp), {"real/v_0", "gen/v_5", "real/v_6"}
            c3cache.cache_set("vif_train", out, fn, batch=2, keep=keep)
            cs = CacheSet(out / "vif_train")
            assert set(cs.meta["key"]) == keep and cs.get(["real/v_6"], "tok")[0, 0, 0, 0] == 6
            n = len(calls)
            c3cache.cache_set("vif_train", out, fn, batch=2, keep=keep)  # resume: nothing left
            assert len(calls) == n
        sk = c3cache.sample_keys(index, 4)
        assert len(sk) == 4 and sum(lab[k] for k in sk) == 2 and sk == c3cache.sample_keys(index.sample(frac=1, random_state=3), 4)
    finally:
        c3cache.set_index, c3cache.set_spec, c3cache.videos = saved


def test_pair_sampler_consistency_and_determinism():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        keys, lab = _keys(20)
        _write_set(tmp / "o", keys, lab)
        _write_set(tmp / "r480", keys[:10], lab, marker=1000)
        _write_set(tmp / "fpsrep", keys[5:15], lab, marker=2000)
        orig = CacheSet(tmp / "o")
        var = {"r480": CacheSet(tmp / "r480"), "fpsrep": CacheSet(tmp / "fpsrep")}
        s = PairSampler(orig, var, keys, pair_pools(), "dct")
        assert abs(s.coverage["S"] - 0.5) < 1e-9 and abs(s.coverage["T"] - 0.5) < 1e-9
        b1 = list(s.epoch(6, seed=0, epoch=1))
        b2 = list(s.epoch(6, seed=0, epoch=1))
        assert sum(len(b["keys"]) for b in b1) == 20 and sorted(k for b in b1 for k in b["keys"]) == sorted(keys)
        for x, z in zip(b1, b2):
            assert x["keys"] == z["keys"] and all(np.array_equal(x["pairs"][p][0], z["pairs"][p][0]) for p in x["pairs"])
        for b in b1:
            idx = [int(k.split("_")[-1]) for k in b["keys"]]
            assert b["y"].tolist() == [lab[k] for k in b["keys"]]
            assert b["tok"][:, 0, 0, 0].tolist() == idx
            for p, (tok, dct, mask, w) in b["pairs"].items():
                assert np.array_equal(w, mask.astype(np.float32))  # one fake generator: weight 1 where paired, else 0
                for j, i in enumerate(idx):
                    v = tok[j, 0, 0, 0]
                    if mask[j]:
                        assert v - 1000 * round(v // 1000) == i and v >= 1000  # same video, a variant
                        assert dct[j, 0, 0, 0] == v
                    else:
                        assert v == i
                    if p == "S":
                        assert mask[j] == (i < 10)
                    if p == "T":
                        assert mask[j] == (5 <= i < 15)
        b3 = list(s.epoch(6, seed=1, epoch=1))
        assert [b["keys"] for b in b3] != [b["keys"] for b in b1]


def test_gen_weights_inverse_coverage_capped():
    gens = np.array(["a"] * 10 + ["b"] * 10 + ["c"] * 10 + ["r"] * 10)
    labels = np.array([1] * 30 + [0] * 10)
    has = np.zeros(40, bool)
    has[:10] = True       # a: coverage 1.0, 10 pairs
    has[10:12] = True     # b: coverage 0.2, 2 pairs
    has[30:40] = True     # real: ignored
    w = gen_weights(gens, labels, has, cap=100.0)
    assert set(w) == {"a", "b"}  # c has no pair: no weight
    # c = 12 / (10/1 + 2/0.2) = 0.6 -> a 0.6, b 3.0; mean over the fake pairs = (10*0.6 + 2*3) / 12 = 1
    assert abs(w["a"] - 0.6) < 1e-9 and abs(w["b"] - 3.0) < 1e-9
    has[10:12], has[12] = False, False
    has[10] = True        # b: coverage 0.1 -> uncapped weight > 3
    w = gen_weights(gens, labels, has)
    assert w["b"] == 3.0 and w["a"] < 1.0
    assert gen_weights(gens, labels, np.zeros(40, bool)) == {}


def test_pair_mse_label_balance_and_weights():
    a = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0])
    b = torch.tensor([0.0, 0.0, 0.0, 3.0, 0.0])  # se = 1, 1, 1, 4, 0
    y = torch.tensor([0, 0, 0, 1, 1])
    m = torch.tensor([True, True, True, True, False])
    assert abs(float(pair_mse(a, b, m, None, y, balance=False)) - 1.75) < 1e-6    # (1+1+1+4)/4
    assert abs(float(pair_mse(a, b, m, None, y, balance=True)) - 2.5) < 1e-6      # (mean real 1 + mean fake 4) / 2
    w = torch.tensor([1.0, 1.0, 2.0, 1.0, 5.0])
    assert abs(float(pair_mse(a, b, m, w, y, balance=True)) - 2.5) < 1e-6         # weights only reweight within a label
    a2 = torch.tensor([1.0, 0.0, 1.0, 3.0, 0.0])
    b2 = torch.tensor([0.0, 2.0, 0.0, 3.0, 0.0])  # real se 1, 4, 1 with w 1, 1, 2 -> (1 + 4 + 2) / 4 = 1.75; fake se 0
    assert abs(float(pair_mse(a2, b2, m, w, y, balance=True)) - (1.75 + 0.0) / 2) < 1e-6
    only_real = torch.tensor([True, True, False, False, False])
    assert abs(float(pair_mse(a, b, only_real, None, y, balance=True)) - 1.0) < 1e-6  # one label present: its mean
    assert float(pair_mse(a, b, torch.zeros(5, dtype=torch.bool), None, y, balance=True)) == 0.0


def test_pair_stopgrad_blocks_the_original_side():
    head = _head().eval()
    tok, dct = _inputs(b=4)
    y = torch.tensor([0, 1, 0, 1])
    pair = (tok + 0.7, dct + 0.7, torch.ones(4, dtype=torch.bool), torch.ones(4))

    def grad(cfg):
        t = tok.clone().requires_grad_(True)
        loss, _ = c3_loss(head, t, dct, y, {r: pair for r in "STF"}, cfg)
        return torch.autograd.grad(loss, t)[0]

    g_bce = grad({"lam": 0.0, "inv": "none"})
    assert torch.allclose(grad({"lam": 1.0, "pair_stopgrad": True}), g_bce, atol=1e-7)
    assert not torch.allclose(grad({"lam": 1.0}), g_bce, atol=1e-5)
    cfg = run_config("A0", pair_stopgrad=True)
    assert cfg["loss"]["pair_stopgrad"] and cfg["loss"]["pair_balance"] and not BASE["loss"]["pair_stopgrad"]


def test_pair_sampler_generator_weights():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        keys = [f"real/v_{i}" for i in range(8)] + [f"ga/v_{i}" for i in range(8, 16)] + [f"gb/v_{i}" for i in range(16, 24)]
        lab = {k: int(not k.startswith("real")) for k in keys}
        _write_set(tmp / "o", keys, lab)
        paired = keys[:8] + keys[8:16] + keys[16:18]  # real all, ga all (cov 1), gb 2/8 (cov 0.25)
        _write_set(tmp / "r480", paired, lab, marker=1000)
        s = PairSampler(CacheSet(tmp / "o"), {"r480": CacheSet(tmp / "r480")}, keys, {"S": ("r480",)}, "dct")
        # c = 10 / (8/1 + 2/0.25) = 0.625 -> ga 0.625, gb 2.5 (< cap 3)
        assert abs(s.gen_weight["S"]["ga"] - 0.625) < 1e-9 and abs(s.gen_weight["S"]["gb"] - 2.5) < 1e-9
        for b in s.epoch(5, seed=0, epoch=0):
            _, _, mask, w = b["pairs"]["S"]
            for k, m, x in zip(b["keys"], mask, w):
                want = 0.0 if not m else (1.0 if k.startswith("real") else s.gen_weight["S"][k.split("/")[0]])
                assert abs(x - want) < 1e-6
        flat = PairSampler(CacheSet(tmp / "o"), {"r480": CacheSet(tmp / "r480")}, keys, {"S": ("r480",)}, "dct",
                           gen_balance=False)
        assert flat.gen_weight["S"] == {} and set(flat.row_weight["S"].tolist()) == {1.0}


def test_single_branch_forward_matches_full_and_saves_memory():
    head = _head().eval()
    tok, dct = _inputs(b=3)
    full = head(tok, dct)
    for r in "STF":
        part = head(tok, dct, only=[r])
        assert part["logit"] is None and list(part["branch"]) == [r]
        assert torch.allclose(part["branch"][r], full["branch"][r], atol=1e-6)
    try:
        _head(branches=["S", "F"])(tok, dct, only=["T"])
        raise AssertionError("a branch outside the head must be refused")
    except ValueError:
        pass


def test_precision_records():
    from deepvision.c3.model import cache_precision
    from deepvision.c3.score import run_precision

    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        assert cache_precision(d) == "unknown"
        (d / "encoder.json").write_text(json.dumps({"amp": "bf16"}))  # caches made before 18/12
        assert cache_precision(d) == "bf16"
        (d / "encoder.json").write_text(json.dumps({"precision": "fp32"}))
        assert cache_precision(d) == "fp32"
        runs = {}
        for name, p in (("a", "fp32"), ("b", "fp32"), ("c", "bf16")):
            (d / name).mkdir()
            (d / name / "final.json").write_text(json.dumps({"data": {"encoder_precision": p}}))
            runs[name] = d / name
        assert run_precision({k: runs[k] for k in "ab"}) == "fp32"
        try:
            run_precision(runs)
            raise AssertionError("mixed precisions must be refused")
        except RuntimeError:
            pass


def test_vif_val_split_and_training_keys():
    with tempfile.TemporaryDirectory() as tmp:
        keys = [f"g/vid_{i}" for i in range(200)]
        _write_set(Path(tmp) / "o", keys, {k: i % 2 for i, k in enumerate(keys)})
        orig = CacheSet(Path(tmp) / "o")
        tr, va = training_keys(orig, "vif")
        assert set(tr).isdisjoint(va) and len(tr) + len(va) == 200
        assert set(va) == {k for k in keys if is_val([k.split("/")[1]])[0]}
        from deepvision.features.scout import name_bucket

        assert all((name_bucket(k.split("/")[1]) < 0.1) == (k in va) for k in keys)


# ------------------------------------------------------------------------------------------------ training
def _toy_cache(root: Path, n=64, t=4, seed=0):
    """Tokens with a learnable label signal; variants = original + small noise."""
    rng = np.random.default_rng(seed)
    keys = [f"g/v_{i}" for i in range(n)]
    labels = {k: i % 2 for i, k in enumerate(keys)}
    base = rng.normal(size=(n, t, 49, D_IN)).astype(np.float32)
    base[:, :, :, 0] += np.array([labels[k] for k in keys])[:, None, None] * 1.5
    dct = rng.normal(size=(n, t, 49, 126)).astype(np.float32)
    for name, noise in (("vif_train", 0.0), ("vif_train_r480", 0.1), ("vif_train_fpsrep", 0.1), ("vif_train_crf18", 0.1)):
        d = root / name
        d.mkdir(parents=True)
        w = c3cache.ShardWriter(d, "s-00000", n, t, D_IN)
        w.add([{"key": k, "video_id": k.split("/")[1], "label": labels[k], "generator": "g" if labels[k] else "real",
                "n_valid": t} for k in keys],
              {"tok": base + noise * rng.normal(size=base.shape), "dct": dct, "dct4": dct})
        w.close(set(keys))
    return keys, labels


def test_overfit_64_videos():
    """64 clips, the head alone, full batch: train AUROC reaches 1 (c3_protocol §7.4 smoke, synthetic tokens)."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        rng = np.random.default_rng(0)
        keys = [f"g/v_{i}" for i in range(64)]
        labels = np.array([i % 2 for i in range(64)])
        rng.shuffle(labels)  # random labels: only memorisation can fit them
        d = root / "o"
        d.mkdir()
        w = c3cache.ShardWriter(d, "s", 64, 4, D_IN)
        w.add([{"key": k, "video_id": k, "label": int(l), "generator": "g", "n_valid": 4} for k, l in zip(keys, labels)],
              {"tok": rng.normal(size=(64, 4, 49, D_IN)), "dct": rng.normal(size=(64, 4, 49, 126)),
               "dct4": np.zeros((64, 4, 49, 126))})
        w.close(set(keys))
        cs = CacheSet(d)
        torch.manual_seed(0)
        head = C3Head(in_dim=D_IN, dropout=0.0)
        opt = torch.optim.AdamW(head.parameters(), lr=1e-3)
        tok, dct = torch.from_numpy(cs.get(keys, "tok")).float(), torch.from_numpy(cs.get(keys, "dct")).float()
        y = torch.from_numpy(labels)
        for _ in range(200):
            loss, _ = c3_loss(head.train(), tok, dct, y, None, {})
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            s = head.eval()(tok, dct)["logit"].numpy()
        assert auroc(labels, s) > 0.99, auroc(labels, s)


def test_fit_resume_and_final_files():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _toy_cache(root / "cache")
        cfg = run_config("A0")
        cfg["opt"] = cfg["opt"] | {"batch": 16, "max_epochs": 3, "min_epochs": 1, "lr": 1e-3}
        data = Data(root / "cache", "vif", cfg)
        assert data.info["variants_cached"] == ["crf18", "fpsrep", "r480"] and data.info["val_videos"] > 0
        assert data.info["pair_coverage"]["S"] == 1.0
        run = root / "run"
        (run / "ckpt").mkdir(parents=True)
        h1 = build_head(cfg, 0, D_IN)
        fit(h1, data, cfg, 0, run, torch.device("cpu"), stop_after_epoch=1)
        p = fit(build_head(cfg, 0, D_IN), data, cfg, 0, run, torch.device("cpu"), stop_after_epoch=3)  # resumes
        rec = [json.loads(l) for l in open(run / "metrics.jsonl")]
        assert [r["epoch"] for r in rec] == [1, 2, 3] and p["epoch"] == 3
        assert all(math.isfinite(r["loss"]) and "mse_S" in r and "mse_T" in r and "mse_F" in r for r in rec)
        # an uninterrupted run gives the same numbers (determinism by seed, exact resume)
        run2 = root / "run2"
        (run2 / "ckpt").mkdir(parents=True)
        fit(build_head(cfg, 0, D_IN), data, cfg, 0, run2, torch.device("cpu"), stop_after_epoch=3)
        rec2 = [json.loads(l) for l in open(run2 / "metrics.jsonl")]
        assert [r["loss"] for r in rec] == [r["loss"] for r in rec2]
        assert [r["val_auroc"] for r in rec] == [r["val_auroc"] for r in rec2]
        a7 = run_config("A7")
        a7["opt"] = cfg["opt"]
        d7 = Data(root / "cache", "vif", a7)
        assert d7.info["pair_pools"] == {}


# ------------------------------------------------------------------------------------------------ branch G (CLS)
def _with_cls(tok, seed=9):
    g = torch.Generator().manual_seed(seed)
    return torch.cat([tok, torch.randn(*tok.shape[:2], 1, tok.shape[-1], generator=g)], 2)


def test_g_branch_is_the_probe_and_isolated():
    from deepvision.features.heads import build_head as probe_head

    tok, dct = _inputs()
    tc = _with_cls(tok)
    head = _head(branches=["S", "T", "F", "G"])
    mean, std = torch.randn(D_IN), torch.rand(D_IN) + 0.5
    head.set_g_stats(mean, std)
    with torch.no_grad():
        a = head(tc, dct)
        t2 = tc.clone()
        t2[:, :, 49] += 1.0  # only the CLS: only G moves
        b = head(t2, dct)
        t3 = tc.clone()
        t3[:, :, :49] += torch.randn(49, D_IN)  # only the patch tokens: G stays
        c = head(t3, dct)
        assert all(torch.equal(a["branch"][r], b["branch"][r]) for r in "STF")
        assert not torch.allclose(a["branch"]["G"], b["branch"]["G"]) and torch.equal(a["branch"]["G"], c["branch"]["G"])
        assert torch.allclose(head(tc, None, only=["G"])["branch"]["G"], a["branch"]["G"])
        probe = probe_head("mlp", D_IN, mean, std).eval()  # same structure: the probe's weights give the same logit
        probe[1][0].load_state_dict(head.g[0].state_dict())
        probe[1][3].load_state_dict(head.out["G"].state_dict())
        assert torch.allclose(probe(tc[:, :, 49].mean(1)), a["branch"]["G"], atol=1e-6)
        again = _head(branches=["S", "T", "F", "G"])  # the statistics travel with the checkpoint
        again.load_state_dict(head.state_dict())
        assert torch.equal(again(tc, dct)["logit"], a["logit"])
    try:
        head(tok, dct)
    except ValueError:
        pass
    else:
        raise AssertionError("G accepted 49 tokens")


def test_heads_without_g_ignore_the_cls():
    tok, dct = _inputs()
    head = _head()
    with torch.no_grad():
        assert torch.equal(head(tok, dct)["logit"], head(_with_cls(tok), dct)["logit"])
    assert "g_hidden" not in head.cfg and not any(k.startswith("g") for k in head.state_dict())
    assert pair_pools() == PAIR_POOLS and pair_pools(with_g=True)["G"] == ("r480", "r320")
    assert run_config("B7")["loss"]["inv"] == "none" and run_config("B0")["loss"] == run_config("A0")["loss"]


def test_g_param_count():
    p, a = block_params(C3Head(branches=["S", "T", "F", "G"])), block_params(C3Head())
    assert p["g"] == 768 * 512 + 512 and p["out"] - a["out"] == 513
    assert p["total"] - a["total"] == p["g"] + 513 + 1 and "G mean CLS" in describe(C3Head(branches=["S", "T", "F", "G"]))


def test_cls_added_to_an_existing_cache():
    keys, lab = _keys(5)
    index = pd.DataFrame({"key": keys, "video_id": [k.split("/")[1] for k in keys], "label": [lab[k] for k in keys],
                          "shard": "vif_train-00000.tar", "n_frames": 16})
    order, shift = [list(keys)], [0.0]

    def fake_videos(name, shards, index, streams, rclone, keep=None):
        for k in order[0]:
            yield {"key": k, "video_id": k.split("/")[1], "label": lab[k], "generator": k.split("/")[0],
                   "n_valid": 16, "frames": [int(k.split("_")[-1])] * 16, "shard": "vif_train-00000.tar"}

    def fn(clips):
        v = np.array([c[0] for c in clips], np.float32)
        return {"tok": np.broadcast_to(v[:, None, None, None] + shift[0], (len(v), 16, 49, 8)).copy(),
                "cls": np.broadcast_to(10 * v[:, None, None], (len(v), 16, 8)).copy(),
                "dct": np.zeros((len(v), 16, 49, 126), np.float32)}

    saved = (c3cache.set_index, c3cache.set_spec, c3cache.videos)
    c3cache.set_index, c3cache.set_spec = (lambda name, rclone="rclone": index), (lambda name: ("root", "vif_train", 16))
    c3cache.videos = fake_videos
    full = ("tok", "dct", "cls")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            out, d = Path(tmp), Path(tmp) / "vif_train"
            c3cache.cache_set("vif_train", out, fn, batch=2)
            before = {f.name: f.read_bytes() for f in d.iterdir()}
            order[0] = keys[::-1]  # another stream order: rows follow the csv
            shift[0] = 0.5  # other tokens than the cached ones: refused, nothing written
            try:
                c3cache.cache_set("vif_train", out, fn, batch=2, fields=full)
            except RuntimeError as e:
                assert "differs" in str(e)
            else:
                raise AssertionError("wrong tokens accepted")
            assert not (d / "vif_train-00000.cls.npy").exists()
            shift[0] = 0.0
            c3cache.cache_set("vif_train", out, fn, batch=2, fields=full)
            assert all((d / n).read_bytes() == b for n, b in before.items())
            cs = CacheSet(d)
            assert cs.get(keys, "cls")[:, 3, 0].tolist() == [0, 10, 20, 30, 40]
            t = cs.tokens(["gen/v_3"], True)
            assert t.shape == (1, 16, 50, 8) and t[0, 0, 48, 0] == 3 and t[0, 0, 49, 0] == 30
            assert cs.tokens(["gen/v_3"]).shape == (1, 16, 49, 8)
        with tempfile.TemporaryDirectory() as tmp:  # a new cache holds the CLS from the start
            c3cache.cache_set("vif_train", Path(tmp), fn, batch=2, fields=full)
            assert CacheSet(Path(tmp) / "vif_train").get(["gen/v_3"], "cls")[0, 0, 0] == 30
    finally:
        c3cache.set_index, c3cache.set_spec, c3cache.videos = saved


def test_g_training_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _toy_cache(root / "cache")
        cfg = run_config("B0")
        cfg["opt"] = cfg["opt"] | {"batch": 16, "max_epochs": 2, "min_epochs": 1, "lr": 1e-3}
        try:
            Data(root / "cache", "vif", cfg)
        except RuntimeError as e:
            assert "CLS" in str(e)
        else:
            raise AssertionError("G trained without cached CLS")
        rng = np.random.default_rng(1)
        for f in (root / "cache").glob("*/*.tok.npy"):
            np.save(str(f).replace(".tok.", ".cls."), (np.load(f).mean(2) + 2 * rng.normal(size=D_IN)).astype(np.float16))
        data = Data(root / "cache", "vif", cfg)
        base = Data(root / "cache", "vif", run_config("A0"))
        assert data.info["pair_pools"]["G"] == ["r480", "r320"] and "G" not in base.info["pair_pools"]
        for x, z in zip(data.sampler.epoch(8, 0, 1), base.sampler.epoch(8, 0, 1)):  # S, T, F draws do not change
            assert x["keys"] == z["keys"] and x["tok"].shape[2] == 50 and z["tok"].shape[2] == 49
            assert all(np.array_equal(x["pairs"][p][0][:, :, :49], z["pairs"][p][0]) for p in "STF")
        cls = data.sampler.orig.get(data.sampler.keys, "cls").astype(np.float64).mean(1)  # training videos only
        m, s = cls_stats(data.sampler.orig, data.sampler.keys, chunk=7)
        assert np.allclose(m.numpy(), cls.mean(0), atol=1e-5) and np.allclose(s.numpy(), cls.std(0), atol=1e-4)
        head = build_head(cfg, 0, D_IN)
        head.set_g_stats(*data.g_stats)
        w0 = head.g[0].weight.detach().clone()
        run = root / "run"
        (run / "ckpt").mkdir(parents=True)
        fit(head, data, cfg, 0, run, torch.device("cpu"), stop_after_epoch=2)
        rec = [json.loads(l) for l in open(run / "metrics.jsonl")]
        assert all(math.isfinite(r["mse_G"]) and len(r["w"]) == 4 for r in rec) and not torch.equal(w0, head.g[0].weight)
        assert torch.allclose(head.g_std.mean, m.float())  # statistics are buffers, not trained
        assert set(predict(head, data.val_set, data.val_keys, "dct", torch.device("cpu"))) == {"logit", *"STFG"}
