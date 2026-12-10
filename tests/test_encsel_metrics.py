"""Torch-free tests of the encoder-selection metrics and report tables."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from deepvision.encsel import metrics as M
from deepvision.encsel import report as R


def table(scores_real, fakes: dict) -> pd.DataFrame:
    rows = [("real", 0, s) for s in scores_real]
    rows += [(g, 1, s) for g, ss in fakes.items() for s in ss]
    df = pd.DataFrame(rows, columns=["generator", "label", "score"])
    return df.assign(key=[f"k{i}" for i in range(len(df))], video_id=[f"v{i}" for i in range(len(df))])


def test_mauroc_is_unweighted_over_generators():
    # generator a (many videos) is perfect, generator b (one video) is fully wrong: mAUROC 0.5, pooled AUROC not
    df = table([0.2, 0.4], {"a": [0.9] * 6, "b": [0.1]})
    assert M.per_generator_auroc(df) == {"a": 1.0, "b": 0.0}
    assert M.mauroc(df) == 0.5
    s = M.summary(df, 0.5)
    assert abs(s["auroc"] - 12 / 14) < 1e-12
    assert (s["worst"], s["worst_gen"], s["n_below_0.5"], s["n_gen"]) == (0.0, "b", 1, 2)


def test_summary_threshold_and_balanced_metrics():
    df = table([0.1, 0.2, 0.3, 0.6], {"a": [0.7, 0.8, 0.9, 0.95, 0.96, 0.97]})
    s = M.summary(df, 0.5)
    assert s["bacc"] == (1.0 + 0.75) / 2
    assert s["tpr_at_fpr5"] == 1.0
    assert s["bal_rec"] == 1.0 and s["bal_ap"] == 1.0  # 4 fakes against 4 reals
    assert abs(s["bal_f1"] - 2 * 0.8 * 1.0 / 1.8) < 1e-12
    assert abs(s["pi_fake"] - 0.6) < 1e-12


def test_bacc_threshold_separates():
    t = M.bacc_threshold([0, 0, 0, 1, 1, 1], [0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    assert 0.3 < t <= 0.7


def test_intervention_gate():
    base = pd.DataFrame({"video_id": [f"v{i}" for i in range(100)], "generator": "r@orig",
                         "score": np.linspace(0, 0.4, 100)})
    same = base.assign(generator="r@reenc")
    shifted = base.assign(generator="r@r320", score=base["score"] + 0.5)
    g = M.intervention_gate(pd.concat([base, same, shifted]), 0.45).set_index("variant")
    assert bool(g.loc["reenc", "pass"]) and not bool(g.loc["r320", "pass"])
    assert g.loc["reenc", "auroc_vs_orig"] == 0.5 and g.loc["r320", "delta_fpr"] > 0.5
    out = M.evaluate_set("aigvd_int", pd.concat([base, shifted]).assign(label=0), 0.45)
    assert out["gate_pass"] is False


def test_epoch_control_follows_protocol_3b():
    assert M.epoch_control(6, 1, 60) == (False, 60)      # below the minimum of 10 epochs
    assert M.epoch_control(10, 5, 60) == (True, 60)      # 5 epochs without a gain
    assert M.epoch_control(10, 6, 60) == (False, 60)
    assert M.epoch_control(60, 58, 60) == (False, 90)    # reached the cap while still gaining: +50 %
    assert M.epoch_control(60, 55, 60) == (True, 60)


def _run(root: Path, name: str, stage: str, train_on: str, enc: str, head: str | None, vals: dict[str, float]):
    d = root / name
    d.mkdir(parents=True)
    for set_name, quality in vals.items():
        # quality 1.0 -> perfect ranking, 0.0 -> inverted
        fake = 0.9 if quality else 0.1
        table([0.4, 0.5], {"g": [fake, fake]}).to_csv(d / f"predictions_{set_name}.csv", index=False)
    info = {"run": name, "stage": stage, "train_on": train_on, "encoder": enc, "seed": 0, "sets": {}}
    if head:
        info["head"] = head
    (d / "final.json").write_text(json.dumps(info))


def test_selection_uses_validation_only_and_marks_incomplete():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _run(root, "encsel_ft_vif_a_s0", "ft", "vif", "a", None, {"vif_val": 1.0, "aigvd_val": 1.0})
        _run(root, "encsel_ft_vif_b_s0", "ft", "vif", "b", None, {"vif_val": 1.0})
        _run(root, "encsel_ft_vif_c_s0", "ft", "vif", "c", None, {"vif_val": 0.0, "aigvd_val": 1.0})
        sel = R.selection(R.val_table(R.load_runs(root, "ft")), "ft").set_index("encoder")
        assert sel.loc["a", "score"] == 1.0 and bool(sel.loc["a", "complete"])
        assert not bool(sel.loc["b", "complete"]) and sel.loc["b", "directions"] == 1
        assert sel.loc["c", "score"] == 0.5


def test_probe_selection_takes_the_better_head():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _run(root, "encsel_probe_vif_a_linear_s0", "probe", "vif", "a", "linear", {"vif_val": 0.0})
        _run(root, "encsel_probe_vif_a_mlp_s0", "probe", "vif", "a", "mlp", {"vif_val": 1.0})
        best = R.best_head(R.selection(R.val_table(R.load_runs(root, "probe")), "probe"))
        assert list(best["head"]) == ["mlp"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)


def test_top_two_prefers_the_cheaper_encoder_within_the_tie_margin():
    def sel(scores: dict, complete: bool = True):
        return pd.DataFrame({"encoder": list(scores), "score": list(scores.values()), "complete": complete})

    assert R.top_two(sel({"dinov2_b14": 0.903, "clip_b16": 0.900, "vit_b16": 0.860, "xclip_b16": 0.850})) == [
        "clip_b16", "dinov2_b14"]
    assert R.top_two(sel({"dinov2_b14": 0.910, "xclip_b16": 0.880, "clip_b16": 0.860, "vit_b16": 0.859})) == [
        "dinov2_b14", "xclip_b16"]
    assert R.top_two(sel({"clip_b16": 0.9, "vit_b16": 0.9, "xclip_b16": 0.5, "dinov2_b14": 0.5})) == [
        "vit_b16", "clip_b16"]  # same GMACs: lower ms/clip first
    assert R.top_two(sel({"clip_b16": 0.9, "vit_b16": 0.8}, complete=False)) == []
