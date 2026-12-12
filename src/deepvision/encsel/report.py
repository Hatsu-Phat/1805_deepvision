"""Tables and the selection score from the saved runs (no torch).

Selection score (PROTOCOL §7.3, never test): mean of the validation mAUROC over the directions
    probe: ViF->ViF-val, ViF->AIGVD-val, AIGVD->AIGVD-val, AIGVD->ViF-val   (4)
    FT:    ViF->ViF-val, ViF->AIGVD-val                                      (2)
each direction being the mean over seeds. A score with missing directions is marked incomplete.
For the probe each encoder is represented by its better head (chosen on the same validation score).

    python -m deepvision.encsel.report --runs reports/runs --stage probe
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .metrics import mauroc

DIRECTIONS = {"probe": (("vif", "vif_val"), ("vif", "aigvd_val"), ("aigvd", "aigvd_val"), ("aigvd", "vif_val")),
              "ft": (("vif", "vif_val"), ("vif", "aigvd_val"))}
COLUMNS = ("mauroc", "auroc", "worst", "n_below_0.5", "tpr_at_fpr5", "bacc", "ap", "ap_norm", "bal_ap", "bal_f1",
           "bal_rec", "bal_acc", "bal_acc05")


def load_runs(root: Path, stage: str) -> list[dict]:
    out = []
    for path in sorted(root.glob(f"encsel_{stage}_*/final.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        r["dir"] = path.parent
        out.append(r)
    return out


def val_table(runs: list[dict]) -> pd.DataFrame:
    """One row per run x validation set, mAUROC recomputed from the saved predictions."""
    rows = []
    for r in runs:
        for name in ("vif_val", "aigvd_val"):
            pred = r["dir"] / f"predictions_{name}.csv"
            if pred.exists():
                rows.append({"encoder": r["encoder"], "head": r.get("head", "ft"), "seed": r["seed"],
                             "train_on": r["train_on"], "set": name, "mauroc": mauroc(pd.read_csv(pred))})
    return pd.DataFrame(rows, columns=["encoder", "head", "seed", "train_on", "set", "mauroc"])


def selection(table: pd.DataFrame, stage: str) -> pd.DataFrame:
    """One row per encoder x head: every direction (mean over seeds), their mean and how many are present."""
    cols = [f"{a}->{b}" for a, b in DIRECTIONS[stage]]
    rows = []
    for (enc, head), part in table.groupby(["encoder", "head"]):
        values = {}
        for train_on, name in DIRECTIONS[stage]:
            m = part[(part["train_on"] == train_on) & (part["set"] == name)]["mauroc"]
            values[f"{train_on}->{name}"] = float(m.mean()) if len(m) else float("nan")
        present = [v for v in values.values() if v == v]
        rows.append({"encoder": enc, "head": head, **values, "score": sum(present) / len(present) if present else
                     float("nan"), "directions": len(present), "complete": len(present) == len(cols)})
    out = pd.DataFrame(rows, columns=["encoder", "head", *cols, "score", "directions", "complete"])
    return out.sort_values("score", ascending=False).reset_index(drop=True)


def best_head(sel: pd.DataFrame) -> pd.DataFrame:
    """The better head of every encoder, ranked."""
    return sel.drop_duplicates("encoder").reset_index(drop=True)


# GMACs/clip and ms/clip of R0 (encoder_select.md §R0.4), the registered cost order for ties
COST_R0 = {"clip_b16": (140.5, 10.95), "vit_b16": (140.5, 8.96), "xclip_b16": (141.1, 11.64),
           "dinov2_b14": (185.3, 13.51)}


def top_two(sel: pd.DataFrame, tie: float = 0.005) -> list[str]:
    """Encoders for step 3, registered before step 2: by the FT selection score (mean of ViF-val and AIGVD-val
    mAUROC, seeds averaged); among scores less than `tie` below the best remaining one, the cheaper encoder
    (GMACs, then ms/clip) is taken first. [] while any direction is missing."""
    if len(sel) < 2 or not sel["complete"].all():
        return []
    left = dict(zip(sel["encoder"], sel["score"]))
    picks = []
    while len(picks) < 2:
        best = max(left.values())
        pick = min((e for e, s in left.items() if best - s < tie), key=COST_R0.__getitem__)
        picks.append(pick)
        del left[pick]
    return picks


def test_table(runs: list[dict]) -> pd.DataFrame:
    """Mean and std over seeds of the test metrics, per train set x encoder x head x set."""
    rows = []
    for r in runs:
        for name, m in r["sets"].items():
            if name.endswith("_val") or name.endswith("_int"):
                continue
            rows.append({"train_on": r["train_on"], "encoder": r["encoder"], "head": r.get("head", "ft"), "set": name,
                         "n": m["n"], **{c: m[c] for c in COLUMNS}})
    if not rows:
        return pd.DataFrame()
    t = pd.DataFrame(rows)
    keys = ["train_on", "set", "encoder", "head"]
    g = t.groupby(keys)
    out = g[list(COLUMNS)].mean()
    std = g[["mauroc", "auroc"]].std()
    out["mauroc_std"], out["auroc_std"] = std["mauroc"], std["auroc"]
    out["seeds"], out["n"] = g.size(), g["n"].first()
    return out.reset_index()


def gate_table(runs: list[dict]) -> pd.DataFrame:
    rows = []
    for r in runs:
        for g in r["sets"].get("aigvd_int", {}).get("gate", []):
            rows.append({"train_on": r["train_on"], "encoder": r["encoder"], "head": r.get("head", "ft"),
                         "seed": r["seed"], **g})
    if not rows:
        return pd.DataFrame()
    t = pd.DataFrame(rows)
    out = t.groupby(["train_on", "encoder", "head", "variant"])[["auroc_vs_orig", "delta_fpr", "pass"]].mean()
    return out.reset_index()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--stage", required=True, choices=["probe", "ft"])
    ap.add_argument("--out", default=None, help="directory for the CSV tables")
    a = ap.parse_args(argv)
    runs = load_runs(Path(a.runs).expanduser(), a.stage)
    sel = selection(val_table(runs), a.stage)
    tables = {"selection": sel, "selection_best_head": best_head(sel), "test": test_table(runs),
              "gate": gate_table(runs)}
    if a.stage == "ft":
        vif = [r for r in runs if r["train_on"] == "vif"]  # step-3 runs do not enter the rule
        done = len(vif) == 12 and (val_table(vif).groupby(["encoder", "set"]).size() == 3).all()
        print("top-2 for step 3:", top_two(best_head(selection(val_table(vif), a.stage))) if done else
              "not yet (12 scored runs needed)")
    for name, t in tables.items():
        print(f"\n== {a.stage} {name} ({len(runs)} runs)")
        print(t.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        if a.out:
            out = Path(a.out).expanduser()
            out.mkdir(parents=True, exist_ok=True)
            t.to_csv(out / f"{a.stage}_{name}.csv", index=False)


if __name__ == "__main__":
    main()
