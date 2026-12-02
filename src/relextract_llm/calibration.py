"""Confidence reliability and usefulness for triage.

    python -m relextract_llm.calibration [--set ablation] [--min-n 50]

For every configuration whose predictions carry a confidence (elicited
confidence or self-consistency agreement) this reports:

* ECE and MCE with 10 equal-width bins, mean confidence, accuracy;
* AUROC of confidence against per-example correctness (does confidence rank
  correct above incorrect predictions at all?);
* coverage and precision when only predictions above a threshold are
  accepted, at thresholds 0.5, 0.7, 0.9 and 0.95 (the triage question);
* post-hoc temperature scaling of the confidence (logit / T) fitted on the
  odd-indexed examples and evaluated on the even-indexed ones, with ECE
  before and after.

Correctness is complete match of the predicted set with the gold set.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from relextract_llm.analysis import TABLES, load_config, load_records, prediction_files
from relextract_llm.data import RelationSpec
from relextract_llm.scoring import canonical

N_BINS = 10
THRESHOLDS = (0.5, 0.7, 0.9, 0.95)


def _correct(r: dict) -> bool:
    if r["pred"] is None:
        return False
    return {canonical(RelationSpec(**d)) for d in r["gold"]} == {canonical(RelationSpec(**d)) for d in r["pred"]}


def ece_mce(conf: np.ndarray, correct: np.ndarray, n_bins: int = N_BINS) -> Tuple[float, float]:
    edges = np.linspace(0, 1, n_bins + 1)
    ece, mce = 0.0, 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            gap = abs(correct[m].mean() - conf[m].mean())
            ece += m.mean() * gap
            mce = max(mce, gap)
    return float(ece), float(mce)


def auroc(conf: np.ndarray, correct: np.ndarray) -> Optional[float]:
    pos, neg = conf[correct == 1], conf[correct == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    # Mann-Whitney U with tie correction
    order = np.argsort(conf)
    ranks = np.empty(len(conf)); ranks[order] = np.arange(1, len(conf) + 1)
    # average ranks for ties
    for v in np.unique(conf):
        m = conf == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    u = ranks[correct == 1].sum() - len(pos) * (len(pos) + 1) / 2
    return float(u / (len(pos) * len(neg)))


def temperature_scale(conf: np.ndarray, correct: np.ndarray) -> Tuple[float, float, float]:
    """Fit T on odd indices, report ECE on even indices before/after."""
    eps = 1e-4
    c = np.clip(conf, eps, 1 - eps)
    logit = np.log(c / (1 - c))
    fit, ev = np.arange(len(c)) % 2 == 1, np.arange(len(c)) % 2 == 0

    def nll(T):
        p = 1 / (1 + np.exp(-logit[fit] / T))
        p = np.clip(p, eps, 1 - eps)
        return -np.mean(correct[fit] * np.log(p) + (1 - correct[fit]) * np.log(1 - p))

    res = minimize_scalar(nll, bounds=(0.05, 50), method="bounded")
    T = float(res.x)
    before, _ = ece_mce(c[ev], correct[ev])
    after, _ = ece_mce(1 / (1 + np.exp(-logit[ev] / T)), correct[ev])
    return T, before, after


def analyse(pred_path: Path, min_n: int) -> Optional[dict]:
    cfg = load_config(pred_path)
    recs = [r for r in load_records(pred_path) if r.get("confidences")]
    if len(recs) < min_n:
        return None
    conf = np.array([float(np.mean(r["confidences"])) for r in recs])
    correct = np.array([1 if _correct(r) else 0 for r in recs], dtype=float)
    ece, mce = ece_mce(conf, correct)
    T, ece_before, ece_after = temperature_scale(conf, correct)
    row = {
        "set": cfg["set_name"], "dataset": cfg["dataset"], "model": cfg["model"],
        "source": "self_consistency" if cfg["inference_mode"] == "self_consistency" else "elicited",
        "n": len(recs), "accuracy": round(correct.mean(), 4), "mean_conf": round(conf.mean(), 4),
        "ECE": round(ece, 4), "MCE": round(mce, 4), "AUROC": None if auroc(conf, correct) is None else round(auroc(conf, correct), 4),
        "T_fit": round(T, 3), "ECE_heldout_before": round(ece_before, 4), "ECE_heldout_after": round(ece_after, 4),
    }
    for t in THRESHOLDS:
        m = conf >= t
        row[f"cov@{t}"] = round(m.mean(), 3)
        row[f"prec@{t}"] = round(correct[m].mean(), 3) if m.any() else None
    row["slug"] = cfg["slug"]
    return row


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set")
    ap.add_argument("--min-n", type=int, default=50)
    args = ap.parse_args(argv)
    rows = [r for p in prediction_files(args.set) if (r := analyse(p, args.min_n))]
    if not rows:
        print("no configurations with confidences yet"); return
    df = pd.DataFrame(rows)
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / "calibration.csv", index=False)
    with pd.option_context("display.max_columns", None, "display.width", 250):
        print(df.drop(columns=["slug"]).to_markdown(index=False))
    print(f"\n-> {TABLES / 'calibration.csv'}")


if __name__ == "__main__":
    main()
