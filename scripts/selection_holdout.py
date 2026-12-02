"""Gain of each selected configuration on the complete test set, split into the selection sample and the rest.

The configuration taken to the full test set was selected on the seed-0 sample (the first n ids of the
seed-0 permutation), which is part of the full test set. This script scores the full-test runs of the
base configuration and of the selected arm (gemma4, plus restricted decoding) on the selection sample and
on the test examples outside it, with the paired bootstrap of ``relextract_llm.analysis``, so that the gain
can be read on examples that played no part in the selection.

    python scripts/selection_holdout.py      # prints the table, writes results/tables/selection_holdout.csv
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from relextract_llm.analysis import paired_bootstrap_delta, per_example_counts, prf_from
from relextract_llm.data import DATASET_NULL_TYPE

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "results" / "fulltest" / "predictions"
STEM = "fulltest__{ds}__gemma4__constrained__t0.0__{arm}__nocot__noprior__noconf__nall__s0__d0{suffix}.jsonl"
BASE = ("few_shot_exhaustive-k1__standard", "")
# dataset -> (selection sample size, [(label, arm, suffix)])
RUNS = {
    "chemprot_BLURB": (1000, [("Template v4 (selected)", "few_shot_exhaustive-k1__standard", "__tplv4"),
                              ("Restricted decoding", "few_shot_exhaustive-k1__restricted", "")]),
    "DDI_BLURB": (1000, [("Hard negatives (selected)", "hard_negative-k1__standard", ""),
                         ("Restricted decoding", "few_shot_exhaustive-k1__restricted", "")]),
    "GAD_BLURB": (500, [("Retrieval, k = 4 (selected)", "retrieval-k4__standard", "")]),
    "SemEval2010_task8": (500, [("Retrieval, k = 4 (selected)", "retrieval-k4__standard", "")]),
}


def load(ds: str, arm: str, suffix: str) -> dict:
    path = PRED / STEM.format(ds=ds, arm=arm, suffix=suffix)
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {r["id"]: r for r in records}


def main() -> None:
    rows = []
    for ds, (n_sel, arms) in RUNS.items():
        perm = json.loads((ROOT / "eval_ids" / f"{ds}__seed0.json").read_text())["ids"]
        sel = set(perm[:n_sel])
        base = load(ds, *BASE)
        null = DATASET_NULL_TYPE[ds]
        for label, arm, suffix in arms:
            other = load(ds, arm, suffix)
            assert set(other) == set(base), (ds, label)
            for part, ids in (("selection sample", [i for i in perm if i in sel]),
                              ("rest of the test set", [i for i in perm if i not in sel])):
                cb = per_example_counts([base[i] for i in ids], null)
                ca = per_example_counts([other[i] for i in ids], null)
                d, lo, hi = paired_bootstrap_delta(ca, cb)
                rows.append({"dataset": ds, "arm": label, "part": part, "n": len(ids),
                             "F1_base": round(prf_from(cb)[2], 4), "F1_arm": round(prf_from(ca)[2], 4),
                             "dF1": round(d, 4), "dF1_lo": round(lo, 4), "dF1_hi": round(hi, 4)})
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "tables" / "selection_holdout.csv"
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
