"""Tables from the stored results.

    python -m relextract_llm.analysis merge                  # results/results.csv -> results/all_results.csv
    python -m relextract_llm.analysis configs --set ablation # per-config F1 with bootstrap CI and baselines
    python -m relextract_llm.analysis ablation               # one-factor arms vs base, per dataset
    python -m relextract_llm.analysis backend                # constrained vs instructor, same examples
    python -m relextract_llm.analysis demos                  # demonstration-selection strategies
    python -m relextract_llm.analysis seeds                  # variability over seeds
    python -m relextract_llm.analysis confusion --set ablation

Every table is printed as Markdown and written to ``results/tables/<name>.csv``.
All numbers are recomputed from the prediction files, not from the summary
rows, so partial results can be inspected at any time.
"""

from __future__ import annotations

import argparse
import glob
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from relextract_llm.data import (
    DATASET_NULL_TYPE, DATASETS, ROOT, RelationSpec, compute_prior, get_relation_types,
    load_train, positive_types,
)
from relextract_llm.samples import get_eval_examples
from relextract_llm.scoring import canonical, canonical_pair

RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
N_BOOT = 1000


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------

def merge_results(results_dir: Path = RESULTS) -> pd.DataFrame:
    path = results_dir / "results.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    df = df.sort_values("finished").drop_duplicates("slug", keep="last").reset_index(drop=True)
    return df


def prediction_files(set_name: Optional[str] = None, results_dir: Path = RESULTS) -> List[Path]:
    pattern = f"{set_name or '*'}/predictions/*.jsonl"
    return sorted(p for p in results_dir.glob(pattern) if not p.name.endswith(".partial.jsonl"))


def load_config(pred_path: Path) -> dict:
    cfg_path = pred_path.parent.parent / "configs" / (pred_path.stem + ".json")
    return json.loads(cfg_path.read_text(encoding="utf-8"))


def load_records(pred_path: Path) -> List[dict]:
    return [json.loads(l) for l in pred_path.read_text(encoding="utf-8").splitlines() if l.strip()]


# ---------------------------------------------------------------------------
# per-example scoring arrays and bootstrap
# ---------------------------------------------------------------------------

def _triples(items) -> set:
    return {canonical(RelationSpec(**d)) for d in items}


def per_example_counts(records: List[dict], null_type: str) -> np.ndarray:
    """Array (n, 6): tp_pos, fp_pos, fn_pos, exact, tp_ent, fp_ent+fn_ent per example."""
    rows = []
    for r in records:
        g = _triples(r["gold"])
        p = set() if r["pred"] is None else _triples(r["pred"])
        gp = {t for t in g if t[2] != null_type}
        pp = {t for t in p if t[2] != null_type}
        ge = {canonical_pair(RelationSpec(**d)) for d in r["gold"]}
        pe = set() if r["pred"] is None else {canonical_pair(RelationSpec(**d)) for d in r["pred"]}
        rows.append([len(gp & pp), len(pp - gp), len(gp - pp), int(g == p), len(ge & pe), len(pe ^ ge)])
    return np.asarray(rows, dtype=np.int64).reshape(-1, 6)


def f1_from(tp, fp, fn) -> float:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def prf_from(c: np.ndarray) -> Tuple[float, float, float]:
    tp, fp, fn = c[:, 0].sum(), c[:, 1].sum(), c[:, 2].sum()
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, f1_from(tp, fp, fn)


def bootstrap_f1(c: np.ndarray, n_boot: int = N_BOOT, seed: int = 0) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(c)
    if n == 0:
        return 0.0, 0.0
    idx = rng.integers(0, n, size=(n_boot, n))
    tp = c[idx, 0].sum(1); fp = c[idx, 1].sum(1); fn = c[idx, 2].sum(1)
    p = np.divide(tp, tp + fp, out=np.zeros(n_boot), where=(tp + fp) > 0)
    r = np.divide(tp, tp + fn, out=np.zeros(n_boot), where=(tp + fn) > 0)
    f = np.divide(2 * p * r, p + r, out=np.zeros(n_boot), where=(p + r) > 0)
    return float(np.percentile(f, 2.5)), float(np.percentile(f, 97.5))


# ---------------------------------------------------------------------------
# label baselines on the same evaluation sample
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def baselines(dataset: str, n_eval: Optional[int], seed: int) -> dict:
    """F1_pos of: always the most frequent positive type (train), always the
    majority label (train), and labels drawn from the train prior (mean of 200 draws)."""
    null = DATASET_NULL_TYPE[dataset]
    examples = get_eval_examples(dataset, n_eval, seed)
    gold = [e.relation.relation_type for e in examples]
    # For cross-validated datasets the prior is taken from the training file of fold 0;
    # the training files of the folds overlap heavily.
    train = load_train(dataset, 0 if dataset == "EU-ADR_BioBERT" else None)
    prior = compute_prior(train)
    top_pos = max(positive_types(dataset), key=lambda t: prior.get(t, 0))
    majority = max(prior, key=prior.get)

    def f1_const(label):
        tp = sum(1 for g in gold if g == label and label != null)
        fp = sum(1 for g in gold if g != label and label != null)
        fn = sum(1 for g in gold if g != null and g != label)
        return f1_from(tp, fp, fn)

    rng = random.Random(seed)
    labels, weights = list(prior), [prior[t] for t in prior]
    f1s = []
    for _ in range(200):
        pred = rng.choices(labels, weights, k=len(gold))
        tp = sum(1 for g, p in zip(gold, pred) if g == p != null)
        fp = sum(1 for g, p in zip(gold, pred) if p != null and g != p)
        fn = sum(1 for g, p in zip(gold, pred) if g != null and g != p)
        f1s.append(f1_from(tp, fp, fn))
    return {"n": len(gold), "top_positive": top_pos, "f1_top_positive": round(f1_const(top_pos), 4),
            "majority": majority, "f1_majority": round(f1_const(majority), 4),
            "f1_random_prior": round(sum(f1s) / len(f1s), 4),
            "positive_ratio": round(sum(1 for g in gold if g != null) / max(1, len(gold)), 4)}


# ---------------------------------------------------------------------------
# per-config table
# ---------------------------------------------------------------------------

def config_rows(set_name: Optional[str] = None) -> pd.DataFrame:
    rows = []
    for p in prediction_files(set_name):
        cfg = load_config(p)
        recs = load_records(p)
        null = DATASET_NULL_TYPE[cfg["dataset"]]
        c = per_example_counts(recs, null)
        prec, rec, f1 = prf_from(c)
        lo, hi = bootstrap_f1(c)
        b = baselines(cfg["dataset"], None if cfg["n_eval"] in (None, "") or pd.isna(cfg["n_eval"]) else int(cfg["n_eval"]), int(cfg["seed"]))
        att = [r["attempts"] for r in recs if r.get("attempts") is not None]
        pt = [r["prompt_tokens"] for r in recs if r.get("prompt_tokens") is not None]
        ws = [r["wall_s"] for r in recs if r.get("wall_s") is not None]
        rows.append({
            "set": cfg["set_name"], "dataset": cfg["dataset"], "model": cfg["model"], "backend": cfg["backend"],
            "T": cfg["temperature"], "prompt_mode": cfg["prompt_mode"], "k": cfg["shots_per_type"],
            "inference": cfg["inference_mode"], "cot": cfg["use_cot"], "prior": cfg["use_prior"],
            "conf": cfg["use_confidence"], "seed": cfg["seed"], "demo_seed": cfg["demo_seed"],
            "template": cfg.get("prompt_template", "v1"),
            "n": len(recs), "failures": sum(r["failed"] for r in recs),
            "fail_rate": round(sum(r["failed"] for r in recs) / max(1, len(recs)), 4),
            "P_pos": round(prec, 4), "R_pos": round(rec, 4), "F1_pos": round(f1, 4),
            "CI_lo": round(lo, 4), "CI_hi": round(hi, 4),
            "acc": round(c[:, 3].mean(), 4) if len(c) else 0.0,
            "ent_err": int(c[:, 5].sum()),
            "F1_top_pos": b["f1_top_positive"], "F1_majority": b["f1_majority"], "F1_random": b["f1_random_prior"],
            "mean_attempts": round(float(np.mean(att)), 2) if att else None,
            "mean_prompt_tok": round(float(np.mean(pt)), 0) if pt else None,
            "mean_wall_s": round(float(np.mean(ws)), 2) if ws else None,
            "early_stopped": cfg.get("early_stopped", False),
            "slug": cfg["slug"],
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# set-specific tables
# ---------------------------------------------------------------------------

def _arm(row) -> str:
    """Name the ablation arm by what differs from the base configuration."""
    base = dict(T=0.0, prompt_mode="few_shot_exhaustive", inference="standard", cot=False, prior=False, conf=False)
    diffs = []
    if row["prompt_mode"] != base["prompt_mode"]: diffs.append(row["prompt_mode"])
    if row["inference"] == "self_consistency": diffs.append("self_consistency(T=0.5; compare with T=0.5 arm)")
    elif row["inference"] != base["inference"]: diffs.append(row["inference"])
    if row["cot"]: diffs.append("cot")
    if row["prior"]: diffs.append("prior")
    if row["conf"]: diffs.append("conf")
    if float(row["T"]) != base["T"] and row["inference"] != "self_consistency": diffs.append(f"T={row['T']}")
    return "+".join(diffs) if diffs else "base"


def table_ablation(df: pd.DataFrame) -> pd.DataFrame:
    """One block per anchor model (gemma4 and qwen2.5)."""
    d = df[df["set"] == "ablation"].copy()
    if d.empty:
        return d
    d["arm"] = d.apply(_arm, axis=1)
    d["F1 [CI]"] = d.apply(lambda r: f"{r.F1_pos:.3f} [{r.CI_lo:.3f}, {r.CI_hi:.3f}]", axis=1)
    order = ["base", "zero_shot", "few_shot_partial", "cot", "prior", "conf", "two_stage",
             "T=0.5", "self_consistency(T=0.5; compare with T=0.5 arm)", "T=1.0"]
    blocks = []
    for model, dm in d.groupby("model", sort=False):
        out = dm.pivot_table(index="arm", columns="dataset", values="F1 [CI]", aggfunc="first")
        out = out.reindex([a for a in order if a in out.index] + [a for a in out.index if a not in order])
        base_row = {ds: f"top-pos {g.F1_top_pos.iloc[0]:.3f} / majority {g.F1_majority.iloc[0]:.3f}"
                    for ds, g in dm.groupby("dataset")}
        out.loc["baselines"] = pd.Series(base_row)
        out.index = pd.MultiIndex.from_product([[model], out.index], names=["model", "arm"])
        blocks.append(out)
    return pd.concat(blocks)


def table_backend(df: pd.DataFrame, set_name: str = "backend") -> pd.DataFrame:
    """Paired backend comparison; ``set_name="backend_cot"`` gives the same table under CoT."""
    d = df[df["set"] == set_name].copy()
    if d.empty:
        return d
    rows = []
    for (ds, m), g in d.groupby(["dataset", "model"]):
        row = {"dataset": ds, "model": m}
        for b in ("constrained", "instructor"):
            s = g[g.backend == b]
            if len(s):
                s = s.iloc[0]
                row[f"{b}_F1"] = s.F1_pos; row[f"{b}_fail"] = s.fail_rate
                row[f"{b}_attempts"] = s.mean_attempts; row[f"{b}_prompt_tok"] = s.mean_prompt_tok
                row[f"{b}_wall_s"] = s.mean_wall_s
        # paired comparison on the identical examples
        paths = {b: RESULTS / set_name / "predictions" / f"{g[g.backend == b].slug.iloc[0]}.jsonl"
                 for b in ("constrained", "instructor") if len(g[g.backend == b])}
        if len(paths) == 2:
            recs = {b: {r["id"]: r for r in load_records(p)} for b, p in paths.items()}
            ids = [i for i in recs["constrained"] if i in recs["instructor"]]
            null = DATASET_NULL_TYPE[ds]
            ca = per_example_counts([recs["constrained"][i] for i in ids], null)
            cb = per_example_counts([recs["instructor"][i] for i in ids], null)
            d, lo, hi = paired_bootstrap_delta(cb, ca)
            row["dF1_instr_minus_constr"] = round(d, 4); row["dF1_CI_lo"] = round(lo, 4); row["dF1_CI_hi"] = round(hi, 4)
            common = [i for i in ids if not recs["constrained"][i]["failed"] and not recs["instructor"][i]["failed"]]
            for b in paths:
                c = per_example_counts([recs[b][i] for i in common], null)
                row[f"{b}_F1_common"] = round(prf_from(c)[2], 4) if len(c) else None
            row["n_common"] = len(common)
        rows.append(row)
    return pd.DataFrame(rows)


def paired_bootstrap_delta(ca: np.ndarray, cb: np.ndarray, n_boot: int = N_BOOT, seed: int = 0):
    """F1(a) - F1(b) with a 95% CI from resampling the same examples for both systems."""
    assert len(ca) == len(cb)
    rng = np.random.default_rng(seed)
    n = len(ca)
    idx = rng.integers(0, n, size=(n_boot, n))

    def f1(c, ix):
        tp = c[ix, 0].sum(1); fp = c[ix, 1].sum(1); fn = c[ix, 2].sum(1)
        p = np.divide(tp, tp + fp, out=np.zeros(n_boot), where=(tp + fp) > 0)
        r = np.divide(tp, tp + fn, out=np.zeros(n_boot), where=(tp + fn) > 0)
        return np.divide(2 * p * r, p + r, out=np.zeros(n_boot), where=(p + r) > 0)

    deltas = f1(ca, idx) - f1(cb, idx)
    point = prf_from(ca)[2] - prf_from(cb)[2]
    return point, float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))


def table_sweep(df: pd.DataFrame) -> pd.DataFrame:
    """Every model at the base configuration (constrained half of the backend set)."""
    d = df[(df["set"] == "backend") & (df.backend == "constrained")].copy()
    if d.empty:
        return d
    d["F1 [CI]"] = d.apply(lambda r: f"{r.F1_pos:.3f} [{r.CI_lo:.3f}, {r.CI_hi:.3f}]", axis=1)
    out = d.pivot_table(index="model", columns="dataset", values="F1 [CI]", aggfunc="first")
    base_row = {ds: f"top-pos {g.F1_top_pos.iloc[0]:.3f} / majority {g.F1_majority.iloc[0]:.3f}"
                for ds, g in d.groupby("dataset")}
    out.loc["baselines"] = pd.Series(base_row)
    return out


def table_demos(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df["set"] == "demos"].copy()
    if d.empty:
        return d
    d["strategy"] = d.apply(lambda r: f"{r.prompt_mode}-k{r.k}", axis=1)
    g = d.groupby(["dataset", "strategy"]).agg(
        runs=("F1_pos", "size"), F1_mean=("F1_pos", "mean"), F1_sd=("F1_pos", "std"),
        F1_min=("F1_pos", "min"), F1_max=("F1_pos", "max"), fail=("fail_rate", "mean"),
        prompt_tok=("mean_prompt_tok", "mean")).reset_index()
    return g.round(4)


def table_seeds(df: pd.DataFrame) -> pd.DataFrame:
    """Base configuration across seeds: seed 0 comes from the ablation set."""
    base = df[(df["set"].isin(["ablation", "seeds"])) & (df.prompt_mode == "few_shot_exhaustive")
              & (df.inference == "standard") & (~df.cot) & (~df.prior) & (~df.conf) & (df["T"] == 0.0)]
    if base.empty:
        return base
    g = base.groupby(["dataset", "model"]).agg(
        seeds=("seed", lambda s: sorted(set(s))), runs=("F1_pos", "size"),
        F1_mean=("F1_pos", "mean"), F1_sd=("F1_pos", "std"),
        P_mean=("P_pos", "mean"), R_mean=("R_pos", "mean")).reset_index()
    return g.round(4)


def table_confusion(set_name: str, dataset: str) -> pd.DataFrame:
    """Gold type -> predicted type (or MISSED / HALLUCINATED) aggregated over the set."""
    null = DATASET_NULL_TYPE[dataset]
    counts: Counter = Counter()
    for p in prediction_files(set_name):
        cfg = load_config(p)
        if cfg["dataset"] != dataset:
            continue
        for r in load_records(p):
            gold = {canonical_pair(RelationSpec(**d)): d["relation_type"] for d in r["gold"]}
            pred = {} if r["pred"] is None else {canonical_pair(RelationSpec(**d)): d["relation_type"] for d in r["pred"]}
            for pair, gt in gold.items():
                counts[(gt, pred.get(pair, "<MISSED>"))] += 1
            for pair, pt in pred.items():
                if pair not in gold:
                    counts[("<HALLUCINATED>", pt)] += 1
    types = get_relation_types(dataset)
    idx = types + ["<HALLUCINATED>"]; cols = types + ["<MISSED>"]
    m = pd.DataFrame(0, index=idx, columns=cols)
    for (g, p), n in counts.items():
        if g in m.index and p in m.columns:
            m.loc[g, p] = n
    return m


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _emit(name: str, df: pd.DataFrame) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    if df is None or len(df) == 0:
        print(f"[{name}] nothing yet")
        return
    df.to_csv(TABLES / f"{name}.csv")
    with pd.option_context("display.max_columns", None, "display.width", 250, "display.max_colwidth", 40):
        try:
            print(df.to_markdown())
        except Exception:
            print(df.to_string())
    print(f"\n-> {TABLES / (name + '.csv')}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["merge", "configs", "ablation", "backend", "backend_cot", "sweep", "demos",
                                     "seeds", "confusion"])
    ap.add_argument("--set")
    ap.add_argument("--dataset")
    args = ap.parse_args(argv)

    if args.what == "merge":
        df = merge_results()
        if df.empty:
            print("no results yet"); return
        df.to_csv(RESULTS / "all_results.csv", index=False)
        print(df.groupby("set_name").size().to_string())
        print(f"-> {RESULTS / 'all_results.csv'}  ({len(df)} configs)")
        return
    if args.what == "confusion":
        for ds in ([args.dataset] if args.dataset else DATASETS):
            m = table_confusion(args.set or "ablation", ds)
            if m.values.sum():
                print(f"\n## {ds}"); _emit(f"confusion__{args.set or 'ablation'}__{ds}", m)
        return

    df = config_rows(args.set if args.what == "configs" else None)
    if args.what == "configs":
        _emit(f"configs__{args.set or 'all'}", df.drop(columns=["slug"]) if len(df) else df)
    elif args.what == "ablation":
        _emit("ablation", table_ablation(df))
    elif args.what == "backend":
        _emit("backend", table_backend(df))
    elif args.what == "backend_cot":
        _emit("backend_cot", table_backend(df, "backend_cot"))
    elif args.what == "sweep":
        _emit("sweep", table_sweep(df))
    elif args.what == "demos":
        _emit("demos", table_demos(df))
    elif args.what == "seeds":
        _emit("seeds", table_seeds(df))


if __name__ == "__main__":
    main()
