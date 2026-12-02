"""Further result tables, computed from the prediction files.

    python -m relextract_llm.tables            # writes every table under results/tables/

- paired_vs_base: every arm of the ablation, templates, mitigation and demos sets against the
  anchor's base run, as a paired bootstrap delta on the shared examples (nested samples).
- seeds_rescored: the base and selected arms across seeds 0-3 at n = 500, with the seed-0 run
  (n = 1,000 on ChemProt/DDI) rescored on its first 500 ids; plus the overlap between seeds.
- per_class: precision, recall and F1 per relation type on the full test sets.
- semeval_official: SemEval-2010 Task 8 macro-F1 over the nine directed relation classes
  (direction counted, Other excluded), as the shared task scores it.
- eu_adr_folds: per-fold F1 on the full EU-ADR test set.
- backend_cot_sensitivity: the chain-of-thought backend comparison with instructor's failures
  split by cause, and its F1 if the schema's reasoning length cap were waived (re-parsed from
  the stored raw text).
- calibration_positive: coverage and precision of positive predictions by confidence threshold,
  and the AUROC of the confidence for positive predictions.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from relextract_llm import config as C
from relextract_llm.analysis import (RESULTS, TABLES, _emit, bootstrap_f1, config_rows, f1_from, load_config,
                                     load_records, paired_bootstrap_delta, per_example_counts, prf_from)
from relextract_llm.data import DATASET_NULL_TYPE, DATASETS, RelationSpec, positive_types
from relextract_llm.samples import get_eval_ids
from relextract_llm.scoring import canonical, canonical_pair

SHORT = {"chemprot_BLURB": "ChemProt", "DDI_BLURB": "DDI", "GAD_BLURB": "GAD",
         "EU-ADR_BioBERT": "EU-ADR", "SemEval2010_task8": "SemEval"}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _by_id(path: Path) -> Dict[str, dict]:
    return {r["id"]: r for r in load_records(path)}


def _base_path(dataset: str, model: str) -> Path:
    """The model's base run on the seed-0 sample: the ablation base for the anchors, otherwise
    the constrained run of the backend set (same configuration, sample and demonstrations)."""
    cfg = next((c for c in C.set_ablation() if c.model == model and c.dataset == dataset and c.demo_seed == 0
                and not c.think and c.temperature == 0 and c.prompt_mode == "few_shot_exhaustive"
                and c.inference_mode == "standard" and not (c.use_cot or c.use_prior or c.use_confidence)), None)
    if cfg is not None:
        p = RESULTS / "ablation" / "predictions" / f"{cfg.slug()}.jsonl"
        if p.exists():
            return p
    cfg = next(c for c in C.set_backend() if c.dataset == dataset and c.model == model and c.backend == "constrained")
    return RESULTS / "backend" / "predictions" / f"{cfg.slug()}.jsonl"


def arm_label(cfg: dict) -> str:
    bits = []
    if cfg["prompt_mode"] != "few_shot_exhaustive":
        bits.append(cfg["prompt_mode"])
    if cfg["shots_per_type"] != 1:
        bits.append(f"k={cfg['shots_per_type']}")
    if cfg["inference_mode"] != "standard":
        bits.append(cfg["inference_mode"])
    if cfg["use_cot"]:
        bits.append("cot")
    if cfg["use_prior"]:
        bits.append("prior")
    if cfg["use_confidence"]:
        bits.append("conf")
    if cfg["temperature"]:
        bits.append(f"T={cfg['temperature']}")
    if cfg.get("prompt_template", "v1") != "v1":
        bits.append(cfg["prompt_template"])
    if cfg.get("think"):
        bits.append("thinking")
    if cfg.get("reasoning_cap") is False:
        bits.append("nocap")
    if cfg.get("confidence_prompt") is False:
        bits.append("confnoask")
    if cfg["demo_seed"] and cfg["prompt_mode"] == "few_shot_exhaustive":
        bits.append(f"demo seed {cfg['demo_seed']}")
    return " ".join(bits) or "base"


def arm_without_draw(cfg: dict) -> str:
    """The arm name with the demonstration draw removed (for grouping across draws)."""
    return arm_label({**cfg, "demo_seed": 0})


def _is_base(cfg: dict) -> bool:
    return arm_without_draw(cfg) == "base" and cfg["backend"] == "constrained"


def _finished(set_name: str) -> List[Path]:
    return sorted(p for p in (RESULTS / set_name / "predictions").glob("*.jsonl")
                  if not p.name.endswith(".partial.jsonl"))


# ---------------------------------------------------------------------------
# 1. paired deltas against the base
# ---------------------------------------------------------------------------

def _set_base_path(set_name: str, dataset: str, model: str) -> Optional[Path]:
    """The set's own base run on the seed-0 sample with demonstration draw 0, if it has one.

    A set evaluated on a sample of another size (the demos set: 500 examples on ChemProt and DDI,
    against 1,000 in the ablation) receives another demonstration draw, so its arms must be paired
    with its own base to stay within one draw."""
    for p in _finished(set_name):
        cfg = load_config(p)
        if (cfg["dataset"] == dataset and cfg["model"] == model and cfg["seed"] == 0
                and not cfg["demo_seed"] and _is_base(cfg)):
            return p
    return None


def paired_vs_base(sets=("ablation", "templates", "mitigation", "demos"), models=("gemma4", "qwen2.5", "phi4")) -> pd.DataFrame:
    """Every arm against the base run of the same sample and demonstration draw: the set's own
    base when it has one (``_set_base_path``), otherwise the anchor's ablation base or the
    constrained backend run (``_base_path``), which share the sample size and so the draw."""
    rows = []
    for model in models:
        for ds in DATASETS:
            default_bp = _base_path(ds, model)
            null = DATASET_NULL_TYPE[ds]
            for set_name in sets:
                bp = _set_base_path(set_name, ds, model) or default_bp
                if not bp.exists():
                    continue
                base = _by_id(bp)
                for p in _finished(set_name):
                    cfg = load_config(p)
                    if cfg["dataset"] != ds or cfg["model"] != model or cfg["seed"] != 0 or p == bp:
                        continue
                    arm = _by_id(p)
                    ids = [i for i in arm if i in base]
                    if not ids:
                        continue
                    ca = per_example_counts([arm[i] for i in ids], null)
                    cb = per_example_counts([base[i] for i in ids], null)
                    d, lo, hi = paired_bootstrap_delta(ca, cb)
                    pa, ra, fa = prf_from(ca); pb, rb, fb = prf_from(cb)
                    rows.append({"model": model, "dataset": SHORT[ds], "set": set_name, "arm": arm_label(cfg),
                                 "n": len(ids), "F1": round(fa, 4), "F1_base": round(fb, 4),
                                 "dF1": round(d, 4), "dF1_lo": round(lo, 4), "dF1_hi": round(hi, 4),
                                 "significant": lo > 0 or hi < 0,
                                 "dP": round(pa - pb, 4), "dR": round(ra - rb, 4),
                                 "fail_rate": round(float(np.mean([arm[i]["failed"] for i in ids])), 4)})
    return pd.DataFrame(rows).sort_values(["model", "dataset", "set", "dF1"], ascending=[True, True, True, False])


def negatives_vs_control(models=("gemma4", "qwen2.5")) -> pd.DataFrame:
    """The hard-negative arm of the demos set paired directly with its random-negative control
    (same sample, same draw of positive demonstrations)."""
    runs: Dict[tuple, Path] = {}
    for p in _finished("demos"):
        cfg = load_config(p)
        if cfg["seed"] == 0 and cfg["model"] in models:
            runs[(cfg["model"], cfg["dataset"], arm_label(cfg))] = p
    rows = []
    for (model, ds, arm), p in sorted(runs.items()):
        ctrl = runs.get((model, ds, "random_negative"))
        if arm != "hard_negative" or ctrl is None:
            continue
        a, b = _by_id(p), _by_id(ctrl)
        ids = [i for i in a if i in b]
        null = DATASET_NULL_TYPE[ds]
        d, lo, hi = paired_bootstrap_delta(per_example_counts([a[i] for i in ids], null),
                                           per_example_counts([b[i] for i in ids], null))
        rows.append({"model": model, "dataset": SHORT[ds], "n": len(ids), "dF1": round(d, 4),
                     "dF1_lo": round(lo, 4), "dF1_hi": round(hi, 4), "significant": lo > 0 or hi < 0})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 1b. the ablation under every demonstration draw: each arm against the base of the same draw
# ---------------------------------------------------------------------------

def ablation_draws(models=("gemma4", "qwen2.5")) -> pd.DataFrame:
    """Paired delta of every ablation arm against the base run that used the same demonstration
    draw (demo_seed), one row per (model, dataset, arm, draw). The native-thinking arm exists for
    draw 0 only. The summary over draws is ``ablation_draws_summary``."""
    files: Dict[tuple, Dict[str, Path]] = defaultdict(dict)   # (model, dataset, draw) -> arm -> path
    for p in _finished("ablation"):
        cfg = load_config(p)
        if cfg["model"] in models and cfg["seed"] == 0:
            files[(cfg["model"], cfg["dataset"], int(cfg["demo_seed"]))][arm_without_draw(cfg)] = p
    rows = []
    for (model, ds, draw), arms in sorted(files.items()):
        if "base" not in arms:
            continue
        base = _by_id(arms["base"]); null = DATASET_NULL_TYPE[ds]
        for arm, p in sorted(arms.items()):
            if arm == "base":
                continue
            run = _by_id(p)
            ids = [i for i in run if i in base]
            ca = per_example_counts([run[i] for i in ids], null)
            cb = per_example_counts([base[i] for i in ids], null)
            d, lo, hi = paired_bootstrap_delta(ca, cb)
            pa, ra, fa = prf_from(ca); pb, rb, fb = prf_from(cb)
            rows.append({"model": model, "dataset": SHORT[ds], "arm": arm, "draw": draw, "n": len(ids),
                         "F1": round(fa, 4), "F1_base": round(fb, 4), "dF1": round(d, 4),
                         "dF1_lo": round(lo, 4), "dF1_hi": round(hi, 4), "significant": lo > 0 or hi < 0,
                         "dP": round(pa - pb, 4), "dR": round(ra - rb, 4),
                         "fail_rate": round(float(np.mean([run[i]["failed"] for i in ids])), 4)})
        rows.append({"model": model, "dataset": SHORT[ds], "arm": "base", "draw": draw, "n": len(base),
                     "F1": round(prf_from(per_example_counts(list(base.values()), null))[2], 4),
                     "F1_base": None, "dF1": None, "dF1_lo": None, "dF1_hi": None, "significant": None,
                     "dP": None, "dR": None,
                     "fail_rate": round(float(np.mean([r["failed"] for r in base.values()])), 4)})
    return pd.DataFrame(rows)


def ablation_draws_summary(draws: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Mean and SD over demonstration draws of the paired delta (or, for the base, of F1);
    ``n_significant`` counts the draws whose paired CI excludes zero on the side of the mean."""
    d = ablation_draws() if draws is None else draws
    rows = []
    for (model, ds, arm), g in d.groupby(["model", "dataset", "arm"], sort=False):
        if arm == "base":
            v = g["F1"].astype(float)
            rows.append({"model": model, "dataset": ds, "arm": arm, "draws": len(g),
                         "F1_mean": round(v.mean(), 4), "F1_sd": round(v.std(ddof=1), 4) if len(g) > 1 else None})
            continue
        v = g["dF1"].astype(float)
        mean = v.mean()
        same_side = ((g["dF1_lo"] > 0) if mean > 0 else (g["dF1_hi"] < 0)).sum()
        rows.append({"model": model, "dataset": ds, "arm": arm, "draws": len(g),
                     "dF1_mean": round(mean, 4), "dF1_sd": round(v.std(ddof=1), 4) if len(g) > 1 else None,
                     "dF1_min": round(v.min(), 4), "dF1_max": round(v.max(), 4),
                     "n_significant": int(same_side), "same_sign": bool((np.sign(v) == np.sign(mean)).all()),
                     "dF1_draw0": g.loc[g.draw == 0, "dF1"].iloc[0] if (g.draw == 0).any() else None,
                     "dF1_lo_draw0": g.loc[g.draw == 0, "dF1_lo"].iloc[0] if (g.draw == 0).any() else None,
                     "dF1_hi_draw0": g.loc[g.draw == 0, "dF1_hi"].iloc[0] if (g.draw == 0).any() else None,
                     "fail_rate_mean": round(g["fail_rate"].astype(float).mean(), 4)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. seeds, rescored at n = 500
# ---------------------------------------------------------------------------

def seeds_rescored(model: str = "gemma4", n: int = 500) -> pd.DataFrame:
    rows = []
    files = _finished("seeds") + [_base_path(ds, model) for ds in DATASETS if _base_path(ds, model).exists()]
    groups: Dict[tuple, Dict[int, Path]] = defaultdict(dict)
    for p in files:
        cfg = load_config(p)
        if cfg["model"] != model:
            continue
        key = (cfg["dataset"], arm_label({**cfg, "demo_seed": 0}))
        groups[key][int(cfg["seed"])] = p
    for (ds, arm), by_seed in sorted(groups.items()):
        null = DATASET_NULL_TYPE[ds]
        f1s, ids_by_seed = {}, {}
        for seed, p in sorted(by_seed.items()):
            ids = get_eval_ids(ds, n, seed)
            recs = _by_id(p)
            recs = [recs[i] for i in ids if i in recs]
            if len(recs) < min(n, len(ids)) * 0.95:
                continue
            f1s[seed] = prf_from(per_example_counts(recs, null))[2]
            ids_by_seed[seed] = set(ids)
        if len(f1s) < 2:
            continue
        overlap = [len(ids_by_seed[s] & ids_by_seed[0]) / len(ids_by_seed[s]) for s in ids_by_seed if s != 0 and 0 in ids_by_seed]
        rows.append({"dataset": SHORT[ds], "arm": arm, "seeds": sorted(f1s), "n": n,
                     **{f"F1_s{s}": round(v, 4) for s, v in sorted(f1s.items())},
                     "mean": round(float(np.mean(list(f1s.values()))), 4), "sd": round(float(np.std(list(f1s.values()), ddof=1)), 4),
                     "range": round(max(f1s.values()) - min(f1s.values()), 4),
                     "ids_shared_with_seed0": round(float(np.mean(overlap)), 3) if overlap else None})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. per-class metrics on the full test sets
# ---------------------------------------------------------------------------

def per_class(set_name: str = "fulltest") -> pd.DataFrame:
    rows = []
    for p in _finished(set_name):
        cfg = load_config(p)
        ds = cfg["dataset"]; null = DATASET_NULL_TYPE[ds]
        tp, fp, fn, support = defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(int)
        for r in load_records(p):
            g = {canonical(RelationSpec(**d)) for d in r["gold"]}
            pr = set() if r["pred"] is None else {canonical(RelationSpec(**d)) for d in r["pred"]}
            for t in g:
                support[t[2]] += 1
            for t in g & pr: tp[t[2]] += 1
            for t in pr - g: fp[t[2]] += 1
            for t in g - pr: fn[t[2]] += 1
        for t in sorted(set(support) | set(fp)):
            pr_, rc_ = (tp[t] / (tp[t] + fp[t]) if tp[t] + fp[t] else 0.0), (tp[t] / (tp[t] + fn[t]) if tp[t] + fn[t] else 0.0)
            rows.append({"dataset": SHORT[ds], "model": cfg["model"], "arm": arm_label(cfg), "type": t, "null": t == null,
                         "support": support[t], "predicted": tp[t] + fp[t], "P": round(pr_, 4), "R": round(rc_, 4),
                         "F1": round(f1_from(tp[t], fp[t], fn[t]), 4)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. SemEval official scoring
# ---------------------------------------------------------------------------

def _undirected(label: str) -> str:
    return label.split("(")[0]


def _semeval_label(r: dict) -> str:
    """The label predicted for the gold pair; empty or absent prediction = Other."""
    gold_pair = canonical_pair(RelationSpec(**r["gold"][0]))
    if r["pred"]:
        for d in r["pred"]:
            if canonical_pair(RelationSpec(**d)) == gold_pair and d["relation_type"] != "Other":
                return d["relation_type"]
    return "Other"


def semeval_official(sets=("fulltest", "ablation", "templates", "demos")) -> pd.DataFrame:
    rows = []
    for set_name in sets:
        for p in _finished(set_name):
            cfg = load_config(p)
            if cfg["dataset"] != "SemEval2010_task8":
                continue
            recs = load_records(p)
            for directed in (True, False):
                tp, fp, fn = defaultdict(int), defaultdict(int), defaultdict(int)
                for r in recs:
                    gold = r["gold"][0]["relation_type"]; pred = _semeval_label(r)
                    gl, pl = (gold, pred) if directed else (_undirected(gold), _undirected(pred))
                    gc, pc = _undirected(gold), _undirected(pred)
                    if gl == pl:
                        if gc != "Other": tp[gc] += 1
                    else:
                        if pc != "Other": fp[pc] += 1
                        if gc != "Other": fn[gc] += 1
                classes = sorted(c for c in set(tp) | set(fp) | set(fn) if c != "Other")
                f1s = [f1_from(tp[c], fp[c], fn[c]) for c in classes]
                acc = float(np.mean([_semeval_label(r) == r["gold"][0]["relation_type"] for r in recs]))
                rows.append({"set": set_name, "arm": arm_label(cfg), "model": cfg["model"], "n": len(recs),
                             "metric": "macro-F1 (9 classes, directed)" if directed else "macro-F1 (9 classes, direction ignored)",
                             "value": round(float(np.mean(f1s)), 4), "accuracy_10way": round(acc, 4),
                             "positive_micro_F1": round(prf_from(per_example_counts(recs, "Other"))[2], 4)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 5. EU-ADR per fold
# ---------------------------------------------------------------------------

def eu_adr_folds(set_name: str = "fulltest") -> pd.DataFrame:
    rows = []
    for p in _finished(set_name):
        cfg = load_config(p)
        if cfg["dataset"] != "EU-ADR_BioBERT":
            continue
        by_fold = defaultdict(list)
        for r in load_records(p):
            by_fold[r["fold"]].append(r)
        f1s = {k: prf_from(per_example_counts(v, "negative"))[2] for k, v in sorted(by_fold.items())}
        rows.append({"arm": arm_label(cfg), "model": cfg["model"], "folds": len(f1s),
                     **{f"fold{k}": round(v, 3) for k, v in f1s.items()},
                     "mean": round(float(np.mean(list(f1s.values()))), 4), "sd": round(float(np.std(list(f1s.values()), ddof=1)), 4),
                     "pooled_F1": round(prf_from(per_example_counts(sum(by_fold.values(), []), "negative"))[2], 4)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 6. backend comparison under CoT: failure causes and the waived length cap
# ---------------------------------------------------------------------------

def _reparse(raw: Optional[str]) -> Optional[List[RelationSpec]]:
    """Relations from the raw answer with the reasoning length constraint ignored; None if the
    raw text is not a JSON object with a valid 'relations' list."""
    if not raw:
        return None
    try:
        obj = json.loads(raw)
        rels = obj["relations"]
        return [RelationSpec(**{k: d[k] for k in ("entity_1", "entity_2", "relation_type")}) for d in rels]
    except Exception:
        return None


def backend_cot_sensitivity(set_name: str = "backend_cot") -> pd.DataFrame:
    rows = []
    files = {}
    for p in _finished(set_name):
        cfg = load_config(p)
        files[(cfg["dataset"], cfg["model"], cfg["backend"])] = p
    for (ds, model, backend), p in sorted(files.items()):
        null = DATASET_NULL_TYPE[ds]
        recs = load_records(p)
        causes = defaultdict(int)
        waived = []
        for r in recs:
            if r["failed"]:
                err = r["error"] or ""
                if "reasoning" in err and ("at most" in err or "String should" in err):
                    causes["reasoning too long"] += 1
                elif "reasoning" in err and "Field required" in err:
                    causes["reasoning missing"] += 1
                elif "IncompleteOutput" in err or "max_tokens" in err:
                    causes["output incomplete"] += 1
                else:
                    causes["other"] += 1
                rels = _reparse(r["calls"][-1].get("raw")) if r.get("calls") else None
                waived.append({**r, "pred": None if rels is None else [x.model_dump() for x in rels], "failed": rels is None})
            else:
                waived.append(r)
        c0 = per_example_counts(recs, null); c1 = per_example_counts(waived, null)
        other = files.get((ds, model, "constrained" if backend == "instructor" else "instructor"))
        row = {"dataset": SHORT[ds], "model": model, "backend": backend, "n": len(recs),
               "fail_rate": round(float(np.mean([r["failed"] for r in recs])), 4), **causes,
               "F1": round(prf_from(c0)[2], 4), "F1_cap_waived": round(prf_from(c1)[2], 4),
               "fail_rate_cap_waived": round(float(np.mean([r["failed"] for r in waived])), 4),
               "early_stopped": bool(load_config(p).get("early_stopped", False))}
        if other is not None and backend == "instructor":
            ob = _by_id(other); ids = [r["id"] for r in recs if r["id"] in ob]
            cw = per_example_counts([w for w in waived if w["id"] in ob], null)
            cc = per_example_counts([ob[i] for i in ids], null)
            d, lo, hi = paired_bootstrap_delta(cw, cc)
            row.update({"dF1_waived_minus_constrained": round(d, 4), "dF1_lo": round(lo, 4), "dF1_hi": round(hi, 4)})
        rows.append(row)
    return pd.DataFrame(rows).fillna(0)


# ---------------------------------------------------------------------------
# 7. calibration restricted to positive predictions
# ---------------------------------------------------------------------------

def _auroc(score: np.ndarray, y: np.ndarray) -> Optional[float]:
    pos, neg = score[y == 1], score[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order)); ranks[order] = np.arange(1, len(order) + 1)
    # average ranks for ties
    s = np.concatenate([pos, neg])
    for v in np.unique(s):
        m = s == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def calibration_positive(sets=("confidence", "ablation"), thresholds=(0.5, 0.7, 0.8, 0.9, 0.95)) -> pd.DataFrame:
    rows = []
    for set_name in sets:
        for p in _finished(set_name):
            cfg = load_config(p)
            if not cfg["use_confidence"] and cfg["inference_mode"] != "self_consistency":
                continue
            ds = cfg["dataset"]; null = DATASET_NULL_TYPE[ds]
            conf, correct = [], []
            n_pos_gold = 0
            for r in load_records(p):
                g = {canonical(RelationSpec(**d)) for d in r["gold"]}
                n_pos_gold += sum(t[2] != null for t in g)
                if not r["pred"]:
                    continue
                for d, c in zip(r["pred"], r.get("confidences") or []):
                    t = canonical(RelationSpec(**d))
                    if t[2] == null:
                        continue
                    conf.append(float(c)); correct.append(int(t in g))
            if len(conf) < 20:
                continue
            conf = np.asarray(conf); correct = np.asarray(correct)
            row = {"set": set_name, "dataset": SHORT[ds], "model": cfg["model"], "arm": arm_label(cfg), "slug": cfg["slug"],
                   "source": "self-consistency agreement" if cfg["inference_mode"] == "self_consistency" else "elicited",
                   "positive_predictions": len(conf), "precision_all": round(float(correct.mean()), 4),
                   "mean_conf": round(float(conf.mean()), 4), "AUROC": None if _auroc(conf, correct) is None else round(_auroc(conf, correct), 4)}
            for th in thresholds:
                m = conf >= th
                row[f"cov@{th}"] = round(float(m.mean()), 3)
                row[f"prec@{th}"] = round(float(correct[m].mean()), 3) if m.any() else None
                row[f"recall@{th}"] = round(float(correct[m].sum() / n_pos_gold), 3) if n_pos_gold else None
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------

def main(argv=None) -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="?", default="all",
                    choices=["all", "paired", "negatives_vs_control", "ablation_draws", "seeds", "per_class", "semeval", "eu_adr", "backend_cot",
                             "calibration_positive"])
    args = ap.parse_args(argv)
    todo = {
        "paired": lambda: paired_vs_base(),
        "negatives_vs_control": lambda: negatives_vs_control(),
        "ablation_draws": lambda: ablation_draws(),
        "ablation_draws_summary": lambda: ablation_draws_summary(pd.read_csv(TABLES / "ablation_draws.csv", index_col=0)),
        "seeds": lambda: seeds_rescored(),
        "per_class": lambda: per_class(),
        "semeval": lambda: semeval_official(),
        "eu_adr": lambda: eu_adr_folds(),
        "backend_cot": lambda: backend_cot_sensitivity(),
        "calibration_positive": lambda: calibration_positive(),
    }
    for name, fn in todo.items():
        if args.what in ("all", name) or (args.what == "ablation_draws" and name == "ablation_draws_summary"):
            print(f"\n## {name}")
            _emit(name, fn())


if __name__ == "__main__":
    main()
