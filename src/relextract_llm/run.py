"""Run an experiment set.

    python -m relextract_llm.run --list-sets
    python -m relextract_llm.run --set smoke --workers 4
    python -m relextract_llm.run --set ablation --workers 4
    python -m relextract_llm.run --set backend --only gemma4 --only instructor --dry-run

Outputs, under ``results/``:

    <set>/predictions/<slug>.jsonl    one record per evaluated example
    <set>/examples/<slug>.txt         the first examples with prompt, gold, prediction
    <set>/configs/<slug>.json         configuration, environment, summary metrics
    results.csv                       one summary row per completed configuration

A configuration whose prediction file exists is skipped; a ``.partial.jsonl``
left by an interrupted run is resumed. Examples run concurrently in a thread
pool; the Ollama server batches concurrent requests up to OLLAMA_NUM_PARALLEL.

Early stop: if every one of the first 20 completed examples failed, the
configuration is stopped and recorded with ``early_stopped=True`` and its
failure rate; it is never silently dropped.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from importlib.metadata import version as pkg_version
from pathlib import Path
from typing import Dict, List, Optional

from tqdm import tqdm

from relextract_llm.backends import (ServerUnreachable, model_available, model_digests, server_version,
                                     wait_for_server)
from relextract_llm.config import SETS, RunConfig, get_set
from relextract_llm.data import (
    DATASET_NULL_TYPE, ROOT, RelationExample, RelationSpec, compute_prior, load_train,
    marked_entities,
)
from relextract_llm.demos import DemoSelector
from relextract_llm.inference import infer
from relextract_llm.prompts import TEMPLATES, get_binary_prompt, type_options
from relextract_llm.samples import get_eval_examples
from relextract_llm.scoring import Counts, match_label

EARLY_STOP_AFTER = 20
MAX_LOG_EXAMPLES = 10


def _git_state() -> tuple:
    """(short commit, dirty flag) of the code that produced a run; (None, None) outside git."""
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                             text=True, timeout=10).stdout.strip() or None
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                                    capture_output=True, text=True, timeout=10).stdout.strip())
        return rev, dirty
    except Exception:
        return None, None


# ---------------------------------------------------------------------------
# one configuration
# ---------------------------------------------------------------------------

class ConfigRunner:
    def __init__(self, cfg: RunConfig, results_dir: Path, workers: int, early_stop: bool,
                 max_examples: Optional[int] = None):
        self.cfg = cfg
        self.workers = workers
        self.early_stop = early_stop
        self.max_examples = max_examples
        d = results_dir / cfg.set_name
        self.pred_path = d / "predictions" / f"{cfg.slug()}.jsonl"
        self.partial_path = d / "predictions" / f"{cfg.slug()}.partial.jsonl"
        self.log_path = d / "examples" / f"{cfg.slug()}.txt"
        self.cfg_path = d / "configs" / f"{cfg.slug()}.json"
        self.csv_path = results_dir / "results.csv"
        self.null_type = DATASET_NULL_TYPE[cfg.dataset]

    # -- setup ---------------------------------------------------------------

    def _prepare(self) -> None:
        cfg = self.cfg
        self.examples = get_eval_examples(cfg.dataset, cfg.n_eval, cfg.seed)
        if self.max_examples:
            self.examples = self.examples[: self.max_examples]
        folds = sorted({e.fold for e in self.examples}, key=lambda x: (x is None, x))
        self._train = {f: load_train(cfg.dataset, f) for f in folds}
        # Demonstration pool: training examples whose text does not occur in the evaluation
        # sample. The official splits share a few sentences (e.g. 15 in SemEval), and a
        # demonstration must never be the sentence being evaluated.
        # Exclusion is per fold: under cross-validation the sample spans all folds, and the
        # training file of fold k is disjoint from test_k but contains the other folds' tests.
        eval_texts: Dict[Optional[int], set] = {}
        for e in self.examples:
            eval_texts.setdefault(e.fold, set()).add(e.text)
        self._demo_pool = {f: [e for e in pool if e.text not in eval_texts.get(f, set())]
                           for f, pool in self._train.items()}
        embedder = None
        if cfg.prompt_mode in ("retrieval", "hard_negative"):
            from relextract_llm.retrieval import Embedder  # lazy: needs an embedding model
            embedder = Embedder(exclude_texts=eval_texts)
        self.selector = DemoSelector(cfg.dataset, cfg.prompt_mode, cfg.shots_per_type,
                                     cfg.demo_seed, lambda f: self._demo_pool[f], embedder)
        # The class prior is a distribution over the whole training split (no per-example leakage).
        self._prior = {f: compute_prior(self._train[f]) for f in folds} if cfg.use_prior else {}
        self.binary_prompt = (get_binary_prompt(cfg.dataset, cfg.with_markers)
                              if cfg.inference_mode == "two_stage" else None)
        self._instr_cache: Dict[tuple, str] = {}
        self._cache_lock = threading.Lock()

    def _instructions(self, ex: RelationExample, shots: List[RelationExample],
                      entities: Optional[tuple] = None) -> str:
        key = (ex.fold, tuple(s.id for s in shots), entities)
        with self._cache_lock:
            hit = self._instr_cache.get(key)
        if hit is not None:
            return hit
        extra = {"entities": entities} if self.cfg.prompt_template == "v4" else {}
        text = TEMPLATES[self.cfg.prompt_template](
            self.cfg.dataset, with_markers=self.cfg.with_markers, shots=shots,
            use_cot=self.cfg.use_cot, use_confidence=self.cfg.use_confidence and self.cfg.confidence_prompt,
            class_prior=self._prior.get(ex.fold), **extra)
        with self._cache_lock:
            if len(self._instr_cache) > 64:        # per-example selectors: do not grow unbounded
                self._instr_cache.clear()
            self._instr_cache[key] = text
        return text

    # -- one example ---------------------------------------------------------

    def _run_example(self, ex: RelationExample) -> dict:
        cfg = self.cfg
        shots = self.selector.for_example(ex)
        text = ex.text_with_entity_marker if cfg.with_markers else ex.text
        # candidate pair taken from the marked input, never from the gold triple
        cand = marked_entities(ex.text_with_entity_marker) or (ex.relation.entity_1, ex.relation.entity_2)
        v4 = cfg.prompt_template == "v4"
        prompt = f"{self._instructions(ex, shots, cand if v4 else None)}\n\nExtract from this text:\n\n{text}"
        t0 = time.perf_counter()
        pred = infer(
            inference_mode=cfg.inference_mode, backend=cfg.backend, model_tag=cfg.model_tag,
            temperature=cfg.temperature, prompt=prompt, binary_prompt=self.binary_prompt,
            text=text, dataset=cfg.dataset, null_type=self.null_type,
            entity_1=cand[0], entity_2=cand[1],
            use_cot=cfg.use_cot, use_confidence=cfg.use_confidence,
            max_retries=cfg.max_retries, sc_samples=cfg.sc_samples,
            type_options=type_options(cfg.dataset, cand) if v4 else None,
            think=cfg.think, reasoning_cap=cfg.reasoning_cap,
        )
        rec = {
            "id": ex.id, "fold": ex.fold,
            "gold": [ex.relation.model_dump()],
            "pred": None if pred.failed else [r.model_dump() for r in pred.relations],
            "failed": pred.failed, "error": pred.error,
            "reasoning": pred.reasoning, "confidences": pred.confidences,
            **({"samples": pred.samples} if pred.samples is not None else {}),
            "demo_ids": [s.id for s in shots],
            "example_wall_s": round(time.perf_counter() - t0, 3),
            **pred.totals(),
            "calls": [c.as_dict() for c in pred.calls],
        }
        rec["_prompt"] = prompt   # kept for the example log only; stripped before writing
        return rec

    # -- driver --------------------------------------------------------------

    def run(self) -> Optional[dict]:
        cfg = self.cfg
        if self.pred_path.exists():
            print(f"[skip] {cfg.slug()} (done)")
            return None
        wait_for_server()                 # a restarting server is waited for, never skipped
        if not model_available(cfg.model_tag):
            print(f"[skip] {cfg.slug()} (model {cfg.model_tag} not available on this server; nothing recorded)")
            return None
        self._prepare()
        done: Dict[str, dict] = {}
        if self.partial_path.exists():
            for line in self.partial_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:      # truncated by a crash mid-write; redo that example
                    print(f"[resume] {cfg.slug()}: skipping a truncated line")
                    continue
                done[r["id"]] = r
            print(f"[resume] {cfg.slug()}: {len(done)} of {len(self.examples)} already done")
        todo = [e for e in self.examples if e.id not in done]
        self.pred_path.parent.mkdir(parents=True, exist_ok=True)

        started = datetime.now(timezone.utc)
        t_cfg = time.perf_counter()
        early_stopped = False
        log_records: List[dict] = []
        n_completed_this_run = 0
        with open(self.partial_path, "a", encoding="utf-8") as out, \
             ThreadPoolExecutor(max_workers=self.workers) as pool:
            futures = {pool.submit(self._run_example, e): e for e in todo}
            bar = tqdm(total=len(self.examples), initial=len(done), unit="ex", leave=False,
                       desc=cfg.slug()[:60])
            try:
                for fut in as_completed(futures):
                    rec = fut.result()
                    if len(log_records) < MAX_LOG_EXAMPLES:
                        log_records.append(dict(rec))      # keeps _prompt for the log
                    rec.pop("_prompt")
                    done[rec["id"]] = rec
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out.flush()
                    n_completed_this_run += 1
                    bar.update(1)
                    if (self.early_stop and len(done) == EARLY_STOP_AFTER
                            and all(r["failed"] for r in done.values())):
                        early_stopped = True
                        tqdm.write(f"  [early-stop] {cfg.slug()}: first {EARLY_STOP_AFTER} examples all failed")
                        pool.shutdown(wait=False, cancel_futures=True)
                        break
            except ServerUnreachable as exc:
                # Nothing is recorded for the in-flight examples; the partial file keeps the
                # finished ones, and a new run of the same set resumes from it.
                pool.shutdown(wait=False, cancel_futures=True)
                tqdm.write(f"  [abort] {cfg.slug()}: {exc}; {len(done)} examples kept, resume later")
                raise
            finally:
                bar.close()

        # order records as in the evaluation sample
        ordered = [done[e.id] for e in self.examples if e.id in done]
        summary = self._summarize(ordered, early_stopped, started, time.perf_counter() - t_cfg)
        self._write_outputs(ordered, log_records, summary)
        return summary

    # -- outputs -------------------------------------------------------------

    def _summarize(self, records: List[dict], early_stopped: bool, started: datetime,
                   cfg_wall: float) -> dict:
        cfg = self.cfg
        counts = Counts()
        for r in records:
            gold = [RelationSpec(**g) for g in r["gold"]]
            pred = None if r["pred"] is None else [RelationSpec(**p) for p in r["pred"]]
            counts.update(gold, pred, self.null_type)
        n = max(1, len(records))

        def _mean(key):
            vals = [r[key] for r in records if r.get(key) is not None]
            return round(sum(vals) / len(vals), 3) if vals else None

        digests = {}
        try:
            digests = model_digests()
        except Exception:
            pass
        return {
            **cfg.as_dict(),
            **counts.summary(),
            "n_planned": len(self.examples),
            "early_stopped": early_stopped,
            "n_transport_retries": sum(1 for r in records
                                       if any(c.get("transport_retries") for c in r.get("calls", []))),
            "mean_attempts": _mean("attempts"),
            "mean_calls": _mean("n_calls"),
            "mean_prompt_tokens": _mean("prompt_tokens"),
            "mean_completion_tokens": _mean("completion_tokens"),
            "mean_wall_s": _mean("wall_s"),
            "mean_model_s": _mean("model_s"),
            "config_wall_s": round(cfg_wall, 1),
            "workers": self.workers,
            "code_commit": _git_state()[0], "code_dirty": _git_state()[1],
            "platform": platform.platform(),
            "model_digest": digests.get(cfg.model_tag),
            "ollama_server": server_version(),
            "ollama_py": pkg_version("ollama"), "instructor": pkg_version("instructor"),
            "pydantic": pkg_version("pydantic"),
            "started": started.isoformat(timespec="seconds"),
            "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }

    def _write_outputs(self, records: List[dict], log_records: List[dict], summary: dict) -> None:
        with open(self.pred_path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        self.partial_path.unlink(missing_ok=True)

        self.cfg_path.parent.mkdir(parents=True, exist_ok=True)
        self.cfg_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "w", encoding="utf-8") as f:
            f.write(f"Experiment: {self.cfg.slug()}\n")
            f.write(f"Logged {len(log_records)} of {len(records)} examples "
                    f"(f1_pos={summary['f1_pos']}, failures={summary['failures']})\n")
            f.write("=" * 72 + "\n\n")
            for i, r in enumerate(log_records, 1):
                gold = [RelationSpec(**g) for g in r["gold"]]
                pred = None if r["pred"] is None else [RelationSpec(**p) for p in r["pred"]]
                f.write(f"--- Example {i}  (ID: {r['id']}) ---\nMATCH: {match_label(gold, pred)}\n")
                if r["error"]:
                    f.write(f"ERROR: {r['error']}\n")
                f.write(f"demos: {r['demo_ids']}  attempts={r['attempts']} tokens="
                        f"{r['prompt_tokens']}+{r['completion_tokens']} wall={r['wall_s']}s\n\n")
                f.write("PROMPT\n" + "-" * 60 + "\n" + r.get("_prompt", "(not kept)") + "\n" + "-" * 60 + "\n")
                if r.get("reasoning"):
                    f.write("REASONING\n  " + r["reasoning"].replace("\n", "\n  ") + "\n")
                if r.get("confidences"):
                    f.write(f"CONFIDENCES: {r['confidences']}\n")
                f.write("GOLD\n" + _fmt(gold) + "\nPREDICTED\n" + _fmt(pred) + "\n\n" + "=" * 72 + "\n\n")

        row = {k: ("" if v is None else v) for k, v in summary.items()}
        write_header = not self.csv_path.exists()
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                w.writeheader()
            w.writerow(row)
        print(f"[done] {self.cfg.slug()}  f1_pos={summary['f1_pos']}  fail={summary['failure_rate']}"
              f"  {summary['config_wall_s']}s")


def _fmt(rels: Optional[List[RelationSpec]]) -> str:
    if rels is None:
        return "  (failed)"
    if not rels:
        return "  (none)"
    return "\n".join(f"  {r.entity_1!r:22s} {r.entity_2!r:22s} {r.relation_type!r}" for r in rels)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def select_configs(args) -> List[RunConfig]:
    cfgs = [c for s in args.set for c in get_set(s)]
    if args.only:
        cfgs = [c for c in cfgs if all(s in c.slug() for s in args.only)]
    if args.exclude:
        cfgs = [c for c in cfgs if not any(s in c.slug() for s in args.exclude)]
    from dataclasses import replace
    if args.n_eval is not None:
        cfgs = [replace(c, n_eval=None if args.n_eval == 0 else args.n_eval) for c in cfgs]
    if args.model:
        cfgs = [replace(c, model=args.model) for c in cfgs]
    return cfgs


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", nargs="+", choices=sorted(SETS), help="one or more sets, run in order")
    ap.add_argument("--list-sets", action="store_true")
    ap.add_argument("--only", action="append", help="keep configs whose slug contains this (repeatable, AND)")
    ap.add_argument("--exclude", action="append", help="drop configs whose slug contains this")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-eval", type=int, help="override sample size (0 = complete test set)")
    ap.add_argument("--model", help="override the model of every selected config (e.g. qwen2.5)")
    ap.add_argument("--max-examples", type=int, help="debug: stop after this many examples")
    ap.add_argument("--no-early-stop", action="store_true")
    ap.add_argument("--results-dir", default=str(ROOT / "results"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    if args.list_sets:
        from relextract_llm.samples import get_eval_ids
        for name in SETS:
            cfgs = get_set(name)
            n_ex = sum(len(get_eval_ids(c.dataset, c.n_eval, c.seed)) for c in cfgs)
            print(f"{name:14s} {len(cfgs):4d} configs  {n_ex:7d} examples")
        return
    if not args.set:
        ap.error("--set is required")

    cfgs = select_configs(args)
    results_dir = Path(args.results_dir)
    print(f"sets={args.set}  configs={len(cfgs)}  workers={args.workers}  results={results_dir}")
    if args.dry_run:
        for c in cfgs:
            state = "done" if (results_dir / c.set_name / "predictions" / f"{c.slug()}.jsonl").exists() else "todo"
            print(f"  [{state}] {c.slug()}")
        return

    try:
        for c in cfgs:
            ConfigRunner(c, results_dir, args.workers, not args.no_early_stop, args.max_examples).run()
    except ServerUnreachable as exc:
        # non-zero exit; running the same command again resumes the interrupted configuration
        print(f"[abort] server unreachable: {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
