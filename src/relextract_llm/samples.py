"""Fixed evaluation samples.

Every configuration of an experiment set is evaluated on the same examples.
For each (dataset, seed) a seeded permutation of the official test set is
written once to ``eval_ids/<dataset>__seed<seed>.json`` (tracked in git and
released with the code). An evaluation sample of size ``n`` is the first ``n``
ids of that permutation, so samples of different sizes are nested: the 300
examples of a short run are the first 300 of the 500-example ablation sample.
``n=None`` means the complete test set.

Usage:
    python -m relextract_llm.samples                 # seeds 0 1 2, all datasets
    python -m relextract_llm.samples --seeds 0 --datasets GAD_BLURB
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import List, Optional

from relextract_llm.data import (
    DATASETS, ROOT, RelationExample, label_distribution, load_test,
)

EVAL_IDS_DIR = ROOT / "eval_ids"


def permutation_path(dataset: str, seed: int) -> Path:
    return EVAL_IDS_DIR / f"{dataset}__seed{seed}.json"


def build_permutation(dataset: str, seed: int) -> List[str]:
    """Deterministic shuffle of the test ids. Sorted first so the result does not
    depend on file order; seeded with dataset name and seed."""
    ids = sorted(e.id for e in load_test(dataset))
    rng = random.Random(f"{dataset}:{seed}")
    rng.shuffle(ids)
    return ids


def write_permutation(dataset: str, seed: int, overwrite: bool = False) -> Path:
    path = permutation_path(dataset, seed)
    if path.exists() and not overwrite:
        existing = json.loads(path.read_text(encoding="utf-8"))["ids"]
        fresh = build_permutation(dataset, seed)
        if existing != fresh:
            raise RuntimeError(
                f"{path} differs from a fresh permutation; the data or the sampler changed. "
                f"Use --overwrite only if that is intended.")
        return path
    EVAL_IDS_DIR.mkdir(parents=True, exist_ok=True)
    ids = build_permutation(dataset, seed)
    path.write_text(json.dumps({"dataset": dataset, "seed": seed, "n_test": len(ids), "ids": ids}),
                    encoding="utf-8")
    return path


def get_eval_ids(dataset: str, n: Optional[int], seed: int) -> List[str]:
    path = permutation_path(dataset, seed)
    if not path.exists():
        write_permutation(dataset, seed)
    ids = json.loads(path.read_text(encoding="utf-8"))["ids"]
    return ids if n is None or n >= len(ids) else ids[:n]


def get_eval_examples(dataset: str, n: Optional[int], seed: int) -> List[RelationExample]:
    by_id = {e.id: e for e in load_test(dataset)}
    return [by_id[i] for i in get_eval_ids(dataset, n, seed)]


def _report(dataset: str, seed: int, sizes: List[int]) -> None:
    test = load_test(dataset)
    full = label_distribution(test)
    n_test = len(test)
    print(f"\n{dataset}  (seed {seed}, test size {n_test})")
    header = f"  {'label':28s} {'test':>8s}" + "".join(f" {('n='+str(n)):>8s}" for n in sizes if n < n_test)
    print(header)
    samples = {n: label_distribution(get_eval_examples(dataset, n, seed)) for n in sizes if n < n_test}
    for label, c in full.items():
        row = f"  {label:28s} {c/n_test:8.3f}"
        for n in samples:
            row += f" {samples[n].get(label, 0)/n:8.3f}"
        print(row)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--sizes", nargs="+", type=int, default=[300, 500, 1000, 3000],
                    help="sample sizes to report label proportions for")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    for dataset in args.datasets:
        for seed in args.seeds:
            path = write_permutation(dataset, seed, overwrite=args.overwrite)
            print(f"[samples] {path.relative_to(ROOT)}")
            if seed == args.seeds[0]:
                _report(dataset, seed, args.sizes)


if __name__ == "__main__":
    main()
