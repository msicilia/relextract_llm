"""Few-shot demonstration selection.

Demonstrations always come from the training split of the evaluated example
(for EU-ADR, the training fold matching the example's test fold), never from
the evaluation sample.

Strategies (``prompt_mode``):

``zero_shot``            no demonstrations
``few_shot_partial``     one random example for each of ceil(n_types/2)
                         randomly chosen types (submitted version)
``few_shot_exhaustive``  one random example for every type (submitted version)
``balanced``             ``k`` random examples for every type
``retrieval``            the ``k * n_types`` training examples nearest to the
                         evaluated text by embedding similarity
``hard_negative``        ``k`` random examples per positive type, plus for
                         each of them the nearest null-labelled training
                         example (a negative that looks like a positive)
``random_negative``      the control for ``hard_negative``: the same number of
                         null-labelled examples, drawn at random

Random and hard-negative strategies are selected once per (configuration,
fold) with a seeded RNG; ``retrieval`` is selected per example. The selector keeps its
own cache so the runner can ask for demonstrations example by example.
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Tuple

from relextract_llm.data import (
    DATASET_NULL_TYPE, RelationExample, get_relation_types, positive_types,
)


def _by_type(pool: List[RelationExample]) -> Dict[str, List[RelationExample]]:
    out: Dict[str, List[RelationExample]] = {}
    for e in pool:
        out.setdefault(e.relation.relation_type, []).append(e)
    return out


def select_coverage(pool: List[RelationExample], dataset: str, exhaustive: bool,
                    rng: random.Random) -> List[RelationExample]:
    """Port of the submitted ``select_shots``: one example per target type."""
    all_types = get_relation_types(dataset)
    n_target = len(all_types) if exhaustive else math.ceil(len(all_types) / 2)
    target = set(rng.sample(all_types, n_target))
    candidates = list(pool)
    rng.shuffle(candidates)
    shots, remaining = [], set(target)
    for e in candidates:
        if not remaining:
            break
        if e.relation.relation_type in remaining:
            shots.append(e)
            remaining.discard(e.relation.relation_type)
    return shots


def select_balanced(pool: List[RelationExample], dataset: str, k: int,
                    rng: random.Random) -> List[RelationExample]:
    groups = _by_type(pool)
    shots: List[RelationExample] = []
    for t in get_relation_types(dataset):
        cands = groups.get(t, [])
        shots.extend(rng.sample(cands, min(k, len(cands))))
    rng.shuffle(shots)
    return shots


class DemoSelector:
    def __init__(self, dataset: str, prompt_mode: str, shots_per_type: int, demo_seed: int,
                 train_for_fold, embedder=None):
        """``train_for_fold(fold)`` returns the training pool for a fold (fold=None
        for datasets without folds). ``embedder`` is required for the
        retrieval strategies (see ``retrieval.py``)."""
        self.dataset = dataset
        self.mode = prompt_mode
        self.k = shots_per_type
        self.seed = demo_seed
        self.train_for_fold = train_for_fold
        self.embedder = embedder
        self._cache: Dict[Optional[int], List[RelationExample]] = {}
        if prompt_mode in ("retrieval", "hard_negative") and embedder is None:
            raise ValueError(f"prompt_mode={prompt_mode} needs an embedder")

    def _rng(self, fold: Optional[int]) -> random.Random:
        return random.Random(f"{self.dataset}:{self.mode}:{self.k}:{self.seed}:{fold}")

    def for_example(self, ex: RelationExample) -> List[RelationExample]:
        if self.mode == "zero_shot":
            return []
        fold = ex.fold
        if self.mode in ("few_shot_partial", "few_shot_exhaustive", "balanced"):
            if fold not in self._cache:
                pool, rng = self.train_for_fold(fold), self._rng(fold)
                if self.mode == "balanced":
                    self._cache[fold] = select_balanced(pool, self.dataset, self.k, rng)
                else:
                    self._cache[fold] = select_coverage(pool, self.dataset,
                                                        self.mode == "few_shot_exhaustive", rng)
            return self._cache[fold]
        if self.mode == "retrieval":
            n = self.k * len(get_relation_types(self.dataset))
            return self.embedder.nearest(self.dataset, fold, ex, n)
        if self.mode in ("hard_negative", "random_negative"):
            # k random demonstrations per positive type, plus one null-labelled training
            # example per positive demonstration: the nearest one (hard_negative) or a
            # random one (random_negative, the control with the same null proportion);
            # selected once per fold.
            if fold not in self._cache:
                pool, rng = self.train_for_fold(fold), self._rng(fold)
                null = DATASET_NULL_TYPE[self.dataset]
                groups = _by_type(pool)
                pos: List[RelationExample] = []
                for t in positive_types(self.dataset):
                    cands = groups.get(t, [])
                    pos.extend(rng.sample(cands, min(self.k, len(cands))))
                if self.mode == "hard_negative":
                    negs = self.embedder.nearest_with_type(self.dataset, fold, pos, null, per_anchor=1)
                else:
                    nulls = groups.get(null, [])
                    negs = rng.sample(nulls, min(len(pos), len(nulls)))
                shots = pos + negs
                rng.shuffle(shots)
                self._cache[fold] = shots
            return self._cache[fold]
        raise ValueError(f"Unknown prompt_mode: {self.mode}")

    @property
    def per_example(self) -> bool:
        return self.mode == "retrieval"
