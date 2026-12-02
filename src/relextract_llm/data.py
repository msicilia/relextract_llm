"""Dataset loading with explicit splits.

Differences from the loader of the submitted version (``src/relextract_llm/util.py`` at
tag ``v1-submitted``):

* Splits are never pooled. ``load_split`` reads exactly one file, and the
  returned examples carry ``split`` (and ``fold`` for EU-ADR).
* Every line of a file is one benchmark instance (one candidate entity pair
  with one gold label), exactly as the official evaluation counts them.
  Lines are not merged by text and nothing is filtered out.
* Example ids are prefixed with the split (``test/semeval_12``) because
  SemEval reuses the same raw ids in train and test.
* The null type of the binary datasets is ``negative``; the submitted code used
  ``None`` and so returned an empty prediction when two-stage inference
  answered "no relation".
"""

from __future__ import annotations

import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Tuple

from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"

DATASETS: List[str] = [
    "chemprot_BLURB",
    "DDI_BLURB",
    "GAD_BLURB",
    "EU-ADR_BioBERT",
    "SemEval2010_task8",
]

# Datasets evaluated by cross-validation: one (train_k, test_k) pair per fold.
CV_FOLDS: dict[str, int] = {"EU-ADR_BioBERT": 10}

DATASET_RELATION_TYPES: dict[str, List[str]] = {
    "chemprot_BLURB":  ["CPR:3", "CPR:4", "CPR:5", "CPR:6", "CPR:9", "CPR:false"],
    "GAD_BLURB":       ["positive", "negative"],
    "DDI_BLURB":       ["DDI-advise", "DDI-effect", "DDI-int", "DDI-mechanism", "DDI-false"],
    "EU-ADR_BioBERT":  ["positive", "negative"],
    "SemEval2010_task8": [
        "Cause-Effect(e1,e2)", "Cause-Effect(e2,e1)",
        "Component-Whole(e1,e2)", "Component-Whole(e2,e1)",
        "Content-Container(e1,e2)", "Content-Container(e2,e1)",
        "Entity-Destination(e1,e2)", "Entity-Destination(e2,e1)",
        "Entity-Origin(e1,e2)", "Entity-Origin(e2,e1)",
        "Instrument-Agency(e1,e2)", "Instrument-Agency(e2,e1)",
        "Member-Collection(e1,e2)", "Member-Collection(e2,e1)",
        "Message-Topic(e1,e2)", "Message-Topic(e2,e1)",
        "Product-Producer(e1,e2)", "Product-Producer(e2,e1)",
        "Other",
    ],
}

# The label that means "no (positive) relation"; excluded from positive-class scoring.
DATASET_NULL_TYPE: dict[str, str] = {
    "chemprot_BLURB":    "CPR:false",
    "DDI_BLURB":         "DDI-false",
    "SemEval2010_task8": "Other",
    "GAD_BLURB":         "negative",
    "EU-ADR_BioBERT":    "negative",
}

# Entity order never encodes direction in these benchmarks (see scoring.py); kept
# only to document the submitted version's convention.
LEGACY_NON_DIRECTIONAL_TYPES: set[str] = {"CPR:false", "DDI-false", "positive", "negative"}

_E1_RE = re.compile(r"\[E1\](.*?)\[/E1\]", re.S)
_E2_RE = re.compile(r"\[E2\](.*?)\[/E2\]", re.S)
_E12_RE = re.compile(r"\[E1-E2\](.*?)\[/E1-E2\]", re.S)   # overlapping entities (ChemProt @CHEM-GENE$, DDI)


def marked_entities(text_with_entity_marker: str) -> Optional[Tuple[str, str]]:
    """The two entity strings as they appear inside [E1]..[/E1] and [E2]..[/E2] in the
    input text (or the single [E1-E2]..[/E1-E2] span when the two entities overlap).
    Used wherever the code needs the candidate pair without looking at the gold triple
    (two-stage null prediction, candidate-restricted schema)."""
    m1, m2 = _E1_RE.search(text_with_entity_marker), _E2_RE.search(text_with_entity_marker)
    if m1 and m2:
        return m1.group(1).strip(), m2.group(1).strip()
    m12 = _E12_RE.search(text_with_entity_marker)
    if m12:
        s = m12.group(1).strip()
        return s, s
    return None


class RelationSpec(BaseModel):
    """A relation triple. This is also the structured-output schema the models fill."""
    entity_1: str
    entity_2: str
    relation_type: str


class RelationExample(BaseModel):
    id: str                       # split-prefixed, unique across the dataset
    raw_id: str                   # id as it appears in the file
    dataset: str
    split: str                    # train | dev | test
    fold: Optional[int] = None    # cross-validation fold, else None
    text: str
    text_with_entity_marker: str
    text_with_typed_entity_marker: str
    relation: RelationSpec


def get_relation_types(dataset: str) -> List[str]:
    if dataset not in DATASET_RELATION_TYPES:
        raise ValueError(f"Unknown dataset: {dataset}")
    return DATASET_RELATION_TYPES[dataset]


def positive_types(dataset: str) -> List[str]:
    null = DATASET_NULL_TYPE[dataset]
    return [t for t in get_relation_types(dataset) if t != null]


def split_file(dataset: str, split: str, fold: int = 0) -> Path:
    return DATA_DIR / dataset / f"{split}_{fold}.json"


def available_splits(dataset: str) -> List[str]:
    return [s for s in ("train", "dev", "test") if split_file(dataset, s, 0).exists()]


@lru_cache(maxsize=None)
def load_split(dataset: str, split: str, fold: int = 0) -> List[RelationExample]:
    """Read one split file. Every line becomes one example; nothing is merged or dropped."""
    path = split_file(dataset, split, fold)
    if not path.exists():
        raise FileNotFoundError(path)
    examples: List[RelationExample] = []
    n_multi = 0
    with open(path, encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            rels = entry.get("relation", [])
            if len(rels) != 1:
                # Not observed in any of the five datasets; counted and reported if it ever is.
                n_multi += 1
                if not rels:
                    continue
            rel = rels[0]
            examples.append(RelationExample(
                id=f"{split}/{entry['id']}",
                raw_id=entry["id"],
                dataset=dataset,
                split=split,
                fold=fold if dataset in CV_FOLDS else None,
                text=entry["text"],
                text_with_entity_marker=entry["text_with_entity_marker"],
                text_with_typed_entity_marker=entry["text_with_typed_entity_marker"],
                relation=RelationSpec(
                    entity_1=rel["entity_1"],
                    entity_2=rel["entity_2"],
                    relation_type=rel["relation_type"],
                ),
            ))
    if n_multi:
        print(f"[data] {path.name}: {n_multi} lines with != 1 relation entry (first entry kept)")
    ids = [e.id for e in examples]
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate ids in {path}")
    return examples


def load_test(dataset: str) -> List[RelationExample]:
    """The official test set. For cross-validated datasets, the union of the test folds."""
    if dataset in CV_FOLDS:
        out: List[RelationExample] = []
        for k in range(CV_FOLDS[dataset]):
            out.extend(load_split(dataset, "test", k))
        return out
    return load_split(dataset, "test", 0)


def load_train(dataset: str, fold: Optional[int] = None) -> List[RelationExample]:
    """Training data from which demonstrations and priors may be drawn.

    For cross-validated datasets ``fold`` is required and selects ``train_<fold>``,
    which is disjoint from ``test_<fold>``.
    """
    if dataset in CV_FOLDS:
        if fold is None:
            raise ValueError(f"{dataset} is cross-validated; pass the fold of the evaluated example")
        return load_split(dataset, "train", fold)
    return load_split(dataset, "train", 0)


def load_dev(dataset: str) -> List[RelationExample]:
    if "dev" not in available_splits(dataset):
        raise FileNotFoundError(f"{dataset} has no dev split")
    return load_split(dataset, "dev", 0)


def compute_prior(examples: List[RelationExample]) -> dict[str, float]:
    """Empirical label distribution, most frequent first."""
    counts = Counter(e.relation.relation_type for e in examples)
    total = sum(counts.values())
    return {k: v / total for k, v in counts.most_common()}


def label_distribution(examples: List[RelationExample]) -> dict[str, int]:
    return dict(Counter(e.relation.relation_type for e in examples).most_common())
