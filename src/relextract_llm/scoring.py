"""Scoring of predictions against gold relations.

Three views are kept for every configuration, all micro-averaged over the
evaluated examples:

* ``pos``  — positive-class P/R/F1 (BLURB convention): only triples whose type
  is not the dataset's null type count as TP/FP/FN. This is the headline metric
  and the one comparable with published fine-tuned results.
* ``full`` — complete-match P/R/F1 over all triples, null type included.
* ``ent``  — entity-pair match regardless of type.

A failed example (no schema-conformant output) is scored as an empty
prediction: its gold triple becomes a false negative under ``full`` and, if
positive, under ``pos``.

Entity order is ignored for every relation type. In these benchmarks the order
of the two entities never encodes the direction of the relation: the BLURB
files list them in order of appearance (gold ``entity_1`` is the protein in 39%
of ChemProt test pairs while the prompt asks for the chemical first), DDI
interactions are symmetric, GAD and EU-ADR associations are symmetric, and
SemEval encodes direction in the label (``Cause-Effect(e1,e2)``). The
submitted version treated the ChemProt and DDI types as directional and so
counted a correct type with swapped entities as one false positive plus one
false negative; the effect differed between models and backends.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Iterable, List, Optional, Tuple

from relextract_llm.data import RelationSpec

Triple = Tuple[str, str, str]
Pair = Tuple[str, str]


def canonical(r: RelationSpec) -> Triple:
    e1, e2 = sorted((r.entity_1, r.entity_2))
    return (e1, e2, r.relation_type)


def canonical_pair(r: RelationSpec) -> Pair:
    e1, e2 = sorted((r.entity_1, r.entity_2))
    return (e1, e2)


def prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


@dataclass
class Counts:
    n: int = 0
    failures: int = 0
    # positive-class
    tp_pos: int = 0
    fp_pos: int = 0
    fn_pos: int = 0
    # complete match, all types
    tp: int = 0
    fp: int = 0
    fn: int = 0
    exact: int = 0          # examples whose predicted set equals the gold set
    # entity pair only
    tp_ent: int = 0
    fp_ent: int = 0
    fn_ent: int = 0
    exact_ent: int = 0

    def update(self, gold: List[RelationSpec], pred: Optional[List[RelationSpec]],
               null_type: str) -> None:
        self.n += 1
        if pred is None:
            self.failures += 1
            pred = []
        g = {canonical(r) for r in gold}
        p = {canonical(r) for r in pred}
        self.tp += len(g & p); self.fp += len(p - g); self.fn += len(g - p)
        self.exact += int(g == p)

        g_pos = {t for t in g if t[2] != null_type}
        p_pos = {t for t in p if t[2] != null_type}
        self.tp_pos += len(g_pos & p_pos); self.fp_pos += len(p_pos - g_pos); self.fn_pos += len(g_pos - p_pos)

        ge = {canonical_pair(r) for r in gold}
        pe = {canonical_pair(r) for r in pred}
        self.tp_ent += len(ge & pe); self.fp_ent += len(pe - ge); self.fn_ent += len(ge - pe)
        self.exact_ent += int(ge == pe)

    def summary(self) -> dict:
        p_pos, r_pos, f_pos = prf(self.tp_pos, self.fp_pos, self.fn_pos)
        p, r, f = prf(self.tp, self.fp, self.fn)
        p_e, r_e, f_e = prf(self.tp_ent, self.fp_ent, self.fn_ent)
        n = self.n or 1
        return {
            **asdict(self),
            "precision_pos": round(p_pos, 4), "recall_pos": round(r_pos, 4), "f1_pos": round(f_pos, 4),
            "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
            "accuracy": round(self.exact / n, 4),
            "precision_ent": round(p_e, 4), "recall_ent": round(r_e, 4), "f1_ent": round(f_e, 4),
            "accuracy_ent": round(self.exact_ent / n, 4),
            "failure_rate": round(self.failures / n, 4),
        }


def score(records: Iterable[Tuple[List[RelationSpec], Optional[List[RelationSpec]]]],
          null_type: str) -> Counts:
    c = Counts()
    for gold, pred in records:
        c.update(gold, pred, null_type)
    return c


def match_label(gold: List[RelationSpec], pred: Optional[List[RelationSpec]]) -> str:
    """Human-readable outcome for example logs."""
    if pred is None:
        return "FAILED"
    g = {canonical(r) for r in gold}; p = {canonical(r) for r in pred}
    ge = {canonical_pair(r) for r in gold}; pe = {canonical_pair(r) for r in pred}
    if g == p:
        return "COMPLETE MATCH"
    if ge == pe:
        return "ENTITY MATCH (type wrong)"
    if ge & pe:
        return "PARTIAL (some pairs overlap)"
    if not pred:
        return "MISSED (empty prediction)"
    return "NO MATCH"
