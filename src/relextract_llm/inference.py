"""Inference strategies built on the backends.

``standard``          one call with the response schema
``two_stage``         a binary has-relation call, then a typing call if yes
``self_consistency``  ``sc_samples`` calls at the configured temperature,
                      majority vote over canonical triples, agreement fraction
                      as confidence
``restricted``        one call with a schema whose entities and type are
                      enumerations (candidate-restricted decoding)

Every strategy returns a ``Prediction`` carrying all backend calls it made,
so attempts, tokens and time can be aggregated per example.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import List, Optional

from relextract_llm.backends import CallResult, call
from relextract_llm.data import RelationSpec, get_relation_types
from relextract_llm.schemas import HasRelation, RelationList, choice_schema, response_schema, restricted_schema
from relextract_llm.scoring import canonical

_ENTITY_BRACKET_RE = re.compile(r"\[/?E\d\]")


@dataclass
class Prediction:
    relations: Optional[List[RelationSpec]]   # None = failure
    reasoning: str = ""
    confidences: List[float] = field(default_factory=list)
    calls: List[CallResult] = field(default_factory=list)
    samples: Optional[List[Optional[List[list]]]] = None   # self-consistency: triples per sample (None = failed)

    @property
    def failed(self) -> bool:
        return self.relations is None

    @property
    def error(self) -> Optional[str]:
        errs = [c.error for c in self.calls if c.error]
        return errs[-1] if errs else None

    def totals(self) -> dict:
        pt = [c.prompt_tokens for c in self.calls if c.prompt_tokens is not None]
        ct = [c.completion_tokens for c in self.calls if c.completion_tokens is not None]
        ms = [c.model_s for c in self.calls if c.model_s is not None]
        return {
            "n_calls": len(self.calls),
            "attempts": sum(c.attempts for c in self.calls),
            "prompt_tokens": sum(pt) if pt else None,
            "completion_tokens": sum(ct) if ct else None,
            "wall_s": round(sum(c.wall_s for c in self.calls), 3),
            "model_s": round(sum(ms), 3) if ms else None,
        }


def _norm_entity(s: str) -> str:
    return _ENTITY_BRACKET_RE.sub("", s).strip()


def _normalize(rels) -> tuple[List[RelationSpec], List[float]]:
    """Strip [E1]/[/E1] markers, drop duplicate triples, split off confidences."""
    seen = set()
    out: List[RelationSpec] = []
    confs: List[float] = []
    for r in rels:
        spec = RelationSpec(entity_1=_norm_entity(r.entity_1), entity_2=_norm_entity(r.entity_2),
                            relation_type=r.relation_type)
        key = (spec.entity_1, spec.entity_2, spec.relation_type)
        if key in seen:
            continue
        seen.add(key)
        out.append(spec)
        if hasattr(r, "confidence"):
            confs.append(_unit_confidence(float(r.confidence)))
    return out, confs


def _unit_confidence(v: float) -> float:
    """Confidence on [0, 1]. The schema asks for that range but constrained decoding cannot
    enforce bounds on a number, so a percentage (1, 100] is divided by 100 and anything else
    is clamped; the raw value stays in the call's ``raw`` text."""
    if 1.0 < v <= 100.0:
        v = v / 100.0
    return min(1.0, max(0.0, v))


def _map_types(rels: List[RelationSpec], type_options: Optional[dict]) -> List[RelationSpec]:
    """Template v4: the model answered with a statement; map it back to the dataset code.
    An answer that is not one of the options (impossible under the enumerated schema,
    kept for safety) is left as it is and will score as wrong."""
    if not type_options:
        return rels
    return [RelationSpec(entity_1=r.entity_1, entity_2=r.entity_2,
                         relation_type=type_options.get(r.relation_type, r.relation_type)) for r in rels]


def infer(*, inference_mode: str, backend: str, model_tag: str, temperature: float,
          prompt: str, binary_prompt: Optional[str], text: str, dataset: str,
          null_type: str, entity_1: str, entity_2: str,
          use_cot: bool, use_confidence: bool, max_retries: int, sc_samples: int,
          type_options: Optional[dict] = None, think: bool = False, reasoning_cap: bool = True) -> Prediction:
    """``type_options`` (statement -> code) is set only for prompt template v4: the output
    schema then enumerates the statements and predictions are mapped back to codes."""

    if type_options and inference_mode in ("two_stage", "restricted"):
        raise ValueError(f"template v4 is not defined for inference_mode={inference_mode}")

    if inference_mode == "standard":
        schema = (choice_schema(list(type_options), use_cot, use_confidence) if type_options
                  else response_schema(use_cot, use_confidence, reasoning_cap))
        c = call(backend, model_tag, prompt, schema, temperature, max_retries, think=think)
        if not c.ok:
            return Prediction(None, calls=[c])
        rels, confs = _normalize(c.parsed.relations)
        return Prediction(_map_types(rels, type_options), getattr(c.parsed, "reasoning", ""), confs, [c])

    if inference_mode == "two_stage":
        c1 = call(backend, model_tag, f"{binary_prompt}\n\nText: {text}", HasRelation, temperature, max_retries, think=think)
        if not c1.ok:
            return Prediction(None, calls=[c1])
        if not c1.parsed.has_relation:
            return Prediction([RelationSpec(entity_1=entity_1, entity_2=entity_2, relation_type=null_type)],
                              calls=[c1])
        c2 = call(backend, model_tag, prompt, RelationList, temperature, max_retries, think=think)
        if not c2.ok:
            return Prediction(None, calls=[c1, c2])
        rels, _ = _normalize(c2.parsed.relations)
        return Prediction(rels, calls=[c1, c2])

    if inference_mode == "self_consistency":
        schema = (choice_schema(list(type_options), use_cot, False) if type_options
                  else response_schema(use_cot, False, reasoning_cap))
        calls: List[CallResult] = []
        votes: Counter = Counter()
        samples: List[Optional[List[list]]] = []      # every sample's triples, for the vote distribution
        for _ in range(sc_samples):
            c = call(backend, model_tag, prompt, schema, temperature, max_retries, think=think)
            calls.append(c)
            if c.ok:
                rels, _ = _normalize(c.parsed.relations)
                triples = [canonical(r) for r in _map_types(rels, type_options)]
                samples.append([list(t) for t in triples])
                for t in triples:
                    votes[t] += 1
            else:
                samples.append(None)
        if not votes:
            if any(c.ok for c in calls):          # every valid sample was empty: a prediction, not a failure
                return Prediction([], calls=calls, samples=samples)
            return Prediction(None, calls=calls, samples=samples)
        (e1, e2, rt), top = votes.most_common(1)[0]
        return Prediction([RelationSpec(entity_1=e1, entity_2=e2, relation_type=rt)],
                          confidences=[top / sc_samples], calls=calls, samples=samples)

    if inference_mode == "restricted":
        schema = restricted_schema(entity_1, entity_2, get_relation_types(dataset))
        c = call(backend, model_tag, prompt, schema, temperature, max_retries, think=think)
        if not c.ok:
            return Prediction(None, calls=[c])
        rels, _ = _normalize(c.parsed.relations)
        return Prediction(rels, calls=[c])

    raise ValueError(f"Unknown inference_mode: {inference_mode}")
