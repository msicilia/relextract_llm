"""Structured-output schemas.

The schemas are the same for both backends, so the backend comparison holds
the output contract constant. ``RelationList`` and its variants are copied
from the submitted version. ``restricted_schema`` is new: it limits the entity
fields to the two marked entities and the type field to the dataset's labels,
so that the output cannot name an entity outside the marked pair.
"""

from __future__ import annotations

from typing import Annotated, List, Literal, Type

from pydantic import BaseModel, Field, create_model

from relextract_llm.data import RelationSpec


class RelationList(BaseModel):
    relations: Annotated[List[RelationSpec], Field(max_length=30)]


class CoTRelationList(BaseModel):
    # reasoning FIRST so the model generates chain-of-thought before values
    reasoning: Annotated[str, Field(max_length=600)]
    relations: Annotated[List[RelationSpec], Field(max_length=30)]


class ConfidenceRelationSpec(BaseModel):
    """Like RelationSpec but carries a model-estimated confidence score.

    The range is stated in the description rather than as ``ge``/``le`` bounds: the server's
    grammar cannot enforce bounds on a number, so under the constrained backend an out-of-range
    value would be a validation failure while instructor would re-ask, which would make the
    failure rates of the two backends incomparable. ``inference._unit_confidence`` maps the
    value onto [0, 1] instead.
    """
    entity_1: str
    entity_2: str
    relation_type: str
    confidence: Annotated[float, Field(description="confidence that this triple is correct, from 0 to 1")]


class ConfidenceRelationList(BaseModel):
    relations: Annotated[List[ConfidenceRelationSpec], Field(max_length=30)]


class CoTConfidenceRelationList(BaseModel):
    reasoning: Annotated[str, Field(max_length=600)]
    relations: Annotated[List[ConfidenceRelationSpec], Field(max_length=30)]


class HasRelation(BaseModel):
    """Stage-1 response for two-stage inference."""
    has_relation: bool


class CoTRelationListNoCap(BaseModel):
    """CoTRelationList without the 600-character limit on the reasoning field that the submitted schema imposed."""
    reasoning: str
    relations: Annotated[List[RelationSpec], Field(max_length=30)]


class CoTConfidenceRelationListNoCap(BaseModel):
    reasoning: str
    relations: Annotated[List[ConfidenceRelationSpec], Field(max_length=30)]


def response_schema(use_cot: bool, use_confidence: bool, reasoning_cap: bool = True) -> Type[BaseModel]:
    if use_cot and use_confidence:
        return CoTConfidenceRelationList if reasoning_cap else CoTConfidenceRelationListNoCap
    if use_cot:
        return CoTRelationList if reasoning_cap else CoTRelationListNoCap
    if use_confidence:
        return ConfidenceRelationList
    return RelationList


def choice_schema(options: List[str], use_cot: bool = False, use_confidence: bool = False) -> Type[BaseModel]:
    """A RelationList whose ``relation_type`` is one of the given statements (template v4).

    Entities stay free text; only the choice is enumerated, so the backend enforces that
    the answer is one of the listed options. Optional reasoning/confidence fields mirror
    ``response_schema``.
    """
    spec_fields: dict = {
        "entity_1": (str, ...),
        "entity_2": (str, ...),
        "relation_type": (Literal[tuple(options)], ...),   # type: ignore[valid-type]
    }
    if use_confidence:
        spec_fields["confidence"] = (Annotated[float, Field(description="confidence that this triple is correct, from 0 to 1")], ...)
    Spec = create_model("ChoiceRelationSpec", **spec_fields)
    top_fields: dict = {}
    if use_cot:
        top_fields["reasoning"] = (Annotated[str, Field(max_length=600)], ...)   # first, as in CoTRelationList
    top_fields["relations"] = (Annotated[List[Spec], Field(max_length=30)], ...)  # type: ignore[valid-type]
    return create_model("ChoiceRelationList", **top_fields)


def restricted_schema(entity_1: str, entity_2: str, relation_types: List[str]) -> Type[BaseModel]:
    """A RelationList whose entities and type are enumerations.

    Exactly one relation is required. Each entity field is an enumeration of
    the two marked placeholders, independently of the other, so the model may
    name the same placeholder twice; the type is one of the dataset's labels.
    """
    ents = tuple(dict.fromkeys([entity_1, entity_2]))  # dedupe, keep order
    Spec = create_model(
        "RestrictedRelationSpec",
        entity_1=(Literal[ents], ...),      # type: ignore[valid-type]
        entity_2=(Literal[ents], ...),      # type: ignore[valid-type]
        relation_type=(Literal[tuple(relation_types)], ...),  # type: ignore[valid-type]
    )
    return create_model(
        "RestrictedRelationList",
        relations=(Annotated[List[Spec], Field(min_length=1, max_length=1)], ...),  # type: ignore[valid-type]
    )
