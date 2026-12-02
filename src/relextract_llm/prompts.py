"""Prompt templates.

The instruction text, type definitions, chain-of-thought instruction and prior
block are copied verbatim from the submitted version
(``src/relextract_llm/util.py`` at tag ``v1-submitted``) so that the revised results differ from
the submitted ones only through the evaluation protocol and not through prompt
wording.

One deliberate deviation. The submitted prompt showed each demonstration's
output as a bare JSON list of triples, while both backends validate against
``RelationList``, an object with a single ``relations`` key. Under constrained
decoding the server forces the wrapper and the mismatch is invisible; under
instructor's JSON mode the model imitates the demonstrations, returns a bare
triple, and fails validation on every attempt (observed on GAD with gemma3:
10 of 10 examples, 3 attempts each). Demonstrations therefore now show the
``{"relations": [...]}`` form and one sentence states that form explicitly.
Otherwise do not edit the strings; add a new template function instead.

Templates. ``v1`` is the submitted prompt. Three further templates vary the wording
and the prompting strategy:

* ``v2`` keeps the type definitions of v1 word for word but changes the framing:
  the output format is stated first, the task is one plain sentence, the
  emphatic wording ("You MUST", "IMPORTANT") is gone, demonstrations are
  labelled Input/Output.
* ``v3`` is written as annotation guidelines: a numbered procedure, label
  definitions condensed to their first clause (the keyword hints of v1 are
  removed), demonstrations labelled Sentence/Annotation.
* ``v4`` is a different prompting strategy, not a rewording: the task is posed
  as a multiple-choice question whose options are natural-language statements
  of each relation (label verbalisation, in the manner of QA4RE, Zhang et al.
  2023). The model copies the chosen statement into ``relation_type``; the
  output schema enumerates the statements, so the choice is enforced by the
  backend, and the statement is mapped back to the dataset code before scoring
  (``type_options``). For SemEval the statements name the two marked spans of
  the instance; for the masked biomedical datasets they name the entity roles.

All templates carry the same information needed to solve the task (entity
markers, label set, null label, output schema) and receive the same
demonstrations, prior block and chain-of-thought request when enabled.
"""

from __future__ import annotations

import json
from typing import Callable, Dict, List

from relextract_llm.data import DATASET_NULL_TYPE, RelationExample, get_relation_types


def _dataset_parts(dataset_name: str) -> tuple[str, str, str]:
    """(intro, markers, types) of the submitted prompt, verbatim."""
    if dataset_name == "chemprot_BLURB":
        intro = ("Classify the relation between the chemical entity and the protein entity in the text below. "
                 "You MUST output exactly one relation for the entity pair — even if no positive interaction "
                 "is stated (use CPR:false in that case). "
                 "entity_1 = the chemical, entity_2 = the protein/gene, "
                 "relation_type = one of the codes below, EXACTLY as written.")
        markers = ("Chemicals are marked with @CHEMICAL$ and proteins with @GENE$. "
                   "Use exactly those marker strings as entity values, not any other text.")
        types = ("Relation type codes — first check whether any of CPR:3–CPR:9 fits; "
                 "if none does, output CPR:false.\n"
                 "  CPR:3 — Chemical upregulates, activates, or increases expression/activity of the protein "
                 "(keywords: activates, induces, upregulates, increases expression of, enhances activity of)\n"
                 "  CPR:4 — Chemical downregulates, inhibits, or decreases expression/activity of the protein "
                 "(keywords: inhibits, suppresses, downregulates, reduces expression of, blocks activity of)\n"
                 "  CPR:5 — Chemical is an agonist of the protein receptor "
                 "(keywords: agonist, mimics, activates receptor, binds and activates). "
                 "Use CPR:5 only when receptor binding/agonism is explicitly stated; use CPR:3 for general activation.\n"
                 "  CPR:6 — Chemical is an antagonist of the protein receptor "
                 "(keywords: antagonist, blocks receptor, receptor blocker). "
                 "Use CPR:6 only when receptor antagonism is explicit; use CPR:4 for general inhibition.\n"
                 "  CPR:9 — Chemical is a substrate of the protein, or the protein produces/metabolises the chemical "
                 "(keywords: substrate of, metabolised by, converted by, product of, catalyses)\n"
                 "  CPR:false — DEFAULT when no positive interaction is stated. "
                 "Use CPR:false whenever: (a) the chemical and protein are merely co-mentioned with no mechanism; "
                 "(b) the sentence is about study design, background, or methodology without asserting an interaction; "
                 "(c) interaction is explicitly denied or unclear. "
                 "Signal phrases for CPR:false: 'was studied', 'was measured', 'was detected', 'used in', "
                 "'reported', 'in the presence of', 'compared to', 'no significant effect', 'did not'. "
                 "IMPORTANT: do NOT skip the entity pair — if CPR:3–CPR:9 do not clearly fit, output CPR:false.")
    elif dataset_name == "GAD_BLURB":
        intro = ("Classify the relationship between the gene entity and the disease entity in the text below. "
                 "You MUST output exactly one relation for the entity pair — always choose either positive or negative. "
                 "entity_1 = the gene, entity_2 = the disease, "
                 "relation_type = one of the two codes below, EXACTLY as written.")
        markers = ("Genes are marked with @GENE$ and diseases with @DISEASE$. "
                   "Use exactly those marker strings as entity values, not any other text.")
        types = ("Relation type codes — choose the best fit:\n"
                 "  positive — The text states or implies that the gene is associated with, contributes to, "
                 "increases risk of, or causes the disease "
                 "(keywords: associated with, linked to, risk factor, mutation causes, predisposes to, "
                 "susceptibility gene, polymorphism in … disease)\n"
                 "  negative — The text states there is NO association between the gene and disease, "
                 "or the gene has a protective/inverse effect. "
                 "Use negative even when the sentence discusses the gene and disease together but explicitly "
                 "denies the association. "
                 "(keywords: not associated, no significant association, protective, reduces risk of, "
                 "inversely associated, failed to replicate, no evidence of)\n"
                 "IMPORTANT: you must always output one of these two types — never skip the entity pair.\n"
                 )
    elif dataset_name == "DDI_BLURB":
        intro = ("Classify the relation between every pair of drug entities in the text below. "
                 "You MUST output a relation for every drug pair — even when no pharmacological interaction "
                 "is stated (use DDI-false in that case). "
                 "entity_1 = the first drug, entity_2 = the second drug, "
                 "relation_type = one of the codes below, EXACTLY as written.")
        markers = ("Drug entities are marked with @DRUG$. "
                   "Use exactly that marker string as the entity value, not any drug name.")
        types = ("Relation type codes — first check DDI-mechanism/effect/advise/int; "
                 "if none clearly fits, output DDI-false.\n"
                 "  DDI-mechanism — The text describes the pharmacokinetic mechanism of the interaction: "
                 "one drug alters the absorption, distribution, metabolism (e.g. CYP enzymes), or excretion of the other "
                 "(keywords: inhibits metabolism of, induces CYP, increases/decreases plasma levels of, "
                 "reduces clearance of, bioavailability)\n"
                 "  DDI-effect — The text states that one drug increases or decreases the clinical effect "
                 "or toxicity of the other, without explaining the mechanism "
                 "(keywords: potentiates, enhances the effect of, increases toxicity of, reduces efficacy of)\n"
                 "  DDI-advise — The text gives a clinical recommendation about co-administration: "
                 "should not be used together, contraindicated, caution advised, dosage adjustment needed "
                 "(keywords: should not be combined, contraindicated with, avoid concomitant use, "
                 "monitor closely when used with)\n"
                 "  DDI-int — An interaction is mentioned but is too vague for any of the above "
                 "(keywords: interacts with, interaction between — with no further detail)\n"
                 "  DDI-false — DEFAULT when no pharmacological interaction is asserted. "
                 "Use DDI-false whenever: (a) the drugs are merely co-mentioned (e.g. listed as comparators, "
                 "study arms, concomitant medications, or controls); "
                 "(b) the sentence describes experimental co-administration without claiming an interaction; "
                 "(c) the text explicitly denies an interaction. "
                 "Signal phrases for DDI-false: 'was administered with', 'patients also received', "
                 "'compared to', 'in addition to', 'along with', 'no significant interaction', 'did not interact'. "
                 "IMPORTANT: do NOT skip the drug pair — if DDI-mechanism/effect/advise/int do not clearly fit, "
                 "output DDI-false.\n"
                 "")
    elif dataset_name == "EU-ADR_BioBERT":
        intro = ("Classify the relationship between the gene entity and the disease entity in the text below. "
                 "You MUST output exactly one relation for the entity pair — always choose either positive or negative. "
                 "entity_1 = the gene, entity_2 = the disease, "
                 "relation_type = one of the two codes below, EXACTLY as written.")
        markers = ("Genes are marked with @GENE$ and diseases with @DISEASE$. "
                   "Use exactly those marker strings as entity values, not any other text.")
        types = ("Relation type codes — choose the best fit:\n"
                 "  positive — The text states or implies that the gene is associated with, contributes to, "
                 "increases risk of, or causes the disease "
                 "(keywords: associated with, linked to, risk factor, mutation causes, predisposes to, "
                 "susceptibility gene)\n"
                 "  negative — The text states there is NO association between the gene and disease, "
                 "or the gene has a protective/inverse effect. "
                 "Use negative even when the sentence discusses the gene and disease together but explicitly "
                 "denies the association. "
                 "(keywords: not associated, no significant association, protective, reduces risk of, "
                 "inversely associated, failed to replicate, no evidence of)\n"
                 "IMPORTANT: you must always output one of these two types — never skip the entity pair.\n"
                 "")
    elif dataset_name == "SemEval2010_task8":
        intro = ("Classify the semantic relation between the two marked entities in the text below. "
                 "You MUST output exactly one relation — use Other if none of the named types clearly fits. "
                 "entity_1 must be the text inside [E1]...[/E1] and entity_2 the text inside [E2]...[/E2]. "
                 "relation_type must be one of the codes below, EXACTLY as written.")
        markers = ("The first entity is marked with [E1]...[/E1] and the second with [E2]...[/E2]. "
                   "Use the literal text inside those markers as the entity values.")
        types = ("Relation type codes — check each named type; if none clearly fits, use Other.\n"
                 "  [E1] is e1, [E2] is e2 in the direction notation:\n"
                 "  Cause-Effect(e1,e2) — e1 causes e2\n"
                 "  Cause-Effect(e2,e1) — e2 causes e1\n"
                 "  Component-Whole(e1,e2) — e1 is a component of e2\n"
                 "  Component-Whole(e2,e1) — e2 is a component of e1\n"
                 "  Content-Container(e1,e2) — e1 is contained in e2\n"
                 "  Content-Container(e2,e1) — e2 is contained in e1\n"
                 "  Entity-Destination(e1,e2) — e1 moves to e2\n"
                 "  Entity-Destination(e2,e1) — e2 moves to e1\n"
                 "  Entity-Origin(e1,e2) — e1 originates from e2\n"
                 "  Entity-Origin(e2,e1) — e2 originates from e1\n"
                 "  Instrument-Agency(e1,e2) — e1 is the instrument, e2 is the agent\n"
                 "  Instrument-Agency(e2,e1) — e2 is the instrument, e1 is the agent\n"
                 "  Member-Collection(e1,e2) — e1 is a member of e2\n"
                 "  Member-Collection(e2,e1) — e2 is a member of e1\n"
                 "  Message-Topic(e1,e2) — e1 is the message, e2 is the topic\n"
                 "  Message-Topic(e2,e1) — e2 is the message, e1 is the topic\n"
                 "  Product-Producer(e1,e2) — e1 is the product, e2 is the producer\n"
                 "  Product-Producer(e2,e1) — e2 is the product, e1 is the producer\n"
                 "  Other — DEFAULT when none of the above named relations clearly hold. "
                 "IMPORTANT: always output one relation — use Other rather than skipping.")
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    return intro, markers, types


DEDUP_RULE = ("Each unique (entity_1, entity_2, relation_type) triple must appear AT MOST ONCE "
              "in the output list. Do not repeat the same triple.")
FORMAT_RULE = ('Return a JSON object of the form {"relations": [{"entity_1": ..., '
               '"entity_2": ..., "relation_type": ...}]}.')
COT_INSTRUCTION = (
    "Before listing relations, reason step by step in the 'reasoning' field: "
    "identify the entities, note the key words or phrases that signal a relation, "
    "explicitly consider whether the text asserts a positive interaction or merely co-mentions the entities, "
    "and justify which relation type best fits (including the 'false'/'negative' type if no positive type holds). "
    "Only then fill in the relations list.")
CONFIDENCE_INSTRUCTION = (
    "For each relation, also give a 'confidence' between 0 and 1: your estimate of the probability "
    "that the triple is correct. Use low values when the text is ambiguous or only co-mentions the entities.")


def _demo_json(shot: RelationExample) -> str:
    rels = [{"entity_1": shot.relation.entity_1,
             "entity_2": shot.relation.entity_2,
             "relation_type": shot.relation.relation_type}]
    return json.dumps({"relations": rels})


def get_prompt_instructions(dataset_name: str, with_markers: bool,
                            shots: List["RelationExample"] | None = None,
                            use_cot: bool = False,
                            use_confidence: bool = False,
                            class_prior: dict[str, float] | None = None) -> str:
    """Template v1: the submitted prompt (see module docstring), optionally with few-shot examples."""
    intro, markers, types = _dataset_parts(dataset_name)
    dedup_rule, format_rule, cot_instruction = DEDUP_RULE, FORMAT_RULE, COT_INSTRUCTION

    parts = [intro]
    if with_markers:
        parts.append(markers)
    parts.append(types)
    if class_prior:
        prior_lines = ["Empirical class distribution in this dataset (use as a calibration prior):"]
        for t, p in class_prior.items():
            prior_lines.append(f"  {t}: {p:.0%}")
        parts.append("\n".join(prior_lines))
    parts.append(dedup_rule)
    parts.append(format_rule)
    if use_cot:
        parts.append(cot_instruction)
    if use_confidence:
        parts.append(CONFIDENCE_INSTRUCTION)

    if shots:
        parts.append("\nHere are some examples of the expected output format:")
        for i, shot in enumerate(shots, 1):
            text = shot.text_with_entity_marker if with_markers else shot.text
            rels = [{"entity_1": shot.relation.entity_1,
                     "entity_2": shot.relation.entity_2,
                     "relation_type": shot.relation.relation_type}]
            parts.append(f"Example {i}:\nText: {text}\nOutput: {json.dumps({'relations': rels})}")

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Alternative templates (same information, different wording and structure)
# ---------------------------------------------------------------------------

_TASK_V2 = {
    "chemprot_BLURB": ("Task: decide which relation, if any, the text asserts between the marked chemical "
                       "and the marked protein, and report it as one triple (entity_1 = the chemical, "
                       "entity_2 = the protein/gene)."),
    "DDI_BLURB": ("Task: decide which interaction, if any, the text asserts between the marked drugs, and "
                  "report one triple per drug pair (entity_1 and entity_2 = the two drugs)."),
    "GAD_BLURB": ("Task: decide whether the text asserts an association between the marked gene and the "
                  "marked disease, and report it as one triple (entity_1 = the gene, entity_2 = the disease)."),
    "EU-ADR_BioBERT": ("Task: decide whether the text asserts an association between the marked gene and the "
                       "marked disease, and report it as one triple (entity_1 = the gene, entity_2 = the disease)."),
    "SemEval2010_task8": ("Task: decide which semantic relation holds between the two marked nominals and report "
                          "it as one triple (entity_1 = the [E1] span, entity_2 = the [E2] span)."),
}

_CORPUS_V3 = {
    "chemprot_BLURB": "chemical-protein interactions in biomedical abstracts",
    "DDI_BLURB": "drug-drug interactions in pharmacological text",
    "GAD_BLURB": "gene-disease associations in biomedical abstracts",
    "EU-ADR_BioBERT": "gene-disease associations in biomedical abstracts",
    "SemEval2010_task8": "semantic relations between nominals in general English text",
}


def _condensed_types(types: str) -> str:
    """Each label line up to its first clause (keyword hints and usage notes dropped);
    the v1 header line is removed because v3 supplies its own."""
    out = []
    for line in types.split("\n")[1:]:
        if not line.strip() or line.strip().startswith("IMPORTANT"):   # emphatic lines belong to v1 only
            continue
        head = line
        for sep in (" (keywords:", ". Use ", " Use ", ". IMPORTANT", " IMPORTANT"):
            head = head.split(sep)[0]
        out.append(head.rstrip(". :") + ("." if line.startswith("  ") and " — " in line else ":"))
    return "\n".join(out)


def _prior_block(class_prior: dict[str, float] | None, header: str) -> str | None:
    if not class_prior:
        return None
    return "\n".join([header] + [f"  {t}: {p:.0%}" for t, p in class_prior.items()])


def template_v2(dataset_name: str, with_markers: bool,
                shots: List["RelationExample"] | None = None,
                use_cot: bool = False,
                use_confidence: bool = False,
                class_prior: dict[str, float] | None = None) -> str:
    """Template v2: output format first, plain task statement, v1 type definitions verbatim."""
    _, markers, types = _dataset_parts(dataset_name)
    parts = [FORMAT_RULE + " List each distinct triple once.", _TASK_V2[dataset_name]]
    if with_markers:
        parts.append(markers)
    parts.append(types)      # v1 definitions verbatim, including their own header line
    prior = _prior_block(class_prior, "Label frequencies in the training data (for reference):")
    if prior:
        parts.append(prior)
    if use_cot:
        parts.append("Write a brief justification in the 'reasoning' field before giving the relations: "
                     "which words signal a relation, whether the text asserts it or only mentions the "
                     "entities together, and why the chosen type fits.")
    if use_confidence:
        parts.append(CONFIDENCE_INSTRUCTION)
    if shots:
        parts.append("\nExamples:")
        for shot in shots:
            text = shot.text_with_entity_marker if with_markers else shot.text
            parts.append(f"Input: {text}\nOutput: {_demo_json(shot)}")
    return "\n".join(parts)


def template_v3(dataset_name: str, with_markers: bool,
                shots: List["RelationExample"] | None = None,
                use_cot: bool = False,
                use_confidence: bool = False,
                class_prior: dict[str, float] | None = None) -> str:
    """Template v3: annotation guidelines with a numbered procedure and condensed label definitions."""
    _, markers, types = _dataset_parts(dataset_name)
    null = DATASET_NULL_TYPE[dataset_name]
    steps = ["1. Read the sentence and locate the marked entities."
             + (f" {markers}" if with_markers else ""),
             f"2. Choose exactly one label from the definitions below. If the sentence does not state a "
             f"positive relation, use the label {null}.",
             f"3. Record the decision as a JSON object {{\"relations\": [{{\"entity_1\": ..., "
             f"\"entity_2\": ..., \"relation_type\": ...}}]}}, one triple per entity pair, without repeats."]
    parts = [f"You are annotating {_CORPUS_V3[dataset_name]} following these guidelines.",
             "Guidelines:\n" + "\n".join(steps),
             "Label definitions:\n" + _condensed_types(types)]
    prior = _prior_block(class_prior, "Expected label distribution (from the training data):")
    if prior:
        parts.append(prior)
    if use_cot:
        parts.append("Note the evidence for your decision in the 'reasoning' field before the relations.")
    if use_confidence:
        parts.append(CONFIDENCE_INSTRUCTION)
    if shots:
        parts.append("\nAnnotated examples:")
        for shot in shots:
            text = shot.text_with_entity_marker if with_markers else shot.text
            parts.append(f"Sentence: {text}\nAnnotation: {_demo_json(shot)}")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Template v4: multiple choice over verbalised relation statements (QA4RE-style)
# ---------------------------------------------------------------------------

# Forward statements with {e1}/{e2} placeholders. SemEval's (e2,e1) labels are the
# forward statement with the placeholders swapped; the null label comes last.
_FORWARD_STATEMENTS: Dict[str, Dict[str, str]] = {
    "chemprot_BLURB": {
        "CPR:3": "{e1} upregulates or activates {e2}",
        "CPR:4": "{e1} downregulates or inhibits {e2}",
        "CPR:5": "{e1} is an agonist of {e2}",
        "CPR:6": "{e1} is an antagonist of {e2}",
        "CPR:9": "{e1} is a substrate or product of {e2}",
        "CPR:false": "no interaction between {e1} and {e2} is stated",
    },
    "DDI_BLURB": {
        "DDI-mechanism": "one drug alters the absorption, distribution, metabolism or excretion of the other",
        "DDI-effect": "one drug changes the clinical effect or toxicity of the other",
        "DDI-advise": "the text advises caution, avoidance or a dose adjustment when the drugs are used together",
        "DDI-int": "the drugs interact, with no further detail given",
        "DDI-false": "no pharmacological interaction between the drugs is stated",
    },
    "GAD_BLURB": {
        "positive": "{e1} is associated with {e2}",
        "negative": "{e1} is not associated with {e2}, or the association is denied or protective",
    },
    "EU-ADR_BioBERT": {
        "positive": "{e1} is associated with {e2}",
        "negative": "{e1} is not associated with {e2}, or the association is denied or protective",
    },
    "SemEval2010_task8": {
        "Cause-Effect": "{e1} causes {e2}",
        "Component-Whole": "{e1} is a component of {e2}",
        "Content-Container": "{e1} is contained in {e2}",
        "Entity-Destination": "{e1} moves to or is put into {e2}",
        "Entity-Origin": "{e1} originates from {e2}",
        "Instrument-Agency": "{e1} is an instrument used by {e2}",
        "Member-Collection": "{e1} is a member of {e2}",
        "Message-Topic": "{e1} is a message about {e2}",
        "Product-Producer": "{e1} is a product made by {e2}",
        "Other": "none of the other options holds between {e1} and {e2}",
    },
}

# Generic names of the two entities, used for the masked biomedical datasets (where the
# text shows only @CHEMICAL$-style placeholders) and as the SemEval fallback.
_GENERIC_ENTITIES: Dict[str, tuple[str, str]] = {
    "chemprot_BLURB": ("the chemical", "the protein"),
    "DDI_BLURB": ("the first drug", "the second drug"),
    "GAD_BLURB": ("the gene", "the disease"),
    "EU-ADR_BioBERT": ("the gene", "the disease"),
    "SemEval2010_task8": ("the first entity", "the second entity"),
}

_ROLES_V4: Dict[str, str] = {
    "chemprot_BLURB": "entity_1 is the chemical (@CHEMICAL$) and entity_2 the protein (@GENE$)",
    "DDI_BLURB": "entity_1 and entity_2 are the two drugs (@DRUG$)",
    "GAD_BLURB": "entity_1 is the gene (@GENE$) and entity_2 the disease (@DISEASE$)",
    "EU-ADR_BioBERT": "entity_1 is the gene (@GENE$) and entity_2 the disease (@DISEASE$)",
    "SemEval2010_task8": "entity_1 is the text inside [E1]...[/E1] and entity_2 the text inside [E2]...[/E2]",
}

FORMAT_RULE_V4 = ('Return a JSON object of the form {"relations": [{"entity_1": ..., "entity_2": ..., '
                  '"relation_type": <the chosen option, copied exactly>}]}.')


def _statement_templates(dataset_name: str) -> Dict[str, str]:
    """code -> statement template with {e1}/{e2}, in the dataset's label order."""
    fwd = _FORWARD_STATEMENTS[dataset_name]
    out: Dict[str, str] = {}
    for code in get_relation_types(dataset_name):
        if code in fwd:
            out[code] = fwd[code]
        elif code.endswith("(e1,e2)"):
            out[code] = fwd[code[:-7]]
        elif code.endswith("(e2,e1)"):
            out[code] = fwd[code[:-7]].replace("{e1}", "{tmp}").replace("{e2}", "{e1}").replace("{tmp}", "{e2}")
        else:
            raise KeyError(code)
    return out


def _entity_names(dataset_name: str, entities: tuple[str, str] | None) -> tuple[str, str]:
    if dataset_name == "SemEval2010_task8" and entities and entities[0] != entities[1]:
        return f"'{entities[0]}'", f"'{entities[1]}'"
    return _GENERIC_ENTITIES[dataset_name]


def type_options(dataset_name: str, entities: tuple[str, str] | None = None) -> Dict[str, str]:
    """statement -> code for one instance, in label order; the statements are distinct."""
    e1, e2 = _entity_names(dataset_name, entities)
    out = {tpl.format(e1=e1, e2=e2): code for code, tpl in _statement_templates(dataset_name).items()}
    if len(out) != len(_statement_templates(dataset_name)):     # collision: fall back to generic names
        e1, e2 = _GENERIC_ENTITIES[dataset_name]
        out = {tpl.format(e1=e1, e2=e2): code for code, tpl in _statement_templates(dataset_name).items()}
    return out


def verbalise(dataset_name: str, code: str, entities: tuple[str, str] | None = None) -> str:
    """The statement for one label, rendered for the given instance."""
    for statement, c in type_options(dataset_name, entities).items():
        if c == code:
            return statement
    raise KeyError(code)


def template_v4(dataset_name: str, with_markers: bool,
                shots: List["RelationExample"] | None = None,
                use_cot: bool = False,
                use_confidence: bool = False,
                class_prior: dict[str, float] | None = None,
                entities: tuple[str, str] | None = None) -> str:
    """Template v4: multiple choice over natural-language statements of each relation.

    ``entities`` are the two marked spans of the instance (used by SemEval to name the
    spans in the options); the runner builds the output schema from the same
    ``type_options`` so that the model can only answer with one of the listed statements.
    """
    _, markers, _ = _dataset_parts(dataset_name)
    options = list(type_options(dataset_name, entities))
    parts = ["Read the text and decide which one of the following statements about the marked "
             "entities it supports."]
    if with_markers:
        parts.append(markers)
    parts.append("Options:\n" + "\n".join(f"  - {s}" for s in options))
    parts.append(f"Choose exactly one option; if none of the others is supported, choose the last one. "
                 f"{_ROLES_V4[dataset_name]}. {FORMAT_RULE_V4}")
    if class_prior:
        parts.append("\n".join(["Frequency of each option in the training data (for reference):"]
                               + [f"  {verbalise(dataset_name, t, entities)}: {p:.0%}"
                                  for t, p in class_prior.items()]))
    if use_cot:
        parts.append("Give a brief justification in the 'reasoning' field before choosing: which words "
                     "support the chosen statement over the others.")
    if use_confidence:
        parts.append(CONFIDENCE_INSTRUCTION)
    if shots:
        parts.append("\nExamples (each answered with the option for its own entities):")
        for shot in shots:
            text = shot.text_with_entity_marker if with_markers else shot.text
            rel = shot.relation
            statement = verbalise(dataset_name, rel.relation_type, (rel.entity_1, rel.entity_2))
            out = {"relations": [{"entity_1": rel.entity_1, "entity_2": rel.entity_2,
                                  "relation_type": statement}]}
            parts.append(f"Text: {text}\nOutput: {json.dumps(out)}")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Null-first variant of v1 (mitigation of over-prediction)
# ---------------------------------------------------------------------------

def _null_first_types(types: str, null: str) -> str:
    """The v1 type block with the null label's line moved to the top, text unchanged."""
    lines = types.split("\n")
    head, body = lines[0], lines[1:]
    null_lines = [l for l in body if l.startswith(f"  {null} ")]
    rest = [l for l in body if l not in null_lines]
    return "\n".join([head] + null_lines + rest)


def template_nullfirst(dataset_name: str, with_markers: bool,
                       shots: List["RelationExample"] | None = None,
                       use_cot: bool = False,
                       use_confidence: bool = False,
                       class_prior: dict[str, float] | None = None) -> str:
    """Null-first instruction: the v1 prompt, verbatim, preceded by an explicit default-to-null
    decision rule and with the null label defined first. Demonstrations list null examples first."""
    null = DATASET_NULL_TYPE[dataset_name]
    intro, markers, types = _dataset_parts(dataset_name)
    rule = (f"Decision rule: the answer is {null} unless the text explicitly asserts one of the positive "
            f"relations between the marked entities. First decide whether such an assertion is present; "
            f"only if it is, choose which positive type it is. Co-mention, background, study design and "
            f"denied or uncertain relations are {null}.")
    parts = [rule, intro]
    if with_markers:
        parts.append(markers)
    parts.append(_null_first_types(types, null))
    if class_prior:
        parts.append("\n".join(["Empirical class distribution in this dataset (use as a calibration prior):"]
                               + [f"  {t}: {p:.0%}" for t, p in class_prior.items()]))
    parts.append(DEDUP_RULE)
    parts.append(FORMAT_RULE)
    if use_cot:
        parts.append(COT_INSTRUCTION)
    if use_confidence:
        parts.append(CONFIDENCE_INSTRUCTION)
    if shots:
        ordered = sorted(shots, key=lambda s: s.relation.relation_type != null)   # null examples first
        parts.append("\nHere are some examples of the expected output format:")
        for i, shot in enumerate(ordered, 1):
            text = shot.text_with_entity_marker if with_markers else shot.text
            parts.append(f"Example {i}:\nText: {text}\nOutput: {_demo_json(shot)}")
    return "\n".join(parts)


TEMPLATES: Dict[str, Callable[..., str]] = {
    "v1": get_prompt_instructions,
    "v2": template_v2,
    "v3": template_v3,
    "v4": template_v4,
    "nullfirst": template_nullfirst,
}


def get_binary_prompt(dataset_name: str, with_markers: bool) -> str:
    """Binary yes/no prompt for stage-1 of two-stage inference.

    Asks whether the entity pair has any specific (non-null) relation.
    The caller pairs this with a HasRelation response model.
    """
    if dataset_name == "chemprot_BLURB":
        question = (
            "Read the text below and decide: does it assert a direct chemical-protein "
            "interaction (activation, inhibition, agonism, antagonism, or a substrate/enzyme "
            "relationship) between @CHEMICAL$ and @GENE$?\n"
            "has_relation=true  → an interaction is explicitly stated.\n"
            "has_relation=false → they are merely co-mentioned with no interaction stated."
        )
        marker_note = "Chemicals are marked with @CHEMICAL$ and proteins with @GENE$."
    elif dataset_name == "DDI_BLURB":
        question = (
            "Read the text below and decide: does it assert a pharmacological interaction "
            "between the @DRUG$ entities (a mechanism, a clinical effect, a recommendation, "
            "or an explicit statement that they interact)?\n"
            "has_relation=true  → a pharmacological interaction is explicitly stated.\n"
            "has_relation=false → the drugs are merely co-mentioned, listed, or co-administered "
            "without claiming an effect."
        )
        marker_note = "Drug entities are marked with @DRUG$."
    elif dataset_name == "SemEval2010_task8":
        question = (
            "Read the text below and decide: does it express one of the 9 named semantic "
            "relations (Cause-Effect, Component-Whole, Content-Container, Entity-Destination, "
            "Entity-Origin, Instrument-Agency, Member-Collection, Message-Topic, Product-Producer) "
            "between [E1] and [E2]?\n"
            "has_relation=true  → one of the 9 named types clearly applies.\n"
            "has_relation=false → the relation is 'Other' (none of the 9 types fit)."
        )
        marker_note = "The first entity is marked with [E1]...[/E1] and the second with [E2]...[/E2]."
    elif dataset_name in ("GAD_BLURB", "EU-ADR_BioBERT"):
        question = (
            "Read the text below and decide: does the gene have a POSITIVE association "
            "with the disease (the gene contributes to, causes, or increases risk of it)?\n"
            "has_relation=true  → positive association.\n"
            "has_relation=false → negative association, null result, or protective effect."
        )
        marker_note = "Genes are marked with @GENE$ and diseases with @DISEASE$."
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    parts = [question]
    if with_markers:
        parts.append(marker_note)
    return "\n".join(parts)

