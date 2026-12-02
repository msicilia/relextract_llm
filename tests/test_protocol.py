"""Protocol invariants that must hold before any result is reported.

Run: uv run pytest -q
No model server is needed; backend calls are monkeypatched where inference is exercised.
"""

from __future__ import annotations

import json
import random
import re
import subprocess
import sys
import types
from dataclasses import replace
from pathlib import Path

import pytest

from relextract_llm import config as C
from relextract_llm.analysis import baselines, bootstrap_f1, per_example_counts, prf_from
from relextract_llm.backends import CallResult
from relextract_llm.data import (
    CV_FOLDS, DATASET_NULL_TYPE, DATASETS, ROOT, RelationSpec, available_splits, compute_prior,
    get_relation_types, load_split, load_test, load_train, split_file,
)
from relextract_llm.demos import DemoSelector
from relextract_llm.inference import _normalize, infer
from relextract_llm.prompts import get_prompt_instructions
from relextract_llm.samples import build_permutation, get_eval_examples, get_eval_ids, permutation_path
from relextract_llm.schemas import HasRelation, RelationList, restricted_schema
from relextract_llm.scoring import Counts, canonical


# ---------------------------------------------------------------------------
# data and splits
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dataset", DATASETS)
def test_loader_keeps_every_instance(dataset):
    folds = range(CV_FOLDS.get(dataset, 1))
    for split in available_splits(dataset):
        for k in folds:
            path = split_file(dataset, split, k)
            n_lines = sum(1 for l in path.read_text(encoding="utf-8").splitlines() if l.strip())
            ex = load_split(dataset, split, k)
            assert len(ex) == n_lines, f"{path.name}: {len(ex)} examples vs {n_lines} lines"
            assert len({e.id for e in ex}) == len(ex)
            assert all(e.id.startswith(f"{split}/") for e in ex)
            assert all(e.relation.relation_type in get_relation_types(dataset) for e in ex)


def test_official_test_sizes():
    sizes = {d: len(load_test(d)) for d in DATASETS}
    assert sizes == {"chemprot_BLURB": 15745, "DDI_BLURB": 5716, "GAD_BLURB": 534,
                     "EU-ADR_BioBERT": 355, "SemEval2010_task8": 2717}


def test_eu_adr_folds_partition_and_do_not_leak():
    test = load_test("EU-ADR_BioBERT")
    assert len({e.text for e in test}) == 355
    for k in range(10):
        tr = {e.text for e in load_train("EU-ADR_BioBERT", k)}
        te = {e.text for e in test if e.fold == k}
        assert te and not (tr & te)
    with pytest.raises(ValueError):
        load_train("EU-ADR_BioBERT")          # fold is mandatory


# ---------------------------------------------------------------------------
# fixed evaluation samples
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dataset", DATASETS)
def test_samples_are_stored_deterministic_and_nested(dataset):
    stored = json.loads(permutation_path(dataset, 0).read_text())["ids"]
    assert stored == build_permutation(dataset, 0)
    assert len(stored) == len(load_test(dataset))
    assert set(stored) == {e.id for e in load_test(dataset)}
    assert get_eval_ids(dataset, 300, 0) == get_eval_ids(dataset, 500, 0)[:300]
    assert get_eval_ids(dataset, 10 ** 6, 0) == stored
    assert build_permutation(dataset, 1) != stored


def test_eval_examples_are_test_split_only():
    for d in DATASETS:
        assert all(e.split == "test" for e in get_eval_examples(d, 50, 0))


# ---------------------------------------------------------------------------
# demonstrations and priors never touch the evaluation sample
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dataset", DATASETS)
@pytest.mark.parametrize("mode,k", [("few_shot_partial", 1), ("few_shot_exhaustive", 1), ("balanced", 2)])
def test_demos_come_from_train_and_never_from_eval(dataset, mode, k):
    evals = get_eval_examples(dataset, 500, 0)
    eval_ids = {e.id for e in evals}
    # in cross-validation the evaluation sample spans all folds; a demonstration for an
    # example of fold k must not duplicate any evaluated text of fold k
    eval_texts_by_fold = {}
    for e in evals:
        eval_texts_by_fold.setdefault(e.fold, set()).add(e.text)
    # same pool construction as run.ConfigRunner._prepare (per-fold exclusion)
    pool = lambda f: [e for e in load_train(dataset, f) if e.text not in eval_texts_by_fold.get(f, set())]  # noqa: E731
    sel = DemoSelector(dataset, mode, k, demo_seed=0, train_for_fold=pool)
    seen = set()
    for ex in evals:
        shots = sel.for_example(ex)
        assert shots, "few-shot modes must return demonstrations"
        for s in shots:
            assert s.split == "train" and s.id not in eval_ids
            assert s.text not in eval_texts_by_fold[ex.fold], "duplicate text between a demonstration and the sample"
            if ex.fold is not None:
                assert s.fold == ex.fold
        if mode == "few_shot_exhaustive":
            assert {s.relation.relation_type for s in shots} == set(get_relation_types(dataset))
        if mode == "balanced":
            types = [s.relation.relation_type for s in shots]
            avail = {t: sum(1 for e in pool(ex.fold) if e.relation.relation_type == t)
                     for t in get_relation_types(dataset)}
            assert all(types.count(t) == min(k, avail[t]) for t in get_relation_types(dataset))
        seen.update(s.id for s in shots)
    # random strategies choose once per fold, not per example
    expected_sets = CV_FOLDS.get(dataset, 1)
    assert len(seen) <= k * len(get_relation_types(dataset)) * expected_sets


def test_demo_selection_is_seeded():
    a = DemoSelector("GAD_BLURB", "balanced", 2, 0, lambda f: load_train("GAD_BLURB", f))
    b = DemoSelector("GAD_BLURB", "balanced", 2, 0, lambda f: load_train("GAD_BLURB", f))
    c = DemoSelector("GAD_BLURB", "balanced", 2, 1, lambda f: load_train("GAD_BLURB", f))
    ex = get_eval_examples("GAD_BLURB", 1, 0)[0]
    assert [s.id for s in a.for_example(ex)] == [s.id for s in b.for_example(ex)]
    assert [s.id for s in a.for_example(ex)] != [s.id for s in c.for_example(ex)]


def test_prior_is_from_train_only():
    for d in DATASETS:
        prior = compute_prior(load_train(d, 0 if d in CV_FOLDS else None))
        assert abs(sum(prior.values()) - 1) < 1e-9
        assert set(prior) <= set(get_relation_types(d))


# ---------------------------------------------------------------------------
# prompts: verbatim except the documented change
# ---------------------------------------------------------------------------

def _legacy_prompts():
    """The prompt module of the submitted version, read from the git tag ``v1-submitted``."""
    try:
        src = subprocess.run(["git", "-C", str(ROOT), "show", "v1-submitted:src/relextract_llm/util.py"],
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git tag v1-submitted not available")
    mod = types.ModuleType("legacy_util")
    sys.modules["legacy_util"] = mod
    exec(compile(src, "v1-submitted:util.py", "exec"), mod.__dict__)
    return mod


FORMAT_RULE = 'Return a JSON object of the form {"relations": [{"entity_1": ..., "entity_2": ..., "relation_type": ...}]}.'


@pytest.mark.parametrize("dataset", DATASETS)
@pytest.mark.parametrize("markers,cot,prior", [(True, False, False), (True, True, True), (False, False, True)])
def test_prompt_identical_to_submitted_except_format(dataset, markers, cot, prior):
    legacy = _legacy_prompts()
    train = load_train(dataset, 0 if dataset in CV_FOLDS else None)
    shots = train[:2]
    class_prior = compute_prior(train) if prior else None
    legacy_shots = [legacy.RelationExample(
        id=s.id, text=s.text, text_with_entity_marker=s.text_with_entity_marker,
        text_with_typed_entity_marker=s.text_with_typed_entity_marker,
        relation=legacy.RelationSpec(**s.relation.model_dump())) for s in shots]
    old = legacy.get_prompt_instructions(dataset, markers, shots=legacy_shots, use_cot=cot, class_prior=class_prior)
    new = get_prompt_instructions(dataset, markers, shots=shots, use_cot=cot, class_prior=class_prior)
    assert FORMAT_RULE in new and FORMAT_RULE not in old
    new_wo = new.replace(FORMAT_RULE + "\n", "")
    old_wrapped = re.sub(r"^Output: (\[.*\])$", r'Output: {"relations": \1}', old, flags=re.M)
    assert new_wo == old_wrapped


@pytest.mark.parametrize("dataset", DATASETS)
def test_alternative_templates_carry_the_same_information(dataset):
    from relextract_llm.prompts import TEMPLATES, FORMAT_RULE
    from relextract_llm.data import DATASET_NULL_TYPE
    train = load_train(dataset, 0 if dataset in CV_FOLDS else None)
    prior = compute_prior(train)
    from relextract_llm.prompts import type_options, verbalise
    texts = {}
    for name, fn in TEMPLATES.items():
        p = fn(dataset, True, shots=train[:2], use_cot=True, class_prior=prior)
        texts[name] = p
        if name == "v4":   # labels appear as statements, every one of them, the null one last
            opts = type_options(dataset)
            assert list(opts.values()) == get_relation_types(dataset)
            for s in opts:
                assert s in p, (name, s)
            assert list(opts)[-1] == verbalise(dataset, DATASET_NULL_TYPE[dataset])
        else:
            for t in get_relation_types(dataset):
                assert t in p, (name, t)
            assert DATASET_NULL_TYPE[dataset] in p
        assert '"relations"' in p and "reasoning" in p
        outs = re.findall(r"^(?:Output|Annotation): (.*)$", p, flags=re.M)
        assert len(outs) == 2
        for o in outs:
            RelationList.model_validate_json(o)
    assert len(set(texts.values())) == len(TEMPLATES)   # genuinely different wordings
    assert FORMAT_RULE in texts["v1"] and FORMAT_RULE in texts["v2"]
    assert "(keywords:" not in texts["v3"] and "Guidelines:" in texts["v3"]
    assert "IMPORTANT" not in texts["v3"] and "IMPORTANT" not in texts["v4"]
    # nullfirst = v1 wording with a leading rule and the null definition first
    v1_lines = set(texts["v1"].split("\n"))
    nf_lines = texts["nullfirst"].split("\n")
    extra = [l for l in nf_lines if l not in v1_lines and not l.startswith("Example ")]
    assert len(extra) == 1 and extra[0].startswith("Decision rule:")
    null = DATASET_NULL_TYPE[dataset]
    types_block = [l for l in nf_lines if l.startswith("  ")]
    assert types_block[0].startswith(f"  {null} ")


@pytest.mark.parametrize("dataset", C.DATASETS)
def test_v4_statements_are_a_bijection_and_round_trip(dataset):
    from relextract_llm.prompts import type_options, verbalise
    opts = type_options(dataset, ("alpha", "beta"))
    assert len(opts) == len(get_relation_types(dataset)) == len(set(opts.values()))
    for code in get_relation_types(dataset):
        assert opts[verbalise(dataset, code, ("alpha", "beta"))] == code
    if dataset == "SemEval2010_task8":
        assert opts["'alpha' causes 'beta'"] == "Cause-Effect(e1,e2)"
        assert opts["'beta' causes 'alpha'"] == "Cause-Effect(e2,e1)"
        same = type_options(dataset, ("x", "x"))          # overlapping spans: generic names, still distinct
        assert len(same) == len(opts) and "the first entity causes the second entity" in same


def test_v4_choice_schema_enforces_options_and_maps_back(monkeypatch):
    from relextract_llm.prompts import type_options
    from relextract_llm.schemas import choice_schema
    import pydantic
    opts = type_options("chemprot_BLURB")
    Schema = choice_schema(list(opts))
    stmt = [s for s, c in opts.items() if c == "CPR:4"][0]
    ok = Schema.model_validate_json(json.dumps({"relations": [{"entity_1": "@CHEMICAL$", "entity_2": "@GENE$",
                                                               "relation_type": stmt}]}))
    with pytest.raises(pydantic.ValidationError):
        Schema.model_validate_json(json.dumps({"relations": [{"entity_1": "a", "entity_2": "b",
                                                              "relation_type": "CPR:4"}]}))
    cot = choice_schema(list(opts), use_cot=True, use_confidence=True)
    assert list(cot.model_fields) == ["reasoning", "relations"]
    assert "confidence" in cot.model_fields["relations"].annotation.__args__[0].model_fields

    seen = {}

    def fake_call(backend, model_tag, prompt, schema, temperature, max_retries=3, **kw):
        seen["schema"] = schema
        return _fake(ok.__class__.model_validate(ok.model_dump()), ok=True)

    monkeypatch.setattr("relextract_llm.inference.call", fake_call)
    p = infer(inference_mode="standard", backend="constrained", model_tag="m", temperature=0,
              prompt="P", binary_prompt=None, text="T", dataset="chemprot_BLURB", null_type="CPR:false",
              entity_1="@CHEMICAL$", entity_2="@GENE$", use_cot=False, use_confidence=False,
              max_retries=3, sc_samples=5, type_options=opts)
    assert p.relations[0].relation_type == "CPR:4"                 # statement mapped back to the code
    assert "relation_type" in seen["schema"].model_json_schema()["$defs"]["ChoiceRelationSpec"]["properties"]
    with pytest.raises(ValueError):
        infer(inference_mode="restricted", backend="constrained", model_tag="m", temperature=0,
              prompt="P", binary_prompt=None, text="T", dataset="chemprot_BLURB", null_type="CPR:false",
              entity_1="a", entity_2="b", use_cot=False, use_confidence=False, max_retries=3, sc_samples=5,
              type_options=opts)


def test_random_negative_matches_hard_negative_null_count():
    from relextract_llm.demos import DemoSelector
    train = load_train("chemprot_BLURB", None)
    sel = DemoSelector("chemprot_BLURB", "random_negative", 1, 0, lambda f: train, None)
    ex = train[0]
    shots = sel.for_example(ex)
    null = DATASET_NULL_TYPE["chemprot_BLURB"]
    n_pos = sum(s.relation.relation_type != null for s in shots)
    n_null = sum(s.relation.relation_type == null for s in shots)
    assert n_pos == 5 and n_null == 5 and len({s.id for s in shots}) == 10


def test_new_sets_have_the_expected_shape():
    tpl = C.set_templates()
    assert sorted({c.prompt_template for c in tpl}) == ["v2", "v3", "v4"] and len(tpl) == 30
    assert all(c.valid() for c in tpl)
    assert not replace(tpl[0], prompt_template="v4", inference_mode="restricted").valid()
    mit = C.set_mitigation()
    assert sum(c.prompt_template == "nullfirst" for c in mit) == 15 and len(mit) == 21
    demos = C.set_demos()
    assert {c.dataset for c in demos} == {"chemprot_BLURB", "DDI_BLURB", "GAD_BLURB", "SemEval2010_task8"}
    assert len(demos) == 104 and sum(c.prompt_mode == "random_negative" for c in demos) == 8
    assert sorted({c.shots_per_type for c in demos if c.prompt_mode == "retrieval"}) == [1, 2, 4]


def test_experiment_sets_match_the_design():
    """Each set has the size and the models of the design, and every evaluation sample it needs is tracked."""
    sizes = {"smoke": 2, "backend": 70, "backend_cot": 24, "backend_cot_nocap": 24, "ablation": 205, "demos": 104,
             "templates": 30, "mitigation": 21, "confidence": 30, "seeds": 33, "fulltest": 41, "mixtral": 4}
    assert {n: len(C.get_set(n)) for n in C.SETS} == sizes
    assert {c.model for c in C.set_backend()} == set(C.ALL_MODELS)
    assert {c.model for c in C.set_backend_cot()} == set(C.DENSE_MODELS)
    assert {c.model for c in C.set_mitigation()} == {"gemma4", "qwen2.5", "phi4"}
    assert {c.model for c in C.set_fulltest() if c.inference_mode == "standard" and c.prompt_mode ==
            "few_shot_exhaustive" and c.prompt_template == "v1"} == set(C.ALL_MODELS)
    abl = C.set_ablation()
    assert sorted({c.demo_seed for c in abl if c.model == "gemma4"}) == [0, 1, 2]
    assert {c.demo_seed for c in abl if c.model == "qwen2.5"} == {0} and sum(c.think for c in abl) == 5
    for name in C.SETS:
        for c in C.get_set(name):
            assert permutation_path(c.dataset, c.seed).exists(), (c.dataset, c.seed)
    for c in C.set_seeds():
        assert get_eval_ids(c.dataset, c.n_eval, c.seed) == build_permutation(c.dataset, c.seed)[:c.n_eval]


def test_v1_slug_unchanged_by_template_field():
    c = C.set_ablation()[0]
    assert "tpl" not in c.slug()
    assert replace(c, prompt_template="v2").slug().endswith("__tplv2")


def test_prompt_demonstrations_match_schema():
    train = load_train("chemprot_BLURB")
    p = get_prompt_instructions("chemprot_BLURB", True, shots=train[:1])
    out = re.search(r"^Output: (.*)$", p, flags=re.M).group(1)
    RelationList.model_validate_json(out)   # the demonstration parses under the real schema


# ---------------------------------------------------------------------------
# schemas
# ---------------------------------------------------------------------------

def test_restricted_schema_only_accepts_candidates():
    S = restricted_schema("@DRUG$", "@DRUG$", get_relation_types("DDI_BLURB"))
    ok = S.model_validate({"relations": [{"entity_1": "@DRUG$", "entity_2": "@DRUG$", "relation_type": "DDI-effect"}]})
    assert ok.relations[0].relation_type == "DDI-effect"
    with pytest.raises(Exception):
        S.model_validate({"relations": [{"entity_1": "aspirin", "entity_2": "@DRUG$", "relation_type": "DDI-effect"}]})
    with pytest.raises(Exception):
        S.model_validate({"relations": [{"entity_1": "@DRUG$", "entity_2": "@DRUG$", "relation_type": "CPR:4"}]})
    with pytest.raises(Exception):
        S.model_validate({"relations": []})
    js = json.dumps(S.model_json_schema())
    assert '"enum"' in js and "DDI-mechanism" in js


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------

R = lambda a, b, t: RelationSpec(entity_1=a, entity_2=b, relation_type=t)  # noqa: E731


def test_scoring_rules():
    c = Counts()
    c.update([R("@GENE$", "@DISEASE$", "positive")], [R("@DISEASE$", "@GENE$", "positive")], "negative")  # swap ok
    c.update([R("a", "b", "CPR:false")], [R("a", "b", "CPR:4")], "CPR:false")   # null gold, positive pred
    c.update([R("a", "b", "CPR:3")], None, "CPR:false")                          # failure on a positive
    c.update([R("a", "b", "CPR:false")], None, "CPR:false")                      # failure on a null
    c.update([R("x", "y", "Cause-Effect(e1,e2)")], [R("y", "x", "Cause-Effect(e1,e2)")], "Other")  # directional swap
    c.update([R("a", "b", "CPR:4")], [R("a", "b", "CPR:4"), R("a", "c", "CPR:4")], "CPR:false")  # one extra pair
    s = c.summary()
    # entity order never counts: the "directional swap" is a correct prediction
    # tp_pos: swap, SemEval swap, extra-pair case; fp_pos: null/positive, extra pair;
    # fn_pos: failed positive
    assert (s["tp_pos"], s["fp_pos"], s["fn_pos"]) == (3, 2, 1)
    assert s["failures"] == 2 and s["n"] == 6
    assert s["exact"] == 2
    assert s["tp_ent"] == 4  # swap, null/positive pair, SemEval swap, extra-pair case


def test_entity_order_is_ignored_but_label_direction_is_not():
    a = canonical(R("@GENE$", "@CHEMICAL$", "CPR:4"))
    b = canonical(R("@CHEMICAL$", "@GENE$", "CPR:4"))
    assert a == b
    assert canonical(R("x", "y", "Cause-Effect(e1,e2)")) != canonical(R("x", "y", "Cause-Effect(e2,e1)"))


@pytest.mark.parametrize("dataset", DATASETS)
def test_marked_entities_match_the_gold_pair(dataset):
    from relextract_llm.data import marked_entities
    test = load_test(dataset)
    ok = sum(1 for e in test
             if (m := marked_entities(e.text_with_entity_marker)) is not None
             and sorted(m) == sorted((e.relation.entity_1, e.relation.entity_2)))
    assert ok / len(test) > 0.99, f"{dataset}: {ok}/{len(test)} marked pairs equal the gold pair"


def test_analysis_counts_agree_with_runner_scoring():
    recs = [
        {"gold": [R("a", "b", "CPR:4").model_dump()], "pred": [R("a", "b", "CPR:4").model_dump()]},
        {"gold": [R("a", "b", "CPR:false").model_dump()], "pred": [R("a", "b", "CPR:3").model_dump()]},
        {"gold": [R("a", "b", "CPR:9").model_dump()], "pred": None},
    ]
    c = Counts()
    for r in recs:
        c.update([RelationSpec(**g) for g in r["gold"]],
                 None if r["pred"] is None else [RelationSpec(**p) for p in r["pred"]], "CPR:false")
    arr = per_example_counts(recs, "CPR:false")
    assert (arr[:, 0].sum(), arr[:, 1].sum(), arr[:, 2].sum()) == (c.tp_pos, c.fp_pos, c.fn_pos)
    assert prf_from(arr)[2] == pytest.approx(c.summary()["f1_pos"], abs=1e-4)
    lo, hi = bootstrap_f1(arr, n_boot=200)
    assert lo <= prf_from(arr)[2] <= hi


def test_baselines_on_full_test_sets():
    b = baselines("chemprot_BLURB", None, 0)
    assert b["top_positive"] == "CPR:4" and b["f1_majority"] == 0.0 and 0.15 < b["f1_top_positive"] < 0.20
    g = baselines("GAD_BLURB", None, 0)
    assert g["majority"] == "positive" and g["f1_majority"] == g["f1_top_positive"] > 0.6


def test_normalize_strips_markers_and_dedups():
    rels, confs = _normalize([R("[E1]@GENE$[/E1]", "[E2]@DISEASE$[/E2]", "positive"),
                              R("@GENE$", "@DISEASE$", "positive")])
    assert rels == [R("@GENE$", "@DISEASE$", "positive")] and confs == []


# ---------------------------------------------------------------------------
# inference strategies with a fake backend
# ---------------------------------------------------------------------------

def _fake(parsed, ok=True):
    return CallResult("constrained", type(parsed).__name__ if parsed else "x", parsed if ok else None,
                      None if ok else "boom", 1, 10, 5, 0.1, 0.1)


def test_two_stage_returns_null_type_when_gate_says_no(monkeypatch):
    calls = []

    def fake_call(backend, model_tag, prompt, schema, temperature, max_retries=3, **kw):
        calls.append(schema.__name__)
        if schema is HasRelation:
            return _fake(HasRelation(has_relation=False))
        raise AssertionError("second stage must not run")

    monkeypatch.setattr("relextract_llm.inference.call", fake_call)
    p = infer(inference_mode="two_stage", backend="constrained", model_tag="m", temperature=0,
              prompt="P", binary_prompt="B", text="T", dataset="GAD_BLURB", null_type="negative",
              entity_1="@GENE$", entity_2="@DISEASE$", use_cot=False, use_confidence=False,
              max_retries=3, sc_samples=5)
    assert p.relations == [R("@GENE$", "@DISEASE$", "negative")] and calls == ["HasRelation"]


def test_self_consistency_majority_and_agreement(monkeypatch):
    answers = iter(["CPR:4", "CPR:4", "CPR:3", "CPR:4", None])

    def fake_call(backend, model_tag, prompt, schema, temperature, max_retries=3, **kw):
        t = next(answers)
        if t is None:
            return _fake(None, ok=False)
        return _fake(RelationList(relations=[R("@CHEMICAL$", "@GENE$", t)]))

    monkeypatch.setattr("relextract_llm.inference.call", fake_call)
    p = infer(inference_mode="self_consistency", backend="constrained", model_tag="m", temperature=0.5,
              prompt="P", binary_prompt=None, text="T", dataset="chemprot_BLURB", null_type="CPR:false",
              entity_1="@CHEMICAL$", entity_2="@GENE$", use_cot=False, use_confidence=False,
              max_retries=3, sc_samples=5)
    assert p.relations[0].relation_type == "CPR:4" and p.confidences == [0.6] and len(p.calls) == 5


def _transport_sequence(monkeypatch, outcomes):
    """Patch the backend dispatch to raise/return the given outcomes in order (no pause)."""
    import httpx
    import ollama
    from relextract_llm import backends as B
    seq = iter(outcomes)

    def fake_dispatch(backend, model_tag, prompt, schema, temperature, max_retries, think=False):
        o = next(seq)
        if o == "timeout":
            raise B.TransportError("timeout", httpx.ReadTimeout("slow"))
        if o == "connection":
            raise B.TransportError("connection", httpx.ConnectError("refused"))
        if o == "server_error":
            raise B.TransportError("server_error", ollama.ResponseError("prediction aborted, token repeat limit reached", 500))
        return B.CallResult("constrained", "RelationList", RelationList(relations=[]), None, 1, 10, 2, 0.1, 0.1)

    monkeypatch.setattr(B, "_dispatch", fake_dispatch)
    monkeypatch.setattr(B, "TRANSPORT_PAUSE", 0.0)
    monkeypatch.setattr(B, "server_alive", lambda timeout=5.0: False)   # outage, unless a test says otherwise
    return B


def test_transport_error_is_resent_once_and_counted(monkeypatch):
    B = _transport_sequence(monkeypatch, ["connection", "ok"])
    r = B.call("constrained", "m", "P", RelationList, 0.0)
    assert r.ok and r.transport_retries == 1 and r.as_dict()["transport_retries"] == 1


@pytest.mark.parametrize("outcomes", [["timeout", "timeout"], ["connection", "connection"], ["timeout", "connection"]])
def test_two_transport_errors_abort_instead_of_recording(monkeypatch, outcomes):
    B = _transport_sequence(monkeypatch, outcomes)
    with pytest.raises(B.ServerUnreachable):
        B.call("constrained", "m", "P", RelationList, 0.0)


def test_transport_kinds():
    import httpx, openai, ollama
    from relextract_llm.backends import _transport_kind
    assert _transport_kind(httpx.ReadTimeout("x")) == "timeout"
    assert _transport_kind(httpx.ConnectError("x")) == "connection"
    assert _transport_kind(openai.APITimeoutError(httpx.Request("POST", "http://x"))) == "timeout"
    assert _transport_kind(ollama.ResponseError("llama runner process has terminated", 500)) == "server_error"
    assert _transport_kind(ollama.ResponseError("bad request", 400)) is None       # a model/request error
    assert _transport_kind(ValueError("validation")) is None


def test_model_check_distinguishes_server_down_from_model_missing(monkeypatch):
    import httpx
    from relextract_llm import backends as B

    class Down:
        def generate(self, **k): raise httpx.ConnectError("refused")
        def list(self): raise httpx.ConnectError("refused")

    class Missing:
        def generate(self, **k): raise RuntimeError("model 'x' not found")

    monkeypatch.setattr(B, "_ollama", Down())
    with pytest.raises(B.ServerUnreachable):
        B.model_available("x")
    with pytest.raises(B.ServerUnreachable):
        B.wait_for_server(max_wait=0.0, poll=0.0)
    monkeypatch.setattr(B, "_ollama", Missing())
    assert B.model_available("x") is False


def test_instructor_client_has_no_client_side_retries():
    from relextract_llm.backends import _openai, DEFAULT_TIMEOUT
    assert _openai.max_retries == 0 and float(_openai.timeout) == DEFAULT_TIMEOUT


def test_confidence_is_mapped_to_unit_interval():
    from relextract_llm.inference import _unit_confidence
    assert _unit_confidence(0.7) == 0.7 and _unit_confidence(85) == 0.85
    assert _unit_confidence(1.0) == 1.0 and _unit_confidence(-0.2) == 0.0 and _unit_confidence(250) == 1.0


def test_self_consistency_all_empty_is_a_prediction_not_a_failure(monkeypatch):
    monkeypatch.setattr("relextract_llm.inference.call",
                        lambda *a, **k: _fake(RelationList(relations=[]), ok=True))
    p = infer(inference_mode="self_consistency", backend="constrained", model_tag="m", temperature=0.5,
              prompt="P", binary_prompt=None, text="T", dataset="GAD_BLURB", null_type="negative",
              entity_1="a", entity_2="b", use_cot=False, use_confidence=False, max_retries=3, sc_samples=3)
    assert not p.failed and p.relations == [] and len(p.calls) == 3


def test_standard_failure_is_none(monkeypatch):
    monkeypatch.setattr("relextract_llm.inference.call", lambda *a, **k: _fake(None, ok=False))
    p = infer(inference_mode="standard", backend="constrained", model_tag="m", temperature=0,
              prompt="P", binary_prompt=None, text="T", dataset="GAD_BLURB", null_type="negative",
              entity_1="a", entity_2="b", use_cot=False, use_confidence=False, max_retries=3, sc_samples=5)
    assert p.failed and p.error == "boom"


# ---------------------------------------------------------------------------
# experiment sets
# ---------------------------------------------------------------------------

FACTORS = ("backend", "temperature", "prompt_mode", "shots_per_type", "use_cot", "use_prior",
           "inference_mode", "use_confidence", "seed", "demo_seed")


def test_all_sets_valid_and_slugs_unique():
    slugs = []
    for name in C.SETS:
        for c in C.get_set(name):
            assert c.valid() and c.model in C.MODELS
            slugs.append(c.slug())
    assert len(slugs) == len(set(slugs))


def test_ablation_changes_one_factor_at_a_time():
    groups = {}
    for c in C.set_ablation():
        groups.setdefault((c.dataset, c.model, c.demo_seed), []).append(c)
    for arms in groups.values():
        base = [c for c in arms if c.prompt_mode == "few_shot_exhaustive" and c.inference_mode == "standard"
                and not c.use_cot and not c.use_prior and not c.use_confidence and c.temperature == 0.0
                and not c.think]
        assert len(base) == 1
        base = base[0]
        for arm in arms:
            diff = [f for f in FACTORS + ("think",) if getattr(arm, f) != getattr(base, f)]
            if arm.inference_mode == "self_consistency":
                assert sorted(diff) == ["inference_mode", "temperature"]   # T>0 is required by the method
            else:
                assert len(diff) <= 1, (arm.slug(), diff)
            assert (arm.model, arm.backend, arm.n_eval, arm.seed) == (base.model, base.backend, base.n_eval, base.seed)


def test_backend_pairs_differ_only_in_backend():
    cfgs = C.set_backend()
    by_key = {}
    for c in cfgs:
        by_key.setdefault((c.dataset, c.model), []).append(c)
    for (ds, m), pair in by_key.items():
        assert {c.backend for c in pair} == {"constrained", "instructor"}
        a, b = pair
        assert replace(a, backend="x") == replace(b, backend="x")


def test_backend_set_uses_the_base_configuration():
    base = C.set_ablation()[0]
    for c in C.set_backend():
        assert (c.prompt_mode, c.shots_per_type, c.inference_mode, c.use_cot, c.use_prior,
                c.use_confidence, c.temperature) == (base.prompt_mode, base.shots_per_type, base.inference_mode,
                                                     base.use_cot, base.use_prior, base.use_confidence, base.temperature)


# ---------------------------------------------------------------------------
# calibration
# ---------------------------------------------------------------------------

def test_calibration_functions_on_synthetic_data():
    import numpy as np
    from relextract_llm.calibration import auroc, ece_mce, temperature_scale

    rng = np.random.default_rng(0)
    # perfectly calibrated: P(correct) = confidence
    conf = rng.uniform(0.05, 0.95, 20000)
    correct = (rng.uniform(size=conf.size) < conf).astype(float)
    ece, mce = ece_mce(conf, correct)
    assert ece < 0.02 and mce < 0.06

    # all predictions at 0.95 confidence but 50% accuracy: ECE = 0.45
    conf2 = np.full(1000, 0.95); correct2 = np.array([1.0, 0.0] * 500)
    ece2, mce2 = ece_mce(conf2, correct2)
    assert ece2 == pytest.approx(0.45, abs=1e-9) and mce2 == pytest.approx(0.45, abs=1e-9)

    # AUROC: separable -> 1, constant confidence -> 0.5, reversed -> 0
    assert auroc(np.array([0.9, 0.8, 0.2, 0.1]), np.array([1.0, 1.0, 0.0, 0.0])) == 1.0
    assert auroc(np.array([0.9, 0.9, 0.9, 0.9]), np.array([1.0, 0.0, 1.0, 0.0])) == 0.5
    assert auroc(np.array([0.1, 0.2, 0.8, 0.9]), np.array([1.0, 1.0, 0.0, 0.0])) == 0.0
    assert auroc(np.array([0.5, 0.6]), np.array([1.0, 1.0])) is None

    # temperature scaling improves held-out ECE on systematically overconfident data
    logit_true = rng.normal(0, 1.5, 4000)
    p_true = 1 / (1 + np.exp(-logit_true))
    correct3 = (rng.uniform(size=p_true.size) < p_true).astype(float)
    conf3 = 1 / (1 + np.exp(-logit_true * 3))          # overconfident by a factor of 3
    T, before, after = temperature_scale(conf3, correct3)
    assert 2.0 < T < 4.5 and after < before


# ---------------------------------------------------------------------------
# Backend behaviour: thinking off, instructor transport symmetry, runaway timeouts,
# elicited confidence, persisted raw text and self-consistency votes
# ---------------------------------------------------------------------------

def test_thinking_is_disabled_on_both_backends(monkeypatch):
    from types import SimpleNamespace
    from relextract_llm import backends as B

    seen = {}

    class FakeOllama:
        def chat(self, **kw):
            seen["native"] = kw
            return SimpleNamespace(message=SimpleNamespace(content='{"relations": []}', thinking=None),
                                   prompt_eval_count=10, eval_count=3, total_duration=1_000_000)

    monkeypatch.setattr(B, "_ollama", FakeOllama())
    r = B.call_constrained("gemma4:e4b", "P", RelationList, 0.0)
    assert r.ok and seen["native"]["think"] is False and r.as_dict()["thinking"] is None
    assert r.as_dict()["raw"] == '{"relations": []}'
    assert seen["native"]["options"]["num_predict"] == B.MAX_TOKENS == 4096

    class FakeInstructor:
        def on(self, *_): pass

        def create_with_completion(self, **kw):
            seen["instructor"] = kw
            return RelationList(relations=[]), None

    monkeypatch.setattr(B.instructor, "from_openai", lambda *_, **__: FakeInstructor())
    r = B.call_instructor("gemma4:e4b", "P", RelationList, 0.0)
    assert r.ok and seen["instructor"]["extra_body"] == {"reasoning_effort": "none"}
    assert seen["instructor"]["max_tokens"] == B.MAX_TOKENS       # same cap on both backends
    assert B.INSTRUCTOR_EXTRA_BODY == {"reasoning_effort": "none"} and B.THINK is False


def test_instructor_reasks_validation_errors_but_not_transport_errors():
    import httpx
    import openai
    from pydantic import ValidationError
    from relextract_llm import backends as B

    retrying = B._instructor_retrying(3)
    assert retrying.stop.max_attempt_number == 3 and retrying.reraise
    try:
        RelationList.model_validate_json('{"nope": 1}')
    except ValidationError as ve:
        assert retrying.retry(SimpleOutcome(ve))
    req = httpx.Request("POST", "http://localhost:11434/v1/chat/completions")
    for exc in (openai.APIConnectionError(request=req), openai.APITimeoutError(request=req),
                openai.InternalServerError("boom", response=httpx.Response(500, request=req), body=None)):
        assert not retrying.retry(SimpleOutcome(exc))


class SimpleOutcome:
    """Minimal stand-in for a tenacity RetryCallState whose outcome failed with ``exc``: only what
    ``retry_if_exception`` reads (``retry_state.outcome.failed`` and ``.outcome.exception()``)."""

    def __init__(self, exc):
        self._exc = exc
        self.failed = True
        self.outcome = self

    def exception(self):
        return self._exc


def test_instructor_transport_error_is_raised_not_recorded(monkeypatch):
    import httpx
    import openai
    from relextract_llm import backends as B

    class FakeInstructor:
        def on(self, *_): pass

        def create_with_completion(self, **kw):
            raise openai.APIConnectionError(request=httpx.Request("POST", "http://localhost:11434/v1/x"))

    monkeypatch.setattr(B.instructor, "from_openai", lambda *_, **__: FakeInstructor())
    with pytest.raises(B.TransportError) as ei:
        B.call_instructor("m", "P", RelationList, 0.0)
    assert ei.value.kind == "connection"


def test_second_timeout_with_a_live_server_is_a_failure_not_an_abort(monkeypatch):
    B = _transport_sequence(monkeypatch, ["timeout", "timeout"])
    monkeypatch.setattr(B, "server_alive", lambda timeout=5.0: True)
    r = B.call("constrained", "m", "P", RelationList, 0.0)
    assert not r.ok and "timeout twice" in r.error and r.transport_retries == 1 and r.attempts == 2
    B = _transport_sequence(monkeypatch, ["timeout", "timeout"])       # server down: still an abort
    with pytest.raises(B.ServerUnreachable):
        B.call("constrained", "m", "P", RelationList, 0.0)


def test_confidence_is_asked_for_only_in_the_confidence_arm():
    from relextract_llm.prompts import CONFIDENCE_INSTRUCTION, TEMPLATES
    shots = load_train("GAD_BLURB")[:1]
    for name, f in TEMPLATES.items():
        kw = {"entities": ("@GENE$", "@DISEASE$")} if name == "v4" else {}
        plain = f("GAD_BLURB", with_markers=True, shots=shots, use_cot=False, use_confidence=False, **kw)
        conf = f("GAD_BLURB", with_markers=True, shots=shots, use_cot=False, use_confidence=True, **kw)
        assert "confidence" not in plain and CONFIDENCE_INSTRUCTION in conf, name
        assert conf.replace(CONFIDENCE_INSTRUCTION + "\n", "") == plain, name     # the only difference


def test_self_consistency_keeps_every_sample(monkeypatch):
    from relextract_llm import inference as I

    outs = [[("a", "b", "CPR:4")], [("a", "b", "CPR:4")], None, [], [("a", "b", "CPR:3")]]
    it = iter(outs)

    def fake_call(backend, model_tag, prompt, schema, temperature, max_retries, **kw):
        o = next(it)
        if o is None:
            return CallResult("constrained", schema.__name__, None, "bad", 1, 1, 1, 0.1, None)
        parsed = schema(relations=[{"entity_1": e1, "entity_2": e2, "relation_type": t} for e1, e2, t in o])
        return CallResult("constrained", schema.__name__, parsed, None, 1, 1, 1, 0.1, None)

    monkeypatch.setattr(I, "call", fake_call)
    p = I.infer(inference_mode="self_consistency", backend="constrained", model_tag="m", temperature=0.5,
                prompt="P", binary_prompt=None, text="t", dataset="chemprot_BLURB", null_type="CPR:false",
                entity_1="a", entity_2="b", use_cot=False, use_confidence=False, max_retries=3, sc_samples=5)
    assert [r.relation_type for r in p.relations] == ["CPR:4"] and p.confidences == [2 / 5]
    assert len(p.samples) == 5 and p.samples[2] is None and p.samples[3] == []
    assert p.samples[0] == [["a", "b", "CPR:4"]] and p.samples[4] == [["a", "b", "CPR:3"]]


def test_server_alive_uses_the_client_base_url(monkeypatch):
    """The liveness and version checks go through the ollama client's httpx client, which knows the base URL."""
    from types import SimpleNamespace
    from relextract_llm import backends as B

    calls = []

    class FakeHttp:
        base_url = "http://127.0.0.1:11434"      # no trailing slash, as ollama configures it

        def get(self, path, timeout):
            calls.append((path, timeout))
            return SimpleNamespace(status_code=200, json=lambda: {"version": "0.40.17"})

    monkeypatch.setattr(B, "_ollama", SimpleNamespace(_client=FakeHttp()))
    assert B.server_alive() and B.server_version() == "0.40.17"
    assert calls and all(p == "/api/version" for p, _ in calls)

    class Dead(FakeHttp):
        def get(self, path, timeout):
            raise ConnectionError("refused")

    monkeypatch.setattr(B, "_ollama", SimpleNamespace(_client=Dead()))
    assert not B.server_alive() and B.server_version() is None


def test_repeated_server_abort_with_a_live_server_is_a_failure(monkeypatch):
    """Ollama 0.40 answers 500 "prediction aborted, token repeat limit reached" for a degenerate
    generation; twice on the same request with the server answering is that example's failure,
    not an outage."""
    B = _transport_sequence(monkeypatch, ["server_error", "server_error"])
    monkeypatch.setattr(B, "server_alive", lambda timeout=5.0: True)
    r = B.call("constrained", "m", "P", RelationList, 0.0)
    assert not r.ok and "server_error twice" in r.error and "token repeat" in r.error
    B = _transport_sequence(monkeypatch, ["server_error", "ok"])        # one 5xx: re-sent, counted
    assert B.call("constrained", "m", "P", RelationList, 0.0).transport_retries == 1
    B = _transport_sequence(monkeypatch, ["server_error", "server_error"])   # server gone: abort
    with pytest.raises(B.ServerUnreachable):
        B.call("constrained", "m", "P", RelationList, 0.0)


def test_thinking_uncapped_and_field_only_arms(monkeypatch):
    """Native thinking, the uncapped reasoning field and the confidence field without the instruction: slugs carry a suffix, validity rules hold, think reaches both
    backends, the uncapped schema has no length constraint, and the no-ask confidence prompt
    equals the plain prompt."""
    from types import SimpleNamespace
    from relextract_llm import backends as B
    from relextract_llm.prompts import get_prompt_instructions
    from relextract_llm.schemas import response_schema

    th = [c for c in C.set_ablation() if c.think]
    assert len(th) == 5 and all(c.slug().endswith("__think") and c.valid() for c in th)
    assert not replace(th[0], model="gemma3").valid()
    nc = C.set_backend_cot_nocap()
    assert len(nc) == 24 and all("__nocap" in c.slug() and c.valid() and c.set_name == "backend_cot_nocap" for c in nc)
    assert not replace(nc[0], use_cot=False).valid()
    na = [c for c in C.set_confidence() if not c.confidence_prompt]
    assert len(na) == 5 and all(c.slug().endswith("__confnoask") and c.valid() for c in na)
    assert not replace(na[0], use_confidence=False).valid()
    extra = [c for c in C.set_seeds() if c.seed in (4, 5, 6)]
    assert len(extra) == 6 and {c.seed for c in extra} == {4, 5, 6}
    for c in extra:
        assert permutation_path(c.dataset, c.seed).exists()

    assert "max_length" not in str(response_schema(True, False, reasoning_cap=False).model_json_schema())
    assert response_schema(True, False, reasoning_cap=True).model_json_schema()["properties"]["reasoning"]["maxLength"] == 600

    seen = {}

    class FakeOllama:
        def chat(self, **kw):
            seen["native"] = kw
            return SimpleNamespace(message=SimpleNamespace(content='{"relations": []}', thinking="hidden text"),
                                   prompt_eval_count=10, eval_count=3, total_duration=1_000_000)

    monkeypatch.setattr(B, "_ollama", FakeOllama())
    r = B.call("constrained", "gemma4:e4b", "P", RelationList, 0.0, think=True)
    assert seen["native"]["think"] is True and r.as_dict()["thinking"] == "hidden text"

    class FakeInstructor:
        def on(self, *_): pass

        def create_with_completion(self, **kw):
            seen["instructor"] = kw
            return RelationList(relations=[]), None

    monkeypatch.setattr(B.instructor, "from_openai", lambda *_, **__: FakeInstructor())
    B.call("instructor", "gemma4:e4b", "P", RelationList, 0.0, think=True)
    assert seen["instructor"]["extra_body"] == {}
    B.call("instructor", "gemma4:e4b", "P", RelationList, 0.0)
    assert seen["instructor"]["extra_body"] == {"reasoning_effort": "none"}

    shots = load_train("GAD_BLURB")[:1]
    plain = get_prompt_instructions("GAD_BLURB", True, shots=shots, use_confidence=False)
    assert get_prompt_instructions("GAD_BLURB", True, shots=shots, use_confidence=na[0].use_confidence and na[0].confidence_prompt) == plain
