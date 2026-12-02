"""Run configurations and the experiment sets of the study.

A ``RunConfig`` is one configuration evaluated on one dataset. Each experiment set is an explicit list
of configurations. The base configuration is constrained decoding, temperature 0, one demonstration per
relation type drawn at random from the training split, standard inference, and no reasoning field,
class prior or confidence field. Every other configuration changes one factor of it.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict, replace
from typing import Dict, List, Optional

# short name -> Ollama tag; the digest of each model is recorded with every run
MODELS: Dict[str, str] = {
    "gemma3":   "gemma3:latest",     # 4.3B Q4_K_M
    "medgemma": "medgemma:4b",       # 4.3B Q4_K_M
    "mistral":  "mistral:latest",    # 7.2B Q4_K_M
    "qwen2.5":  "qwen2.5:7b",        # 7.6B Q4_K_M
    "gemma4":   "gemma4:e4b",        # 8.0B Q4_K_M
    "phi4":     "phi4:latest",       # 14.7B Q4_K_M
    "mixtral":  "mixtral:latest",    # 46.7B Q4_0
}
DENSE_MODELS = ["gemma3", "medgemma", "mistral", "qwen2.5", "gemma4", "phi4"]
ALL_MODELS = DENSE_MODELS + ["mixtral"]
DATASETS = ["chemprot_BLURB", "DDI_BLURB", "GAD_BLURB", "EU-ADR_BioBERT", "SemEval2010_task8"]
ANCHOR = "gemma4"                  # anchor model of the one-factor experiments
SECOND_ANCHOR = "qwen2.5"
THINKING_MODELS = {"gemma4"}       # the models that declare a native reasoning mode


@dataclass(frozen=True)
class RunConfig:
    set_name: str
    dataset: str
    model: str
    backend: str = "constrained"          # constrained | instructor
    temperature: float = 0.0
    prompt_mode: str = "few_shot_exhaustive"
    shots_per_type: int = 1
    use_cot: bool = False
    use_prior: bool = False
    inference_mode: str = "standard"      # standard | two_stage | self_consistency | restricted
    use_confidence: bool = False
    n_eval: Optional[int] = 500           # None = complete test set
    seed: int = 0                         # evaluation-sample seed
    demo_seed: int = 0                    # demonstration-draw seed
    with_markers: bool = True
    max_retries: int = 3
    sc_samples: int = 5
    prompt_template: str = "v1"           # v1 = base wording; v2, v3, v4, nullfirst = alternatives
    think: bool = False                   # native reasoning mode of the model
    reasoning_cap: bool = True            # 600-character limit on the reasoning field
    confidence_prompt: bool = True        # with use_confidence: also ask for the confidence in the prompt

    @property
    def model_tag(self) -> str:
        return MODELS[self.model]

    def slug(self) -> str:
        n = "all" if self.n_eval is None else str(self.n_eval)
        tpl = "" if self.prompt_template == "v1" else f"__tpl{self.prompt_template}"
        tpl += ("__think" if self.think else "") + ("" if self.reasoning_cap else "__nocap") \
            + ("" if self.confidence_prompt else "__confnoask")
        return (f"{self.set_name}__{self.dataset}__{self.model}__{self.backend}__t{self.temperature}"
                f"__{self.prompt_mode}-k{self.shots_per_type}__{self.inference_mode}"
                f"__{'cot' if self.use_cot else 'nocot'}__{'prior' if self.use_prior else 'noprior'}"
                f"__{'conf' if self.use_confidence else 'noconf'}__n{n}__s{self.seed}__d{self.demo_seed}{tpl}")

    def as_dict(self) -> dict:
        d = asdict(self)
        d["model_tag"] = self.model_tag
        d["slug"] = self.slug()
        return d

    def valid(self) -> bool:
        if self.inference_mode == "self_consistency" and self.temperature == 0:
            return False
        if self.inference_mode != "standard" and (self.use_cot or self.use_confidence):
            return False
        if self.prompt_template not in ("v1", "v2", "v3", "v4", "nullfirst"):
            return False
        if self.prompt_template == "v4" and self.inference_mode in ("two_stage", "restricted"):
            return False       # v4 enumerates statements; those modes enumerate codes or ask yes/no
        if self.think and self.model not in THINKING_MODELS:
            return False       # the server rejects think=True for models without the capability
        if not self.reasoning_cap and not self.use_cot:
            return False       # the limit only exists on the reasoning field
        if not self.confidence_prompt and not self.use_confidence:
            return False
        return True


def _base(set_name: str, dataset: str, model: str, **kw) -> RunConfig:
    return RunConfig(set_name=set_name, dataset=dataset, model=model, **kw)


def sample_size(dataset: str) -> int:
    """Evaluation sample size: 1,000 on the two largest test sets, 500 elsewhere (EU-ADR has 355)."""
    return 1000 if dataset in ("chemprot_BLURB", "DDI_BLURB") else 500


def set_smoke() -> List[RunConfig]:
    """Ten GAD examples with gemma3 under both backends, to check an installation."""
    return [_base("smoke", "GAD_BLURB", "gemma3", backend=b, n_eval=10) for b in ("constrained", "instructor")]


def set_backend() -> List[RunConfig]:
    """The seven models at the base configuration under both backends, on the same examples.
    The constrained runs are the model sweep on the evaluation samples."""
    return [_base("backend", d, m, backend=b, n_eval=sample_size(d))
            for d in DATASETS for m in ALL_MODELS for b in ("constrained", "instructor")]


def set_backend_cot() -> List[RunConfig]:
    """The backend comparison with a reasoning field before the relations (chain of thought), limited
    to 600 characters, on one multi-class and one binary dataset."""
    return [_base("backend_cot", d, m, backend=b, use_cot=True, n_eval=sample_size(d))
            for d in ("chemprot_BLURB", "GAD_BLURB") for m in DENSE_MODELS for b in ("constrained", "instructor")]


def set_backend_cot_nocap() -> List[RunConfig]:
    """The same comparison without the 600-character limit on the reasoning field."""
    return [replace(c, set_name="backend_cot_nocap", reasoning_cap=False) for c in set_backend_cot()]


def _ablation_arms(model: str, demo_seed: int = 0) -> List[RunConfig]:
    out: List[RunConfig] = []
    for d in DATASETS:
        base = _base("ablation", d, model, n_eval=sample_size(d), demo_seed=demo_seed)
        out += [
            base,
            replace(base, prompt_mode="zero_shot"),
            replace(base, prompt_mode="few_shot_partial"),
            replace(base, use_cot=True),
            replace(base, use_prior=True),
            replace(base, use_confidence=True),
            replace(base, inference_mode="two_stage"),
            replace(base, inference_mode="self_consistency", temperature=0.5),
            replace(base, temperature=0.5),
            replace(base, temperature=1.0),
        ]
    return out


def set_ablation() -> List[RunConfig]:
    """One factor at a time from the base configuration: the anchor model under three demonstration
    draws, the second anchor under one, and the anchor's native reasoning mode as a further arm."""
    out = [c for s in (0, 1, 2) for c in _ablation_arms(ANCHOR, demo_seed=s)]
    out += _ablation_arms(SECOND_ANCHOR)
    out += [_base("ablation", d, ANCHOR, n_eval=sample_size(d), think=True) for d in DATASETS]
    return out


def _demos(model: str) -> List[RunConfig]:
    out: List[RunConfig] = []
    for d in ("chemprot_BLURB", "DDI_BLURB", "GAD_BLURB", "SemEval2010_task8"):
        base = _base("demos", d, model, n_eval=500)
        out += [replace(base, demo_seed=s) for s in range(5)]                 # five random draws
        out += [replace(base, prompt_mode="balanced", shots_per_type=k) for k in (1, 2, 4)]
        out += [replace(base, prompt_mode="retrieval", shots_per_type=k) for k in (1, 2, 4)]
        out += [replace(base, prompt_mode="hard_negative", shots_per_type=1)]
        out += [replace(base, prompt_mode="random_negative", shots_per_type=1)]   # control
    return out


def set_demos() -> List[RunConfig]:
    """Demonstration selection for both anchors: random draws, balanced and retrieved demonstrations
    with k = 1, 2, 4 per type, hard negatives and their random-negative control."""
    return _demos(ANCHOR) + _demos(SECOND_ANCHOR)


def set_templates() -> List[RunConfig]:
    """The base configuration under three alternative prompt wordings, for both anchors."""
    return [_base("templates", d, m, n_eval=sample_size(d), prompt_template=t)
            for m in (ANCHOR, SECOND_ANCHOR) for d in DATASETS for t in ("v2", "v3", "v4")]


def _mitigation(model: str) -> List[RunConfig]:
    out = [_base("mitigation", d, model, inference_mode="restricted", n_eval=sample_size(d))
           for d in ("chemprot_BLURB", "DDI_BLURB")]
    out += [_base("mitigation", d, model, prompt_template="nullfirst", n_eval=sample_size(d)) for d in DATASETS]
    return out


def set_mitigation() -> List[RunConfig]:
    """Candidate-restricted decoding (ChemProt, DDI) and the null-first instruction (all datasets),
    for both anchors and phi4."""
    return _mitigation(ANCHOR) + _mitigation(SECOND_ANCHOR) + _mitigation("phi4")


def set_confidence() -> List[RunConfig]:
    """The confidence field for the dense models other than the anchor, whose instructed arm is in the
    ablation set, and the anchor's field without the instruction sentence."""
    out = [_base("confidence", d, m, use_confidence=True, n_eval=sample_size(d))
           for d in DATASETS for m in DENSE_MODELS if m != ANCHOR]
    out += [_base("confidence", d, ANCHOR, use_confidence=True, confidence_prompt=False, n_eval=sample_size(d))
            for d in DATASETS]
    return out


# Configuration taken to the complete test sets, fixed by a rule stated before the complete test sets
# were run: among the anchor's arms of the ablation, demonstration, template and mitigation sets on
# the seed-0 sample, the arm with the highest positive-class F1 whose paired 95% interval against the
# base excludes zero. No arm met the rule on EU-ADR, which keeps the base configuration.
SELECTED: Dict[str, dict] = {
    "chemprot_BLURB": dict(prompt_template="v4"),
    "DDI_BLURB": dict(prompt_mode="hard_negative", shots_per_type=1),
    "GAD_BLURB": dict(prompt_mode="retrieval", shots_per_type=4),
    "SemEval2010_task8": dict(prompt_mode="retrieval", shots_per_type=4),
}


def set_seeds() -> List[RunConfig]:
    """The anchor's base configuration under seeds 1 to 3 (each seed changes the evaluation sample and
    the demonstration draw), seeds 4 to 6 of the base and of hard negatives on DDI, and seeds 1 to 3
    of the selected configuration where it differs from the base."""
    out = [_base("seeds", d, ANCHOR, n_eval=500, seed=s, demo_seed=s) for d in DATASETS for s in (1, 2, 3)]
    for s in (4, 5, 6):
        out.append(_base("seeds", "DDI_BLURB", ANCHOR, n_eval=500, seed=s, demo_seed=s))
        out.append(_base("seeds", "DDI_BLURB", ANCHOR, n_eval=500, seed=s, demo_seed=s,
                         prompt_mode="hard_negative", shots_per_type=1))
    out += [_base("seeds", d, ANCHOR, n_eval=500, seed=s, demo_seed=s, **kw)
            for d, kw in SELECTED.items() for s in (1, 2, 3)]
    return out


def set_fulltest() -> List[RunConfig]:
    """The complete official test sets: the base configuration of the seven models, and for the anchor
    candidate-restricted decoding (ChemProt, DDI) and the selected configuration."""
    out = [_base("fulltest", d, m, n_eval=None) for m in ALL_MODELS for d in DATASETS]
    out += [_base("fulltest", d, ANCHOR, inference_mode="restricted", n_eval=None)
            for d in ("chemprot_BLURB", "DDI_BLURB")]
    out += [_base("fulltest", d, ANCHOR, n_eval=None, **kw) for d, kw in SELECTED.items()]
    return out


def set_mixtral() -> List[RunConfig]:
    """Mixtral on fifty examples of one multi-class and one binary dataset under both backends."""
    return [_base("mixtral", d, "mixtral", backend=b, n_eval=50)
            for d in ("chemprot_BLURB", "GAD_BLURB") for b in ("constrained", "instructor")]


SETS = {
    "smoke": set_smoke,
    "backend": set_backend,
    "backend_cot": set_backend_cot,
    "backend_cot_nocap": set_backend_cot_nocap,
    "ablation": set_ablation,
    "demos": set_demos,
    "templates": set_templates,
    "mitigation": set_mitigation,
    "confidence": set_confidence,
    "seeds": set_seeds,
    "fulltest": set_fulltest,
    "mixtral": set_mixtral,
}


def get_set(name: str) -> List[RunConfig]:
    cfgs = SETS[name]()
    bad = [c.slug() for c in cfgs if not c.valid()]
    if bad:
        raise ValueError(f"invalid configs in set {name}: {bad}")
    return cfgs
