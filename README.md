# relextract-llm

Controlled evaluation of in-context learning (zero-shot and few-shot, no fine-tuning) for relation extraction with locally served open-weight language models. The models run through [Ollama](https://ollama.com). Structured JSON output is enforced either by constrained decoding, with the schema passed to the server (the call that [Outlines](https://github.com/dottxt-ai/outlines) makes), or by retry-based validation with [Instructor](https://github.com/jxnl/instructor).

## Repository layout

- `src/relextract_llm/`: the code of the experiments and of the result tables.
- `eval_ids/`: the seeded permutation of each official test set; an evaluation sample of size n is its first n ids.
- `scripts/`: launching long runs, and the hold-out check of the selected configurations.
- `tests/`: tests of the protocol (`uv run pytest`).

The code of the version first submitted is the git tag `v1-submitted`. Its retry-based backend never reached the model: `instructor.from_provider()` was called with bare model names (`"mistral"`) where the library requires `"ollama/mistral"`, so every call failed before reaching the server. The current code corrects this and repeats the backend comparison under the protocol below.

## Datasets

Four biomedical benchmarks and one general-domain benchmark, placed under `data/` (not distributed with the code):

- **ChemProt** (BLURB): chemical–protein interactions, CPR:3/4/5/6/9 and CPR:false
- **DDI** (BLURB): drug–drug interactions, advise/effect/int/mechanism and DDI-false
- **GAD** (BLURB): gene–disease associations, positive/negative
- **EU-ADR** (BioBERT release, ten folds): gene–disease associations, positive/negative
- **SemEval 2010 Task 8**: nine directed relations in both directions, and Other

## Setup

Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

Ollama 0.40.17 serves the models, started with `OLLAMA_CONTEXT_LENGTH=8192` and `OLLAMA_NUM_PARALLEL=4`. The models are `gemma3:latest`, `medgemma:4b`, `mistral:latest`, `qwen2.5:7b`, `gemma4:e4b`, `phi4:latest` and `mixtral:latest`, and `nomic-embed-text` for retrieved demonstrations. The digest of each model is recorded with every run.

## Protocol

- Evaluation only on the official test splits: the BLURB test sets, the ten BioBERT test folds for EU-ADR, and the SemEval test set. All configurations of an experiment set are evaluated on the same sample.
- Demonstrations and class priors come only from the training split, fold-matched for EU-ADR.
- Outputs that do not conform to the schema are scored as empty predictions and reported as failures.
- Metric: positive-class micro-F1 (BLURB convention) with bootstrap confidence intervals, next to label baselines computed on the same examples.

## Running the experiments

```bash
python -m relextract_llm.run --list-sets                 # the experiment sets and their sizes
python -m relextract_llm.run --set smoke --workers 4     # 10 GAD examples, both backends
python -m relextract_llm.run --set ablation --workers 4  # one set
scripts/run_detached.sh --set backend --workers 4        # long runs, detached; stop with scripts/stop_run.sh
```

The sets are `backend`, `backend_cot`, `backend_cot_nocap`, `ablation`, `demos`, `templates`, `mitigation`, `confidence`, `seeds`, `fulltest` and `mixtral` (586 configurations in all). A finished configuration is skipped and an interrupted one resumes.

Outputs under `results/`: `<set>/predictions/<slug>.jsonl` (one record per example with the prediction, attempts, tokens and time), `<set>/examples/<slug>.txt` (the first prompts and answers), `<set>/configs/<slug>.json` (configuration, environment and summary) and `results.csv` (one row per configuration).

## Result tables

```bash
python -m relextract_llm.analysis merge          # results.csv -> all_results.csv
python -m relextract_llm.analysis configs        # F1 of each configuration with its interval and baselines
python -m relextract_llm.analysis ablation|backend|backend_cot|sweep|demos|seeds|confusion
python -m relextract_llm.tables                  # paired differences, draws, seeds, per class, SemEval, folds
python -m relextract_llm.calibration             # calibration, AUROC, coverage and precision by threshold
python scripts/selection_holdout.py              # gain of the selected configurations outside the selection sample
```

All tables are recomputed from the prediction files and written to `results/tables/`.

## Archived data and citation

The release used for the article and the data it generated (evaluation-sample ids, prompts, and the configuration, predictions and per-example records of every run, with the result tables) are archived on Zenodo: https://doi.org/10.5281/zenodo.XXXXXXX. If you use the code or the data, please cite the article:

> González-García L, Sicilia M-A, García-Barriocanal E, Nogales A, Ballesteros-Rodríguez A, Mora-Cantallops M. A controlled evaluation of in-context learning with open-weight language models for biomedical relation extraction. Under revision.

## License

MIT. See `LICENSE`.
