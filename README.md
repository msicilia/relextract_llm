# relextract-llm

Controlled evaluation of in-context learning (zero-shot and few-shot, no fine-tuning) for relation extraction with locally served open-weight language models, run through [Ollama](https://ollama.com).

## Repository layout

- `src/relextract_llm/`: the code of the experiments and of the result tables.
- `eval_ids/`: the seeded permutation of each official test set; an evaluation sample of size n is its first n ids.
- `scripts/`: launching long runs, and the hold-out check of the selected configurations.
- `tests/`: tests of the protocol (`uv run pytest`).

## Datasets

The five benchmarks are publicly available and are not distributed with this code. Download them from their sources:

| Dataset | Relation | Labels | Train | Test | Source |
|---|---|---|---:|---:|---|
| ChemProt | chemical–protein | CPR:3, 4, 5, 6, 9 and CPR:false | 18,035 | 15,745 | [BLURB](https://microsoft.github.io/BLURB/tasks.html) |
| DDI | drug–drug | advise, effect, int, mechanism and DDI-false | 25,296 | 5,716 | [BLURB](https://microsoft.github.io/BLURB/tasks.html) |
| GAD | gene–disease | positive, negative | 4,261 | 534 | [BLURB](https://microsoft.github.io/BLURB/tasks.html) |
| EU-ADR | gene–disease | positive, negative | ten folds | ten folds | [BioBERT](https://github.com/dmis-lab/biobert) |
| SemEval 2010 Task 8 | general domain | nine directed relations and Other | 8,000 | 2,717 | [Hugging Face](https://huggingface.co/datasets/SemEvalWorkshop/sem_eval_2010_task_8) |

The code reads each split from `data/<dataset>/<split>_<fold>.json` (for example `data/GAD_BLURB/test_0.json`; fold 0 except for EU-ADR), one JSON object per line with the fields `id`, `text`, `text_with_entity_marker`, `text_with_typed_entity_marker` and `relation` (a list with one `{entity_1, entity_2, relation_type}`), and the label set from `data/<dataset>/relation_types.json`. The dataset folder names are `chemprot_BLURB`, `DDI_BLURB`, `GAD_BLURB`, `EU-ADR_BioBERT` and `SemEval2010_task8`.

## Setup

Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

Ollama 0.40.17 serves the models, started with `OLLAMA_CONTEXT_LENGTH=8192` and `OLLAMA_NUM_PARALLEL=4`. Pull the models listed in `MODELS` in `src/relextract_llm/config.py`, and `nomic-embed-text` for retrieved demonstrations.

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

Each configuration writes three files under `results/<set>/`, named after its settings (for example `backend__GAD_BLURB__gemma3__constrained__t0.0__few_shot_exhaustive-k1__standard__nocot__noprior__noconf__n500__s0__d0`: set, dataset, model, backend, temperature, demonstrations, inference mode, chain of thought, prior, confidence, sample size, sample seed and demonstration seed):

- `predictions/<name>.jsonl`: one record per example with the prediction, attempts, tokens and time;
- `examples/<name>.txt`: the first prompts and answers;
- `configs/<name>.json`: the configuration, the environment and the summary scores.

`results/results.csv` has one row per configuration.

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
