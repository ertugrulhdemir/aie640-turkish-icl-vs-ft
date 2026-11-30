# When Does Fine-Tuning Beat Prompting in Turkish?
AIE640 term project, Hacettepe University (Ertuğrul Halisdemir, N26122478).
A data- and compute-budget study of in-context learning, LoRA and full fine-tuning for Turkish text classification.

## Data
`uv run python prepare_data.py` downloads the three tasks into `data/` (parquet):

| Task | Source | Classes | License |
|---|---|---|---|
| Intent (MASSIVE tr) | `mteb/amazon_massive_intent`, config `tr` | 60 | CC BY 4.0 |
| Offensive language | `stefan-it/offenseval2020_tr` (Çöltekin 2020) | 2 (≈19 % OFF) | CC BY |
| NLI (XNLI tr) | `facebook/xnli`, config `tr` | 3 | CC BY-NC 4.0 |

## Protocol (`src/trcls/data.py`)
* Budgets 16 / 64 / 256 / 1024 labelled examples × 5 seeds, drawn class-balanced (round-robin) and **nested**
  (the 64-set of a seed contains its 16-set). With 60 intents, budget 16 covers 16 intents.
* Every method is evaluated on the same fixed, stratified 1000-example subset of the official test split.
* No development-set tuning (true few-shot): every method uses fixed hyper-parameters.
* Fine-tuning (LoRA, BERTurk) always takes **400 optimiser steps**, whatever the budget, so a learning curve
  shows the effect of data, not of training length. Each run logs its first/last training loss.
  An earlier grid with `max(100 steps, k epochs)` under-trained the small budgets (runs collapsing to one class);
  it is kept in `results/runs_v1_short_schedule/` as an ablation.
* Metric: macro-F1 (OffensEval is imbalanced), plus accuracy, train/inference seconds and peak GPU memory.

## Methods
| Method | What |
|---|---|
| `embed_lr` | `intfloat/multilingual-e5-base` embeddings + logistic regression (pairs: `[u, v, |u−v|, u·v]`) |
| `icl_zero` | zero-shot prompting |
| `icl_random` | 16 fixed random demonstrations (budget 16 only: a larger pool does not change the prompt) |
| `icl_similar` | the 16 most similar demonstrations from the budget, per test input (e5 cosine) |
| `icl_random_en` | `icl_random` with an English prompt (prompt-language ablation) |
| `lora` | QLoRA sequence classifier (4-bit NF4, r = 16, all linear layers) on the same LLM |
| `encoder_ft` | full fine-tuning of `dbmdz/bert-base-turkish-cased` |

ICL is scored by **label likelihood**: each verbalised label plus the end-of-answer token is scored on the cached
prompt and the most likely label wins, so the LLM can never give an invalid answer. Because small LLMs
prefer some labels regardless of the input, every ICL run also reports **batch-calibrated** results
(`bc_macro_f1`; Zhou et al., ICLR 2024: subtract each label's mean log-probability over the test batch). The raw
label scores are stored in the run file, so other calibrations can be applied later without re-running. Default LLM:
`Qwen/Qwen2.5-3B-Instruct` (plan B of the proposal; `--llm Qwen/Qwen2.5-7B-Instruct` on GPUs with >= 8 GB).

## Run (GPU machine)
```
uv sync                                   # creates uv.lock; PyTorch from the CUDA 12.6 index
uv run python scripts/check_env.py        # CUDA, 4-bit loading, ICL speed per task
uv run python scripts/run.py --smoke      # every method once, tiny settings -> results/smoke/
uv run python scripts/run.py --methods embed_lr encoder_ft     # then the full grid, method by method
```
Runs are resumable: each finished run is `results/runs/<task>__<method>__b<budget>__s<seed>.json` (metrics,
MLflow `run_id`, and the test predictions for paired tests) and is skipped on the next call.
MLflow: `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`.

## Results
* `results/runs/`: one JSON per finished run (metrics, MLflow `run_id`, test predictions).
* `results/runs_v1_short_schedule/`: the earlier, under-trained grid, kept as an ablation.
* `uv run python scripts/analyze.py` rebuilds every table and figure in `results/analysis/`.
