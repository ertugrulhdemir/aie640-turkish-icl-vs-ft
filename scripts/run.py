"""Run the data-budget grid. Resumable: finished runs (results/runs/*.json) are skipped.

Examples
  uv run python scripts/run.py --smoke                       # 2-minute check of every method
  uv run python scripts/run.py --methods embed_lr encoder_ft # cheap methods, full grid
  uv run python scripts/run.py --methods icl_random icl_similar --llm Qwen/Qwen2.5-3B-Instruct

Methods
  embed_lr      multilingual-e5-base embeddings + logistic regression
  icl_zero      zero-shot prompting (budget 0, run once per task)
  icl_random    16 fixed random demonstrations from the budget
  icl_similar   16 most similar demonstrations from the budget (per test input)
  icl_random_en icl_random with an English prompt (prompt-language ablation)
  icl_similar_en icl_similar with an English prompt (strongest ICL setting on OffensEval/XNLI)
  lora          QLoRA (4-bit, r=16) sequence classifier on the same LLM
  encoder_ft    full fine-tuning of BERTurk
"""
from __future__ import annotations

import argparse
import json
import os
import time

os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")           # MLflow: no git on PATH
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # Windows cache warning

import mlflow
import numpy as np

from trcls import data as D
from trcls.common import reset_peak_memory, scores, set_seed

# Random-demonstration ICL always shows 16 examples, so a larger budget adds nothing to its prompt;
# it is run at budget 16 only. Similar-demonstration ICL uses the budget as its retrieval pool.
DEFAULT_BUDGETS = {"icl_random": [16], "icl_random_en": [16]}

ALL_METHODS = ["embed_lr", "icl_zero", "icl_random", "icl_similar", "icl_random_en",
               "icl_similar_en", "lora", "encoder_ft"]

ap = argparse.ArgumentParser()
ap.add_argument("--tasks", nargs="+", default=D.TASKS)
ap.add_argument("--methods", nargs="+", default=ALL_METHODS)
ap.add_argument("--budgets", type=int, nargs="+", default=None,
                help="default: 16 64 256 1024 (icl_random / icl_random_en: 16 only)")
ap.add_argument("--seeds", type=int, nargs="+", default=D.SEEDS)
ap.add_argument("--llm", default=None, help="decoder LLM (default: trcls.llm.DEFAULT_LLM)")
ap.add_argument("--embedder", default=None, help="embedding model (default intfloat/multilingual-e5-base)")
ap.add_argument("--encoder", default=None, help="encoder for encoder_ft (default dbmdz/bert-base-turkish-cased)")
ap.add_argument("--no-4bit", action="store_true", help="load the LLM in bf16 instead of 4-bit")
ap.add_argument("--eval-n", type=int, default=D.EVAL_N)
ap.add_argument("--label-chunk", type=int, default=16, help="labels scored together in ICL")
ap.add_argument("--overwrite", action="store_true",
                help="re-run and replace existing result files of the selected grid")
ap.add_argument("--smoke", action="store_true",
                help="tiny check: 0.5B LLM, 40 test inputs, budget 16, seed 0, results/smoke/")
args = ap.parse_args()

from trcls.llm import DEFAULT_LLM  # noqa: E402  (after argparse so --help is fast)

llm_name = args.llm or ("Qwen/Qwen2.5-0.5B-Instruct" if args.smoke else DEFAULT_LLM)
if args.smoke:
    args.budgets, args.seeds, args.eval_n = [16], [0], 40


def budgets_for(method):
    if args.budgets is not None:
        return args.budgets
    return DEFAULT_BUDGETS.get(method, D.BUDGETS)
out_dir = D.ROOT / "results" / ("smoke" if args.smoke else "runs")
out_dir.mkdir(parents=True, exist_ok=True)

mlflow.set_tracking_uri(f"sqlite:///{D.ROOT / 'mlflow.db'}")
mlflow.set_experiment("smoke" if args.smoke else "budget_grid")

_cache: dict = {}


def embedder():
    if "emb" not in _cache:
        from trcls.embed_lr import Embedder
        _cache["emb"] = Embedder(args.embedder) if args.embedder else Embedder()
    return _cache["emb"]


def causal_lm():
    if "lm" not in _cache:
        from trcls.llm import load_causal_lm
        _cache["lm"] = load_causal_lm(llm_name, four_bit=not args.no_4bit)
    return _cache["lm"]


def run_one(task, method, budget, seed, train_full, test):
    train = D.sample_budget(train_full, budget, seed) if budget > 0 else train_full.iloc[:0]
    set_seed(seed)
    reset_peak_memory()
    if method == "embed_lr":
        from trcls.embed_lr import run
        return run(task, train, test, seed, embedder())
    if method.startswith("icl"):
        from trcls.icl import run
        tok, model = causal_lm()
        strategy = "similar" if method.startswith("icl_similar") else "random"
        lang = "en" if method.endswith("_en") else "tr"
        return run(task, train, test, seed, tok, model, strategy, lang,
                   embedder() if strategy == "similar" else None, args.label_chunk)
    if method == "lora":
        from trcls.finetune import run_lora
        _cache.pop("lm", None)  # free the ICL model before training
        return run_lora(task, train, test, seed, llm_name, four_bit=not args.no_4bit)
    if method == "encoder_ft":
        from trcls.finetune import run_encoder
        return run_encoder(task, train, test, seed, *( [args.encoder] if args.encoder else []))
    raise ValueError(method)


for method in args.methods:
    for task_name in args.tasks:
        task = D.get_task(task_name)
        train_full = D.load_split(task, "train")
        test = D.eval_subset(D.load_split(task, "test"), args.eval_n)
        grid = [(0, 0)] if method == "icl_zero" else [(b, s) for b in budgets_for(method)
                                                        for s in args.seeds]
        for budget, seed in grid:
            path = out_dir / f"{task_name}__{method}__b{budget}__s{seed}.json"
            if path.exists() and not args.overwrite:
                continue
            t0 = time.time()
            pred, info = run_one(task, method, budget, seed, train_full, test)
            label_scores = info.pop("label_scores", None)
            calib = {}
            if label_scores is not None:  # ICL: also report batch-calibrated predictions
                from trcls.icl import batch_calibrate
                pred_bc = batch_calibrate(label_scores)
                calib = {f"bc_{k}": v for k, v in scores(test["label"].to_numpy(), pred_bc,
                                                        len(task.labels_tr)).items()}
            res = {"task": task_name, "method": method, "budget": budget, "seed": seed,
                   "llm": llm_name if (method.startswith("icl") or method == "lora") else None,
                   "eval_n": len(test), **scores(test["label"].to_numpy(), pred,
                                                  len(task.labels_tr)),
                   **calib, **info, "wall_seconds": time.time() - t0}
            with mlflow.start_run(run_name=path.stem) as run:
                mlflow.log_params({k: res[k] for k in ("task", "method", "budget", "seed",
                                                       "llm", "eval_n")})
                mlflow.log_metrics({k: v for k, v in res.items()
                                    if isinstance(v, (int, float)) and k not in ("budget", "seed",
                                                                                "eval_n")})
                res["run_id"] = run.info.run_id
            res["predictions"] = np.asarray(pred).astype(int).tolist()
            if label_scores is not None:
                res["predictions_bc"] = np.asarray(pred_bc).astype(int).tolist()
                res["label_scores"] = np.round(label_scores, 4).tolist()
            path.write_text(json.dumps(res), encoding="utf-8")
            print(f"{task_name:<11} {method:<14} b={budget:<5} s={seed}  "
                  f"macro-F1 {res['macro_f1']:.3f}  acc {res['accuracy']:.3f}  "
                  + (f"[calibrated F1 {res['bc_macro_f1']:.3f}]  " if calib else "") +
                  f"({res['wall_seconds']:.0f}s)", flush=True)
