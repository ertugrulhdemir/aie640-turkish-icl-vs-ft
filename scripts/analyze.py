"""Aggregate the run files into the tables and figures of the paper.

    uv run python scripts/analyze.py

Inputs : results/runs/*.json (main grid), results/runs_v1_short_schedule/*.json (ablation)
Outputs: results/analysis/  learning_curves.png, main_table.md, comparisons.csv/.md, cost.md,
         ablations.md, failed_runs.md

Failed training runs are flagged from the training data alone: a fine-tuning run whose mean loss
over its last 20 steps is still >= 0.9 * ln(K) (K = number of classes, i.e. no better than a
uniform guess) did not learn. Main numbers include every run; the tables also give the mean
without flagged runs.

Paired comparisons: for two methods at the same budget, the seeds both share (the same labelled
sample) are averaged, and the test items are resampled 2 000 times (the same resample for both
methods and all seeds) to get a 95 % CI of the macro-F1 difference.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from trcls import data as D  # noqa: E402

RES = D.ROOT / "results"
OUT = RES / "analysis"
N_BOOT = 2000
METHOD_LABEL = {
    "icl_zero": "ICL zero-shot", "icl_random": "ICL 16 random", "icl_random_en": "ICL 16 random (EN prompt)",
    "icl_similar": "ICL 16 similar", "icl_similar_en": "ICL 16 similar (EN prompt)", "embed_lr": "e5 + LogReg", "lora": "QLoRA (Qwen2.5-3B)",
    "encoder_ft": "BERTurk full FT",
}
TASK_LABEL = {"massive": "MASSIVE-tr (60 intents)", "offenseval": "OffensEval-TR (2)",
              "xnli": "XNLI-tr (3)"}


def load(folder: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(folder.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        d.pop("label_scores", None)
        rows.append(d)
    return pd.DataFrame(rows)


def gold_labels() -> dict[str, np.ndarray]:
    return {t: D.eval_subset(D.load_split(D.get_task(t), "test"))["label"].to_numpy()
            for t in D.TASKS}


def flag_failed(df: pd.DataFrame) -> pd.Series:
    k = df["task"].map({t: len(D.get_task(t).labels_tr) for t in D.TASKS})
    last = df.get("train_loss_last20")
    if last is None:
        return pd.Series(False, index=df.index)
    return last.notna() & (last >= 0.9 * np.log(k))


def macro_f1(y, p, k):
    return f1_score(y, p, average="macro", labels=list(range(k)), zero_division=0)


def weighted_macro_f1(W, y, p, k):
    """Macro-F1 for every bootstrap replicate at once. W: (n_boot, n) item counts."""
    Y = np.eye(k)[y]                     # (n, k) one-hot gold
    P = np.eye(k)[p]                     # (n, k) one-hot prediction
    tp, pred, true = W @ (Y * P), W @ P, W @ Y
    denom = pred + true
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp, dtype=float), where=denom > 0)
    return f1.mean(axis=1)               # same convention as sklearn, zero_division=0


def paired_bootstrap(y, preds_a, preds_b, k, rng):
    """preds_*: list of prediction arrays (one per shared seed). Returns diff, CI low, CI high."""
    n = len(y)
    point = (np.mean([macro_f1(y, a, k) for a in preds_a])
             - np.mean([macro_f1(y, b, k) for b in preds_b]))
    W = rng.multinomial(n, np.full(n, 1 / n), size=N_BOOT).astype(float)  # same resample for all
    fa = np.mean([weighted_macro_f1(W, y, a, k) for a in preds_a], axis=0)
    fb = np.mean([weighted_macro_f1(W, y, b, k) for b in preds_b], axis=0)
    return point, *np.percentile(fa - fb, [2.5, 97.5])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load(RES / "runs")
    df["failed"] = flag_failed(df)
    gold = gold_labels()
    for t in D.TASKS:  # every run must be scored on the same items
        assert (df[df.task == t].predictions.map(len) == len(gold[t])).all(), t

    # ---------- main table: mean ± sd macro-F1 by task, method, budget
    def cell(g):
        s = f"{g.macro_f1.mean():.3f} ± {g.macro_f1.std(ddof=1) if len(g) > 1 else 0:.3f}"
        if g.failed.any():
            s += f" ({g[~g.failed].macro_f1.mean():.3f}†)"
        return s
    order = ["icl_zero", "icl_random", "icl_random_en", "icl_similar", "icl_similar_en", "embed_lr",
             "lora", "encoder_ft"]
    lines = ["# Macro-F1 (mean ± sd over seeds)", "",
             "ICL/e5: 5 seeds; QLoRA/BERTurk: 3 seeds. † = mean without runs flagged as failed "
             "training (final loss at chance level). bc = batch-calibrated.", ""]
    for t in D.TASKS:
        sub = df[df.task == t]
        tab = sub.groupby(["method", "budget"]).apply(cell, include_groups=False).unstack("budget")
        tab = tab.reindex([m for m in order if m in tab.index])
        tab.index = [METHOD_LABEL[m] for m in tab.index]
        bc = (sub[sub.method.str.startswith("icl")].groupby(["method", "budget"]).bc_macro_f1
              .mean().unstack("budget").round(3))
        bc.index = [METHOD_LABEL[m] + " — bc" for m in bc.index]
        tab = pd.concat([tab, bc.astype(str)]).fillna("")
        lines += [f"## {TASK_LABEL[t]}", "", tab.to_markdown(), ""]
    (OUT / "main_table.md").write_text("\n".join(lines), encoding="utf-8")

    # ---------- learning curves
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=False)
    styles = {"icl_similar": ("C0", "o", "-"), "icl_similar_en": ("C4", "*", "-"), "embed_lr": ("C2", "s", "-"),
              "lora": ("C3", "^", "-"), "encoder_ft": ("C1", "D", "-")}
    for ax, t in zip(axes, D.TASKS):
        sub = df[df.task == t]
        for m, (c, mk, ls) in styles.items():
            g = sub[(sub.method == m) & ~sub.failed].groupby("budget").macro_f1  # failed: see table
            if g.ngroups == 0:
                continue
            ax.errorbar(g.mean().index, g.mean(), yerr=g.std(ddof=1), color=c, marker=mk, ls=ls,
                        capsize=3, label=METHOD_LABEL[m])
        z = sub[sub.method == "icl_zero"].macro_f1.mean()
        ax.axhline(z, color="grey", ls=":", label="ICL zero-shot")
        bc = sub[sub.method == "icl_similar"].groupby("budget").bc_macro_f1.mean()
        ax.plot(bc.index, bc, color="C0", ls="--", marker="o", mfc="none", label="ICL 16 similar (bc)")
        en = sub[sub.method == "icl_random_en"]
        if t == "massive":  # EN prompt only run at budget 16 here (it hurts: English intent codes)
            ax.plot([16], [en.macro_f1.mean()], "*", color="C4", ms=11, label="ICL 16 random, EN prompt")
        else:
            bce = sub[sub.method == "icl_similar_en"].groupby("budget").bc_macro_f1.mean()
            ax.plot(bce.index, bce, color="C4", ls="--", marker="*", mfc="none", ms=9,
                    label="ICL 16 similar, EN prompt (bc)")
        ax.set_xscale("log", base=2); ax.set_xticks(D.BUDGETS, [str(b) for b in D.BUDGETS])
        ax.set_title(TASK_LABEL[t]); ax.set_xlabel("labelled examples"); ax.grid(alpha=.3)
    axes[0].set_ylabel("macro-F1")
    seen = {}
    for ax in axes:  # one legend for all panels (some series exist only on some tasks)
        for h, lab in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(lab, h)
    fig.legend(seen.values(), seen.keys(), loc="lower center", ncol=5, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(OUT / "learning_curves.png", dpi=200)

    # ---------- paired comparisons at every budget: fine-tuning vs best ICL
    rng = np.random.default_rng(0)
    comps = []
    pairs = [("lora", "icl_similar"), ("encoder_ft", "icl_similar"),
             ("lora", "icl_similar_en"), ("encoder_ft", "icl_similar_en"), ("lora", "encoder_ft"),
             ("lora", "embed_lr"), ("icl_similar", "embed_lr"), ("icl_similar_en", "icl_similar")]
    for t in D.TASKS:
        y, k = gold[t], len(D.get_task(t).labels_tr)
        sub = df[df.task == t]
        for b in D.BUDGETS:
            for a, bname in pairs:
                A = sub[(sub.method == a) & (sub.budget == b)].set_index("seed")
                B = sub[(sub.method == bname) & (sub.budget == b)].set_index("seed")
                seeds = sorted(set(A.index) & set(B.index))
                if not seeds:  # e.g. icl_similar_en was not run on MASSIVE
                    continue
                d, lo, hi = paired_bootstrap(y, [np.array(A.loc[s, "predictions"]) for s in seeds],
                                             [np.array(B.loc[s, "predictions"]) for s in seeds], k, rng)
                comps.append({"task": t, "budget": b, "comparison": f"{a} − {bname}",
                              "seeds": len(seeds), "diff": d, "ci_low": lo, "ci_high": hi,
                              "significant": not (lo <= 0 <= hi)})
    comps = pd.DataFrame(comps)
    comps.to_csv(OUT / "comparisons.csv", index=False)
    show = comps.copy()
    show["95% CI"] = show.apply(lambda r: f"[{r.ci_low:+.3f}, {r.ci_high:+.3f}]", axis=1)
    show = show[["task", "budget", "comparison", "seeds", "diff", "95% CI", "significant"]].round(3)
    # crossover: first budget where fine-tuning is significantly better than ICL-similar
    cross = []
    for t in D.TASKS:
        for a in ["lora", "encoder_ft"]:
            row = {"task": t, "method": METHOD_LABEL[a]}
            for icl, col in [("icl_similar", "vs ICL-similar (TR prompt)"),
                             ("icl_similar_en", "vs ICL-similar (EN prompt)")]:
                c = comps[(comps.task == t) & (comps.comparison == f"{a} − {icl}")]
                win = c[(c["diff"] > 0) & c["significant"]]["budget"]
                row[col] = (int(win.min()) if len(win) else "none ≤ 1024") if len(c) else "not run"
            cross.append(row)
    (OUT / "comparisons.md").write_text(
        "# Crossover\n\n" + pd.DataFrame(cross).to_markdown(index=False)
        + "\n\n# Paired comparisons (macro-F1 difference, seeds shared by both methods, "
          "test items bootstrapped)\n\n" + show.to_markdown(index=False) + "\n", encoding="utf-8")

    # ---------- cost
    cost = df.copy()
    cost["train_s"] = cost.get("train_seconds", 0).fillna(0) + cost.get("prep_seconds", 0).fillna(0)
    cost["infer_s_per_1k"] = cost["infer_seconds"] / cost["eval_n"] * 1000
    ctab = (cost.groupby(["method", "budget"])[["train_s", "infer_s_per_1k", "peak_gpu_mem_gb"]]
            .median().round(1))
    ctab.index = [f"{METHOD_LABEL[m]} @ {b}" for m, b in ctab.index]
    (OUT / "cost.md").write_text("# Compute cost (median over tasks and seeds, RTX 3070)\n\n"
                                 "train_s = training (or embedding/retrieval preparation) seconds; "
                                 "infer_s_per_1k = seconds to classify 1 000 inputs.\n\n"
                                 + ctab.to_markdown() + "\n", encoding="utf-8")

    # ---------- ablations
    ab = ["# Ablations (macro-F1, mean over seeds)", ""]
    a1 = df[df.method.isin(["icl_random", "icl_random_en"])].pivot_table(
        index="task", columns="method", values=["macro_f1", "bc_macro_f1"]).round(3)
    ab += ["## Prompt language (16 random demonstrations)", "", a1.to_markdown(), ""]
    a2 = df[df.method.isin(["icl_random", "icl_similar"]) & (df.budget == 16)].pivot_table(
        index="task", columns="method", values="macro_f1").round(3)
    ab += ["## Demonstration selection at budget 16", "", a2.to_markdown(), ""]
    icl = df[df.method.str.startswith("icl")]
    a3 = icl.assign(gain=icl.bc_macro_f1 - icl.macro_f1).groupby(["task", "method"]).gain.agg(
        ["mean", "min", "max"]).round(3)
    ab += ["## Batch calibration: gain in macro-F1 (bc − raw)", "", a3.to_markdown(), ""]
    v1p = RES / "runs_v1_short_schedule"
    if v1p.exists():
        v1 = load(v1p)
        v1 = v1[v1.seed.isin([0, 1, 2])]
        both = pd.concat([v1.assign(schedule="v1: max(100 steps, k epochs)"),
                          df[df.method.isin(["lora", "encoder_ft"])].assign(schedule="v2: 400 steps")])
        a4 = both.pivot_table(index=["task", "method", "budget"], columns="schedule",
                              values="macro_f1").round(3)
        ab += ["## Training schedule (seeds 0–2)", "", a4.to_markdown(), ""]
    (OUT / "ablations.md").write_text("\n".join(ab), encoding="utf-8")

    fl = df[df.failed][["task", "method", "budget", "seed", "train_loss_first20",
                        "train_loss_last20", "macro_f1"]]
    n_ft = df.method.isin(["lora", "encoder_ft"]).sum()
    (OUT / "failed_runs.md").write_text(
        f"# Runs flagged as failed training ({len(fl)} of {n_ft} fine-tuning runs)\n\n"
        + (fl.round(3).to_markdown(index=False) if len(fl) else "none") + "\n", encoding="utf-8")
    print(f"{len(df)} runs analysed -> {OUT}")


if __name__ == "__main__":
    main()
