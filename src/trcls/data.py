"""Tasks, label verbalisers, and the data-budget sampling protocol."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"

BUDGETS = [16, 64, 256, 1024]
SEEDS = [0, 1, 2, 3, 4]
EVAL_N = 1000          # fixed, stratified test subset shared by every method
EVAL_SEED = 1234


@dataclass
class Task:
    name: str
    file: str
    text_cols: list[str]
    instruction_tr: str
    instruction_en: str
    labels_tr: dict = field(default_factory=dict)   # label id -> Turkish verbaliser
    labels_en: dict = field(default_factory=dict)   # label id -> English verbaliser

    def text(self, row) -> str:
        if len(self.text_cols) == 1:
            return str(row[self.text_cols[0]])
        return f"Öncül: {row['premise']}\nHipotez: {row['hypothesis']}"

    def text_en(self, row) -> str:
        if len(self.text_cols) == 1:
            return str(row[self.text_cols[0]])
        return f"Premise: {row['premise']}\nHypothesis: {row['hypothesis']}"

    def pair(self, df: pd.DataFrame) -> tuple[list[str], list[str] | None]:
        """Inputs for encoders: (text, None) or (premise, hypothesis)."""
        if len(self.text_cols) == 1:
            return df[self.text_cols[0]].astype(str).tolist(), None
        return df["premise"].astype(str).tolist(), df["hypothesis"].astype(str).tolist()


def _massive_labels() -> list[str]:
    tr = pd.read_parquet(DATA / "massive_tr_train.parquet")
    return sorted(tr["label"].unique())


def get_task(name: str) -> Task:
    if name == "massive":
        intents = _massive_labels()
        verb = {i: lab.replace("_", " ") for i, lab in enumerate(intents)}
        return Task(
            name, "massive_tr", ["text"],
            "Aşağıdaki kullanıcı komutunun niyetini (intent) verilen etiketlerden biriyle sınıflandır.",
            "Classify the intent of the following user command with one of the given labels.",
            verb, verb,  # intent names are English identifiers in the dataset; kept as-is
        )
    if name == "offenseval":
        return Task(
            name, "offenseval_tr", ["text"],
            "Aşağıdaki tweet saldırgan (hakaret içeren) bir dil içeriyor mu? Verilen etiketlerden biriyle cevap ver.",
            "Does the following tweet contain offensive language? Answer with one of the given labels.",
            {0: "saldırgan değil", 1: "saldırgan"},
            {0: "not offensive", 1: "offensive"},
        )
    if name == "xnli":
        return Task(
            name, "xnli_tr", ["premise", "hypothesis"],
            "Öncül ile hipotez arasındaki ilişkiyi verilen etiketlerden biriyle sınıflandır.",
            "Classify the relation between the premise and the hypothesis with one of the given labels.",
            {0: "gerektirme", 1: "nötr", 2: "çelişki"},
            {0: "entailment", 1: "neutral", 2: "contradiction"},
        )
    raise ValueError(name)


TASKS = ["massive", "offenseval", "xnli"]


def load_split(task: Task, split: str) -> pd.DataFrame:
    df = pd.read_parquet(DATA / f"{task.file}_{split}.parquet")
    if task.name == "massive":  # string intents -> integer ids (sorted order, stable)
        idx = {lab: i for i, lab in enumerate(_massive_labels())}
        df = df.assign(label=df["label"].map(idx).astype(int))
    return df.reset_index(drop=True)


def sample_budget(train: pd.DataFrame, budget: int, seed: int) -> pd.DataFrame:
    """Draw `budget` labelled examples, as class-balanced as possible (round-robin over a random
    class order). With 60 MASSIVE intents and budget 16, only 16 intents are covered: that is the
    real few-shot regime the study asks about. Budgets are nested: the 64-example set of a seed
    contains its 16-example set, and so on, so curves differ only by the added data."""
    rng = np.random.default_rng(seed)
    pools = {c: list(rng.permutation(g.index.to_numpy()))
             for c, g in train.groupby("label")}
    order = list(rng.permutation(sorted(pools)))
    chosen, i = [], 0
    max_budget = max(BUDGETS)
    while len(chosen) < max_budget and any(pools.values()):
        c = order[i % len(order)]
        if pools[c]:
            chosen.append(pools[c].pop())
        i += 1
    return train.loc[chosen[:budget]].reset_index(drop=True)


def eval_subset(test: pd.DataFrame, n: int = EVAL_N) -> pd.DataFrame:
    """Fixed stratified subset of the official test split (same for every method and seed)."""
    if len(test) <= n:
        return test
    frac = n / len(test)
    parts = [g.sample(max(1, round(len(g) * frac)), random_state=EVAL_SEED)
             for _, g in test.groupby("label")]
    return pd.concat(parts).sample(frac=1, random_state=EVAL_SEED).reset_index(drop=True)
