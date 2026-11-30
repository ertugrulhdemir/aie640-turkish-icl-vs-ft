"""Cheapest baseline: frozen multilingual sentence embeddings + logistic regression."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

from .common import Timer, device

EMBED_MODEL = "intfloat/multilingual-e5-base"


class Embedder:
    """Mean-pooled, L2-normalised embeddings (E5 convention: 'query: ' prefix)."""

    def __init__(self, name: str = EMBED_MODEL, batch_size: int = 64, max_length: int = 128):
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(device()).eval()
        if device().type == "cuda":
            self.model.half()
        self.bs, self.max_length = batch_size, max_length
        self.prefix = "query: " if "e5" in name.lower() else ""

    @torch.no_grad()
    def __call__(self, texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), self.bs):
            batch = [self.prefix + t for t in texts[i : i + self.bs]]
            enc = self.tok(batch, padding=True, truncation=True, max_length=self.max_length,
                           return_tensors="pt").to(device())
            h = self.model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
            emb = (h * m).sum(1) / m.sum(1).clamp(min=1)
            out.append(F.normalize(emb.float(), dim=-1).cpu().numpy())
        return np.concatenate(out)


def features(emb: Embedder, a: list[str], b: list[str] | None) -> np.ndarray:
    """Single texts: the embedding. Pairs (NLI): [u, v, |u - v|, u * v] (Sentence-BERT)."""
    u = emb(a)
    if b is None:
        return u
    v = emb(b)
    return np.hstack([u, v, np.abs(u - v), u * v])


def run(task, train, test, seed: int, embedder: Embedder | None = None) -> tuple[np.ndarray, dict]:
    timer = Timer()
    emb = embedder or Embedder()
    with timer("train"):
        x_tr = features(emb, *task.pair(train))
        # Standardise first: e5 embeddings are unit-length, so with raw features C=1 shrinks the
        # weights to ~0 and the intercept decides (classes with 2 examples win everywhere).
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(C=1.0, max_iter=2000, random_state=seed))
        clf.fit(x_tr, train["label"].to_numpy())
    with timer("infer"):
        x_te = features(emb, *task.pair(test))
        pred = clf.predict(x_te)
    return pred, timer.report()
