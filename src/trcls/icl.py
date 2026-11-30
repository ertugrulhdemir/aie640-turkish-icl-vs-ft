"""In-context learning scored by label likelihood (no free-text parsing, no invalid answers).

For each test input the prompt is run once; every candidate label (followed by the end-of-answer
token) is then scored on the cached prompt, and the label with the highest mean token
log-probability wins."""
from __future__ import annotations

import copy

import numpy as np
import torch
from tqdm import tqdm

from .common import Timer, device
from .llm import build_prompt, end_token_id

N_DEMOS = 16  # demonstrations shown in the prompt (all of them when the budget is 16)


class LabelScorer:
    def __init__(self, tok, model, task, lang: str = "tr", label_chunk: int = 16):
        self.tok, self.model, self.task, self.lang = tok, model, task, lang
        labels = task.labels_tr if lang == "tr" else task.labels_en
        end = end_token_id(tok)
        self.label_ids = [tok(labels[i], add_special_tokens=False)["input_ids"] + [end]
                          for i in sorted(labels)]
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else end
        self.chunk = label_chunk

    @torch.no_grad()
    def scores(self, prompt: str) -> np.ndarray:
        dev = self.model.device if hasattr(self.model, "device") else device()
        ids = self.tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
        out = self.model(input_ids=ids, use_cache=True)
        first_logp = torch.log_softmax(out.logits[0, -1].float(), dim=-1)
        result = np.empty(len(self.label_ids))
        for s in range(0, len(self.label_ids), self.chunk):
            group = self.label_ids[s : s + self.chunk]
            longest = max(len(g) for g in group)
            total = torch.tensor([first_logp[g[0]].item() for g in group], dtype=torch.float64)
            if longest > 1:
                # feed tokens 0..T-2 of every label on top of a copy of the prompt cache;
                # right padding is harmless because it only follows real tokens (causal mask)
                inp = torch.full((len(group), longest - 1), self.pad, dtype=torch.long, device=dev)
                for r, g in enumerate(group):
                    inp[r, : len(g) - 1] = torch.tensor(g[:-1], device=dev)
                cache = copy.deepcopy(out.past_key_values)
                cache.batch_repeat_interleave(len(group))
                logp = torch.log_softmax(
                    self.model(input_ids=inp, past_key_values=cache, use_cache=True)
                    .logits.float(), dim=-1)
                for r, g in enumerate(group):
                    for j in range(1, len(g)):
                        total[r] += logp[r, j - 1, g[j]].item()
            lengths = torch.tensor([len(g) for g in group], dtype=torch.float64)
            result[s : s + len(group)] = (total / lengths).numpy()
        return result


def select_demos(train, query_emb, pool_emb, strategy: str, rng) -> list[int]:
    """Indices into `train`. random: one fixed random set per run; similar: the most similar pool
    examples to the query (cosine), most similar placed last (closest to the query)."""
    n = min(N_DEMOS, len(train))
    if n == 0:
        return []
    if strategy == "random":
        return list(rng.permutation(len(train))[:n])
    sims = pool_emb @ query_emb
    top = np.argsort(-sims)[:n]
    return list(top[::-1])


def run(task, train, test, seed: int, tok, model, strategy: str = "random", lang: str = "tr",
        embedder=None, label_chunk: int = 16) -> tuple[np.ndarray, dict]:
    timer = Timer()
    scorer = LabelScorer(tok, model, task, lang, label_chunk)
    fmt = task.text if lang == "tr" else task.text_en
    tr_texts = [fmt(r) for _, r in train.iterrows()]
    tr_labels = train["label"].to_numpy()
    te_texts = [fmt(r) for _, r in test.iterrows()]
    rng = np.random.default_rng(seed)
    fixed = select_demos(train, None, None, "random", rng) if strategy == "random" else None
    with timer("prep"):
        if strategy == "similar" and len(train):
            pool_emb = embedder(tr_texts)
            q_emb = embedder(te_texts)
    preds, all_scores = [], []
    with timer("infer"):
        for i, q in enumerate(tqdm(te_texts, desc=f"icl-{strategy}", leave=False)):
            if strategy == "similar" and len(train):
                idx = select_demos(train, q_emb[i], pool_emb, "similar", rng)
            else:
                idx = fixed or []
            demos = [(tr_texts[j], int(tr_labels[j])) for j in idx]
            sc = scorer.scores(build_prompt(task, tok, q, demos, lang))
            all_scores.append(sc)
            preds.append(int(np.argmax(sc)))
    return np.array(preds), {**timer.report(), "label_scores": np.vstack(all_scores)}


def batch_calibrate(scores: np.ndarray) -> np.ndarray:
    """Batch calibration (Zhou et al., ICLR 2024): subtract each label's mean log-probability over
    the evaluation batch, removing the model's prior preference for some labels. Uses only the
    unlabelled test inputs and needs no extra forward pass."""
    logp = scores - np.logaddexp.reduce(scores, axis=1, keepdims=True)  # normalise per input
    return (logp - logp.mean(axis=0, keepdims=True)).argmax(axis=1)
