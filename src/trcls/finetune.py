"""Fine-tuning: LoRA (QLoRA) on the decoder LLM, and full fine-tuning of BERTurk.

Both use one training loop with fixed hyper-parameters (no dev-set tuning: true few-shot setting).
Every run takes the same number of optimiser steps (STEPS) whatever the budget, so the learning
curves reflect the amount of data and not the amount of training. Linear warm-up (10 %) and decay.

History: a first grid used steps = max(100, epochs x batches). Small budgets then got only 100 steps
and several runs collapsed to one class (visible in the prediction distribution, without labels):
under-training, as described by Mosbach et al. (ICLR 2021). Those runs are kept in
results/runs_v1_short_schedule as an ablation."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from .common import Timer, device

ENCODER = "dbmdz/bert-base-turkish-cased"

SETTINGS = {
    "lora": dict(lr=2e-4, batch=8, steps=400, max_length=256),
    "encoder_ft": dict(lr=3e-5, batch=16, steps=400, max_length=256),
}


def _encode(tok, task, df, max_length):
    a, b = task.pair(df)
    if task.name == "xnli" and getattr(tok, "is_decoder_only", False):
        a, b = [task.text(r) for _, r in df.iterrows()], None
    return tok(a, b, truncation=True, max_length=max_length)


def _batches(enc, labels, batch, shuffle, rng, tok):
    idx = np.arange(len(enc["input_ids"]))
    if shuffle:
        idx = rng.permutation(idx)
    for s in range(0, len(idx), batch):
        sel = idx[s : s + batch]
        feats = [{k: enc[k][i] for k in enc.keys()} for i in sel]
        out = tok.pad(feats, return_tensors="pt")
        if labels is not None:
            out["labels"] = torch.tensor(labels[sel], dtype=torch.long)
        yield out


def train_and_predict(model, tok, task, train, test, seed, cfg, timer, desc):
    rng = np.random.default_rng(seed)
    dev = next(p for p in model.parameters()).device
    enc_tr = _encode(tok, task, train, cfg["max_length"])
    y_tr = train["label"].to_numpy()
    n_steps = cfg["steps"]
    losses = []
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * n_steps), n_steps)
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    model.train()
    with timer("train"):
        step, bar = 0, tqdm(total=n_steps, desc=desc, leave=False)
        while step < n_steps:
            for batch in _batches(enc_tr, y_tr, cfg["batch"], True, rng, tok):
                batch = {k: v.to(dev) for k, v in batch.items()}
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                    loss = model(**batch).loss
                losses.append(loss.item())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1; bar.update(1)
                if step >= n_steps:
                    break
        bar.close()
    model.eval()
    enc_te = _encode(tok, task, test, cfg["max_length"])
    preds = []
    with timer("infer"), torch.no_grad():
        for batch in _batches(enc_te, None, 32, False, rng, tok):
            batch = {k: v.to(dev) for k, v in batch.items()}
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                preds.append(model(**batch).logits.float().argmax(-1).cpu().numpy())
    return np.concatenate(preds), {
        "train_steps": n_steps,
        "epochs_seen": n_steps * cfg["batch"] / len(train),
        "train_loss_first20": float(np.mean(losses[:20])),
        "train_loss_last20": float(np.mean(losses[-20:])),  # under-training check, no test labels
    }


def run_encoder(task, train, test, seed, name: str = ENCODER):
    timer = Timer()
    n_labels = len(task.labels_tr)
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=n_labels).to(device())
    pred, extra = train_and_predict(model, tok, task, train, test, seed, SETTINGS["encoder_ft"],
                                    timer, "encoder-ft")
    del model
    return pred, {**timer.report(), **extra}


def run_lora(task, train, test, seed, name: str, four_bit: bool = True, r: int = 16):
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

    from .llm import quant_config

    timer = Timer()
    n_labels = len(task.labels_tr)
    tok = AutoTokenizer.from_pretrained(name)
    tok.is_decoder_only = True
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {}
    if torch.cuda.is_available():
        kw["dtype"] = torch.bfloat16
        kw["device_map"] = {"": 0}
        if four_bit:
            kw["quantization_config"] = quant_config()
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=n_labels, **kw)
    model.config.pad_token_id = tok.pad_token_id
    if four_bit and torch.cuda.is_available():
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False})
    lora = LoraConfig(task_type=TaskType.SEQ_CLS, r=r, lora_alpha=2 * r, lora_dropout=0.05,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pred, extra = train_and_predict(model, tok, task, train, test, seed, SETTINGS["lora"],
                                    timer, "lora")
    del model
    return pred, {**timer.report(), **extra, "trainable_params": n_train, "lora_r": r}
