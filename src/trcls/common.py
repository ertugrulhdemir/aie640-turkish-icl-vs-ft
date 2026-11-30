"""Metrics, timing and seeding shared by all methods."""
from __future__ import annotations

import random
import time
from contextlib import contextmanager

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def scores(y_true, y_pred, n_labels: int) -> dict:
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro",
                                   labels=list(range(n_labels)), zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


class Timer:
    """Wall-clock seconds with CUDA synchronisation, plus peak GPU memory."""

    def __init__(self):
        self.seconds: dict[str, float] = {}

    @contextmanager
    def __call__(self, name: str):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        yield
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.seconds[name] = self.seconds.get(name, 0.0) + time.perf_counter() - t0

    def report(self) -> dict:
        out = {f"{k}_seconds": v for k, v in self.seconds.items()}
        if torch.cuda.is_available():
            out["peak_gpu_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
        return out


def reset_peak_memory() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
