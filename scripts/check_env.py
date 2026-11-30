"""First thing to run on the GPU machine: is CUDA visible, does 4-bit loading work, how fast is ICL?

    uv run python scripts/check_env.py                      # checks + 3B timing
    uv run python scripts/check_env.py --llm Qwen/Qwen2.5-7B-Instruct   # needs >= 8 GB
"""
import argparse
import time

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--llm", default="Qwen/Qwen2.5-3B-Instruct")
args = ap.parse_args()

print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("CUDA not visible: check the NVIDIA driver and that torch is the +cu126 build.")
p = torch.cuda.get_device_properties(0)
print(f"GPU: {p.name}, {p.total_memory / 1e9:.1f} GB, bf16: {torch.cuda.is_bf16_supported()}")

import bitsandbytes  # noqa: E402,F401

from trcls import data as D  # noqa: E402
from trcls.icl import LabelScorer  # noqa: E402
from trcls.llm import build_prompt, load_causal_lm  # noqa: E402

t0 = time.time()
tok, model = load_causal_lm(args.llm, four_bit=True)
print(f"loaded {args.llm} in 4-bit in {time.time() - t0:.0f}s, "
      f"GPU memory {torch.cuda.memory_allocated() / 1e9:.1f} GB")

for name in D.TASKS:
    task = D.get_task(name)
    train = D.sample_budget(D.load_split(task, "train"), 16, 0)
    test = D.eval_subset(D.load_split(task, "test"), 20)
    scorer = LabelScorer(tok, model, task)
    demos = [(task.text(r), int(r.label)) for _, r in train.iterrows()]
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    correct = 0
    for _, r in test.iterrows():
        s = scorer.scores(build_prompt(task, tok, task.text(r), demos))
        correct += int(s.argmax() == r.label)
    dt = (time.time() - t0) / len(test)
    print(f"{name:<11} 16-shot: {dt:.2f} s/input, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB, "
          f"{correct}/{len(test)} correct  -> 1000 inputs ~ {dt * 1000 / 60:.0f} min")
