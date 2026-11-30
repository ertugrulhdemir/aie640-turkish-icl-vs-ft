"""Loading the decoder LLM (optionally 4-bit) and building classification prompts."""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

DEFAULT_LLM = "Qwen/Qwen2.5-3B-Instruct"   # plan B of the proposal: 7B does not fit a 6 GB GPU
MAX_DEMO_CHARS = 300                       # long tweets/premises are cut in demonstrations


def quant_config() -> BitsAndBytesConfig:
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_use_double_quant=True,
                              bnb_4bit_compute_dtype=torch.bfloat16)


def load_causal_lm(name: str, four_bit: bool):
    tok = AutoTokenizer.from_pretrained(name)
    kw = {"dtype": torch.bfloat16} if torch.cuda.is_available() else {}
    if four_bit and torch.cuda.is_available():
        kw["quantization_config"] = quant_config()
    model = AutoModelForCausalLM.from_pretrained(name, device_map="auto" if torch.cuda.is_available()
                                                 else None, **kw).eval()
    return tok, model


def end_token_id(tok) -> int:
    """Token that closes an assistant answer; scoring it stops 'saldırgan' from matching as a prefix
    of 'saldırgan değil'."""
    tid = tok.convert_tokens_to_ids("<|im_end|>")
    if tid is None or tid == tok.unk_token_id:
        tid = tok.eos_token_id
    return tid


def build_prompt(task, tok, query: str, demos: list[tuple[str, int]], lang: str = "tr") -> str:
    labels = task.labels_tr if lang == "tr" else task.labels_en
    instr = task.instruction_tr if lang == "tr" else task.instruction_en
    w_labels, w_text, w_label = (("Etiketler", "Metin", "Etiket") if lang == "tr"
                                 else ("Labels", "Text", "Label"))
    parts = [instr, f"{w_labels}: " + ", ".join(labels[i] for i in sorted(labels))]
    for text, y in demos:
        t = text if len(text) <= MAX_DEMO_CHARS else text[:MAX_DEMO_CHARS] + "…"
        parts.append(f"{w_text}: {t}\n{w_label}: {labels[y]}")
    parts.append(f"{w_text}: {query}\n{w_label}:")
    messages = [{"role": "user", "content": "\n\n".join(parts)}]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
