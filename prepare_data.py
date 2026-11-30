"""Download the three Turkish datasets and save them as parquet under data/.

Run once:  pip install -U datasets pandas pyarrow
           python prepare_data.py
"""
import re
from pathlib import Path

import pandas as pd
from datasets import load_dataset

OUT = Path(__file__).parent / "data"
OUT.mkdir(exist_ok=True)

# name -> (hub id, config, text columns, label column)
SOURCES = {
    # Intent classification, 60 classes (MASSIVE tr-TR, via the MTEB parquet/json copy)
    "massive_tr":  ("mteb/amazon_massive_intent", "tr", ["text"], "label"),
    # Offensive language, 2 classes (OffensEval-TR 2020; this copy has a dev split carved from train)
    "offenseval_tr": ("stefan-it/offenseval2020_tr", None, None, None),
    # NLI, 3 classes (XNLI Turkish)
    "xnli_tr":     ("facebook/xnli", "tr", ["premise", "hypothesis"], "label"),
}

def split_fasttext_label(df):
    """This copy stores rows as '__label__NOT <tweet>'; split into text + label (0=NOT, 1=OFF)."""
    parts = df["text"].str.extract(r"^__label__(NOT|OFF)\s+(.*)$", flags=re.S)
    assert parts[0].notna().all(), "unexpected row format in OffensEval"
    return pd.DataFrame({"text": parts[1], "label": (parts[0] == "OFF").astype(int),
                         "label_text": parts[0]})


for name, (hub_id, config, text_cols, label_col) in SOURCES.items():
    ds = load_dataset(hub_id, config) if config else load_dataset(hub_id)
    print(f"\n== {name} ({hub_id}) ==")
    for split, part in ds.items():
        df = part.to_pandas()
        if name == "offenseval_tr":
            df = split_fasttext_label(df)
        print(f"  {split:<11} {len(df):>7} rows  columns={list(df.columns)}")
        df.to_parquet(OUT / f"{name}_{split}.parquet", index=False)

print(f"\nSaved to {OUT.resolve()}")
