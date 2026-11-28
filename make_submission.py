"""Train on the full training set and write submission.parquet.

Output format (official): one row per id in test.csv, columns `id`, `model`,
where `model` is one of the 18 candidate labels, spelled exactly.

Usage:
    python make_submission.py [--data-dir data] [--out submission.parquet]
"""

import argparse
import os

import pandas as pd

from train_baseline import BaselineModel

MODELS = sorted([
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash",
    "gemini-3.8-flash",
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
    "claude-sonnet-5",
    "qwen3.8-max",
    "glm-5.3", "glm-5.3-flash",
    "kimi-k3",
])


def main(data_dir, out_path):
    train = pd.read_csv(os.path.join(data_dir, "train.csv"))
    test = pd.read_csv(os.path.join(data_dir, "test.csv"))
    assert list(test.columns) == ["id", "text"], test.columns

    model = BaselineModel().fit(train["text"].values, train["model"].values)
    pred = model.predict(test["text"].values)

    sub = pd.DataFrame({"id": test["id"], "model": pred})
    assert len(sub) == len(test) and sub["id"].is_unique
    assert set(sub["model"]) <= set(MODELS), set(sub["model"]) - set(MODELS)
    assert sub["model"].notna().all()

    sub.to_parquet(out_path, index=False)
    # Round-trip check: the file Kaggle will read must parse back identically.
    back = pd.read_parquet(out_path)
    assert list(back.columns) == ["id", "model"] and len(back) == len(test)
    print(f"wrote {out_path}: {len(back)} rows, "
          f"{back['model'].nunique()} distinct labels predicted")
    print(back["model"].value_counts().to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="submission.parquet")
    args = ap.parse_args()
    main(args.data_dir, args.out)
