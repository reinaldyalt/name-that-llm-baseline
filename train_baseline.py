"""Baseline classifier for Name That LLM (Kaggle, 18-class authorship attribution).

Method: word TF-IDF (1-2 grams) + character TF-IDF (3-5 grams) -> Logistic
Regression (multinomial, balanced class weights). This mirrors the official
starter notebook's approach (word + char TF-IDF into LogisticRegression) with
a stronger regularisation setting and a proper prompt-disjoint evaluation.

Evaluation: 5-fold GroupKFold grouped by prompt_id, so no prompt appears in
both train and validation -- the same protocol the hidden test set enforces
(test prompts never appear in train). Metric: balanced accuracy
(macro-averaged recall), the official competition metric.

Controls:
  * negative control -- labels shuffled: balanced accuracy must collapse to
    ~1/18 (chance), proving the score comes from real signal, not leakage.
  * leakage check -- assert no prompt_id overlap between any train/val fold.

Usage:
    python train_baseline.py [--data-dir data] [--out-dir runs/baseline]
Reads train.csv, writes metrics.json, confusion_matrix.csv, per_class.csv.
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer  # noqa: F401  (kept for clarity)


def build_features():
    word = TfidfVectorizer(
        analyzer="word", ngram_range=(1, 2), min_df=2, max_features=60000,
        sublinear_tf=True,
    )
    char = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=60000,
        sublinear_tf=True,
    )
    return word, char


class BaselineModel:
    def __init__(self):
        self.word_vec, self.char_vec = build_features()
        self.clf = LogisticRegression(
            C=10.0, max_iter=1000, class_weight="balanced",
            solver="lbfgs",
        )
        self.classes_ = None

    def fit(self, texts, y):
        xw = self.word_vec.fit_transform(texts)
        xc = self.char_vec.fit_transform(texts)
        self.clf.fit(hstack([xw, xc]).tocsr(), y)
        self.classes_ = list(self.clf.classes_)
        return self

    def predict(self, texts):
        xw = self.word_vec.transform(texts)
        xc = self.char_vec.transform(texts)
        return self.clf.predict(hstack([xw, xc]).tocsr())


def evaluate(train_csv, out_dir, seed=42):
    df = pd.read_csv(train_csv)
    assert list(df.columns) == ["id", "prompt_id", "text", "model"], df.columns
    assert df["model"].nunique() == 18, df["model"].unique()
    assert df["text"].str.split().str.len().min() >= 40

    X = df["text"].values
    y = df["model"].values
    groups = df["prompt_id"].values

    gkf = GroupKFold(n_splits=5)
    fold_scores, oof_pred = [], np.empty(len(df), dtype=object)
    t0 = time.time()
    for fold, (tr, va) in enumerate(gkf.split(X, y, groups)):
        # Leakage check: no prompt in both sides.
        assert not set(groups[tr]) & set(groups[va])
        model = BaselineModel().fit(X[tr], y[tr])
        pred = model.predict(X[va])
        oof_pred[va] = pred
        score = balanced_accuracy_score(y[va], pred)
        fold_scores.append(score)
        print(f"fold {fold}: balanced accuracy = {score:.4f} "
              f"(n_val={len(va)}, prompts={len(set(groups[va]))})")

    oof_score = balanced_accuracy_score(y, oof_pred)
    print(f"\nOOF balanced accuracy: {oof_score:.4f} "
          f"(mean fold {np.mean(fold_scores):.4f} +- {np.std(fold_scores):.4f})")
    print(f"chance level (1/18): {1 / 18:.4f} | runtime: {time.time() - t0:.1f}s")

    # Negative control: shuffled labels, same folds.
    rng = np.random.RandomState(seed)
    y_shuf = rng.permutation(y)
    shuf_scores = []
    for tr, va in gkf.split(X, y_shuf, groups):
        m = BaselineModel().fit(X[tr], y_shuf[tr])
        shuf_scores.append(balanced_accuracy_score(y_shuf[va], m.predict(X[va])))
    print(f"negative control (shuffled labels): "
          f"mean balanced accuracy = {np.mean(shuf_scores):.4f}")

    classes = sorted(df["model"].unique())
    cm = confusion_matrix(y, oof_pred, labels=classes)
    per_class = []
    for i, c in enumerate(classes):
        per_class.append({
            "model": c,
            "recall": float(cm[i, i] / cm[i].sum()),
            "support": int(cm[i].sum()),
            "most_confused_with": classes[int(np.argmax(
                [cm[i, j] if j != i else -1 for j in range(len(classes))]))],
        })
    per_class.sort(key=lambda r: r["recall"])

    os.makedirs(out_dir, exist_ok=True)
    metrics = {
        "metric": "balanced_accuracy",
        "oof_balanced_accuracy": float(oof_score),
        "fold_scores": [float(s) for s in fold_scores],
        "fold_mean": float(np.mean(fold_scores)),
        "fold_std": float(np.std(fold_scores)),
        "chance_level": 1 / 18,
        "negative_control_shuffled_mean": float(np.mean(shuf_scores)),
        "n_train": int(len(df)),
        "n_prompts": int(df["prompt_id"].nunique()),
        "n_classes": 18,
        "protocol": "5-fold GroupKFold by prompt_id (prompt-disjoint)",
        "model": "word TF-IDF (1-2g) + char TF-IDF (3-5g) -> LogisticRegression C=10, balanced",
        "runtime_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(
        os.path.join(out_dir, "confusion_matrix.csv"))
    pd.DataFrame(per_class).to_csv(
        os.path.join(out_dir, "per_class.csv"), index=False)
    print(f"\nwrote {out_dir}/metrics.json, confusion_matrix.csv, per_class.csv")
    print("worst 5 classes by recall:")
    for r in per_class[:5]:
        print(f"  {r['model']:<24} recall {r['recall']:.3f} "
              f"(confused with {r['most_confused_with']})")
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default="runs/baseline")
    args = ap.parse_args()
    evaluate(os.path.join(args.data_dir, "train.csv"), args.out_dir)
