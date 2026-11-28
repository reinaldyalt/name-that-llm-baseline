"""Generate name-that-llm-baseline.ipynb (Kaggle Notebook version of the pipeline).

Reads /kaggle/input/name-that-llm/train.csv + test.csv, trains the TF-IDF +
LogisticRegression baseline on the full training set, validates with a
prompt-disjoint holdout, and writes submission.parquet.
"""
import json

CELLS = [
    ("markdown",
     "# Name That LLM — TF-IDF + Logistic Regression Baseline\n"
     "\n"
     "18-class authorship attribution. Method: word TF-IDF (1-2 grams) + char "
     "TF-IDF (3-5 grams) into multinomial logistic regression. Evaluated with a "
     "prompt-disjoint holdout (test prompts never appear in train, same as the "
     "hidden test set). Metric: balanced accuracy.\n"
     "\n"
     "CPU-only, runs in a few minutes."),
    ("code",
     "import os\n"
     "import pandas as pd\n"
     "from scipy.sparse import hstack\n"
     "from sklearn.feature_extraction.text import TfidfVectorizer\n"
     "from sklearn.linear_model import LogisticRegression\n"
     "from sklearn.metrics import balanced_accuracy_score\n"
     "from sklearn.model_selection import GroupShuffleSplit\n"
     "\n"
     "INPUT = \"/kaggle/input/name-that-llm\"\n"
     "train = pd.read_csv(f\"{INPUT}/train.csv\")\n"
     "test = pd.read_csv(f\"{INPUT}/test.csv\")\n"
     "print(train.shape, test.shape)\n"
     "print(train['model'].value_counts())"),
    ("code",
     "# Prompt-disjoint holdout: 15% of prompts held out, never seen in training.\n"
     "gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)\n"
     "tr_idx, va_idx = next(gss.split(train, train['model'], train['prompt_id']))\n"
     "assert not set(train.iloc[tr_idx]['prompt_id']) & set(train.iloc[va_idx]['prompt_id'])\n"
     "\n"
     "word_vec = TfidfVectorizer(analyzer='word', ngram_range=(1, 2), min_df=2,\n"
     "                          max_features=60000, sublinear_tf=True)\n"
     "char_vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=2,\n"
     "                          max_features=60000, sublinear_tf=True)\n"
     "\n"
     "def feats(vecs, texts):\n"
     "    return hstack([v.transform(texts) for v in vecs]).tocsr()\n"
     "\n"
     "xw_tr = word_vec.fit_transform(train.iloc[tr_idx]['text'])\n"
     "xc_tr = char_vec.fit_transform(train.iloc[tr_idx]['text'])\n"
     "clf = LogisticRegression(C=10.0, max_iter=1000, class_weight='balanced',\n"
     "                       solver='lbfgs')\n"
     "clf.fit(hstack([xw_tr, xc_tr]).tocsr(), train.iloc[tr_idx]['model'])\n"
     "pred_va = clf.predict(feats([word_vec, char_vec], train.iloc[va_idx]['text']))\n"
     "print('holdout balanced accuracy:',\n"
     "      round(balanced_accuracy_score(train.iloc[va_idx]['model'], pred_va), 4))\n"
     "print('chance level (1/18):', round(1 / 18, 4))"),
    ("code",
     "# Refit on the full training set and predict the hidden test set.\n"
     "word_vec = TfidfVectorizer(analyzer='word', ngram_range=(1, 2), min_df=2,\n"
     "                          max_features=60000, sublinear_tf=True)\n"
     "char_vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=2,\n"
     "                          max_features=60000, sublinear_tf=True)\n"
     "xw = word_vec.fit_transform(train['text'])\n"
     "xc = char_vec.fit_transform(train['text'])\n"
     "clf = LogisticRegression(C=10.0, max_iter=1000, class_weight='balanced',\n"
     "                       solver='lbfgs')\n"
     "clf.fit(hstack([xw, xc]).tocsr(), train['model'])\n"
     "pred = clf.predict(feats([word_vec, char_vec], test['text']))\n"
     "\n"
     "sub = pd.DataFrame({'id': test['id'], 'model': pred})\n"
     "assert len(sub) == len(test) and sub['id'].is_unique\n"
     "assert set(sub['model']) <= set(train['model'].unique())\n"
     "sub.to_parquet('submission.parquet', index=False)\n"
     "print(f'wrote submission.parquet: {len(sub)} rows')\n"
     "print(sub['model'].value_counts().to_string())"),
]

nb = {
    "cells": [
        {"cell_type": t,
         "metadata": {},
         "source": s.splitlines(keepends=True),
         **({"outputs": [], "execution_count": None} if t == "code" else {})}
        for t, s in CELLS
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"},
    },
    "nbformat": 4,
    "nbformat_minor": 4,
}

if __name__ == "__main__":
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "name-that-llm-baseline.ipynb"), "w") as f:
        json.dump(nb, f, indent=1)
    print("wrote name-that-llm-baseline.ipynb")
