# Name That LLM — Baseline

18-class authorship attribution: identify which of 18 frontier language models
wrote a given passage. Built for the Kaggle competition
[Name That LLM](https://www.kaggle.com/competitions/name-that-llm)
(sponsored by Google LLC, $50,000 prize pool — $5,000 each for places 1–10).

## Method

Word TF-IDF (1–2 grams) + character TF-IDF (3–5 grams) fed into a multinomial
logistic regression (`C=10`, balanced class weights). This follows the same
family as the official starter notebook, with a stronger regularisation setting
and a strict prompt-disjoint evaluation.

## Evaluation protocol

The hidden test set uses prompts that never appear in training, so validation
must do the same: **5-fold GroupKFold grouped by `prompt_id`**. The metric is
**balanced accuracy** (macro-averaged recall), the official competition metric.

## Results (synthetic validation data)

The repository ships with a synthetic dataset (`synthetic_data.py`) that mirrors
the official schema exactly (2,700 train rows over 150 prompts × 18 models,
360 test rows over 20 held-out prompts). It exists only to validate the
pipeline end to end — real training must use the official `train.csv` after
accepting the competition rules on Kaggle.

| Model | OOF balanced accuracy |
|---|---|
| TF-IDF + Logistic Regression (this baseline) | **1.000** (2,340 rows, 5-fold GroupKFold) |
| Chance (1/18) | 0.056 |
| Negative control (shuffled labels) | 0.060 |

**Read the 1.000 honestly:** the synthetic fingerprints (distinct openers,
closers and signature phrases per model) make the synthetic task trivially
separable — a perfect score here validates the pipeline end to end (features,
prompt-disjoint folds, no leakage: the shuffled-label control collapses to
chance), it does **not** predict the real leaderboard. For reference, the
official starter notebook scores ~0.32 on the public leaderboard; strong
public notebooks reach ~0.52–0.70. The real score is unknown until the
pipeline runs on the official `train.csv`.

## Files

- `train_baseline.py` — trains and evaluates the baseline (5-fold GroupKFold,
  confusion matrix, per-class recall, negative control).
- `make_submission.py` — trains on the full training set and writes
  `submission.parquet` (`id`, `model`) in the official format.
- `synthetic_data.py` — generates schema-identical synthetic data for
  pipeline validation.
- `name-that-llm-baseline.ipynb` — the same pipeline as a Kaggle Notebook:
  reads `/kaggle/input/name-that-llm/`, writes `submission.parquet`. CPU-only,
  runs in minutes.
- `data/` — synthetic `train.csv` / `test.csv` (replace with the official
  files after accepting the competition rules).

## Usage

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python synthetic_data.py      # regenerate synthetic data (optional)
.venv/bin/python train_baseline.py     # 5-fold prompt-disjoint evaluation
.venv/bin/python make_submission.py    # train on full data, write submission.parquet
```

## Submitting to Kaggle

1. Accept the competition rules at
   https://www.kaggle.com/competitions/name-that-llm (entry closes
   **6 Jan 2027, 23:59 UTC**; final submission **13 Jan 2027, 23:59 UTC** —
   the Kaggle API lists 14 Jan, so plan for the earlier date).
2. Upload `name-that-llm-baseline.ipynb` as a Kaggle Notebook (code competition:
   notebooks run offline on ~4,000 hidden passages, ≤ 9 hours, internet off).
3. The notebook writes `submission.parquet`; submit it from the notebook
   output. Up to 5 submissions per day, up to 2 final submissions.

## The 18 labels

`gpt-5.5`, `gpt-5.6-luna`, `gpt-5.6-sol`, `gpt-5.6-terra`, `gpt-6-astra`,
`gemini-3.1-pro-preview`, `gemini-3.6-flash`, `gemini-3.7-flash`,
`gemini-3.8-flash`, `claude-fable-5`, `claude-opus-4-6`, `claude-opus-4-8`,
`claude-opus-5`, `claude-sonnet-5`, `qwen3.8-max`, `glm-5.3`,
`glm-5.3-flash`, `kimi-k3`.

## License

MIT. Competition data is governed by the Kaggle competition rules (CC BY-SA 4.0).
