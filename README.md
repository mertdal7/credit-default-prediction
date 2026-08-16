# Credit Default Prediction

Predicting whether a borrower will experience serious delinquency within 2 years, using the
[Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit) dataset (150,000 labeled records).

Built as an end-to-end learning project: data cleaning → EDA → baseline model → tree-based models →
threshold/precision-recall analysis → hyperparameter tuning → SHAP interpretability. The full writeup,
including the reasoning behind each decision, is in **[reports/REPORT.md](reports/REPORT.md)**.

## Highlights

- **Best model:** tuned HistGradientBoosting, AUC 0.870, Average Precision 0.404 on a held-out validation
  split (the provided "test" file is unlabeled, so it's not usable for scoring — see the report for why).
- **A real data-quality bug found and fixed mid-project:** `DebtRatio` looked like a normal skewed feature
  at first glance, but turned out to be two different populations mixed into one column (rows with
  missing/zero income had ratios computed against a near-zero denominator, producing values in the
  thousands). Diagnosed via a mean-vs-median sanity check, fixed by winsorizing against only the reliable
  subgroup. Full story in the report's data-cleaning section.
- **SHAP interpretability surfaced a concrete model limitation:** a borrower with genuine past delinquency
  who did *not* default was confidently flagged as high-risk, because the model has no way to represent
  recency — "delinquent 2 years ago, clean since" looks identical to "delinquent last month" if the raw
  counts match.

## Project structure

```
.
├── data/
│   ├── raw/            # original Kaggle files
│   └── processed/       # cleaned train/test CSVs (src/clean_data.py output)
├── src/
│   ├── clean_data.py     # cleaning + winsorizing, with documented rationale
│   ├── eda.py             # distribution / correlation / target-balance plots
│   ├── train_baseline.py  # logistic regression baseline
│   ├── train_trees.py     # Random Forest + HistGradientBoosting
│   ├── roc_pr_curves.py   # ROC / PR curves, threshold tradeoff analysis
│   ├── tune_hgb.py        # cross-validated hyperparameter search
│   └── shap_analysis.py   # global + local SHAP interpretability
├── reports/
│   ├── figures/          # all generated plots
│   ├── best_model_hgb_tuned.joblib
│   └── REPORT.md          # full writeup
└── requirements.txt
```

## Reproducing this

```bash
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt

# run in order:
./.venv/bin/python src/clean_data.py
./.venv/bin/python src/eda.py
./.venv/bin/python src/train_baseline.py
./.venv/bin/python src/train_trees.py
./.venv/bin/python src/roc_pr_curves.py
./.venv/bin/python src/tune_hgb.py
./.venv/bin/python src/shap_analysis.py
```

## Data

`data/raw/cs-training.csv` is labeled and used for all training/validation (via an 80/20 stratified split).
`data/raw/cs-test.csv` is Kaggle's original unscored competition holdout — its target column is 100%
missing, so it's included for completeness but never used for evaluation.

## License

MIT — see [LICENSE](LICENSE).
