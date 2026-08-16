# Credit Default Prediction — Project Report

**Dataset:** [Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit) (Kaggle) — predicting whether a
borrower will experience serious delinquency (`SeriousDlqin2yrs`) within 2 years, from 150,000 labeled
training records and 10 financial/demographic features.

**Goal:** educational — practice a full ML workflow end to end (cleaning → EDA → modeling → evaluation →
interpretability), and document the reasoning behind each decision, not just the code.

---

## 1. Data

| File | Rows | Notes |
|---|---|---|
| `data/raw/cs-training.csv` | 150,000 | Labeled — used for all training/validation |
| `data/raw/cs-test.csv` | 101,503 | **Target is 100% missing** — this is Kaggle's unscored competition holdout, not usable for evaluation |
| `data/raw/Data Dictionary.xls` | — | Column definitions |

Target balance: **93.3% no-default / 6.7% default** — a meaningfully imbalanced problem, which shaped every
metric choice downstream.

## 2. Data quality issues & cleaning decisions

| Issue | Decision | Why |
|---|---|---|
| 1 row with `age == 0` | Dropped | Physically invalid, negligible row count |
| `96`/`98` codes in the three "days past due" columns (269 rows) | **Capped at 20, not imputed/dropped** | These rows have a **54.6% default rate** vs. 6.7% overall — the codes carry real signal (likely a top-coded "very delinquent" bucket), so discarding them would have thrown away the strongest signal in the dataset |
| `MonthlyIncome` missing (19.8%) | Median imputation + `MonthlyIncome_was_missing` flag | Missingness itself may be informative, so it's preserved as a feature rather than silently imputed away |
| `NumberOfDependents` missing (2.6%) | Filled with 0 + `NumberOfDependents_was_missing` flag | Same reasoning |
| Extreme outliers in `RevolvingUtilizationOfUnsecuredLines` (max 50,708) | Winsorized at the 99.5th percentile | Caps influence of clearly erroneous/extreme values without discarding rows |
| `DebtRatio` contamination (max 329,664) | **Winsorize cap fit only on the "reliable" subgroup** (income known and > 0), then applied to the whole column | See below — this wasn't a simple outlier problem |

**`DebtRatio` deep dive.** A first pass winsorized `DebtRatio` at the 99.5th percentile of the whole column
(cap ≈ 6,186) — but even after that, the mean (325) was still ~900x the median (0.37), which is not normal
skew, it's a sign of two different populations mixed into one column. Splitting by `MonthlyIncome` status
confirmed it: rows with **missing** income had median `DebtRatio` 1,159 (vs. 0.30 for rows with known
income), and rows with income reported as exactly **0** showed the identical signature (median 930) — both
consistent with the ratio having been computed against a ~0/missing denominator rather than real income.
The fix: compute the winsorize cap only from the reliable subgroup (`MonthlyIncome` known **and** > 0),
giving a cap of **15.8** instead of 6,186, then apply that single cap to every row. Post-fix, `DebtRatio`
mean is 3.37 vs. median 0.37 (~9x) — still right-skewed as a real financial ratio should be, but no longer
implausible. This mattered downstream: `DebtRatio` and `MonthlyIncome_was_missing` had been getting outsized
SHAP influence purely from the contamination (see §6).

Full logic: [`src/clean_data.py`](../src/clean_data.py).

## 3. EDA — key findings

- **Correlation with target**: `RevolvingUtilizationOfUnsecuredLines` (0.28) and the three past-due-count
  columns (0.17–0.24) dominate; `age` is negatively correlated (-0.12); income/debt ratio are weak.
- The three past-due columns are highly correlated **with each other** (0.74–0.86) — a multicollinearity
  note relevant for linear models, less so for trees.
- `MonthlyIncome_was_missing` correlates 0.90 with `DebtRatio` post-cleaning — expected, since 88% of
  missing-income rows get clipped to the same winsorize cap (see §2). This makes `DebtRatio` almost
  redundant with the missingness flag for that subgroup; it no longer carries much extra gradation there.
- **Default rate by age** drops monotonically: ~11% for 18–25 year-olds down to ~2% for 75+.

Figures: [`reports/figures/correlation_heatmap.png`](figures/correlation_heatmap.png),
[`default_rate_by_age.png`](figures/default_rate_by_age.png),
[`feature_by_target.png`](figures/feature_by_target.png).

## 4. Modeling

Validation methodology: `cs-test.csv` has no usable labels, so all evaluation uses an 80/20
stratified train/validation split of `cs-training.csv`.

| Model | Validation AUC | Average Precision |
|---|---|---|
| Logistic Regression (baseline, `class_weight="balanced"`) | 0.8570 | 0.375 |
| Random Forest | 0.8676 | 0.394 |
| HistGradientBoosting (default params) | 0.8692 | 0.401 |
| HistGradientBoosting (tuned, 5-fold CV × 40 candidates) | 0.8699 | 0.404 |

**Takeaway:** trees beat the linear baseline by a modest ~1.3 AUC points — most of the signal in this
dataset is fairly monotonic/linear (utilization + past-due counts), so extra model complexity has limited
room to help. **Hyperparameter tuning moved the needle almost not at all** (0.8692 → 0.8699): scikit-learn's
defaults were already close to optimal for this feature set. The practical lesson is that further gains
here would have to come from better features, not more tuning.

*(These numbers are after fixing the `DebtRatio` contamination described in §2 — the fix barely moved
overall performance, since `DebtRatio` was never a top predictor, but it did clean up the interpretability
story; see §6.)*

Scripts: [`src/train_baseline.py`](../src/train_baseline.py), [`src/train_trees.py`](../src/train_trees.py),
[`src/tune_hgb.py`](../src/tune_hgb.py).

## 5. Threshold / precision-recall trade-off

ROC-AUC looks nearly identical across all three models (0.86–0.87) — but ROC is a misleadingly flattering
metric here because 93% of the data is the negative class. **Average Precision (area under the PR curve)
is the more honest comparison** for a rare-event problem like this, and it separates the models more
clearly (0.375 → 0.404).

At the default 0.5 threshold, HistGradientBoosting gets recall 0.78 / precision 0.22 on defaults — it
over-flags, by design (`class_weight="balanced"`). Sweeping the threshold shows the best-F1 operating point
is **0.776**, giving precision 0.409 / recall 0.503 / F1 0.451 — a more balanced trade-off. In a real
underwriting setting, though, the threshold should be set from the actual $ cost of a missed default vs. a
false decline, not from F1 alone.

Figures: [`roc_curves.png`](figures/roc_curves.png), [`pr_curves.png`](figures/pr_curves.png),
[`threshold_tradeoff.png`](figures/threshold_tradeoff.png).

## 6. Interpretability (SHAP)

Global (beeswarm) plot confirms the feature ranking from earlier steps but adds direction: high utilization,
any nonzero late-payment history, and youth all push risk up; the past-due features behave almost as
binary switches — near-zero effect at 0, then a large jump for any nonzero count. `DebtRatio` and
`MonthlyIncome_was_missing` now sit near the bottom of the ranking with a visibly tighter SHAP spread than
before the §2 fix — confirming those two features had been getting inflated importance purely from the
`DebtRatio` contamination, not real signal.

The most useful finding came from a **false-positive case study**: a borrower with real past delinquency
(90/60-89/30-59-day lates all nonzero) who did *not* default was flagged with 98% predicted probability.
SHAP showed the model relied almost entirely on raw historical counts, which have **no sense of recency or
trend** — "delinquent 2 years ago, clean since" is indistinguishable from "delinquent last month" if the
counts match. This is a concrete, evidence-backed direction for future feature engineering (e.g.,
recency-weighted or most-recent-N-months versions of the past-due counts).

Figures: [`shap_summary.png`](figures/shap_summary.png),
[`shap_waterfall_true_positive.png`](figures/shap_waterfall_true_positive.png),
[`shap_waterfall_false_positive.png`](figures/shap_waterfall_false_positive.png).

## 7. Limitations & ideas for future work

- **No recency information** in the past-due features — the single biggest limitation surfaced by SHAP.
- The `DebtRatio` fix solves the contamination problem but at a cost: 88% of missing-income rows now sit at
  the exact same winsorize cap, so `DebtRatio` is close to a duplicate of `MonthlyIncome_was_missing` for
  that subgroup (correlation 0.90) rather than carrying independent information. A cleaner long-term fix
  would be a proper income-imputation model instead of a shared cap.
- `NumberOfOpenCreditLinesAndLoans` has a mildly counterintuitive positive relationship with risk — worth
  a deeper look (could be genuine overextension signal, or a spurious correlation, e.g. with age or income).
- `cs-test.csv` was never used for scoring since it's unlabeled; a natural extension would be generating a
  Kaggle-style submission file from it purely as an exercise.
- Only one 80/20 split was used for final numbers; a full k-fold CV would show how stable these AUC/AP
  figures actually are.
- No feature engineering was attempted (interaction terms, income-to-debt ratios, etc.) — the modeling
  section's conclusion is that this, not more tuning, is where remaining gains likely live.

## 8. Project structure

```
deneme/
├── data/
│   ├── raw/            # original files, untouched
│   └── processed/      # cleaned train/test CSVs (src/clean_data.py output)
├── src/
│   ├── clean_data.py
│   ├── eda.py
│   ├── train_baseline.py
│   ├── train_trees.py
│   ├── roc_pr_curves.py
│   ├── tune_hgb.py
│   └── shap_analysis.py
├── reports/
│   ├── figures/         # all plots referenced above
│   ├── best_model_hgb_tuned.joblib
│   └── REPORT.md         # this file
└── .venv/                # project virtual environment
```

To reproduce: `./.venv/bin/python src/<script>.py`, run in the order listed in `src/` above.
