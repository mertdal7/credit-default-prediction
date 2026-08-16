"""Hyperparameter tuning for HistGradientBoosting via randomized search + CV.

We tune on Average Precision (not ROC-AUC) since we established earlier that
AP is the more honest metric for this imbalanced problem -- but we report
both at the end so the number stays comparable to the earlier baselines.
"""
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)

train = pd.read_csv("data/processed/cs-training-clean.csv", index_col=0)
X = train.drop(columns=["SeriousDlqin2yrs"])
y = train["SeriousDlqin2yrs"]

# Hold out a final validation set that the search never sees, so the tuned
# score isn't optimistic from being selected on the same data it's judged on.
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

param_dist = {
    "max_iter": randint(100, 500),
    "learning_rate": uniform(0.01, 0.19),       # 0.01 - 0.20
    "max_depth": randint(3, 12),
    "max_leaf_nodes": randint(15, 63),
    "min_samples_leaf": randint(10, 100),
    "l2_regularization": uniform(0.0, 1.0),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

search = RandomizedSearchCV(
    estimator=HistGradientBoostingClassifier(class_weight="balanced", random_state=42),
    param_distributions=param_dist,
    n_iter=40,
    scoring="average_precision",
    cv=cv,
    n_jobs=-1,
    random_state=42,
    verbose=1,
)
search.fit(X_train, y_train)

print("\nBest CV average precision:", search.best_score_)
print("Best params:")
for k, v in search.best_params_.items():
    print(f"  {k}: {v}")

best_model = search.best_estimator_
val_proba = best_model.predict_proba(X_val)[:, 1]

print("\n=== Held-out validation (never seen by search) ===")
print(f"AUC: {roc_auc_score(y_val, val_proba):.4f}")
print(f"Average Precision: {average_precision_score(y_val, val_proba):.4f}")

print("\n=== Comparison ===")
print("Default HistGradientBoosting: AUC 0.8695")
print(f"Tuned HistGradientBoosting:   AUC {roc_auc_score(y_val, val_proba):.4f}")

import joblib
joblib.dump(best_model, "reports/best_model_hgb_tuned.joblib")
print("\nSaved tuned model to reports/best_model_hgb_tuned.joblib")
