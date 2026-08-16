"""ROC and Precision-Recall curves comparing all three models."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    PrecisionRecallDisplay,
    RocCurveDisplay,
    average_precision_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

train = pd.read_csv("data/processed/cs-training-clean.csv", index_col=0)
X = train.drop(columns=["SeriousDlqin2yrs"])
y = train["SeriousDlqin2yrs"]

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

logreg = LogisticRegression(max_iter=1000, class_weight="balanced")
logreg.fit(X_train_scaled, y_train)

rf = RandomForestClassifier(
    n_estimators=300, max_depth=10, min_samples_leaf=20,
    class_weight="balanced", n_jobs=-1, random_state=42,
)
rf.fit(X_train, y_train)

hgb = HistGradientBoostingClassifier(
    max_iter=300, learning_rate=0.05, max_depth=6,
    class_weight="balanced", random_state=42,
)
hgb.fit(X_train, y_train)

probas = {
    "LogisticRegression": logreg.predict_proba(X_val_scaled)[:, 1],
    "RandomForest": rf.predict_proba(X_val)[:, 1],
    "HistGradientBoosting": hgb.predict_proba(X_val)[:, 1],
}

# ROC curves
fig, ax = plt.subplots(figsize=(6, 6))
for name, proba in probas.items():
    RocCurveDisplay.from_predictions(y_val, proba, name=name, ax=ax)
ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
ax.set_title("ROC Curves")
ax.legend()
fig.tight_layout()
fig.savefig("reports/figures/roc_curves.png", dpi=120)

# Precision-Recall curves
fig, ax = plt.subplots(figsize=(6, 6))
for name, proba in probas.items():
    ap = average_precision_score(y_val, proba)
    PrecisionRecallDisplay.from_predictions(y_val, proba, name=f"{name} (AP={ap:.3f})", ax=ax)
baseline_rate = y_val.mean()
ax.axhline(baseline_rate, linestyle="--", color="gray", label=f"Chance (base rate={baseline_rate:.3f})")
ax.set_title("Precision-Recall Curves")
ax.legend()
fig.tight_layout()
fig.savefig("reports/figures/pr_curves.png", dpi=120)

# Precision/recall/F1 vs threshold for the best model (HistGradientBoosting)
from sklearn.metrics import precision_recall_curve

precision, recall, thresholds = precision_recall_curve(y_val, probas["HistGradientBoosting"])
f1 = 2 * precision * recall / (precision + recall + 1e-9)

fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(thresholds, precision[:-1], label="Precision")
ax.plot(thresholds, recall[:-1], label="Recall")
ax.plot(thresholds, f1[:-1], label="F1")
best_f1_idx = f1[:-1].argmax()
ax.axvline(thresholds[best_f1_idx], linestyle="--", color="gray",
           label=f"Best F1 threshold={thresholds[best_f1_idx]:.3f}")
ax.set_xlabel("Decision threshold")
ax.set_ylabel("Score")
ax.set_title("HistGradientBoosting: Precision/Recall/F1 vs Threshold")
ax.legend()
fig.tight_layout()
fig.savefig("reports/figures/threshold_tradeoff.png", dpi=120)

print("Saved: roc_curves.png, pr_curves.png, threshold_tradeoff.png")
print(f"\nBest F1 threshold: {thresholds[best_f1_idx]:.3f}")
print(f"At that threshold -> Precision: {precision[best_f1_idx]:.3f}, Recall: {recall[best_f1_idx]:.3f}, F1: {f1[best_f1_idx]:.3f}")
