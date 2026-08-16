"""SHAP interpretability for the tuned HistGradientBoosting model.

Global view (summary plot): which features matter most, and in which
direction, across many predictions at once.
Local view (waterfall plots): why the model made a specific decision for
one particular borrower -- a true positive, a false positive, and a
confident true negative.
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shap
from sklearn.model_selection import train_test_split

train = pd.read_csv("data/processed/cs-training-clean.csv", index_col=0)
X = train.drop(columns=["SeriousDlqin2yrs"])
y = train["SeriousDlqin2yrs"]

# Same split as tune_hgb.py / train_trees.py so the validation set (and thus
# the model's behavior on it) lines up with what we've already looked at.
_, X_val, _, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

model = joblib.load("reports/best_model_hgb_tuned.joblib")

# Sample for speed -- SHAP on tree models is fast, but we don't need all 30k
# validation rows to see the global pattern.
X_sample = X_val.sample(n=2000, random_state=42)

explainer = shap.TreeExplainer(model)
shap_values = explainer(X_sample)

# For a binary classifier, shap_values may come back with an extra class
# dimension -- normalize to the "class 1" (default) explanation.
if shap_values.values.ndim == 3:
    sv = shap_values[:, :, 1]
else:
    sv = shap_values

# --- Global: summary (beeswarm) plot ---
fig = plt.figure(figsize=(9, 7))
shap.plots.beeswarm(sv, show=False, max_display=13)
plt.tight_layout()
plt.savefig("reports/figures/shap_summary.png", dpi=120)
plt.close(fig)

# --- Global: mean |SHAP value| bar plot ---
fig = plt.figure(figsize=(8, 6))
shap.plots.bar(sv, show=False, max_display=13)
plt.tight_layout()
plt.savefig("reports/figures/shap_bar.png", dpi=120)
plt.close(fig)

# --- Local: pick a true positive, a false positive, and a confident true negative ---
val_proba = model.predict_proba(X_val)[:, 1]
val_pred = (val_proba >= 0.5).astype(int)

results = pd.DataFrame({"y_true": y_val, "y_pred": val_pred, "proba": val_proba}, index=X_val.index)

tp_idx = results[(results.y_true == 1) & (results.y_pred == 1)].sort_values("proba", ascending=False).index[0]
fp_idx = results[(results.y_true == 0) & (results.y_pred == 1)].sort_values("proba", ascending=False).index[0]
tn_idx = results[(results.y_true == 0) & (results.y_pred == 0)].sort_values("proba").index[0]

cases = {"true_positive": tp_idx, "false_positive": fp_idx, "confident_true_negative": tn_idx}

for name, idx in cases.items():
    row = X_val.loc[[idx]]
    row_shap = explainer(row)
    row_sv = row_shap[:, :, 1] if row_shap.values.ndim == 3 else row_shap

    fig = plt.figure(figsize=(9, 5))
    shap.plots.waterfall(row_sv[0], show=False, max_display=12)
    plt.title(f"{name} (row id {idx}, true={results.loc[idx, 'y_true']}, "
              f"predicted proba={results.loc[idx, 'proba']:.3f})")
    plt.tight_layout()
    plt.savefig(f"reports/figures/shap_waterfall_{name}.png", dpi=120)
    plt.close(fig)

    print(f"\n{name}: row {idx}, true={results.loc[idx,'y_true']}, proba={results.loc[idx,'proba']:.3f}")
    print(row.T)

print("\nSaved: shap_summary.png, shap_bar.png, shap_waterfall_{true_positive,false_positive,confident_true_negative}.png")
