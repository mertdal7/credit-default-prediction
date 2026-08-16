"""Tree-based models: Random Forest and Histogram Gradient Boosting.

Trees handle the outliers/skew/nonlinearity in this dataset more naturally
than logistic regression, so no scaling is needed here.
"""
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.model_selection import train_test_split

train = pd.read_csv("data/processed/cs-training-clean.csv", index_col=0)

X = train.drop(columns=["SeriousDlqin2yrs"])
y = train["SeriousDlqin2yrs"]

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

models = {
    "RandomForest": RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=20,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    ),
    "HistGradientBoosting": HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_depth=6,
        class_weight="balanced",
        random_state=42,
    ),
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    val_proba = model.predict_proba(X_val)[:, 1]
    val_pred = model.predict(X_val)
    auc = roc_auc_score(y_val, val_proba)
    results[name] = auc

    print(f"\n=== {name} ===")
    print(f"Validation AUC: {auc:.4f}")
    print(classification_report(y_val, val_pred))

    importances = pd.Series(
        getattr(model, "feature_importances_", None), index=X.columns
    ) if hasattr(model, "feature_importances_") else None
    if importances is not None:
        print("Top feature importances:")
        print(importances.sort_values(ascending=False).head(8))

print("\n=== Summary ===")
print("Logistic Regression (baseline): AUC 0.8566")
for name, auc in results.items():
    print(f"{name}: AUC {auc:.4f}")
