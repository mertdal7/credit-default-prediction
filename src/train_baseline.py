"""Baseline model: logistic regression with a stratified train/val split."""
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix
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

model = LogisticRegression(max_iter=1000, class_weight="balanced")
model.fit(X_train_scaled, y_train)

val_proba = model.predict_proba(X_val_scaled)[:, 1]
val_pred = model.predict(X_val_scaled)

auc = roc_auc_score(y_val, val_proba)
print(f"Validation AUC: {auc:.4f}\n")
print("Classification report (threshold=0.5):")
print(classification_report(y_val, val_pred))
print("Confusion matrix:")
print(confusion_matrix(y_val, val_pred))

coef = pd.Series(model.coef_[0], index=X.columns).sort_values(key=abs, ascending=False)
print("\nStandardized coefficients (by magnitude):")
print(coef)
