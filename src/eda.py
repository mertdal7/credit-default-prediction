"""Generate EDA plots for the cleaned training data."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

train = pd.read_csv("data/processed/cs-training-clean.csv", index_col=0)

# 1. Target balance
fig, ax = plt.subplots(figsize=(4, 4))
train["SeriousDlqin2yrs"].value_counts().plot.bar(ax=ax)
ax.set_title("Target balance (0 = no default, 1 = default)")
fig.tight_layout()
fig.savefig("reports/figures/target_balance.png", dpi=120)

# 2. Correlation heatmap
fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(train.corr(numeric_only=True), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
fig.tight_layout()
fig.savefig("reports/figures/correlation_heatmap.png", dpi=120)

# 3. Key feature distributions by target
key_features = [
    "age",
    "RevolvingUtilizationOfUnsecuredLines",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "MonthlyIncome",
    "DebtRatio",
    "NumberOfOpenCreditLinesAndLoans",
]
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, col in zip(axes.flat, key_features):
    sns.boxplot(data=train, x="SeriousDlqin2yrs", y=col, ax=ax, showfliers=False)
    ax.set_title(col)
fig.tight_layout()
fig.savefig("reports/figures/feature_by_target.png", dpi=120)

# 4. Default rate by age bucket
train["age_bucket"] = pd.cut(train["age"], bins=[0, 25, 35, 45, 55, 65, 75, 110])
rate_by_age = train.groupby("age_bucket", observed=True)["SeriousDlqin2yrs"].mean()
fig, ax = plt.subplots(figsize=(6, 4))
rate_by_age.plot.bar(ax=ax)
ax.set_ylabel("Default rate")
ax.set_title("Default rate by age bucket")
fig.tight_layout()
fig.savefig("reports/figures/default_rate_by_age.png", dpi=120)

print("Saved plots to reports/figures/")
