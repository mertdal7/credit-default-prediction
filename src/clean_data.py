"""Clean the Give Me Some Credit training/test data.

Decisions (see reports/REPORT.md for the full reasoning):
- age == 0 is invalid -> drop (single row in training set).
- The 96/98 codes in the three "days past due" columns are NOT noise:
  rows carrying them have a ~55% default rate (vs ~6.7% overall), so they're
  capped to a sentinel value rather than imputed away, to preserve signal.
- MonthlyIncome / NumberOfDependents missingness is imputed with the median
  and 0 respectively, each with a companion "_was_missing" indicator column,
  since missingness itself may be predictive.
- RevolvingUtilizationOfUnsecuredLines is winsorized at the 99.5th percentile
  to tame extreme outliers without dropping rows.
- DebtRatio is contaminated: for rows where MonthlyIncome is missing OR
  reported as exactly 0, DebtRatio is not a real ratio (median ~930-1159 vs
  0.29 for rows with known positive income) -- almost certainly computed
  against a ~0/missing income denominator. Winsorizing the whole column (as
  we first tried, using notna() only) still left the mean 900x the median,
  because rows with MonthlyIncome == 0 have the identical contamination
  signature and weren't excluded. Fix: compute the winsorize cap ONLY from
  the reliable subgroup (income known AND > 0), then apply that lower cap
  (~15.8 vs the naive column-wide 6186) to every row.
- All caps/medians are fit on the TRAINING data only and reused as-is for
  the test data, to avoid leaking test-set statistics into the pipeline.
"""
import pandas as pd

PAST_DUE_COLS = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
    "NumberOfTime60-89DaysPastDueNotWorse",
]
SENTINEL_CAP = 20
WINSORIZE_PCT = 0.995


def fit_cleaning_params(train_raw: pd.DataFrame) -> dict:
    """Compute all thresholds/imputation values from the training data only."""
    income_reliable = train_raw["MonthlyIncome"].notna() & (train_raw["MonthlyIncome"] > 0)
    return {
        "monthly_income_median": train_raw["MonthlyIncome"].median(),
        "revolving_util_cap": train_raw["RevolvingUtilizationOfUnsecuredLines"].quantile(WINSORIZE_PCT),
        # Fit ONLY on rows with known, positive income -- see module docstring.
        "debt_ratio_cap": train_raw.loc[income_reliable, "DebtRatio"].quantile(WINSORIZE_PCT),
    }


def clean(df: pd.DataFrame, params: dict, is_train: bool) -> pd.DataFrame:
    df = df.copy()

    if is_train:
        df = df[df["age"] > 0]

    for col in PAST_DUE_COLS:
        df[col] = df[col].clip(upper=SENTINEL_CAP)

    df["MonthlyIncome_was_missing"] = df["MonthlyIncome"].isna().astype(int)
    df["MonthlyIncome"] = df["MonthlyIncome"].fillna(params["monthly_income_median"])

    df["NumberOfDependents_was_missing"] = df["NumberOfDependents"].isna().astype(int)
    df["NumberOfDependents"] = df["NumberOfDependents"].fillna(0)

    df["RevolvingUtilizationOfUnsecuredLines"] = df["RevolvingUtilizationOfUnsecuredLines"].clip(
        upper=params["revolving_util_cap"]
    )
    df["DebtRatio"] = df["DebtRatio"].clip(upper=params["debt_ratio_cap"])

    return df


if __name__ == "__main__":
    train = pd.read_csv("data/raw/cs-training.csv", index_col=0)
    test = pd.read_csv("data/raw/cs-test.csv", index_col=0)

    params = fit_cleaning_params(train)
    print("Cleaning params fit on training data:")
    for k, v in params.items():
        print(f"  {k}: {v:.4f}")

    train_clean = clean(train, params, is_train=True)
    test_clean = clean(test, params, is_train=False)

    train_clean.to_csv("data/processed/cs-training-clean.csv")
    test_clean.to_csv("data/processed/cs-test-clean.csv")

    print("\nTrain:", train.shape, "->", train_clean.shape)
    print("Test:", test.shape, "->", test_clean.shape)
    print("\nRemaining missing values (train):")
    print(train_clean.isna().sum()[train_clean.isna().sum() > 0])
    print("\nDebtRatio after fix:")
    print(train_clean["DebtRatio"].describe())
