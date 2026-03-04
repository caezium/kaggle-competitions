"""
Sharpe Ratio Evaluation Script for Mitsui Commodity Prediction Challenge
Evaluates OOF predictions using the official rank correlation Sharpe ratio metric.
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path

# ====================================================
# Configuration
# ====================================================
DATA_PATH = Path("./mitsui-commodity-prediction-challenge")
OOF_DATA_PATH = Path("./oof")
SEED = 42

# ====================================================
# Scoring Functions (from competition)
# ====================================================
SOLUTION_NULL_FILLER = -999999


def rank_correlation_sharpe_ratio(merged_df: pd.DataFrame, skip_bad_days: bool = True):
    """
    Calculates the rank correlation between predictions and target values,
    and returns its Sharpe ratio (mean / standard deviation).

    If skip_bad_days=True, days with zero variance are skipped instead of raising an error.
    """
    prediction_cols = [
        col for col in merged_df.columns if col.startswith("prediction_")
    ]
    target_cols = [col for col in merged_df.columns if col.startswith("target_")]

    def _compute_rank_correlation(row):
        non_null_targets = [col for col in target_cols if not pd.isnull(row[col])]
        matching_predictions = [
            col
            for col in prediction_cols
            if col.replace("prediction", "target") in non_null_targets
        ]
        if not non_null_targets:
            return np.nan
        if (
            row[non_null_targets].std(ddof=0) == 0
            or row[matching_predictions].std(ddof=0) == 0
        ):
            return np.nan  # Skip days with zero variance
        return np.corrcoef(
            row[matching_predictions].rank(method="average"),
            row[non_null_targets].rank(method="average"),
        )[0, 1]

    daily_rank_corrs = merged_df.apply(_compute_rank_correlation, axis=1)

    # Remove NaN days if skip_bad_days is True
    if skip_bad_days:
        valid_corrs = daily_rank_corrs.dropna()
        if len(valid_corrs) == 0:
            raise ValueError("No valid days with non-zero variance found")
        daily_rank_corrs = valid_corrs

    std_dev = daily_rank_corrs.std(ddof=0)
    if std_dev == 0:
        raise ZeroDivisionError("Denominator is zero, unable to compute Sharpe ratio.")
    sharpe_ratio = daily_rank_corrs.mean() / std_dev
    return float(sharpe_ratio), daily_rank_corrs


def build_solution_and_submission_for_fold_full(
    fold_date_ids,
    train_labels_wide: pd.DataFrame,
    valid_df_long: pd.DataFrame,
    valid_pred: np.ndarray,
    time_key: str = "date_id",
    n_targets: int = None,
):
    """
    Returns (solution_df, submission_df) in official wide format.
    """
    target_cols = [c for c in train_labels_wide.columns if c.startswith("target_")]
    if n_targets is not None:
        target_cols = [f"target_{i}" for i in range(n_targets)]

    sol_base = train_labels_wide[train_labels_wide[time_key].isin(fold_date_ids)].copy()
    sol_base = sol_base[[time_key] + target_cols]

    sub_base = sol_base[[time_key]].copy()
    for c in target_cols:
        sub_base[c] = np.nan

    vd = valid_df_long[[time_key, "target_id"]].copy()
    vd["pred"] = valid_pred
    vd["target_col"] = "target_" + vd["target_id"].astype(int).astype(str)

    pred_wide = vd.pivot_table(
        index=time_key, columns="target_col", values="pred", aggfunc="first"
    )
    pred_wide = pred_wide.reindex(index=sol_base[time_key].values, columns=target_cols)

    submission = sub_base.copy()
    valid_mask = ~sol_base[target_cols].isna()
    submission.loc[:, target_cols] = np.where(valid_mask, pred_wide.values, np.nan)

    solution = sol_base.copy()
    solution[target_cols] = solution[target_cols].fillna(SOLUTION_NULL_FILLER)
    solution = solution.rename(columns={time_key: "row_id"})
    submission = submission.rename(columns={time_key: "row_id"})

    return solution, submission


def score_official_compatible(
    solution_df: pd.DataFrame,
    submission_df: pd.DataFrame,
    row_id_column_name: str = "row_id",
):
    sol = solution_df.copy()
    sub = submission_df.copy()
    del sol[row_id_column_name]
    del sub[row_id_column_name]
    assert list(sol.columns) == list(sub.columns)
    sub = sub.rename(
        columns={c: c.replace("target_", "prediction_") for c in sub.columns}
    )
    sol = sol.replace(SOLUTION_NULL_FILLER, None)
    merged = pd.concat([sol, sub], axis=1)
    return rank_correlation_sharpe_ratio(merged)


# ====================================================
# Load Data
# ====================================================
print("=" * 60)
print("Mitsui Commodity Prediction - Sharpe Ratio Evaluation")
print("=" * 60)

print("\nLoading data...")
train_df = pd.read_csv(DATA_PATH / "train.csv")
train_labels_df = pd.read_csv(DATA_PATH / "train_labels.csv")

# Add fold assignment (time-series CV)
train_df["fold"] = -1
train_df.loc[1827 - 90 * 5 : 1827 - 90 * 4 - 1, "fold"] = 0
train_df.loc[1827 - 90 * 4 : 1827 - 90 * 3 - 1, "fold"] = 1
train_df.loc[1827 - 90 * 3 : 1827 - 90 * 2 - 1, "fold"] = 2
train_df.loc[1827 - 90 * 2 : 1827 - 90 - 1, "fold"] = 3
train_df.loc[1827 - 90 : 1827 - 1, "fold"] = 4
train_df.loc[1827:, "fold"] = 5  # = Public LB

print(f"Train shape: {train_df.shape}")
print(f"Labels shape: {train_labels_df.shape}")

# Create long format labels
labels_long = (
    train_labels_df.replace([np.inf, -np.inf], np.nan)
    .set_index("date_id")
    .stack(dropna=True)
    .rename("target")
    .reset_index()
    .rename(columns={"level_1": "target_col"})
)
labels_long = labels_long[labels_long["target"].abs() <= 1e10]
labels_long["target_id"] = (
    labels_long["target_col"].str.split("_").str[1].astype("int16")
)
labels_long = labels_long.drop(columns=["target_col"])

# Merge with fold info
training_df = labels_long.merge(train_df[["date_id", "fold"]], on="date_id", how="left")
training_df["target"] = training_df["target"].astype("float32")

print(f"Training long format shape: {training_df.shape}")

# ====================================================
# Load OOF Predictions
# ====================================================
print("\n" + "=" * 60)
print("Loading OOF Predictions")
print("=" * 60)

oof_files = {
    "LightGBM": OOF_DATA_PATH / "oof_lightgbm_takaito_seed42_ver1.npy",
    "XGBoost": OOF_DATA_PATH / "oof_xgboost_takaito_seed42_ver1.npy",
    "CatBoost": OOF_DATA_PATH / "oof_catboost_takaito_seed42_ver1.npy",
}

# Also check for Optuna-tuned models (fold5-only predictions - stored separately)
optuna_files = list(OOF_DATA_PATH.glob("lgbm_top*_fold5_pred_*.npy"))
optuna_fold5_files = {}
for f in optuna_files:
    name = f.stem.split("_pred_")[0]
    optuna_fold5_files[f"Optuna_{name}"] = f

oof_predictions = {}
for name, path in oof_files.items():
    if path.exists():
        oof_predictions[name] = np.load(path)
        print(f"Loaded {name}: shape {oof_predictions[name].shape}")
    else:
        print(f"NOT FOUND: {name} ({path})")

# ====================================================
# Evaluate Each Model
# ====================================================
print("\n" + "=" * 60)
print("Sharpe Ratio Evaluation (Fold 5 = Public LB Proxy)")
print("=" * 60)

results = []

for model_name, oof_pred in oof_predictions.items():
    print(f"\nEvaluating {model_name}...")

    # Get fold 5 data (Public LB proxy)
    fold = 5
    valid_df_long = (
        training_df[training_df["fold"] == fold].copy().reset_index(drop=True)
    )
    fold_date_ids = training_df.loc[training_df["fold"] == fold, "date_id"].unique()

    # Extract predictions for fold 5
    fold_mask = training_df["fold"] == fold
    fold_pred = oof_pred[fold_mask.values]

    if len(fold_pred) != len(valid_df_long):
        print(
            f"  WARNING: Shape mismatch! Predictions: {len(fold_pred)}, Expected: {len(valid_df_long)}"
        )
        continue

    try:
        solution_df, submission_df = build_solution_and_submission_for_fold_full(
            fold_date_ids=fold_date_ids,
            train_labels_wide=train_labels_df,
            valid_df_long=valid_df_long,
            valid_pred=fold_pred,
            time_key="date_id",
            n_targets=424,
        )

        sharpe, daily_corrs = score_official_compatible(
            solution_df, submission_df, row_id_column_name="row_id"
        )

        results.append(
            {
                "Model": model_name,
                "Sharpe Ratio": sharpe,
                "Mean Daily Corr": daily_corrs.mean(),
                "Std Daily Corr": daily_corrs.std(),
                "Min Daily Corr": daily_corrs.min(),
                "Max Daily Corr": daily_corrs.max(),
                "Num Days": len(daily_corrs),
            }
        )

        print(f"  Sharpe Ratio: {sharpe:.6f}")
        print(f"  Mean Daily Rank Correlation: {daily_corrs.mean():.6f}")
        print(f"  Std Daily Rank Correlation: {daily_corrs.std():.6f}")

    except Exception as e:
        print(f"  ERROR: {e}")

# ====================================================
# Evaluate Optuna Fold5-Only Predictions
# ====================================================
if optuna_fold5_files:
    print("\n" + "=" * 60)
    print("Evaluating Optuna Fold5-Only Predictions")
    print("=" * 60)

    fold = 5
    valid_df_long = (
        training_df[training_df["fold"] == fold].copy().reset_index(drop=True)
    )
    fold_date_ids = training_df.loc[training_df["fold"] == fold, "date_id"].unique()

    for model_name, path in optuna_fold5_files.items():
        if path.exists():
            fold_pred = np.load(path)
            print(f"\nEvaluating {model_name}... (shape: {fold_pred.shape})")

            if len(fold_pred) != len(valid_df_long):
                print(
                    f"  WARNING: Shape mismatch! Predictions: {len(fold_pred)}, Expected: {len(valid_df_long)}"
                )
                continue

            try:
                solution_df, submission_df = (
                    build_solution_and_submission_for_fold_full(
                        fold_date_ids=fold_date_ids,
                        train_labels_wide=train_labels_df,
                        valid_df_long=valid_df_long,
                        valid_pred=fold_pred,
                        time_key="date_id",
                        n_targets=424,
                    )
                )

                sharpe, daily_corrs = score_official_compatible(
                    solution_df, submission_df, row_id_column_name="row_id"
                )

                results.append(
                    {
                        "Model": model_name,
                        "Sharpe Ratio": sharpe,
                        "Mean Daily Corr": daily_corrs.mean(),
                        "Std Daily Corr": daily_corrs.std(),
                        "Min Daily Corr": daily_corrs.min(),
                        "Max Daily Corr": daily_corrs.max(),
                        "Num Days": len(daily_corrs),
                    }
                )

                print(f"  Sharpe Ratio: {sharpe:.6f}")
                print(f"  Mean Daily Rank Correlation: {daily_corrs.mean():.6f}")
                print(f"  Std Daily Rank Correlation: {daily_corrs.std():.6f}")

            except Exception as e:
                print(f"  ERROR: {e}")

# ====================================================
# Summary Table
# ====================================================
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)

if results:
    results_df = pd.DataFrame(results).sort_values("Sharpe Ratio", ascending=False)
    print("\n" + results_df.to_string(index=False))

    print("\n" + "-" * 60)
    best = results_df.iloc[0]
    print(f"Best Model: {best['Model']}")
    print(f"Best Sharpe Ratio: {best['Sharpe Ratio']:.6f}")
else:
    print("No models were successfully evaluated.")

# ====================================================
# Simple Ensemble Test
# ====================================================
print("\n" + "=" * 60)
print("Simple Ensemble (Average of Available Models)")
print("=" * 60)

base_models = ["LightGBM", "XGBoost", "CatBoost"]
available_base = [m for m in base_models if m in oof_predictions]

if len(available_base) >= 2:
    print(f"Averaging: {available_base}")

    fold = 5
    valid_df_long = (
        training_df[training_df["fold"] == fold].copy().reset_index(drop=True)
    )
    fold_date_ids = training_df.loc[training_df["fold"] == fold, "date_id"].unique()
    fold_mask = training_df["fold"] == fold

    # Average predictions
    ensemble_pred = np.mean(
        [oof_predictions[m][fold_mask.values] for m in available_base], axis=0
    )

    try:
        solution_df, submission_df = build_solution_and_submission_for_fold_full(
            fold_date_ids=fold_date_ids,
            train_labels_wide=train_labels_df,
            valid_df_long=valid_df_long,
            valid_pred=ensemble_pred,
            time_key="date_id",
            n_targets=424,
        )

        sharpe, daily_corrs = score_official_compatible(
            solution_df, submission_df, row_id_column_name="row_id"
        )

        print(f"\nEnsemble Sharpe Ratio: {sharpe:.6f}")
        print(f"Mean Daily Rank Correlation: {daily_corrs.mean():.6f}")
        print(f"Std Daily Rank Correlation: {daily_corrs.std():.6f}")

    except Exception as e:
        print(f"Ensemble ERROR: {e}")
else:
    print("Not enough base models available for ensemble.")

print("\n" + "=" * 60)
print("Evaluation Complete")
print("=" * 60)
