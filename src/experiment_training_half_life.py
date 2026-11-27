
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from xgboost import XGBClassifier
from sklearn.metrics import (
    log_loss,
    brier_score_loss,
    accuracy_score,
)

# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "nba.duckdb"
OUTPUT_DIR = ROOT / "data" / "results"

TABLES = {
    "V1": "model_features_v1",
    "V3": "model_features_v3",
}

TRAIN_START = 2015
VALIDATION_SEASONS = range(2019, 2025)
FINAL_TEST_SEASON = 2025

# None means no sample weighting.
HALF_LIVES_YEARS = [None, 1, 2, 4, 8]

EXCLUDED = {
    "game_id",
    "game_date",
    "season_start_year",
    "home_team_id",
    "away_team_id",
    "home_win",
}

XGB_PARAMS = {
    "n_estimators": 350,
    "max_depth": 3,
    "learning_rate": 0.035,
    "min_child_weight": 8,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "reg_lambda": 10.0,
    "reg_alpha": 0.1,
    "objective": "binary:logistic",
    "tree_method": "hist",
    "eval_metric": "logloss",
    "random_state": 42,
    "n_jobs": 4,
}

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. LOAD DATA
# ==========================================

print("\nLoading development datasets...")

con = duckdb.connect(str(DB_PATH), read_only=True)

try:
    frames = {}

    for name, table in TABLES.items():
        frames[name] = con.execute(f"""
            SELECT *
            FROM {table}
            WHERE season_start_year >= ?
              AND season_start_year < ?
            ORDER BY game_id
        """, [TRAIN_START, FINAL_TEST_SEASON]).df()

finally:
    con.close()

reference = frames["V1"].copy()
reference["game_date"] = pd.to_datetime(
    reference["game_date"]
)

for name, df in frames.items():
    if not df["game_id"].equals(reference["game_id"]):
        raise ValueError(f"Game IDs differ for {name}")

    if not df["home_win"].equals(reference["home_win"]):
        raise ValueError(f"Targets differ for {name}")

    if df["game_id"].duplicated().any():
        raise ValueError(f"Duplicate games in {name}")

    if (df["season_start_year"] >= FINAL_TEST_SEASON).any():
        raise ValueError("Final test season was loaded")

print(f"Development games: {len(reference):,}")

# ==========================================
# 3. PREPARE PREDICTORS
# ==========================================

matrices = {}

for name, df in frames.items():

    columns = [
        c for c in df.columns
        if c not in EXCLUDED
    ]

    X = df[columns].apply(
        pd.to_numeric,
        errors="coerce"
    )

    for column in columns:
        if (
            X[column].isna().all()
            and df[column].notna().any()
        ):
            raise ValueError(
                f"Non-numeric feature in {name}: {column}"
            )

    X = X.astype("float32").replace(
        [np.inf, -np.inf], np.nan
    )

    matrices[name] = X

    print(f"{name}: {len(columns)} predictors")

# ==========================================
# 4. TRAINING SAMPLE WEIGHTS
# ==========================================

def make_weights(training_dates, cutoff, half_life):
    if half_life is None:
        return None, float(len(training_dates))

    # A game's age is evaluated relative to the
    # beginning of its validation season.
    age_days = (
        cutoff - training_dates
    ).dt.days.to_numpy(dtype=float)

    if (age_days < 0).any():
        raise ValueError(
            "Future training dates detected."
        )

    half_life_days = 365.25 * half_life

    weights = np.exp2(
        -age_days / half_life_days
    )

    # Keep average sample weight equal to 1.
    # This avoids unintentionally changing the
    # overall strength of XGBoost regularization.
    weights = weights / weights.mean()

    # Effective sample size describes how
    # concentrated the weights are.
    effective_n = (
        weights.sum() ** 2
        / np.square(weights).sum()
    )

    return weights.astype("float32"), effective_n

# ==========================================
# 5. EVALUATION
# ==========================================

def score(y, p):
    y = np.asarray(y, dtype=int)
    p = np.clip(
        np.asarray(p, dtype=float),
        1e-12,
        1 - 1e-12
    )

    return {
        "log_loss": log_loss(y, p, labels=[0, 1]),
        "brier": brier_score_loss(y, p),
        "accuracy": accuracy_score(
            y, (p >= 0.5).astype(int)
        ),
    }


results = []
predictions = []

# ==========================================
# 6. WALK-FORWARD EXPERIMENT
# ==========================================

for season in VALIDATION_SEASONS:

    train_mask = (
        (reference["season_start_year"] >= TRAIN_START)
        & (reference["season_start_year"] < season)
    )

    valid_mask = (
        reference["season_start_year"] == season
    )

    cutoff = reference.loc[
        valid_mask, "game_date"
    ].min()

    y_train = (
        reference.loc[train_mask, "home_win"]
        .astype(int).to_numpy()
    )

    y_valid = (
        reference.loc[valid_mask, "home_win"]
        .astype(int).to_numpy()
    )

    train_dates = reference.loc[
        train_mask, "game_date"
    ]

    validation_ids = reference.loc[
        valid_mask, "game_id"
    ].tolist()

    if len(y_train) == 0 or len(y_valid) == 0:
        raise ValueError(f"Empty fold: {season}")

    print(
        f"\n=== {season} === "
        f"Train {len(y_train):,}, "
        f"validate {len(y_valid):,}"
    )

    # Elo remains unchanged by this experiment.
    elo_predictions = reference.loc[
        valid_mask, "elo_home_win_probability"
    ].to_numpy(dtype=float)

    elo_metrics = score(
        y_valid, elo_predictions
    )

    results.append({
        "season": season,
        "model": "Elo",
        "half_life_years": "None",
        "train_games": 0,
        "effective_train_n": 0,
        "validation_games": len(y_valid),
        **elo_metrics,
    })

    for game_id, actual, prob in zip(
        validation_ids, y_valid, elo_predictions
    ):
        predictions.append({
            "game_id": game_id,
            "season": season,
            "model": "Elo",
            "half_life_years": "None",
            "actual": actual,
            "probability": prob,
        })

    print(
        f"Elo baseline: "
        f"{elo_metrics['log_loss']:.5f}"
    )

    for half_life in HALF_LIVES_YEARS:

        weights, effective_n = make_weights(
            train_dates, cutoff, half_life
        )

        label = (
            "None" if half_life is None
            else str(half_life)
        )

        for model_name, X in matrices.items():

            model = XGBClassifier(**XGB_PARAMS)

            model.fit(
                X.loc[train_mask],
                y_train,
                sample_weight=weights,
                verbose=False,
            )

            p = model.predict_proba(
                X.loc[valid_mask]
            )[:, 1]

            metrics = score(y_valid, p)

            results.append({
                "season": season,
                "model": model_name,
                "half_life_years": label,
                "train_games": len(y_train),
                "effective_train_n": effective_n,
                "validation_games": len(y_valid),
                **metrics,
            })

            for game_id, actual, prob in zip(
                validation_ids, y_valid, p
            ):
                predictions.append({
                    "game_id": game_id,
                    "season": season,
                    "model": model_name,
                    "half_life_years": label,
                    "actual": actual,
                    "probability": float(prob),
                })

            print(
                f"{model_name:2} | "
                f"Half-life {label:4} | "
                f"Log loss {metrics['log_loss']:.5f} | "
                f"Effective N {effective_n:.0f}"
            )

# ==========================================
# 7. OVERALL RESULTS
# ==========================================

season_df = pd.DataFrame(results)
prediction_df = pd.DataFrame(predictions)

summary = []

for (model, half_life), group in prediction_df.groupby(
    ["model", "half_life_years"]
):

    metrics = score(
        group["actual"],
        group["probability"]
    )

    fold_rows = season_df.loc[
        (season_df["model"] == model)
        & (season_df["half_life_years"] == half_life)
    ]

    summary.append({
        "model": model,
        "half_life_years": half_life,
        "games": len(group),
        "mean_season_log_loss":
            fold_rows["log_loss"].mean(),
        "pooled_log_loss": metrics["log_loss"],
        "brier": metrics["brier"],
        "accuracy": metrics["accuracy"],
    })

summary_df = pd.DataFrame(summary).sort_values(
    "pooled_log_loss"
)

# ==========================================
# 8. SAVE EVERYTHING
# ==========================================

season_path = (
    OUTPUT_DIR / "half_life_by_season.csv"
)

summary_path = (
    OUTPUT_DIR / "half_life_comparison.csv"
)

predictions_path = (
    OUTPUT_DIR / "half_life_predictions.csv"
)

season_df.to_csv(season_path, index=False)
summary_df.to_csv(summary_path, index=False)
prediction_df.to_csv(
    predictions_path,
    index=False
)

print("\n=== FINAL HALF-LIFE COMPARISON ===")

print(
    summary_df.to_string(
        index=False,
        formatters={
            "mean_season_log_loss":
                "{:.5f}".format,
            "pooled_log_loss":
                "{:.5f}".format,
            "brier":
                "{:.5f}".format,
            "accuracy":
                "{:.2%}".format,
        }
    )
)

print("\nSaved:")
print(season_path)
print(summary_path)
print(predictions_path)

print("\nExperiment complete.")
print("2025-26 final test season remains untouched.")
