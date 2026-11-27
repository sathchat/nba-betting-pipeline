
from pathlib import Path
import numpy as np
import pandas as pd
import duckdb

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
    "XGBoost V1": "model_features_v1",
    "XGBoost V2": "model_features_v2",
    "XGBoost V3": "model_features_v3",
}

TRAIN_START = 2015
VALIDATION_SEASONS = range(2019, 2025)
RESERVED_TEST_SEASON = 2025

# Identifiers and outcome are NOT predictors.
EXCLUDED = {
    "game_id",
    "game_date",
    "season_start_year",
    "home_team_id",
    "away_team_id",
    "home_win",
}

# Same parameters for all three models.
# Initial comparison settings, not optimized.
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
# 2. LOAD DEVELOPMENT DATA
# ==========================================

print("\nLoading feature datasets...")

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
        """, [
            TRAIN_START,
            RESERVED_TEST_SEASON,
        ]).df()

finally:
    con.close()

reference = frames["XGBoost V1"]

for name, frame in frames.items():
    if not frame["game_id"].equals(reference["game_id"]):
        raise ValueError(f"Game IDs differ in {name}")

    if not frame["home_win"].equals(reference["home_win"]):
        raise ValueError(f"Targets differ in {name}")

    if not frame["season_start_year"].equals(
        reference["season_start_year"]
    ):
        raise ValueError(f"Season labels differ in {name}")

    if frame["game_id"].duplicated().any():
        raise ValueError(f"Duplicate games in {name}")

    if (frame["season_start_year"] >= 2025).any():
        raise ValueError("Reserved test data was loaded.")

print(f"Development games: {len(reference):,}")

# ==========================================
# 3. PREPARE NUMERIC PREDICTORS
# ==========================================

print("\nPreparing numeric features...")

matrices = {}

for name, frame in frames.items():
    features = [
        col for col in frame.columns
        if col not in EXCLUDED
    ]

    X = frame[features].apply(
        pd.to_numeric,
        errors="coerce",
    )

    # Catch unexpected string/categorical columns.
    for col in features:
        if (
            X[col].isna().all()
            and frame[col].notna().any()
        ):
            raise ValueError(
                f"Non-numeric predictor in {name}: {col}"
            )

    X = X.astype("float32")
    X = X.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    matrices[name] = X

    print(
        f"{name}: {len(features)} candidate predictors"
    )

# ==========================================
# 4. EVALUATION FUNCTIONS
# ==========================================

def metrics(y_true, probabilities):
    p = np.asarray(probabilities, dtype=float)
    y = np.asarray(y_true, dtype=int)

    p = np.clip(p, 1e-12, 1 - 1e-12)

    return {
        "log_loss": log_loss(
            y, p, labels=[0, 1]
        ),
        "brier_score": brier_score_loss(y, p),
        "accuracy": accuracy_score(
            y, (p >= 0.5).astype(int)
        ),
    }


season_results = []
all_predictions = {
    "Elo": [],
    **{name: [] for name in TABLES},
}

# ==========================================
# 5. WALK-FORWARD COMPARISON
# ==========================================

for season in VALIDATION_SEASONS:

    train_mask = (
        reference["season_start_year"] >= TRAIN_START
    ) & (
        reference["season_start_year"] < season
    )

    valid_mask = (
        reference["season_start_year"] == season
    )

    y_train = (
        reference.loc[train_mask, "home_win"]
        .astype(int)
        .to_numpy()
    )

    y_valid = (
        reference.loc[valid_mask, "home_win"]
        .astype(int)
        .to_numpy()
    )

    if len(y_train) == 0 or len(y_valid) == 0:
        raise ValueError(
            f"Empty training/validation split: {season}"
        )

    print(
        f"\n=== VALIDATION SEASON {season} ==="
    )

    print(
        f"Training games: {len(y_train):,} | "
        f"Validation games: {len(y_valid):,}"
    )

    # --------------------------------------
    # A. ELO BASELINE
    # --------------------------------------

    elo_p = (
        reference.loc[
            valid_mask,
            "elo_home_win_probability",
        ]
        .astype(float)
        .to_numpy()
    )

    scored = metrics(y_valid, elo_p)

    season_results.append({
        "season": season,
        "model": "Elo",
        "training_games": 0,
        "validation_games": len(y_valid),
        **scored,
    })

    all_predictions["Elo"].extend(
        zip(y_valid.tolist(), elo_p.tolist())
    )

    print(
        f"Elo: "
        f"log loss={scored['log_loss']:.5f} | "
        f"accuracy={scored['accuracy']:.2%}"
    )

    # --------------------------------------
    # B. XGBOOST FEATURE GROUPS
    # --------------------------------------

    for name, X in matrices.items():

        model = XGBClassifier(**XGB_PARAMS)

        model.fit(
            X.loc[train_mask],
            y_train,
            verbose=False,
        )

        probabilities = model.predict_proba(
            X.loc[valid_mask]
        )[:, 1]

        scored = metrics(
            y_valid,
            probabilities,
        )

        season_results.append({
            "season": season,
            "model": name,
            "training_games": len(y_train),
            "validation_games": len(y_valid),
            **scored,
        })

        all_predictions[name].extend(
            zip(
                y_valid.tolist(),
                probabilities.tolist(),
            )
        )

        print(
            f"{name}: "
            f"log loss={scored['log_loss']:.5f} | "
            f"accuracy={scored['accuracy']:.2%}"
        )

# ==========================================
# 6. SAVE SEASON-LEVEL RESULTS
# ==========================================

season_df = pd.DataFrame(season_results)

season_path = (
    OUTPUT_DIR / "feature_group_by_season.csv"
)

season_df.to_csv(
    season_path,
    index=False,
)

# ==========================================
# 7. OVERALL COMPARISON
# ==========================================

summary = []

for name, predictions in all_predictions.items():

    y = np.array(
        [item[0] for item in predictions]
    )

    p = np.array(
        [item[1] for item in predictions]
    )

    scored = metrics(y, p)

    rows = season_df[
        season_df["model"] == name
    ]

    summary.append({
        "model": name,
        "games": len(y),
        "mean_season_log_loss":
            rows["log_loss"].mean(),
        "pooled_log_loss": scored["log_loss"],
        "brier_score": scored["brier_score"],
        "accuracy": scored["accuracy"],
    })

summary_df = pd.DataFrame(summary).sort_values(
    "pooled_log_loss"
).reset_index(drop=True)

summary_path = (
    OUTPUT_DIR / "feature_group_comparison.csv"
)

summary_df.to_csv(
    summary_path,
    index=False,
)

print("\n=== FINAL FEATURE GROUP COMPARISON ===")

print(
    summary_df.to_string(
        index=False,
        formatters={
            "mean_season_log_loss":
                "{:.5f}".format,
            "pooled_log_loss":
                "{:.5f}".format,
            "brier_score":
                "{:.5f}".format,
            "accuracy":
                "{:.2%}".format,
        }
    )
)

print("\n=== INCREMENTAL PLAYER FEATURE EFFECT ===")

by_name = {
    row["model"]: row
    for row in summary
}

v1 = by_name["XGBoost V1"]["pooled_log_loss"]
v2 = by_name["XGBoost V2"]["pooled_log_loss"]
v3 = by_name["XGBoost V3"]["pooled_log_loss"]

print(
    f"V1 -> V2 log-loss improvement: "
    f"{v1 - v2:+.5f}"
)

print(
    f"V2 -> V3 log-loss improvement: "
    f"{v2 - v3:+.5f}"
)

print(
    "\nPositive improvement means the added "
    "feature group reduced log loss."
)

print("\nSaved:")
print(season_path)
print(summary_path)

print("\nFeature group comparison complete.")
print("2025-26 remains reserved for final evaluation.")
