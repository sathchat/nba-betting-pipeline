
from pathlib import Path

import gc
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
DB = ROOT / "data" / "nba.duckdb"
OUT = ROOT / "data" / "results"
OUT.mkdir(parents=True, exist_ok=True)

STAGES = {
    "V3": "model_features_v3",
    "V4_flow": "model_features_v4_flow",
    "V4_ranked": "model_features_v4_ranked",
    "V4_structural": "model_features_v4_structural",
    "V4_experience": "model_features_v4_experience",
}

START_SEASON = 2015
VALIDATION_SEASONS = range(2019, 2025)
RESERVED_SEASON = 2025

BLEND_WEIGHTS = np.round(
    np.arange(0, 1.001, 0.05), 2
)

EXCLUDED = {
    "game_id",
    "game_date",
    "season_start_year",
    "home_team_id",
    "away_team_id",
    "home_win",
}

# Same parameters for every feature group.
# No half-life weighting.
PARAMS = {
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

def score(y, p):
    y = np.asarray(y, dtype=int)
    p = np.clip(
        np.asarray(p, dtype=float),
        1e-12,
        1 - 1e-12,
    )

    return {
        "log_loss": log_loss(y, p, labels=[0, 1]),
        "brier": brier_score_loss(y, p),
        "accuracy": accuracy_score(
            y, (p >= 0.5).astype(int)
        ),
    }


# ==========================================
# 2. CHECK NESTED FEATURE GROUPS
# ==========================================

print("\n=== V4 FEATURE GROUP COMPARISON ===")

con = duckdb.connect(str(DB), read_only=True)

try:
    schemas = {}

    for name, table in STAGES.items():
        schemas[name] = [
            row[1]
            for row in con.execute(
                f"PRAGMA table_info('{table}')"
            ).fetchall()
        ]

    names = list(STAGES)

    for earlier, later in zip(names[:-1], names[1:]):
        prefix = schemas[earlier]

        if schemas[later][:len(prefix)] != prefix:
            raise ValueError(
                f"{later} is not an exact column "
                f"extension of {earlier}."
            )

    # Each stage is a prefix of the full V4 schema.
    feature_groups = {}

    for name in names:
        feature_groups[name] = [
            c for c in schemas[name]
            if c not in EXCLUDED
        ]

    final_cols = feature_groups["V4_experience"]

    print("\n=== FEATURES PER GROUP ===")

    for name, cols in feature_groups.items():
        print(f"{name}: {len(cols):,} predictors")

    # ==========================================
    # 3. LOAD DEVELOPMENT SEASONS ONLY
    # ==========================================

    print("\nLoading development data...")

    df = con.execute("""
        SELECT *
        FROM model_features_v4_experience
        WHERE season_start_year >= ?
          AND season_start_year < ?
        ORDER BY game_id
    """, [START_SEASON, RESERVED_SEASON]).df()

finally:
    con.close()

if df["game_id"].duplicated().any():
    raise ValueError("Duplicate game IDs.")

if (df["season_start_year"] >= RESERVED_SEASON).any():
    raise ValueError("Reserved season loaded.")

if not df["home_win"].isin([0, 1, True, False]).all():
    raise ValueError("Invalid home-win target.")

ids = df["game_id"].astype(str).to_numpy()
seasons = df["season_start_year"].to_numpy()
y = df["home_win"].astype(int).to_numpy()

elo = (
    df["elo_home_win_probability"]
    .astype(float)
    .to_numpy()
)

if not np.isfinite(elo).all():
    raise ValueError("Invalid Elo probabilities.")

if ((elo < 0) | (elo > 1)).any():
    raise ValueError("Elo probability outside [0,1].")

print(f"Development games: {len(df):,}")

# ==========================================
# 4. PREPARE ONE NUMERIC FEATURE MATRIX
# ==========================================

print("\nPreparing XGBoost matrix...")

X = df[final_cols].apply(
    pd.to_numeric,
    errors="coerce",
)

for col in final_cols:
    if X[col].isna().all() and df[col].notna().any():
        raise ValueError(
            f"Non-numeric feature requiring review: {col}"
        )

X = (
    X.astype("float32")
    .replace([np.inf, -np.inf], np.nan)
)

matrix = X.to_numpy(
    dtype=np.float32,
    copy=False,
)

# All feature groups are schema prefixes
# after the common excluded fields are removed.
for name, cols in feature_groups.items():
    if final_cols[:len(cols)] != cols:
        raise ValueError(
            f"Feature ordering mismatch: {name}"
        )

del df, X
gc.collect()

# ==========================================
# 5. WALK-FORWARD MODEL TRAINING
# ==========================================

predictions = []

for season in VALIDATION_SEASONS:

    train_mask = (
        (seasons >= START_SEASON)
        & (seasons < season)
    )

    valid_mask = seasons == season

    if not train_mask.any() or not valid_mask.any():
        raise ValueError(f"Empty fold for {season}.")

    y_train = y[train_mask]
    y_valid = y[valid_mask]

    print(
        f"\n=== {season} === "
        f"Train {len(y_train):,}, "
        f"validate {len(y_valid):,}",
        flush=True,
    )

    for name, feature_cols in feature_groups.items():

        n_features = len(feature_cols)

        # Train exclusively on earlier seasons.
        X_train = matrix[train_mask, :n_features]
        X_valid = matrix[valid_mask, :n_features]

        model = XGBClassifier(**PARAMS)

        model.fit(
            X_train,
            y_train,
            verbose=False,
        )

        p = model.predict_proba(
            X_valid
        )[:, 1]

        metrics = score(y_valid, p)

        print(
            f"{name:16} "
            f"log loss={metrics['log_loss']:.5f} "
            f"accuracy={metrics['accuracy']:.2%}",
            flush=True,
        )

        for game_id, actual, elo_p, model_p in zip(
            ids[valid_mask],
            y_valid,
            elo[valid_mask],
            p,
        ):
            predictions.append({
                "game_id": game_id,
                "season": season,
                "model": name,
                "actual": int(actual),
                "elo_probability": float(elo_p),
                "xgb_probability": float(model_p),
            })

        del model, X_train, X_valid
        gc.collect()

pred_df = pd.DataFrame(predictions)

pred_df.to_csv(
    OUT / "v4_ablation_raw_predictions.csv",
    index=False,
)

# ==========================================
# 6. WALK-FORWARD ELO BLENDING
# ==========================================

print("\n=== WALK-FORWARD BLEND SELECTION ===")

walk_rows = []
walk_predictions = []

for name in names:

    model_df = pred_df.loc[
        pred_df["model"] == name
    ].copy()

    for season in range(2020, 2025):

        past = model_df.loc[
            model_df["season"] < season
        ]

        future = model_df.loc[
            model_df["season"] == season
        ]

        if past.empty or future.empty:
            raise ValueError(
                f"Missing historical folds for "
                f"{name}, season {season}"
            )

        candidate_scores = []

        for weight in BLEND_WEIGHTS:

            past_p = (
                (1 - weight)
                * past["elo_probability"].to_numpy()
                + weight
                * past["xgb_probability"].to_numpy()
            )

            loss = score(
                past["actual"],
                past_p,
            )["log_loss"]

            candidate_scores.append(
                (loss, float(weight))
            )

        # Prefer less XGBoost when scores tie.
        _, selected_weight = min(
            candidate_scores
        )

        future_p = (
            (1 - selected_weight)
            * future["elo_probability"].to_numpy()
            + selected_weight
            * future["xgb_probability"].to_numpy()
        )

        blend_metrics = score(
            future["actual"],
            future_p,
        )

        elo_metrics = score(
            future["actual"],
            future["elo_probability"],
        )

        walk_rows.append({
            "model": name,
            "season": season,
            "games": len(future),
            "xgb_weight": selected_weight,
            "elo_log_loss": elo_metrics["log_loss"],
            "blend_log_loss": blend_metrics["log_loss"],
            "improvement_over_elo":
                elo_metrics["log_loss"]
                - blend_metrics["log_loss"],
        })

        for game_id, actual, elo_p, xgb_p, blend_p in zip(
            future["game_id"],
            future["actual"],
            future["elo_probability"],
            future["xgb_probability"],
            future_p,
        ):
            walk_predictions.append({
                "game_id": game_id,
                "season": season,
                "model": name,
                "actual": int(actual),
                "elo_probability": float(elo_p),
                "xgb_probability": float(xgb_p),
                "blend_probability": float(blend_p),
                "xgb_weight": selected_weight,
            })

walk_df = pd.DataFrame(walk_rows)
blended_df = pd.DataFrame(walk_predictions)

print(
    walk_df.to_string(
        index=False,
        float_format=lambda z: f"{z:.5f}",
    )
)

# ==========================================
# 7. POOLED COMPARISON
# ==========================================

summary = []

for name, subset in blended_df.groupby("model"):

    elo_scores = score(
        subset["actual"],
        subset["elo_probability"],
    )

    xgb_scores = score(
        subset["actual"],
        subset["xgb_probability"],
    )

    blend_scores = score(
        subset["actual"],
        subset["blend_probability"],
    )

    summary.append({
        "model": name,
        "games": len(subset),
        "elo_log_loss": elo_scores["log_loss"],
        "xgb_log_loss": xgb_scores["log_loss"],
        "blend_log_loss": blend_scores["log_loss"],
        "blend_brier": blend_scores["brier"],
        "blend_accuracy": blend_scores["accuracy"],
        "gain_over_elo":
            elo_scores["log_loss"]
            - blend_scores["log_loss"],
    })

summary_df = pd.DataFrame(summary)

v3_loss = summary_df.loc[
    summary_df["model"] == "V3",
    "blend_log_loss",
].iloc[0]

summary_df["gain_over_v3_blend"] = (
    v3_loss - summary_df["blend_log_loss"]
)

summary_df = summary_df.sort_values(
    "blend_log_loss"
).reset_index(drop=True)

print("\n=== FINAL V4 FEATURE GROUP COMPARISON ===")

print(
    summary_df.to_string(
        index=False,
        float_format=lambda z: f"{z:.5f}",
    )
)

# ==========================================
# 8. SAVE
# ==========================================

walk_df.to_csv(
    OUT / "v4_ablation_by_season.csv",
    index=False,
)

blended_df.to_csv(
    OUT / "v4_ablation_blend_predictions.csv",
    index=False,
)

summary_df.to_csv(
    OUT / "v4_ablation_comparison.csv",
    index=False,
)

print("\nSaved V4 ablation results to:")
print(OUT)

print("\nExperiment complete.")
print("2025-26 final test season remains untouched.")
