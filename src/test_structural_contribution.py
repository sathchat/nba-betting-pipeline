
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from xgboost import XGBClassifier


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "nba.duckdb"
RESULTS = ROOT / "data" / "results"

START_SEASON = 2015
FINAL_TEST_SEASON = 2025
VALIDATION_SEASONS = range(2019, 2025)

EXCLUDED = {
    "game_id",
    "game_date",
    "season_start_year",
    "home_team_id",
    "away_team_id",
    "home_win",
}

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

BLEND_WEIGHTS = np.round(
    np.arange(0, 1.001, 0.05), 2
)


def get_columns(con, table):
    return [
        row[1]
        for row in con.execute(
            f"PRAGMA table_info('{table}')"
        ).fetchall()
    ]


def quote(name):
    return '"' + name.replace('"', '""') + '"'


def loss(y, probabilities):
    return log_loss(
        y,
        np.clip(
            np.asarray(probabilities, dtype=float),
            1e-12,
            1 - 1e-12,
        ),
        labels=[0, 1],
    )


# ==========================================
# 1. LOAD ONLY THE NECESSARY FEATURES
# ==========================================

def load_data():

    with duckdb.connect(
        str(DB_PATH),
        read_only=True,
    ) as con:

        base_columns = get_columns(
            con, "model_features_v3"
        )

        before_structural = get_columns(
            con, "model_features_v4_ranked"
        )

        after_structural = get_columns(
            con, "model_features_v4_structural"
        )

        if (
            after_structural[:len(before_structural)]
            != before_structural
        ):
            raise ValueError(
                "Structural table schema is not "
                "an extension of ranked V4."
            )

        structural_columns = (
            after_structural[len(before_structural):]
        )

        base_features = [
            c for c in base_columns
            if c not in EXCLUDED
        ]

        features = (
            base_features + structural_columns
        )

        if len(features) != len(set(features)):
            raise ValueError(
                "Duplicate predictor columns."
            )

        required = list(dict.fromkeys(
            [
                "game_id",
                "season_start_year",
                "home_win",
                "elo_home_win_probability",
            ] + features
        ))

        select = ", ".join(
            quote(c) for c in required
        )

        frame = con.execute(f"""
            SELECT {select}

            FROM model_features_v4_structural

            WHERE season_start_year >= ?
              AND season_start_year < ?

            ORDER BY game_id
        """, [
            START_SEASON,
            FINAL_TEST_SEASON,
        ]).df()

    if frame["game_id"].duplicated().any():
        raise ValueError(
            "Duplicate games in source data."
        )

    if (
        frame["season_start_year"]
        >= FINAL_TEST_SEASON
    ).any():
        raise ValueError(
            "Reserved test season entered dataset."
        )

    print(
        f"V3 features: {len(base_features):,}"
    )

    print(
        f"Structural features: "
        f"{len(structural_columns):,}"
    )

    print(
        f"Total predictors: {len(features):,}"
    )

    print(
        f"Development games: {len(frame):,}"
    )

    return frame, features


# ==========================================
# 2. CHRONOLOGICAL XGBOOST TRAINING
# ==========================================

def train_structural_only(frame, features):

    X = (
        frame[features]
        .apply(pd.to_numeric, errors="coerce")
        .astype("float32")
        .replace([np.inf, -np.inf], np.nan)
    )

    season_values = (
        frame["season_start_year"].to_numpy()
    )

    targets = frame["home_win"].astype(
        int
    ).to_numpy()

    elo = frame[
        "elo_home_win_probability"
    ].to_numpy(dtype=float)

    if not np.isfinite(elo).all():
        raise ValueError(
            "Nonfinite Elo probability."
        )

    predictions = []

    for season in VALIDATION_SEASONS:

        train = season_values < season
        valid = season_values == season

        if not train.any() or not valid.any():
            raise ValueError(
                f"Empty training or evaluation "
                f"set for {season}"
            )

        model = XGBClassifier(**PARAMS)

        model.fit(
            X.loc[train],
            targets[train],
            verbose=False,
        )

        probabilities = model.predict_proba(
            X.loc[valid]
        )[:, 1]

        print(
            f"{season}: standalone log loss "
            f"{loss(targets[valid], probabilities):.5f}",
            flush=True,
        )

        predictions.append(pd.DataFrame({
            "game_id": (
                frame.loc[valid, "game_id"]
                .astype(str)
                .to_numpy()
            ),
            "season": season,
            "model": "V3+structural",
            "actual": targets[valid],
            "elo_probability": elo[valid],
            "xgb_probability": probabilities,
        }))

    return pd.concat(
        predictions,
        ignore_index=True,
    )


# ==========================================
# 3. LOAD PRIOR EXPERIMENT RESULTS
# ==========================================

def load_previous_predictions():

    baseline = pd.read_csv(
        RESULTS / "v4_ablation_raw_predictions.csv",
        dtype={"game_id": str},
    )

    isolated = pd.read_csv(
        RESULTS / "v4_isolated_raw_predictions.csv",
        dtype={"game_id": str},
    )

    baseline = baseline.loc[
        baseline["model"] == "V3"
    ]

    isolated = isolated.loc[
        isolated["model"].isin([
            "V3+experience",
            "V3+structural+experience",
        ])
    ]

    return pd.concat(
        [baseline, isolated],
        ignore_index=True,
    )


# ==========================================
# 4. WALK-FORWARD BLENDING
# ==========================================

def evaluate_blends(predictions):

    annual_rows = []
    pooled_rows = []

    for name, frame in predictions.groupby("model"):

        out_of_sample = []

        for season in range(2020, 2025):

            past = frame.loc[
                frame["season"] < season
            ]

            current = frame.loc[
                frame["season"] == season
            ]

            if past.empty or current.empty:
                raise ValueError(
                    f"Missing season for {name}: "
                    f"{season}"
                )

            candidate_losses = []

            for weight in BLEND_WEIGHTS:

                blended = (
                    (1 - weight)
                    * past["elo_probability"].to_numpy()
                    + weight
                    * past["xgb_probability"].to_numpy()
                )

                candidate_losses.append((
                    loss(past["actual"], blended),
                    float(weight),
                ))

            _, chosen_weight = min(
                candidate_losses
            )

            probabilities = (
                (1 - chosen_weight)
                * current["elo_probability"].to_numpy()
                + chosen_weight
                * current["xgb_probability"].to_numpy()
            )

            season_loss = loss(
                current["actual"],
                probabilities,
            )

            annual_rows.append({
                "model": name,
                "season": season,
                "blend_weight": chosen_weight,
                "log_loss": season_loss,
            })

            out_of_sample.append(pd.DataFrame({
                "game_id": current["game_id"].to_numpy(),
                "actual": current["actual"].to_numpy(),
                "probability": probabilities,
            }))

        result = pd.concat(
            out_of_sample,
            ignore_index=True,
        )

        pooled_rows.append({
            "model": name,
            "games": len(result),
            "blend_log_loss": loss(
                result["actual"],
                result["probability"],
            ),
        })

    return (
        pd.DataFrame(pooled_rows),
        pd.DataFrame(annual_rows),
    )


# ==========================================
# 5. EXECUTION AND REPORTING
# ==========================================

def main():

    print(
        "\n=== STRUCTURAL FEATURE CONTRIBUTION ==="
    )

    frame, features = load_data()

    print("\nTraining V3 + structural...")

    new_predictions = train_structural_only(
        frame, features
    )

    previous = load_previous_predictions()

    all_predictions = pd.concat(
        [previous, new_predictions],
        ignore_index=True,
    )

    if all_predictions.duplicated(
        ["game_id", "model"]
    ).any():
        raise ValueError(
            "Duplicate saved predictions."
        )

    # Ensure fair comparisons use the
    # same evaluation game IDs.
    evaluation = all_predictions.loc[
        all_predictions["season"].between(
            2020, 2024
        )
    ]

    expected_games = set(
        evaluation.loc[
            evaluation["model"] == "V3",
            "game_id",
        ]
    )

    for name, subset in evaluation.groupby("model"):
        if set(subset["game_id"]) != expected_games:
            raise ValueError(
                f"Game mismatch for {name}"
            )

    print("\nEvaluating Elo blends...")

    summary, annual = evaluate_blends(
        all_predictions
    )

    baseline_loss = summary.loc[
        summary["model"] == "V3",
        "blend_log_loss",
    ].iloc[0]

    summary["gain_over_v3"] = (
        baseline_loss
        - summary["blend_log_loss"]
    )

    summary = summary.sort_values(
        "blend_log_loss"
    )

    print("\n=== SUMMARY ===")

    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.5f}",
        )
    )

    print("\n=== ANNUAL LOG LOSS ===")

    pivot = annual.pivot(
        index="season",
        columns="model",
        values="log_loss",
    )

    print(
        pivot.to_string(
            float_format=lambda x: f"{x:.5f}",
        )
    )

    summary.to_csv(
        RESULTS / "structural_contribution_summary.csv",
        index=False,
    )

    annual.to_csv(
        RESULTS / "structural_contribution_annual.csv",
        index=False,
    )

    new_predictions.to_csv(
        RESULTS / "structural_only_predictions.csv",
        index=False,
    )

    print("\nResults saved.")
    print(
        "2025-26 final test remains untouched."
    )


if __name__ == "__main__":
    main()
