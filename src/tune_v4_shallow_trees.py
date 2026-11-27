
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from xgboost import XGBClassifier


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "nba.duckdb"
RESULTS = ROOT / "data" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

START_SEASON = 2015
RESERVED_SEASON = 2025

PREDICTION_SEASONS = range(2019, 2025)
ASSESSMENT_SEASONS = range(2021, 2025)

DEPTHS = [2, 3, 4]
MIN_CHILD_WEIGHTS = [8, 20]
BLEND_WEIGHTS = np.round(
    np.arange(0, 1.001, 0.05), 2
)

# Previously trained in our isolation experiment.
REUSED_SETTING = (3, 8)

PARAMS = {
    "n_estimators": 350,
    "learning_rate": 0.035,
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

EXCLUDE = {
    "game_id",
    "game_date",
    "season_start_year",
    "home_team_id",
    "away_team_id",
    "home_win",
}


def columns(con, table):
    return [
        row[1]
        for row in con.execute(
            f"PRAGMA table_info('{table}')"
        ).fetchall()
    ]


def quote(name):
    return '"' + name.replace('"', '""') + '"'


def logloss(y, p):
    y = np.asarray(y, dtype=float)
    p = np.clip(
        np.asarray(p, dtype=float),
        1e-12,
        1 - 1e-12,
    )

    return float(
        np.mean(
            -y * np.log(p)
            - (1 - y) * np.log1p(-p)
        )
    )


def metrics(y, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)

    return {
        "log_loss": logloss(y, p),
        "brier": float(np.mean((p - y) ** 2)),
        "accuracy": float(
            np.mean((p >= 0.5) == y)
        ),
    }


# ==========================================
# LOAD FEATURES
# ==========================================

def load_features():

    with duckdb.connect(
        str(DB_PATH),
        read_only=True,
    ) as con:

        v3 = columns(
            con, "model_features_v3"
        )

        ranked = columns(
            con, "model_features_v4_ranked"
        )

        structural = columns(
            con, "model_features_v4_structural"
        )

        experience = columns(
            con, "model_features_v4_experience"
        )

        if structural[:len(ranked)] != ranked:
            raise ValueError(
                "Unexpected structural schema."
            )

        if experience[:len(structural)] != structural:
            raise ValueError(
                "Unexpected experience schema."
            )

        base_cols = [
            c for c in v3
            if c not in EXCLUDE
        ]

        structural_cols = [
            c for c in structural[len(ranked):]
            if c not in EXCLUDE
        ]

        experience_cols = [
            c for c in experience[len(structural):]
            if c not in EXCLUDE
        ]

        predictors = (
            base_cols
            + structural_cols
            + experience_cols
        )

        if len(predictors) != len(set(predictors)):
            raise ValueError(
                "Duplicate predictor names."
            )

        required = list(dict.fromkeys(
            [
                "game_id",
                "season_start_year",
                "home_win",
                "elo_home_win_probability",
            ] + predictors
        ))

        fields = ", ".join(
            quote(c) for c in required
        )

        df = con.execute(f"""
            SELECT {fields}
            FROM model_features_v4_experience

            WHERE season_start_year >= ?
              AND season_start_year < ?

            ORDER BY game_id
        """, [
            START_SEASON,
            RESERVED_SEASON,
        ]).df()

    if df["game_id"].duplicated().any():
        raise ValueError("Duplicate game IDs.")

    if (
        df["season_start_year"] >= RESERVED_SEASON
    ).any():
        raise ValueError(
            "Reserved final-test season loaded."
        )

    if not df["home_win"].isin([0, 1]).all():
        raise ValueError("Invalid targets.")

    print(f"Games: {len(df):,}")
    print(f"Predictors: {len(predictors):,}")

    return df, predictors


# ==========================================
# LOAD HISTORICAL SAVED PREDICTIONS
# ==========================================

def load_saved_predictions(filename, model_name):

    path = RESULTS / filename

    frame = pd.read_csv(
        path,
        dtype={"game_id": str},
    )

    frame = frame.loc[
        frame["model"] == model_name,
        [
            "game_id",
            "season",
            "actual",
            "elo_probability",
            "xgb_probability",
        ],
    ].copy()

    if frame.empty:
        raise ValueError(
            f"No saved predictions for {model_name}"
        )

    if frame.duplicated("game_id").any():
        raise ValueError(
            f"Duplicate saved games for {model_name}"
        )

    return frame


def validate_saved_predictions(saved, df):

    reference = df.loc[
        df["season_start_year"].isin(
            PREDICTION_SEASONS
        ),
        [
            "game_id",
            "season_start_year",
            "home_win",
            "elo_home_win_probability",
        ],
    ].copy()

    reference["game_id"] = (
        reference["game_id"].astype(str)
    )

    if set(saved["game_id"]) != set(
        reference["game_id"]
    ):
        raise ValueError(
            "Saved predictions use different games."
        )

    matched = saved.merge(
        reference,
        on="game_id",
        how="inner",
        validate="one_to_one",
    )

    if not (
        matched["season"].to_numpy()
        == matched["season_start_year"].to_numpy()
    ).all():
        raise ValueError(
            "Saved season assignments changed."
        )

    if not (
        matched["actual"].to_numpy()
        == matched["home_win"].to_numpy()
    ).all():
        raise ValueError(
            "Saved outcome labels changed."
        )

    if not np.allclose(
        matched["elo_probability"],
        matched["elo_home_win_probability"],
        atol=1e-8,
        rtol=0,
    ):
        raise ValueError(
            "Saved Elo probabilities changed."
        )


# ==========================================
# TRAIN EACH SHALLOW-TREE CONFIGURATION
# ==========================================

def train_settings(df, predictors, incumbent):

    X = (
        df[predictors]
        .apply(pd.to_numeric, errors="coerce")
        .astype("float32")
        .replace([np.inf, -np.inf], np.nan)
    )

    seasons = (
        df["season_start_year"].to_numpy()
    )

    y = df["home_win"].astype(int).to_numpy()

    elo = df[
        "elo_home_win_probability"
    ].to_numpy(dtype=float)

    if not np.isfinite(elo).all():
        raise ValueError(
            "Invalid Elo probabilities."
        )

    if ((elo < 0) | (elo > 1)).any():
        raise ValueError(
            "Elo outside probability bounds."
        )

    prediction_cache = {}

    for depth in DEPTHS:

        for min_child in MIN_CHILD_WEIGHTS:

            setting = (depth, min_child)

            print(
                f"\n=== Depth={depth}, "
                f"min_child_weight={min_child} ===",
                flush=True,
            )

            # Reuse the exact existing model setting.
            if setting == REUSED_SETTING:
                prediction_cache[setting] = (
                    incumbent.copy()
                )

                print(
                    "Reusing existing predictions."
                )
                continue

            fold_predictions = []

            for season in PREDICTION_SEASONS:

                train = seasons < season
                valid = seasons == season

                if not train.any() or not valid.any():
                    raise ValueError(
                        f"Empty fold: {season}"
                    )

                model = XGBClassifier(
                    **PARAMS,
                    max_depth=depth,
                    min_child_weight=min_child,
                )

                model.fit(
                    X.loc[train],
                    y[train],
                    verbose=False,
                )

                probabilities = model.predict_proba(
                    X.loc[valid]
                )[:, 1]

                print(
                    f"{season}: "
                    f"log loss="
                    f"{logloss(y[valid], probabilities):.5f}",
                    flush=True,
                )

                fold_predictions.append(pd.DataFrame({
                    "game_id": (
                        df.loc[valid, "game_id"]
                        .astype(str)
                        .to_numpy()
                    ),
                    "season": season,
                    "actual": y[valid],
                    "elo_probability": elo[valid],
                    "xgb_probability": probabilities,
                }))

            prediction_cache[setting] = pd.concat(
                fold_predictions,
                ignore_index=True,
            )

    return prediction_cache


# ==========================================
# SELECT BLEND WEIGHT FROM PRIOR SEASONS
# ==========================================

def select_blend_weight(history):

    choices = []

    y = history["actual"].to_numpy()

    elo = history[
        "elo_probability"
    ].to_numpy()

    xgb = history[
        "xgb_probability"
    ].to_numpy()

    for weight in BLEND_WEIGHTS:

        blended = (
            (1 - weight) * elo
            + weight * xgb
        )

        choices.append((
            logloss(y, blended),
            float(weight),
        ))

    # Prefer less XGBoost when losses tie.
    return min(choices)


# ==========================================
# WALK-FORWARD SELECTION
# ==========================================

def assess_settings(cache, baseline, incumbent):

    rows = []
    predictions = []

    for season in ASSESSMENT_SEASONS:

        # Tuning considers only seasons BEFORE
        # the season we are evaluating.
        candidates = []

        for (depth, min_child), frame in cache.items():

            history = frame.loc[
                frame["season"] < season
            ]

            history_loss, weight = (
                select_blend_weight(history)
            )

            candidates.append((
                history_loss,
                depth,
                min_child,
                weight,
            ))

        _, depth, min_child, weight = min(
            candidates
        )

        selected = cache[(depth, min_child)]

        current = selected.loc[
            selected["season"] == season
        ]

        print(
            f"\n{season}: selected depth={depth}, "
            f"min_child={min_child}, "
            f"XGB weight={weight:.2f}"
        )

        # Compare on the same season and game IDs.
        for label, source, selected_weight in [
            ("Tuned_shallow", current, weight),
            ("V3", baseline, None),
            (
                "V3_structural_experience",
                incumbent,
                None,
            ),
        ]:

            if selected_weight is None:

                past = source.loc[
                    source["season"] < season
                ]

                _, selected_weight = (
                    select_blend_weight(past)
                )

                evaluation = source.loc[
                    source["season"] == season
                ]

            else:
                evaluation = source

            p = (
                (1 - selected_weight)
                * evaluation["elo_probability"].to_numpy()
                + selected_weight
                * evaluation["xgb_probability"].to_numpy()
            )

            scores = metrics(
                evaluation["actual"],
                p,
            )

            rows.append({
                "season": season,
                "model": label,
                "games": len(evaluation),
                "depth": (
                    depth if label == "Tuned_shallow"
                    else np.nan
                ),
                "min_child_weight": (
                    min_child
                    if label == "Tuned_shallow"
                    else np.nan
                ),
                "xgb_weight": selected_weight,
                **scores,
            })

            predictions.append(pd.DataFrame({
                "game_id": evaluation[
                    "game_id"
                ].to_numpy(),
                "season": season,
                "model": label,
                "actual": evaluation[
                    "actual"
                ].to_numpy(),
                "probability": p,
            }))

    return (
        pd.DataFrame(rows),
        pd.concat(
            predictions,
            ignore_index=True,
        ),
    )


# ==========================================
# EXECUTION
# ==========================================

def main():

    print("\n=== SHALLOW TREE TUNING ===")

    df, predictors = load_features()

    baseline = load_saved_predictions(
        "v4_ablation_raw_predictions.csv",
        "V3",
    )

    incumbent = load_saved_predictions(
        "v4_isolated_raw_predictions.csv",
        "V3+structural+experience",
    )

    validate_saved_predictions(baseline, df)
    validate_saved_predictions(incumbent, df)

    print("\nTraining candidate configurations...")

    cache = train_settings(
        df,
        predictors,
        incumbent,
    )

    print("\nSelecting settings chronologically...")

    annual, predictions = assess_settings(
        cache,
        baseline,
        incumbent,
    )

    print("\n=== ANNUAL RESULTS ===")

    print(
        annual.to_string(
            index=False,
            float_format=lambda x: f"{x:.5f}",
        )
    )

    summary = []

    for name, part in predictions.groupby("model"):

        summary.append({
            "model": name,
            "games": len(part),
            **metrics(
                part["actual"],
                part["probability"],
            ),
        })

    summary = pd.DataFrame(summary).sort_values(
        "log_loss"
    )

    incumbent_loss = summary.loc[
        summary["model"]
        == "V3_structural_experience",
        "log_loss",
    ].iloc[0]

    summary["gain_over_incumbent"] = (
        incumbent_loss - summary["log_loss"]
    )

    print("\n=== FAIR 2021-2024 COMPARISON ===")

    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.5f}",
        )
    )

    annual.to_csv(
        RESULTS / "v4_shallow_tuning_by_season.csv",
        index=False,
    )

    predictions.to_csv(
        RESULTS / "v4_shallow_tuning_predictions.csv",
        index=False,
    )

    summary.to_csv(
        RESULTS / "v4_shallow_tuning_summary.csv",
        index=False,
    )

    print("\nSaved tuning results.")
    print(
        "2025-26 remains reserved for final evaluation."
    )


if __name__ == "__main__":
    main()
