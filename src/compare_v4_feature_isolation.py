
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "nba.duckdb"
OUT = ROOT / "data" / "results"

START = 2015
RESERVED = 2025
SEASONS = range(2019, 2025)
WEIGHTS = np.round(np.arange(0, 1.001, 0.05), 2)

EXCLUDE = {
    "game_id", "game_date", "season_start_year",
    "home_team_id", "away_team_id", "home_win",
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

def score(y, p):
    return log_loss(
        y,
        np.clip(p, 1e-12, 1 - 1e-12),
        labels=[0, 1],
    )

print("\n=== V4 ISOLATED FEATURE EXPERIMENT ===")

con = duckdb.connect(str(DB), read_only=True)

try:
    stages = {
        "base": "model_features_v3",
        "flow": "model_features_v4_flow",
        "ranked": "model_features_v4_ranked",
        "structural": "model_features_v4_structural",
        "experience": "model_features_v4_experience",
    }

    schemas = {
        key: [
            row[1]
            for row in con.execute(
                f"PRAGMA table_info('{table}')"
            ).fetchall()
        ]
        for key, table in stages.items()
    }

    names = list(stages)

    for earlier, later in zip(names[:-1], names[1:]):
        a = schemas[earlier]
        b = schemas[later]

        if b[:len(a)] != a:
            raise ValueError(
                f"Unexpected schema order: {later}"
            )

    def predictors(cols):
        return [
            c for c in cols if c not in EXCLUDE
        ]

    base = predictors(schemas["base"])

    # Identify each incremental feature family.
    increments = {}

    for earlier, later in zip(names[:-1], names[1:]):
        existing = len(schemas[earlier])

        increments[later] = predictors(
            schemas[later][existing:]
        )

    # These models isolate feature-family effects.
    combinations = {
        "V3+experience": (
            base + increments["experience"]
        ),
        "V3+flow+experience": (
            base
            + increments["flow"]
            + increments["experience"]
        ),
        "V3+ranked+experience": (
            base
            + increments["ranked"]
            + increments["experience"]
        ),
        "V3+structural+experience": (
            base
            + increments["structural"]
            + increments["experience"]
        ),
    }

    print("\nFeature counts:")

    for name, cols in combinations.items():
        if len(cols) != len(set(cols)):
            raise ValueError(
                f"Duplicate predictor in {name}"
            )
        print(f"{name}: {len(cols):,}")

    all_columns = list(dict.fromkeys(
        c
        for columns in combinations.values()
        for c in columns
    ))

    print("\nLoading development data...")

    select_cols = [
        "game_id",
        "season_start_year",
        "home_win",
        "elo_home_win_probability",
    ] + [
        c for c in all_columns
        if c != "elo_home_win_probability"
    ]

    quoted = ", ".join(
        '"' + c.replace('"', '""') + '"'
        for c in select_cols
    )

    df = con.execute(f"""
        SELECT {quoted}
        FROM model_features_v4_experience
        WHERE season_start_year >= ?
          AND season_start_year < ?
        ORDER BY game_id
    """, [START, RESERVED]).df()

finally:
    con.close()

if df["game_id"].duplicated().any():
    raise ValueError("Duplicate game IDs.")

if (df["season_start_year"] >= RESERVED).any():
    raise ValueError("Reserved season was loaded.")

print(f"Development games: {len(df):,}")

ids = df["game_id"].astype(str).to_numpy()
seasons = df["season_start_year"].to_numpy()
y = df["home_win"].astype(int).to_numpy()
elo = df["elo_home_win_probability"].to_numpy(
    dtype=float
)

if not np.isfinite(elo).all():
    raise ValueError("Invalid Elo probabilities.")

if not np.isin(y, [0, 1]).all():
    raise ValueError("Invalid outcomes.")

# ==========================================
# 1. TRAIN THE NEW COMBINATIONS
# ==========================================

new_predictions = []

for name, cols in combinations.items():

    print(f"\n=== {name} ===", flush=True)

    X = (
        df[cols]
        .apply(pd.to_numeric, errors="coerce")
        .astype("float32")
        .replace([np.inf, -np.inf], np.nan)
    )

    for season in SEASONS:

        train = seasons < season
        valid = seasons == season

        model = XGBClassifier(**PARAMS)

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
            f"{score(y[valid], probabilities):.5f}",
            flush=True,
        )

        new_predictions.append(pd.DataFrame({
            "game_id": ids[valid],
            "season": season,
            "model": name,
            "actual": y[valid],
            "elo_probability": elo[valid],
            "xgb_probability": probabilities,
        }))

new_df = pd.concat(
    new_predictions,
    ignore_index=True,
)

# ==========================================
# 2. REUSE EXISTING BASELINE PREDICTIONS
# ==========================================

old = pd.read_csv(
    OUT / "v4_ablation_raw_predictions.csv",
    dtype={"game_id": str},
)

old = old.loc[
    old["model"].isin(["V3", "V4_experience"])
].copy()

all_preds = pd.concat(
    [old, new_df],
    ignore_index=True,
)

if all_preds.duplicated(
    ["game_id", "model"]
).any():
    raise ValueError("Duplicate predictions.")

# ==========================================
# 3. WALK-FORWARD BLENDING
# ==========================================

print("\n=== WALK-FORWARD BLEND RESULTS ===")

rows = []
annual = []

for name, frame in all_preds.groupby("model"):

    evaluated = []

    for season in range(2020, 2025):

        past = frame.loc[frame["season"] < season]
        future = frame.loc[frame["season"] == season]

        if past.empty or future.empty:
            raise ValueError(
                f"Missing validation season: "
                f"{name}, {season}"
            )

        candidates = []

        for weight in WEIGHTS:
            prediction = (
                (1 - weight)
                * past["elo_probability"]
                + weight * past["xgb_probability"]
            )

            candidates.append((
                score(past["actual"], prediction),
                float(weight),
            ))

        _, selected_weight = min(candidates)

        blended = (
            (1 - selected_weight)
            * future["elo_probability"].to_numpy()
            + selected_weight
            * future["xgb_probability"].to_numpy()
        )

        evaluated.append(pd.DataFrame({
            "actual": future["actual"].to_numpy(),
            "elo_probability":
                future["elo_probability"].to_numpy(),
            "blend_probability": blended,
        }))

        annual.append({
            "model": name,
            "season": season,
            "weight": selected_weight,
            "log_loss": score(
                future["actual"], blended
            ),
        })

    evaluated = pd.concat(
        evaluated,
        ignore_index=True,
    )

    rows.append({
        "model": name,
        "games": len(evaluated),
        "elo_log_loss": score(
            evaluated["actual"],
            evaluated["elo_probability"],
        ),
        "blend_log_loss": score(
            evaluated["actual"],
            evaluated["blend_probability"],
        ),
    })

summary = pd.DataFrame(rows)

v3_loss = summary.loc[
    summary["model"] == "V3",
    "blend_log_loss",
].iloc[0]

full_loss = summary.loc[
    summary["model"] == "V4_experience",
    "blend_log_loss",
].iloc[0]

summary["gain_over_v3"] = (
    v3_loss - summary["blend_log_loss"]
)

summary["gain_over_full_v4"] = (
    full_loss - summary["blend_log_loss"]
)

summary = summary.sort_values("blend_log_loss")

print(
    summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.5f}",
    )
)

summary.to_csv(
    OUT / "v4_isolated_feature_comparison.csv",
    index=False,
)

pd.DataFrame(annual).to_csv(
    OUT / "v4_isolated_feature_by_season.csv",
    index=False,
)

new_df.to_csv(
    OUT / "v4_isolated_raw_predictions.csv",
    index=False,
)

print("\nExperiment complete.")
print("Reserved 2025 season was not used.")
