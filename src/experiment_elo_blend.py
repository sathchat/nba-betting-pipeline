
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    log_loss,
    brier_score_loss,
    accuracy_score,
)

ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT / "data" / "results"
INPUT = RESULTS_DIR / "half_life_predictions.csv"

# Weight assigned to XGBoost.
# Zero means Elo only.
WEIGHTS = np.round(
    np.arange(0.0, 1.0001, 0.05), 2
)

MODELS = ["V1", "V3"]

print("\n=== ELO + XGBOOST BLENDING ===")

# ==========================================
# 1. LOAD OUT-OF-SAMPLE PREDICTIONS
# ==========================================

pred = pd.read_csv(
    INPUT,
    keep_default_na=False
)

# Use only unweighted XGBoost predictions.
pred = pred.loc[
    (pred["half_life_years"] == "None")
    & (pred["model"].isin(["Elo", "V1", "V3"]))
].copy()

if pred.empty:
    raise ValueError(
        "No unweighted predictions found."
    )

# Every game must have exactly one prediction
# from Elo, V1, and V3.
duplicates = pred.duplicated(
    ["game_id", "model"]
)

if duplicates.any():
    raise ValueError(
        "Duplicate game/model predictions."
    )

data = pred.pivot(
    index=["game_id", "season", "actual"],
    columns="model",
    values="probability",
).reset_index()

if data[["Elo", "V1", "V3"]].isna().any().any():
    raise ValueError(
        "Missing predictions for some games."
    )

data = data.sort_values(
    ["season", "game_id"]
).reset_index(drop=True)

assert data["season"].max() < 2025

print(f"Games: {len(data):,}")
print(
    "Validation seasons:",
    sorted(data["season"].unique())
)

# ==========================================
# 2. METRICS
# ==========================================

def evaluate(actual, probabilities):
    y = np.asarray(actual, dtype=int)
    p = np.clip(
        np.asarray(probabilities, dtype=float),
        1e-12,
        1 - 1e-12,
    )

    return {
        "log_loss": log_loss(
            y, p, labels=[0, 1]
        ),
        "brier": brier_score_loss(y, p),
        "accuracy": accuracy_score(
            y, (p >= 0.5).astype(int)
        ),
    }


def blend(frame, model_name, weight):
    return (
        (1.0 - weight)
        * frame["Elo"].to_numpy()
        + weight
        * frame[model_name].to_numpy()
    )


# ==========================================
# 3. FIXED-WEIGHT EXPLORATION
# ==========================================

print("\n=== FIXED BLEND WEIGHTS ===")

grid_results = []

for model_name in MODELS:
    for weight in WEIGHTS:

        scores = evaluate(
            data["actual"],
            blend(data, model_name, weight),
        )

        grid_results.append({
            "model": model_name,
            "xgb_weight": weight,
            "elo_weight": 1.0 - weight,
            "games": len(data),
            **scores,
        })

grid_df = pd.DataFrame(grid_results)

for model_name in MODELS:
    subset = grid_df.loc[
        grid_df["model"] == model_name
    ].sort_values("log_loss")

    print(f"\nElo + {model_name}:")

    print(
        subset.head(5).to_string(
            index=False,
            float_format=lambda v: f"{v:.5f}",
        )
    )

# This fixed-weight exploration uses all
# development folds and is NOT an
# independent performance estimate.

# ==========================================
# 4. WALK-FORWARD WEIGHT SELECTION
# ==========================================

print("\n=== WALK-FORWARD BLENDING ===")

seasons = sorted(data["season"].unique())

walk_forward_rows = []
walk_forward_predictions = []

# Start with the second validation season.
# Its blend is selected using the first.
for season in seasons[1:]:

    past = data.loc[
        data["season"] < season
    ]

    future = data.loc[
        data["season"] == season
    ]

    for model_name in MODELS:

        candidate_scores = []

        for weight in WEIGHTS:
            loss = evaluate(
                past["actual"],
                blend(past, model_name, weight),
            )["log_loss"]

            candidate_scores.append(
                (loss, weight)
            )

        # If weights tie, prefer less XGBoost.
        _, chosen_weight = min(
            candidate_scores
        )

        probabilities = blend(
            future, model_name, chosen_weight
        )

        blend_scores = evaluate(
            future["actual"], probabilities
        )

        elo_scores = evaluate(
            future["actual"], future["Elo"]
        )

        walk_forward_rows.append({
            "season": season,
            "model": model_name,
            "xgb_weight_selected": chosen_weight,
            "games": len(future),
            "blend_log_loss":
                blend_scores["log_loss"],
            "elo_log_loss":
                elo_scores["log_loss"],
            "log_loss_improvement":
                elo_scores["log_loss"]
                - blend_scores["log_loss"],
        })

        for game_id, actual, elo_p, blend_p in zip(
            future["game_id"],
            future["actual"],
            future["Elo"],
            probabilities,
        ):
            walk_forward_predictions.append({
                "game_id": game_id,
                "season": season,
                "model": model_name,
                "xgb_weight": chosen_weight,
                "actual": int(actual),
                "elo_probability": float(elo_p),
                "blend_probability": float(blend_p),
            })

walk_df = pd.DataFrame(walk_forward_rows)

print(
    walk_df.to_string(
        index=False,
        float_format=lambda v: f"{v:.5f}",
    )
)

# ==========================================
# 5. POOLED WALK-FORWARD COMPARISON
# ==========================================

print("\n=== POOLED WALK-FORWARD RESULTS ===")

prediction_df = pd.DataFrame(
    walk_forward_predictions
)

summary = []

for name, group in prediction_df.groupby("model"):

    elo_metrics = evaluate(
        group["actual"],
        group["elo_probability"],
    )

    blend_metrics = evaluate(
        group["actual"],
        group["blend_probability"],
    )

    summary.append({
        "model": name,
        "games": len(group),
        "elo_log_loss": elo_metrics["log_loss"],
        "blend_log_loss":
            blend_metrics["log_loss"],
        "improvement":
            elo_metrics["log_loss"]
            - blend_metrics["log_loss"],
        "elo_accuracy": elo_metrics["accuracy"],
        "blend_accuracy":
            blend_metrics["accuracy"],
        "elo_brier": elo_metrics["brier"],
        "blend_brier": blend_metrics["brier"],
    })

summary_df = pd.DataFrame(summary)

print(
    summary_df.to_string(
        index=False,
        float_format=lambda v: f"{v:.5f}",
    )
)

# ==========================================
# 6. SAVE RESULTS
# ==========================================

grid_df.to_csv(
    RESULTS_DIR / "elo_blend_weight_grid.csv",
    index=False,
)

walk_df.to_csv(
    RESULTS_DIR / "elo_blend_by_season.csv",
    index=False,
)

summary_df.to_csv(
    RESULTS_DIR / "elo_blend_summary.csv",
    index=False,
)

prediction_df.to_csv(
    RESULTS_DIR / "elo_blend_predictions.csv",
    index=False,
)

print("\nBlending experiment complete.")
print("2025-26 final test season remains untouched.")
