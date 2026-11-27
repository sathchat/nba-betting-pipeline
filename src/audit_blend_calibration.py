
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "data" / "results"

INPUT = RESULTS / "elo_blend_predictions.csv"

df = pd.read_csv(INPUT)

# Focus on the walk-forward V3 blend.
df = df.loc[df["model"] == "V3"].copy()

if df.empty:
    raise ValueError("No V3 blend predictions found.")

if df["game_id"].duplicated().any():
    raise ValueError("Duplicate game predictions.")

if df["season"].max() >= 2025:
    raise ValueError("Reserved test season included.")

required = [
    "actual",
    "elo_probability",
    "blend_probability",
]

if df[required].isna().any().any():
    raise ValueError("Missing predictions or outcomes.")

for col in ["elo_probability", "blend_probability"]:
    if not df[col].between(0, 1).all():
        raise ValueError(f"Invalid probabilities: {col}")

if not df["actual"].isin([0, 1]).all():
    raise ValueError("Invalid outcomes.")

print("\n=== ELO + V3 CALIBRATION AUDIT ===")
print(f"Games: {len(df):,}")

# ==========================================
# 1. PER-GAME LOG LOSSES
# ==========================================

y = df["actual"].to_numpy(dtype=int)

def individual_log_loss(probabilities):
    p = np.clip(
        np.asarray(probabilities, dtype=float),
        1e-12,
        1 - 1e-12,
    )

    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


df["elo_loss"] = individual_log_loss(
    df["elo_probability"]
)

df["blend_loss"] = individual_log_loss(
    df["blend_probability"]
)

df["improvement"] = (
    df["elo_loss"] - df["blend_loss"]
)

# ==========================================
# 2. ANNUAL COMPARISON
# ==========================================

season_summary = (
    df.groupby("season")
    .agg(
        games=("game_id", "size"),
        elo_loss=("elo_loss", "mean"),
        blend_loss=("blend_loss", "mean"),
        improvement=("improvement", "mean"),
    )
    .reset_index()
)

print("\n=== IMPROVEMENT BY SEASON ===")
print(
    season_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.5f}",
    )
)

# ==========================================
# 3. PROBABILITY CALIBRATION
# ==========================================

print("\n=== CALIBRATION BY PROBABILITY DECILE ===")

calibration = []

for model_name, column in [
    ("Elo", "elo_probability"),
    ("Elo + V3", "blend_probability"),
]:
    temp = df[["actual", column]].copy()

    # Equal-frequency probability buckets.
    temp["bin"] = pd.qcut(
        temp[column],
        q=10,
        duplicates="drop",
    )

    summary = (
        temp.groupby(
            "bin",
            observed=True,
        )
        .agg(
            games=("actual", "size"),
            predicted_win_rate=(column, "mean"),
            actual_win_rate=("actual", "mean"),
        )
        .reset_index()
    )

    summary["calibration_gap"] = (
        summary["actual_win_rate"]
        - summary["predicted_win_rate"]
    )

    summary["model"] = model_name

    calibration.append(summary)

    print(f"\n{model_name}")
    print(
        summary[
            [
                "games",
                "predicted_win_rate",
                "actual_win_rate",
                "calibration_gap",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}",
        )
    )

calibration_df = pd.concat(
    calibration,
    ignore_index=True,
)

# ==========================================
# 4. EXPLORATORY SEASON-BLOCK BOOTSTRAP
# ==========================================

# Resample entire seasons rather than individual
# games to preserve within-season dependence.
# With only five seasons, uncertainty estimates
# are rough and should not be treated as proof.

rng = np.random.default_rng(42)

annual = season_summary[
    ["games", "improvement"]
].to_numpy(dtype=float)

iterations = 10000
bootstrapped = []

for _ in range(iterations):
    selected = annual[
        rng.integers(
            0,
            len(annual),
            size=len(annual),
        )
    ]

    pooled_improvement = np.average(
        selected[:, 1],
        weights=selected[:, 0],
    )

    bootstrapped.append(pooled_improvement)

lower, upper = np.percentile(
    bootstrapped,
    [2.5, 97.5],
)

overall = df["improvement"].mean()

print("\n=== BLEND ROBUSTNESS ===")
print(f"Observed log-loss improvement: {overall:.5f}")
print(f"Exploratory bootstrap interval: [{lower:.5f}, {upper:.5f}]")

# ==========================================
# 5. SAVE DIAGNOSTICS
# ==========================================

season_summary.to_csv(
    RESULTS / "blend_calibration_by_season.csv",
    index=False,
)

calibration_df.to_csv(
    RESULTS / "blend_calibration_bins.csv",
    index=False,
)

print("\nSaved:")
print(RESULTS / "blend_calibration_by_season.csv")
print(RESULTS / "blend_calibration_bins.csv")

print("\nCalibration audit complete.")
