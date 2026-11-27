
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "nba.duckdb"
RESULTS = ROOT / "data" / "results"

RESULTS.mkdir(parents=True, exist_ok=True)

# Use development seasons, not the reserved final test.
START_SEASON = 2015
END_SEASON = 2024

con = duckdb.connect(str(DB), read_only=True)

try:
    cols = [
        row[1]
        for row in con.execute(
            "PRAGMA table_info('player_games_clean')"
        ).fetchall()
    ]

    source_col = (
        "numMinutes"
        if "numMinutes" in cols
        else "minutes_rank_value"
    )

    print("\n=== MINUTES ENCODING AUDIT ===")
    print(f"Minutes source: {source_col}")

    df = con.execute(f"""
        SELECT
            p.game_id,
            p.team_id,
            t.season_start_year,
            CAST(p."{source_col}" AS VARCHAR)
                AS raw_minutes
        FROM player_games_clean p
        JOIN regular_season_team_games_corrected t
          ON p.game_id = t.game_id
         AND p.team_id = t.team_id
        WHERE t.season_start_year BETWEEN ? AND ?
          AND NOT COALESCE(
              t.requires_boxscore_review, FALSE
          )
          AND p.minutes_rank_value > 0
    """, [START_SEASON, END_SEASON]).df()

finally:
    con.close()

print(f"Positive-minute player records: {len(df):,}")

# ==========================================
# 1. EXTRACT MINUTE COMPONENTS
# ==========================================

raw = df["raw_minutes"].astype("string").str.strip()

parts = raw.str.extract(
    r"^(?P<minutes>\d+)(?:[.:](?P<seconds>\d{1,2}))?$"
)

minutes = pd.to_numeric(
    parts["minutes"],
    errors="coerce",
)

seconds_text = parts["seconds"].fillna("0")

one_digit = (
    parts["seconds"].notna()
    & (parts["seconds"].str.len() == 1)
)

print(
    "Single-digit fractional values:",
    f"{int(one_digit.sum()):,}",
)

print(
    "Unparseable records:",
    f"{int(minutes.isna().sum()):,}",
)

# Candidate A:
# 38.3 -> 38 minutes, 03 seconds

seconds_left = pd.to_numeric(
    seconds_text.str.zfill(2),
    errors="coerce",
)

# Candidate B:
# 38.3 -> 38 minutes, 30 seconds

seconds_right = pd.to_numeric(
    seconds_text.str.ljust(2, "0"),
    errors="coerce",
)

df["minutes_left"] = (
    minutes + seconds_left / 60
)

df["minutes_right"] = (
    minutes + seconds_right / 60
)

# Reject invalid seconds and unparseable values.
df.loc[
    (seconds_left >= 60)
    | minutes.isna(),
    "minutes_left",
] = np.nan

df.loc[
    (seconds_right >= 60)
    | minutes.isna(),
    "minutes_right",
] = np.nan

print(
    "Invalid left-padding interpretations:",
    f"{int(df['minutes_left'].isna().sum()):,}",
)

print(
    "Invalid right-padding interpretations:",
    f"{int(df['minutes_right'].isna().sum()):,}",
)

# ==========================================
# 2. SUM TEAM MINUTES PER GAME
# ==========================================

team_games = (
    df.groupby(
        ["game_id", "team_id", "season_start_year"]
    )
    .agg(
        players=("raw_minutes", "size"),
        invalid_left=("minutes_left", lambda x: x.isna().sum()),
        invalid_right=("minutes_right", lambda x: x.isna().sum()),
        total_left=("minutes_left", "sum"),
        total_right=("minutes_right", "sum"),
    )
    .reset_index()
)

# Require at least eight players and complete
# parseable minutes under both interpretations.
usable = team_games.loc[
    (team_games["players"] >= 8)
    & (team_games["invalid_left"] == 0)
    & (team_games["invalid_right"] == 0)
].copy()

# Regulation: 240 team player-minutes.
# Each 5-minute overtime adds 25 minutes.
possible_totals = np.array(
    [240, 265, 290, 315, 340],
    dtype=float,
)

for variant in ["left", "right"]:
    totals = usable[
        f"total_{variant}"
    ].to_numpy(dtype=float)

    distances = np.abs(
        totals[:, None]
        - possible_totals[None, :]
    )

    nearest = distances.argmin(axis=1)

    usable[f"expected_{variant}"] = (
        possible_totals[nearest]
    )

    usable[f"absolute_error_{variant}"] = (
        distances[
            np.arange(len(totals)),
            nearest,
        ]
    )

print("\n=== TEAM-MINUTE CONSERVATION ===")
print(f"Usable team-games: {len(usable):,}")

for variant in ["left", "right"]:
    error = usable[
        f"absolute_error_{variant}"
    ]

    print(f"\nInterpretation: {variant}")
    print(
        f"Median absolute deviation: "
        f"{error.median():.3f} minutes"
    )
    print(
        f"Mean absolute deviation: "
        f"{error.mean():.3f} minutes"
    )
    print(
        f"Within 2 minutes: "
        f"{(error <= 2).mean():.2%}"
    )
    print(
        f"Within 5 minutes: "
        f"{(error <= 5).mean():.2%}"
    )

# ==========================================
# 3. COMPARE THE SAME TEAM-GAMES
# ==========================================

usable["left_better"] = (
    usable["absolute_error_left"]
    < usable["absolute_error_right"]
)

usable["right_better"] = (
    usable["absolute_error_right"]
    < usable["absolute_error_left"]
)

print("\n=== PAIRED COMPARISON ===")

print(
    "Left-padding closer:",
    f"{int(usable['left_better'].sum()):,}",
)

print(
    "Right-padding closer:",
    f"{int(usable['right_better'].sum()):,}",
)

print(
    "Equal errors:",
    f"{int((~usable['left_better'] & ~usable['right_better']).sum()):,}",
)

usable["difference_in_error"] = (
    usable["absolute_error_left"]
    - usable["absolute_error_right"]
)

print("\n=== EXAMPLES WITH LARGE DISAGREEMENTS ===")

examples = usable.iloc[
    np.argsort(
        np.abs(
            usable["difference_in_error"].to_numpy()
        )
    )[::-1][:15]
]

print(
    examples[
        [
            "season_start_year",
            "game_id",
            "players",
            "total_left",
            "total_right",
            "absolute_error_left",
            "absolute_error_right",
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}",
    )
)

# ==========================================
# 4. SAVE
# ==========================================

output = (
    RESULTS / "minutes_encoding_audit.csv"
)

usable.to_csv(output, index=False)

print("\nSaved:", output)

print(
    "\nAudit complete. No database tables changed."
)
