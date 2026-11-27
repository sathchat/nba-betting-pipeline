"""Read existing research tables without modifying the original DuckDB.

The source of truth for results is the raw `games` table or Games.csv;
features are always taken from the existing point-in-time feature tables.
No holdout (season_start_year >= 2025) is loaded into model experiments.
"""
from __future__ import annotations
import json
from pathlib import Path
import re
import pandas as pd
import numpy as np

TABLES = ["model_features_v3", "model_features_v4_ranked",
          "model_features_v4_structural", "model_features_v4_experience"]
SUSPECT_GAME_IDS = {20400090, 21000028, 22400627, 22400988}
META = {"game_id", "season", "season_start_year", "season_year", "game_date",
        "game_datetime", "game_type", "home_team_id", "away_team_id",
        "home_team", "away_team", "home_team_name", "away_team_name",
        "home_score", "away_score", "home_points", "away_points",
        "home_win", "away_win", "winner", "winner_id", "target", "y",
        "point_margin", "home_margin", "score_margin", "total_points",
        "actual", "result", "requires_boxscore_review"}
# Exact-match and explicit final-score checks only: don't exclude valid
# trailing-roll statistics merely because their names contain "win"/"score".
SUSPECT_PATTERN = re.compile(r"(^actual_|_actual$|^final_|_final$|^target_|_target$|^postgame_|_postgame$|^label_|_label$)", re.I)


def feature_manifest(schemas: dict[str, list[str]]) -> dict[str, list[str]]:
    for t in TABLES:
        if t not in schemas:
            raise ValueError(f"Missing required feature table: {t}")
    v3 = set(schemas[TABLES[0]])
    structural = set(schemas[TABLES[2]]) - set(schemas[TABLES[1]])
    experience = set(schemas[TABLES[3]]) - set(schemas[TABLES[2]])
    # "ranked" features are intentionally not part of the core model.
    available = set(schemas[TABLES[3]])
    clean = lambda names: sorted(x for x in names if x in available and
                                 x.lower() not in META and
                                 not SUSPECT_PATTERN.search(x))
    out = {
        "v3": clean(v3),
        "v3_struct": clean(v3 | structural),
        "v3_exp": clean(v3 | experience),
        "core": clean(v3 | structural | experience),
    }
    if not out["v3"] or not out["core"]:
        raise ValueError("Could not construct core feature manifest")
    return out


def inspect_database(db_path: str | Path, output_path: str | Path | None = None) -> dict:
    import duckdb
    db_path = Path(db_path)
    if not db_path.is_file():
        raise FileNotFoundError(f"DuckDB file is missing: {db_path}")
    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        tables = [r[0] for r in conn.execute("SHOW TABLES").fetchall()]
        schemas = {}
        for name in TABLES:
            if name not in tables:
                raise ValueError(f"Missing {name}; available tables: {tables[:30]}")
            schemas[name] = [x[0] for x in conn.execute(f"DESCRIBE {name}").fetchall()]
        season_name = next((c for c in ("season_start_year", "season", "season_year")
                            if c in schemas[TABLES[-1]]), None)
        if season_name is None:
            raise ValueError("Final feature table lacks identifiable season column")
        games_count = conn.execute(f"SELECT COUNT(*) FROM {TABLES[-1]}").fetchone()[0]
        out = {"tables": tables, "feature_columns_per_table": {k: len(v) for k,v in schemas.items()},
               "feature_groups": feature_manifest(schemas), "season_column": season_name,
               "feature_game_rows": games_count}
        if "games" in tables:
            out["games_columns"] = [r[0] for r in conn.execute("DESCRIBE games").fetchall()]
        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            Path(output_path).write_text(json.dumps(out, indent=2), encoding="utf-8")
        return out
    finally:
        conn.close()


def add_game_metadata(data: pd.DataFrame, games: pd.DataFrame,
                      training_through: int = 2024) -> tuple[pd.DataFrame, dict]:
    needed = {"game_id", "season"}
    if not needed.issubset(data):
        raise ValueError(f"Feature data must have {needed}")
    data = data.copy()
    data["game_id"] = data.game_id.astype(str).str.lstrip("0")
    data["season"] = pd.to_numeric(data.season, errors="coerce")
    if data.game_id.duplicated().any():
        raise ValueError("Duplicate game IDs in model feature table")
    # Holdout guard BEFORE score-joining / model fitting.
    if data.season.max() >= 2025:
        data = data[data.season <= training_through].copy()
    raw = games.copy()
    if "gameId" in raw:
        raw["game_id"] = raw.gameId.astype(str).str.replace(r"\.0$", "", regex=True).str.lstrip("0")
    if "game_id" not in raw:
        raise ValueError("Games must contain gameId or game_id")
    if "hometeamCity" in raw:
        raw["home_team"] = (raw.hometeamCity.fillna("").astype(str).str.strip() + " " +
                            raw.hometeamName.fillna("").astype(str).str.strip()).str.strip()
        raw["away_team"] = (raw.awayteamCity.fillna("").astype(str).str.strip() + " " +
                            raw.awayteamName.fillna("").astype(str).str.strip()).str.strip()
    if "gameDateTimeEst" in raw:
        raw["tipoff_utc"] = pd.to_datetime(raw.gameDateTimeEst, errors="coerce").dt.tz_localize(
            "America/New_York", ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
    elif "tipoff_utc" in raw:
        raw["tipoff_utc"] = pd.to_datetime(raw.tipoff_utc, utc=True, errors="coerce")
    else:
        raise ValueError("Games require gameDateTimeEst or tipoff_utc")
    if "homeScore" in raw:
        raw["home_score"] = pd.to_numeric(raw.homeScore, errors="coerce")
        raw["away_score"] = pd.to_numeric(raw.awayScore, errors="coerce")
    elif "home_score" not in raw or "away_score" not in raw:
        raise ValueError("Games require homeScore and awayScore (or snake-case equivalents)")
    cols = ["game_id", "home_team", "away_team", "tipoff_utc", "home_score", "away_score"]
    if raw.game_id.duplicated().any():
        raise ValueError("Multiple games have the same game ID")
    out = data.merge(raw[cols], on="game_id", how="left", validate="one_to_one")
    initial_rows = len(out)
    invalid = out.home_score.isna() | out.away_score.isna() | (out.home_score == out.away_score)
    invalid |= (out.home_score < 1) | (out.away_score < 1) | out.tipoff_utc.isna()
    invalid |= out.game_id.isin({str(i) for i in SUSPECT_GAME_IDS})
    invalid |= out.home_team.isna() | out.away_team.isna()
    out = out[~invalid].copy()
    out["home_score"] = out.home_score.astype(int)
    out["away_score"] = out.away_score.astype(int)
    out["home_win"] = (out.home_score > out.away_score).astype(int)
    out["home_margin"] = out.home_score - out.away_score
    out["total_points"] = out.home_score + out.away_score
    if out.season.max() >= 2025:
        raise AssertionError("Holdout season entered the training frame")
    audit = {"source_feature_rows": initial_rows, "valid_rows": len(out),
             "removed_incomplete_or_suspect": int(invalid.sum()),
             "max_season": int(out.season.max()), "unique_games": int(out.game_id.nunique())}
    return out.sort_values(["season", "tipoff_utc", "game_id"]).reset_index(drop=True), audit


def load_from_duckdb(db_path: str, group_names: list[str], games_csv: str | None = None,
                     min_season: int = 2015) -> tuple[pd.DataFrame, dict, dict]:
    import duckdb
    audit = inspect_database(db_path)
    manifest = audit["feature_groups"]
    unknown = set(group_names) - set(manifest)
    if unknown:
        raise ValueError(f"Unknown feature groups: {unknown}")
    needed = sorted(set().union(*(manifest[g] for g in group_names)))
    season_col = audit["season_column"]
    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        # Explicit projection avoids loading the original 6,000+ columns.
        def ident(s): return '"' + s.replace('"','""') + '"'
        fields = [f"{ident('game_id')} AS game_id", f"{ident(season_col)} AS season"]
        fields.extend(ident(c) for c in needed)
        features = conn.execute(f"SELECT {', '.join(fields)} FROM model_features_v4_experience "
                                f"WHERE {ident(season_col)} BETWEEN ? AND 2024", [min_season]).df()
        if games_csv:
            games = pd.read_csv(games_csv, low_memory=False)
        else:
            if "games" not in audit["tables"]:
                raise ValueError("DuckDB has no games table; supply --games-csv")
            games = conn.execute("SELECT * FROM games").df()
    finally:
        conn.close()
    data, join_audit = add_game_metadata(features, games)
    audit.update(join_audit)
    return data, manifest, audit


def load_from_csv(features_csv: str, games_csv: str,
                  manifest_json: str, group_names: list[str],
                  min_season: int = 2015) -> tuple[pd.DataFrame, dict, dict]:
    config = json.loads(Path(manifest_json).read_text(encoding="utf-8"))
    manifest = config.get("feature_groups", config)
    allowed = sorted(set().union(*(manifest[g] for g in group_names)))
    hdr = list(pd.read_csv(features_csv, nrows=0).columns)
    season_col = next((c for c in ("season_start_year", "season", "season_year") if c in hdr), None)
    if season_col is None:
        raise ValueError("Feature CSV must provide season_start_year or season")
    missing = set(allowed) - set(hdr)
    if missing:
        raise ValueError(f"Feature CSV lacks {len(missing)} expected features, e.g. {sorted(missing)[:10]}")
    usecols = ["game_id", season_col] + [c for c in allowed if c not in {"game_id", season_col}]
    features = pd.read_csv(features_csv, usecols=usecols, low_memory=False)
    features = features.rename(columns={season_col: "season"})
    features = features[features.season.between(min_season, 2024)]
    games = pd.read_csv(games_csv, low_memory=False)
    data, audit = add_game_metadata(features, games)
    return data, manifest, audit
