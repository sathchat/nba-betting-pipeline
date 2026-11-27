"""Normalize The Odds API historical featured-market snapshots without network I/O.

These snapshots are *time stamped observations*, not a proof that prices were
bettable by every user. Reject stale quotes. Treat player props separately.
"""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
import numpy as np

COLS = ["provider_event_id", "home_team", "away_team", "commence_time_utc",
        "snapshot_time_utc", "quote_last_update_utc", "bookmaker",
        "market", "selection", "line", "american_odds"]

# Never silently coerce unknown team names into another franchise.
ALIASES = {
    "la clippers": "los angeles clippers",
    "los angeles clippers": "los angeles clippers",
}


def normalized_team(name: str) -> str:
    s = " ".join(str(name).lower().strip().replace(".", "").split())
    return ALIASES.get(s, s)


def utc(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True, errors="coerce")


def parse_snapshot(payload: dict) -> pd.DataFrame:
    snapshot = payload.get("timestamp")
    if not snapshot:
        raise ValueError("Historical snapshot requires top-level 'timestamp' (UTC)")
    rows = []
    for event in payload.get("data", []):
        for book in event.get("bookmakers", []):
            for m in book.get("markets", []):
                key = m.get("key")
                if key not in ("h2h", "spreads", "totals"):
                    continue
                market_updated = m.get("last_update") or book.get("last_update") or snapshot
                for outcome in m.get("outcomes", []):
                    name = outcome.get("name", "")
                    if key == "totals":
                        selection = str(name).lower()
                        if selection not in ("over", "under"):
                            continue
                    else:
                        if normalized_team(name) == normalized_team(event.get("home_team", "")):
                            selection = "home"
                        elif normalized_team(name) == normalized_team(event.get("away_team", "")):
                            selection = "away"
                        else:
                            continue
                    line = outcome.get("point")
                    if key != "h2h" and line is None:
                        continue
                    rows.append({
                        "provider_event_id": str(event["id"]),
                        "home_team": str(event["home_team"]),
                        "away_team": str(event["away_team"]),
                        "commence_time_utc": event.get("commence_time"),
                        "snapshot_time_utc": snapshot,
                        "quote_last_update_utc": market_updated,
                        "bookmaker": str(book.get("key", "")).lower(),
                        "market": key, "selection": selection,
                        "line": float(line) if line is not None else np.nan,
                        "american_odds": outcome.get("price"),
                    })
    return pd.DataFrame(rows, columns=COLS)


def load_odds(path: str | Path) -> pd.DataFrame:
    """Read a directory of raw JSON snapshots OR normalized CSV quotes."""
    path = Path(path)
    if path.is_file() and path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        files = sorted(path.glob("*.json")) if path.is_dir() else [path]
        if not files:
            raise FileNotFoundError(f"No odds JSON snapshots found at {path}")
        dfs = [parse_snapshot(json.loads(f.read_text(encoding="utf-8"))) for f in files]
        df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame(columns=COLS)
    missing = set(COLS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing normalized odds columns: {sorted(missing)}")
    for col in ("snapshot_time_utc", "quote_last_update_utc", "commence_time_utc"):
        df[col] = utc(df[col])
    for col in ("american_odds", "line"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["bookmaker"] = df["bookmaker"].astype(str).str.lower()
    df["selection"] = df["selection"].astype(str).str.lower()
    df["market"] = df["market"].astype(str).str.lower()
    df["home_team_norm"] = df["home_team"].map(normalized_team)
    df["away_team_norm"] = df["away_team"].map(normalized_team)
    df = df[df.market.isin(["h2h", "spreads", "totals"]) & df.american_odds.notna()].copy()
    if df.empty:
        raise ValueError("No h2h, spreads, or totals odds in the supplied input")
    return df.drop_duplicates().reset_index(drop=True)


def match_games(odds: pd.DataFrame, games: pd.DataFrame,
                max_hours_between_starts: float = 4) -> tuple[pd.DataFrame, dict]:
    """Match by canonical teams and start-time proximity; NEVER guess ambiguous IDs."""
    keys = ["game_id", "home_team", "away_team", "tipoff_utc"]
    if not set(keys).issubset(games):
        raise ValueError(f"Games require columns {keys}")
    g = games[keys].copy()
    g["home_team_norm"] = g.home_team.map(normalized_team)
    g["away_team_norm"] = g.away_team.map(normalized_team)
    g["tipoff_utc"] = utc(g.tipoff_utc)
    joined = odds.merge(g[["game_id", "home_team_norm", "away_team_norm", "tipoff_utc"]],
                        on=["home_team_norm", "away_team_norm"], how="left")
    hours = (joined.commence_time_utc - joined.tipoff_utc).abs().dt.total_seconds() / 3600
    joined = joined[hours <= max_hours_between_starts].copy()
    # A provider event should map to exactly one historical game.
    n_matches = joined.groupby("provider_event_id").game_id.nunique()
    ambiguous = n_matches[n_matches != 1].index
    joined = joined[~joined.provider_event_id.isin(ambiguous)].copy()
    # Duplicate provider game ID could be reused across days only by corrupted data.
    joined = joined.drop_duplicates().reset_index(drop=True)
    report = {"odds_input_rows": int(len(odds)), "matched_rows": int(len(joined)),
              "unmatched_rows": int(len(odds)-len(joined)),
              "ambiguous_provider_events": int(len(ambiguous)),
              "matched_games": int(joined.game_id.nunique())}
    return joined, report


def select_quotations(matched: pd.DataFrame, games: pd.DataFrame, bookmaker: str,
                       cutoff_minutes: int = 60, snapshot_max_age_minutes: int = 15,
                       quote_max_age_minutes: int = 120) -> tuple[pd.DataFrame, dict]:
    """One coherent two-sided quote per game/market at a fixed cutoff.

    NEVER forward-fill from an arbitrarily earlier observation. Both sides
    must be observed together at the exact same snapshot and bookmaker.
    """
    g = games[["game_id", "tipoff_utc"]].drop_duplicates("game_id").copy()
    g.tipoff_utc = utc(g.tipoff_utc)
    g["cutoff_utc"] = g.tipoff_utc - pd.Timedelta(minutes=cutoff_minutes)
    # Only the bookmaker declared before evaluation may be used.
    df = matched[matched.bookmaker.eq(bookmaker.lower())].copy()
    df = df.drop(columns=["tipoff_utc", "cutoff_utc"], errors="ignore").merge(g[["game_id", "cutoff_utc"]], on="game_id", how="inner")
    snap_age = (df.cutoff_utc-df.snapshot_time_utc).dt.total_seconds()/60
    quote_age = (df.cutoff_utc-df.quote_last_update_utc).dt.total_seconds()/60
    df = df[snap_age.between(0, snapshot_max_age_minutes) & quote_age.between(0, quote_max_age_minutes) &
            (df.quote_last_update_utc <= df.snapshot_time_utc)].copy()
    paired = []
    for (_, _, _), frame in df.groupby(["game_id", "market", "snapshot_time_utc"], sort=False):
        market = frame.market.iloc[0]
        required = {"h2h": {"home", "away"}, "spreads": {"home", "away"}, "totals": {"over", "under"}}[market]
        if len(frame) != 2 or set(frame.selection) != required:
            continue
        frame = frame.sort_values("selection")
        if market == "spreads":
            if not np.isclose(frame.line.sum(), 0, atol=1e-8):
                continue
        if market == "totals":
            if frame.line.nunique() != 1:
                continue
        if market != "h2h" and not np.isfinite(frame.line).all():
            continue
        paired.append(frame)
    df = pd.concat(paired, ignore_index=True) if paired else df.iloc[:0].copy()
    # Prefer latest eligible observed snapshot. Complete pairs are never mixed.
    if not df.empty:
        df = df.sort_values("snapshot_time_utc").drop_duplicates(
            ["game_id", "market", "selection"], keep="last")
    counts = df.groupby("market").game_id.nunique().to_dict() if not df.empty else {}
    return df.reset_index(drop=True), {"selected_games_by_market": counts,
            "selected_quote_rows": int(len(df)), "bookmaker": bookmaker,
            "prediction_minutes_before_tipoff": cutoff_minutes}
