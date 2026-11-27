"""Optional historical API acquisition. DRY RUN by default.

Never retrieves API data unless a human supplies --execute-paid-api.
Historical odds endpoint has usage charges/credits. Keys are read from env.
One request returns a historical snapshot of featured markets for the league.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import pandas as pd

ROOT = "https://api.the-odds-api.com/v4/historical/sports/basketball_nba/odds"


def fetch_historical_snapshots(timestamps: list[str], output: str,
                              execute_paid_api: bool = False,
                              region: str = "us") -> dict:
    timestamps = [pd.Timestamp(t).tz_convert("UTC") if pd.Timestamp(t).tzinfo
                  else pd.Timestamp(t).tz_localize("UTC") for t in timestamps]
    if len(timestamps) > 50:
        raise ValueError("Cap each API-fetch invocation at 50 timestamps to limit costs")
    base = Path(output); base.mkdir(parents=True,exist_ok=True)
    log = {"requests":len(timestamps),"estimated_usage_credits":len(timestamps)*30,
           "execute_paid_api":execute_paid_api,"saved":[],"skipped_existing":[]}
    print("Historical snapshot requests:",len(timestamps),
          "indicative cost: ~30 credits/request for 1 region x 3 markets. Confirm plan.")
    if not execute_paid_api:
        print("DRY RUN: no API requests made. Pass --execute-paid-api deliberately to spend credits.")
        return log
    key = os.getenv("ODDS_API_KEY", "").strip()
    if not key:
        raise ValueError("Set ODDS_API_KEY in your terminal; never put it in a script")
    for t in timestamps:
        path = base / (t.strftime("%Y%m%dT%H%M%SZ") + ".json")
        if path.exists():
            log["skipped_existing"].append(str(path)); continue
        query = {"apiKey":key,"regions":region,"markets":"h2h,spreads,totals",
                 "oddsFormat":"american","date":t.strftime("%Y-%m-%dT%H:%M:%SZ")}
        req = Request(ROOT+"?"+urlencode(query),headers={"User-Agent":"nba-market-research/0.1"})
        # Never log full URL: it includes user's private key.
        with urlopen(req,timeout=45) as response:
            payload = json.load(response)
            remaining = response.headers.get("x-requests-remaining")
            if remaining is not None:
                print("API credits remaining:",remaining)
        if "timestamp" not in payload or "data" not in payload:
            raise ValueError("Unexpected The Odds API historical schema; no file saved")
        path.write_text(json.dumps(payload),encoding="utf-8")
        log["saved"].append(str(path))
        print("Saved snapshot:",path.name)
    return log


def plan_nba_snapshots(games_csv: str, first_season: int, last_season: int,
                       cutoff_minutes: int = 60, from_date: str | None = None,
                       to_date: str | None = None) -> tuple[list[str], dict]:
    """Return distinct targeted API timestamps from past regular-season starts.

    Season from NBA game ID: 00224xxxxx -> season_start_year=2024.
    This assumes the game's regular-season type and canonical ID formatting.
    Do not use this to request 2025 holdout snapshots yet.
    """
    if first_season < 2020 or last_season > 2024 or first_season > last_season:
        raise ValueError("Only development NBA seasons 2020..2024 may be planned")
    games = pd.read_csv(games_csv,low_memory=False)
    required = {"gameId","gameDateTimeEst","gameType"}
    if not required.issubset(games):
        raise ValueError(f"Games.csv must contain {required}")
    selected = games.copy()
    selected["nba_season"] = ((pd.to_numeric(selected.gameId,errors="coerce")//100000).astype("Int64")%100)+2000
    selected = selected[selected.nba_season.between(first_season,last_season)]
    selected = selected[selected.gameType.astype(str).str.strip().str.lower().eq("regular season")]
    selected["start_utc"] = pd.to_datetime(selected.gameDateTimeEst,errors="coerce").dt.tz_localize(
        "America/New_York",ambiguous="NaT",nonexistent="NaT").dt.tz_convert("UTC")
    if selected.start_utc.isna().any():
        raise ValueError("Some NBA game start timestamps could not be localized")
    # UTC date filters should not change what season a game belongs to.
    local_day = selected.start_utc.dt.tz_convert("America/New_York").dt.date
    if from_date:
        selected=selected[local_day >= pd.Timestamp(from_date).date()]
        local_day=selected.start_utc.dt.tz_convert("America/New_York").dt.date
    if to_date:
        selected=selected[local_day <= pd.Timestamp(to_date).date()]
    requested = selected.start_utc - pd.Timedelta(minutes=cutoff_minutes)
    snapshots = sorted(set(x.strftime("%Y-%m-%dT%H:%M:%SZ") for x in requested))
    return snapshots, {"season_start": first_season,"season_end":last_season,
        "games":len(selected), "distinct_snapshot_requests":len(snapshots),
        "indicative_credits_one_region_three_markets":len(snapshots)*30,
        "warning":"Estimates only; verify vendor billing and archive coverage. Do not fetch in bulk without checking costs."}
