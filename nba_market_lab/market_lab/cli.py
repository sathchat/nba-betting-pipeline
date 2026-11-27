"""CLI for NBA market laboratory; no wagers placed."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import pandas as pd
from .source import inspect_database, load_from_duckdb, load_from_csv
from .models import Settings, run_walkforward
from .odds import load_odds, match_games, select_quotations
from .backtest import candidates_and_scores, write_reports, add_closing_line_signals
from .api import fetch_historical_snapshots, plan_nba_snapshots


def evaluate(preds: pd.DataFrame, path: str, out: str, bookmaker: str,
             ev_threshold: float, cutoff_minutes: int,
             snapshot_max_age: int, quote_max_age: int,
             output_audit: dict | None = None):
    if preds.season.max() >= 2025:
        raise ValueError("Reserved season 2025+ found in predictions; refusing analysis")
    quotes = load_odds(path)
    games = preds.drop_duplicates("game_id")[["game_id","home_team","away_team","tipoff_utc"]].copy()
    matched, match_audit = match_games(quotes, games)
    chosen, selection_audit = select_quotations(matched, games, bookmaker,
                          cutoff_minutes, snapshot_max_age, quote_max_age)
    audit = {**(output_audit or {}), "odds_match":match_audit, "odds_selection":selection_audit,
             "min_modeled_ev":ev_threshold,
             "market_comparison_note":"Development results; no claim of profitable edge",
             "pricing_mode":"Fixed single bookmaker, no hindsight line shopping"}
    if chosen.empty:
        raise ValueError("No valid odds: inspect timestamps, team names, bookmaker, and snapshot freshness. "
                         "No prices are forward-filled or invented.")
    candidates, scored = candidates_and_scores(preds, chosen, ev_threshold)
    # Optional closing prices from the SAME input dataset: within 5min of tipoff.
    # Only comparable at identical spread/total thresholds. No bet decisions use this.
    closing, close_audit = select_quotations(matched,games,bookmaker,5,
                                             snapshot_max_age,quote_max_age)
    candidates = add_closing_line_signals(candidates,closing)
    audit["closing_quote_coverage"] = close_audit
    # Caller may save model-only outputs separately. This writes all reports.
    return candidates,scored,audit


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    inspect = sub.add_parser("inspect",help="Read-only inspect current DuckDB schemas")
    inspect.add_argument("--db",default="data/nba.duckdb")
    inspect.add_argument("--out",default="data/results/market_lab/feature_manifest.json")
    ingest = sub.add_parser("normalize-odds",help="Convert historical snapshot JSON to normalized CSV")
    ingest.add_argument("--input",required=True)
    ingest.add_argument("--out",required=True)
    plan = sub.add_parser("plan-odds",help="Estimate historical snapshot count/credits; NO API calls")
    plan.add_argument("--games-csv",required=True)
    plan.add_argument("--first-season",type=int,default=2020)
    plan.add_argument("--last-season",type=int,default=2020)
    plan.add_argument("--cutoff-minutes",type=int,default=60)
    plan.add_argument("--from-date",help="Optional start of pilot date range, YYYY-MM-DD (Eastern)")
    plan.add_argument("--to-date",help="Optional end of pilot date range, YYYY-MM-DD (Eastern)")
    plan.add_argument("--out",default="data/odds_request_plan.txt")
    fetch = sub.add_parser("fetch-odds",help="Optional paid historical The Odds API snapshots; dry run by default")
    fetch.add_argument("--at",action="append",default=[],help="ISO8601 UTC timestamp; repeat or use --timestamps-file")
    fetch.add_argument("--out",default="data/odds_history")
    fetch.add_argument("--timestamps-file",help="Optional file of UTC timestamps; fetch max 50 per invocation")
    fetch.add_argument("--skip-first",type=int,default=0)
    fetch.add_argument("--max-requests",type=int,default=10)
    fetch.add_argument("--execute-paid-api",action="store_true")
    fetch.add_argument("--region",default="us")
    def odds_flags(p):
        p.add_argument("--odds",help="Directory of historical snapshot JSON or normalized CSV")
        p.add_argument("--bookmaker",default="draftkings",help="Fixed book chosen before evaluation")
        p.add_argument("--ev-threshold",type=float,default=.025,
                       help="Minimum expected profit units per $1 wager; default .025")
        p.add_argument("--cutoff-minutes",type=int,default=60)
        p.add_argument("--snapshot-max-age",type=int,default=15)
        p.add_argument("--quote-max-age",type=int,default=120)
        p.add_argument("--out",default="data/results/market_lab")
    run = sub.add_parser("run",help="Train 3 targets with walk-forward evaluation")
    run.add_argument("--db",default="data/nba.duckdb")
    run.add_argument("--games-csv",help="Optional Games.csv file; otherwise read DuckDB games table")
    run.add_argument("--features-csv",help="Optional feature CSV alternative to DuckDB")
    run.add_argument("--feature-manifest",help="Needed when using --features-csv")
    run.add_argument("--groups",nargs="+",default=["v3","core"],
                     choices=["v3","v3_struct","v3_exp","core"])
    run.add_argument("--n-estimators",type=int,default=250)
    run.add_argument("--n-jobs",type=int,default=4)
    run.add_argument("--last-report",type=int,default=2024)
    odds_flags(run)
    eva = sub.add_parser("evaluate",help="Use saved model predictions against archival odds without retraining")
    eva.add_argument("--predictions",required=True)
    odds_flags(eva)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "inspect":
        a = inspect_database(args.db,args.out)
        print(json.dumps({"feature_columns_per_table":a["feature_columns_per_table"],
                          "group_column_counts":{k:len(v) for k,v in a["feature_groups"].items()},
                          "feature_game_rows":a["feature_game_rows"],
                          "saved_feature_manifest":args.out},indent=2))
        return
    if args.command == "normalize-odds":
        data = load_odds(args.input);Path(args.out).parent.mkdir(parents=True,exist_ok=True)
        keep = [c for c in data if not c.endswith("_norm")]
        data[keep].to_csv(args.out,index=False)
        print(f"Wrote {len(data):,} normalized side quotes to {args.out}")
        return
    if args.command == "plan-odds":
        moments,summary=plan_nba_snapshots(args.games_csv,args.first_season,
                                             args.last_season,args.cutoff_minutes,args.from_date,args.to_date)
        Path(args.out).parent.mkdir(parents=True,exist_ok=True)
        Path(args.out).write_text("\n".join(moments)+"\n",encoding="utf-8")
        print(json.dumps({**summary,"saved_request_plan":args.out},indent=2))
        return
    if args.command == "fetch-odds":
        stamps=list(args.at)
        if args.timestamps_file:
            stamps += [line.strip() for line in Path(args.timestamps_file).read_text().splitlines() if line.strip()]
        stamps=stamps[args.skip_first:args.skip_first+args.max_requests]
        if not stamps:raise ValueError("No timestamps requested (--at or --timestamps-file)")
        print(json.dumps(fetch_historical_snapshots(stamps,args.out,
                          args.execute_paid_api,args.region),indent=2))
        return
    if args.command == "run":
        if args.last_report > 2024 or args.last_report < 2020:
            raise ValueError("Development report end season must be 2020..2024. Never evaluate 2025 here.")
        if args.features_csv:
            if not args.feature_manifest or not args.games_csv:
                raise ValueError("CSV mode requires --features-csv --feature-manifest --games-csv")
            data, manifest, audit = load_from_csv(args.features_csv,args.games_csv,
                                                  args.feature_manifest,args.groups)
        else:
            data, manifest, audit = load_from_duckdb(args.db,args.groups,args.games_csv)
        config = Settings(last_report=args.last_report,n_estimators=args.n_estimators,n_jobs=args.n_jobs)
        predictions=[]; by_year=[]
        for group in args.groups:
            cols = manifest[group]
            print(f"Fitting 3 models x 2019..{args.last_report} for group {group} ({len(cols)} columns)", flush=True)
            p, s = run_walkforward(data,cols,group,config)
            predictions.append(p);by_year.append(s)
            print(s.round(4).to_string(index=False),flush=True)
        preds = pd.concat(predictions,ignore_index=True)
        metrics = pd.concat(by_year,ignore_index=True)
        audit["feature_group_sizes"] = {g:len(manifest[g]) for g in args.groups}
        audit["settings"] = vars(config)
        Path(args.out).mkdir(parents=True,exist_ok=True)
        if args.odds:
            cand,scored,audit = evaluate(preds,args.odds,args.out,args.bookmaker,
                args.ev_threshold,args.cutoff_minutes,args.snapshot_max_age,
                args.quote_max_age,audit)
        else:
            cand = scored = None
        write_reports(preds,metrics,cand,scored,audit,args.out)
        print("Files saved:",Path(args.out).resolve())
        if not args.odds:print("No odds supplied: model comparison only; no betting edge measured.")
        return
    if args.command == "evaluate":
        if not args.odds:raise ValueError("evaluate requires --odds")
        preds=pd.read_csv(args.predictions)
        preds.tipoff_utc=pd.to_datetime(preds.tipoff_utc,utc=True,errors="raise")
        if preds.season.max()>=2025:raise ValueError("Reserved 2025 season encountered")
        model_path=Path(args.predictions).parent/"model_by_season.csv"
        scores=pd.read_csv(model_path) if model_path.exists() else pd.DataFrame()
        cand,scored,audit=evaluate(preds,args.odds,args.out,args.bookmaker,
                args.ev_threshold,args.cutoff_minutes,args.snapshot_max_age,args.quote_max_age)
        write_reports(preds,scores,cand,scored,audit,args.out)
        print("Saved evaluation:",Path(args.out).resolve())
        return

if __name__ == "__main__":
    main()
