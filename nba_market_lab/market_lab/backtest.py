"""Reproducible, market-neutral selection/settlement of archival quotes.

No order placement or bookmaker accounts. Flat stakes. Prices and bet rules
must be frozen *before* inspecting a reserved test season.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, brier_score_loss
from .markets import (american_profit, implied_probability, no_vig_probability,
                      bet_probabilities, expected_units, realized_units, settle)


def candidates_and_scores(preds: pd.DataFrame, quotes: pd.DataFrame,
                          minimum_ev: float = .025) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Consider all three markets on the SAME predeclared book and cutoff.

    One or zero bets per game per market; best available side by model EV,
    not by seeing its realized result. Both quote sides from same book/snapshot.
    """
    if minimum_ev < 0:
        raise ValueError("Minimum EV threshold cannot be negative")
    p = preds[preds.season.between(2020, 2024)].copy()
    if p.empty:
        raise ValueError("No report-period predictions")
    if p[["game_id", "group"]].duplicated().any():
        raise ValueError("Duplicate group-game predictions")
    q = quotes.copy()
    rows = []; scores = []
    for (_, market), qq in q.groupby(["game_id", "market"], sort=False):
        if len(qq) != 2:
            raise ValueError("Odds quotes must contain exactly 2 same-book outcomes per market")
        two = {x.selection: x for x in qq.itertuples(index=False)}
        expected = {"h2h": ("home","away"), "spreads": ("home","away"),
                    "totals": ("over","under")}[market]
        if set(two) != set(expected):
            raise ValueError(f"Unexpected selections {set(two)} for {market}")
        o0, o1 = two[expected[0]], two[expected[1]]
        base_0 = no_vig_probability(float(o0.american_odds), float(o1.american_odds))
        ps = p[p.game_id.astype(str) == str(o0.game_id)]
        for m in ps.itertuples(index=False):
            pro = {}
            for side in expected:
                o = two[side]
                try:
                    pw, push, pl = bet_probabilities(market, side,
                        None if pd.isna(o.line) else float(o.line),
                        float(m.p_home), float(m.margin_pred), float(m.total_pred),
                        float(m.margin_sigma), float(m.total_sigma))
                except ValueError:
                    continue
                fair_conditional = pw/(pw+pl) if (pw+pl) > 0 else np.nan
                result = settle(market, side, None if pd.isna(o.line) else float(o.line),
                                int(m.home_score), int(m.away_score))
                row = {"game_id": m.game_id, "season": int(m.season),
                       "game_date": pd.Timestamp(m.tipoff_utc).date().isoformat(),
                       "group": m.group, "market": market, "bookmaker": o.bookmaker,
                       "selection": side, "line": o.line, "american_odds": o.american_odds,
                       "snapshot_time_utc": o.snapshot_time_utc,
                       "p_win": pw, "p_push": push, "p_loss": pl,
                       "p_win_conditional": fair_conditional,
                       "market_no_vig": base_0 if side == expected[0] else 1-base_0,
                       "market_implied_with_vig": implied_probability(float(o.american_odds)),
                       "expected_units": expected_units(pw, pl, float(o.american_odds)),
                       "result": result,
                       "realized_units": realized_units(result, float(o.american_odds))}
                pro[side] = row
                rows.append(row)
            if len(pro) != 2:
                continue
            chosen = pro[expected[0]]
            # Only non-push observations for proper binary calibration comparison.
            if chosen["result"] != 0 and np.isfinite(chosen["p_win_conditional"]):
                scores.append({"game_id": m.game_id, "season": int(m.season),
                    "group": m.group, "market": market,
                    "home_or_over_win": int(chosen["result"] == 1),
                    "model_prob": chosen["p_win_conditional"],
                    "market_no_vig_prob": chosen["market_no_vig"]})
    candidates = pd.DataFrame(rows)
    if candidates.empty:
        raise ValueError("No predictions matched to valid odds quotes")
    candidates["bet"] = False
    keys = ["group", "game_id", "market"]
    choice = candidates.sort_values(["expected_units", "selection"], ascending=[False,True])
    choice = choice.drop_duplicates(keys, keep="first")
    chosen = choice[choice.expected_units >= minimum_ev]
    candidates.loc[chosen.index, "bet"] = True
    return candidates, pd.DataFrame(scores)


def market_predictive_scores(scored: pd.DataFrame) -> pd.DataFrame:
    """Per-market comparison on exactly the games having two-sided quotes."""
    rows = []
    for (group, market), sub in scored.groupby(["group", "market"]):
        y = sub.home_or_over_win.astype(int)
        a = sub.model_prob.clip(1e-5,1-1e-5)
        b = sub.market_no_vig_prob.clip(1e-5,1-1e-5)
        rows.append({"group": group, "market": market, "nonpush_games": len(sub),
            "model_logloss": log_loss(y,a,labels=[0,1]),
            "market_logloss": log_loss(y,b,labels=[0,1]),
            "model_minus_market_logloss": log_loss(y,a,labels=[0,1]) - log_loss(y,b,labels=[0,1]),
            "model_brier": brier_score_loss(y,a),
            "market_brier": brier_score_loss(y,b),
            "model_minus_market_brier": brier_score_loss(y,a)-brier_score_loss(y,b)})
    return pd.DataFrame(rows).sort_values(["group", "market"]).reset_index(drop=True)


def _cluster_roi_interval(bets: pd.DataFrame, n_boot: int = 1000,
                          seed: int = 42) -> tuple[float, float]:
    """Block bootstrap by game date; exploratory CI, not multiplicity-adjusted."""
    if bets.empty:
        return np.nan, np.nan
    daily = bets.groupby("game_date").agg(units=("realized_units","sum"), n=("bet","size"))
    if len(daily) < 10:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    x = daily[["units", "n"]].to_numpy(float)
    ix = rng.integers(len(x), size=(n_boot,len(x)))
    sample = x[ix].sum(axis=1)
    roi = sample[:,0]/sample[:,1]
    return tuple(np.quantile(roi,[.025,.975]).tolist())


def summarize_bets(candidates: pd.DataFrame) -> tuple[pd.DataFrame,pd.DataFrame]:
    bets = candidates[candidates.bet].copy()
    def summarise(sub, market, group, season):
        chosen = sub[sub.bet]
        lower,upper = _cluster_roi_interval(chosen)
        return {"group": group,"market": market,"season": season,
            "eligible_market_games": int(sub.game_id.nunique()),
            "bets": int(len(chosen)), "bet_rate": len(chosen)/max(1,sub.game_id.nunique()),
            "wins": int((chosen.result==1).sum()), "losses": int((chosen.result==-1).sum()),
            "pushes": int((chosen.result==0).sum()),
            "realized_units": float(chosen.realized_units.sum()),
            "roi": float(chosen.realized_units.mean()) if len(chosen) else np.nan,
            "avg_modeled_ev": float(chosen.expected_units.mean()) if len(chosen) else np.nan,
            "comparable_close_bets": int(chosen.has_comparable_close.sum()) if "has_comparable_close" in chosen else 0,
            "avg_closing_fair_prob_move": float(chosen.closing_fair_probability_move.mean())
                    if "closing_fair_probability_move" in chosen and chosen.has_comparable_close.any()
                    else np.nan,
            "roi_date_bootstrap_95_low": lower, "roi_date_bootstrap_95_high": upper}
    annual = [summarise(sub, market, group, int(year))
              for (group,market,year),sub in candidates.groupby(["group","market","season"])]
    pooled = [summarise(sub,market,group,"2020-2024")
              for (group,market),sub in candidates.groupby(["group","market"])]
    return pd.DataFrame(pooled), pd.DataFrame(annual)


def common_game_comparison(candidates: pd.DataFrame) -> tuple[pd.DataFrame,pd.DataFrame]:
    """Recompute market ROI on intersection of games with all three prices.

    Reporting fair availability does not mean we require a bet in every market.
    """
    required = {"h2h","spreads","totals"}
    common = candidates.groupby(["group","game_id"]).market.agg(lambda x: set(x))
    ids = set(common[common.map(lambda x: required.issubset(x))].index)
    keep = candidates[["group","game_id"]].apply(tuple,axis=1).isin(ids)
    sub = candidates[keep].copy()
    if sub.empty:
        return pd.DataFrame(), pd.DataFrame()
    return summarize_bets(sub)


def write_reports(predictions: pd.DataFrame, model_scores: pd.DataFrame,
                  candidates: pd.DataFrame | None, scored: pd.DataFrame | None,
                  audit: dict, output: str | Path) -> dict:
    folder = Path(output);folder.mkdir(parents=True,exist_ok=True)
    predictions.to_csv(folder/"walkforward_predictions.csv",index=False)
    model_scores.to_csv(folder/"model_by_season.csv",index=False)
    if candidates is None or scored is None:
        audit["odds_backtest"] = "NOT RUN: no archived sportsbook odds loaded"
        (folder/"audit.json").write_text(json.dumps(audit,indent=2,default=str),encoding="utf-8")
        return audit
    candidates.to_csv(folder/"all_side_quotes_and_probabilities.csv",index=False)
    candidates[candidates.bet].to_csv(folder/"simulated_bets.csv",index=False)
    scored.to_csv(folder/"market_probability_scores_game_level.csv",index=False)
    market_predictive_scores(scored).to_csv(folder/"market_vs_model_scoring.csv",index=False)
    season_scores,calibration_bins=probability_diagnostics(scored)
    season_scores.to_csv(folder/"market_probability_scores_by_season.csv",index=False)
    calibration_bins.to_csv(folder/"market_calibration_by_decile.csv",index=False)
    main,year = summarize_bets(candidates)
    main.to_csv(folder/"bet_summary_full_coverage.csv",index=False)
    year.to_csv(folder/"bet_summary_by_season.csv",index=False)
    common,common_year=common_game_comparison(candidates)
    common.to_csv(folder/"bet_summary_common_games.csv",index=False)
    common_year.to_csv(folder/"bet_summary_common_games_by_season.csv",index=False)
    audit["odds_backtest"] = "Development only: 2020-2024; NO FINAL HOLDOUT"
    audit["total_simulated_bets"] = int(candidates.bet.sum())
    audit["common_games_per_group"] = {g:int(n) for g,n in candidates.groupby("group").apply(
        lambda f: sum(f.groupby("game_id").market.nunique()==3), include_groups=False).items()}
    (folder/"audit.json").write_text(json.dumps(audit,indent=2,default=str),encoding="utf-8")
    return audit


def add_closing_line_signals(candidates: pd.DataFrame,
                             close_quotes: pd.DataFrame) -> pd.DataFrame:
    """Attach narrowly comparable near-close market movement.

    This is NOT a full closing-line-value estimator: changing spreads/totals
    cannot be compared by this method. Missing comparables stay NaN.
    The closing line is NEVER used in bet selection.
    """
    out=candidates.copy()
    out["closing_no_vig"] = np.nan
    out["closing_fair_probability_move"] = np.nan
    out["has_comparable_close"] = False
    if close_quotes.empty:
        return out
    pair_values=[]
    for (_,market),q in close_quotes.groupby(["game_id","market"]):
        required = ("home","away") if market!="totals" else ("over","under")
        both={r.selection:r for r in q.itertuples(index=False)}
        if set(both)!=set(required):continue
        try:
            b0=no_vig_probability(float(both[required[0]].american_odds),
                                  float(both[required[1]].american_odds))
        except ValueError:
            continue
        for side in required:
            r=both[side]
            pair_values.append({"game_id":str(r.game_id),"market":market,"selection":side,
                "close_line":r.line,"close_prob":b0 if side==required[0] else 1-b0})
    if not pair_values:return out
    lookup=pd.DataFrame(pair_values)
    out["_match_game_id"]=out.game_id.astype(str)
    lookup=lookup.rename(columns={"game_id":"_match_game_id"})
    out=out.merge(lookup,on=["_match_game_id","market","selection"],how="left",validate="many_to_one")
    is_h2h=out.market.eq("h2h")
    same_line=is_h2h | (out.line.notna() & out.close_line.notna() &
                        (out.line-out.close_line).abs().lt(1e-8))
    mask=same_line & out.close_prob.notna()
    out.loc[mask,"closing_no_vig"]=out.loc[mask,"close_prob"]
    out.loc[mask,"closing_fair_probability_move"] = (
        out.loc[mask,"close_prob"] - out.loc[mask,"market_no_vig"])
    out.loc[mask,"has_comparable_close"]=True
    return out.drop(columns=["_match_game_id","close_line","close_prob"])


def probability_diagnostics(scored: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Season-level sportsbook-vs-model diagnostics and 10-bin calibration."""
    per_year=[]; bins=[]
    for (g,market,season), frame in scored.groupby(["group","market","season"]):
        y=frame.home_or_over_win.astype(int)
        model=frame.model_prob.clip(1e-5,1-1e-5)
        book=frame.market_no_vig_prob.clip(1e-5,1-1e-5)
        per_year.append({"group":g,"market":market,"season":int(season),
            "nonpush_games":len(frame),
            "model_logloss":log_loss(y,model,labels=[0,1]),
            "market_logloss":log_loss(y,book,labels=[0,1]),
            "model_brier":brier_score_loss(y,model),
            "market_brier":brier_score_loss(y,book)})
    df=scored.copy()
    df["prob_bin"] = pd.cut(df.model_prob.clip(0,1),
                   bins=np.linspace(0,1,11),include_lowest=True)
    for (g,market,bin_id), f in df.groupby(["group","market","prob_bin"],observed=True):
        bins.append({"group":g,"market":market,"probability_bin":str(bin_id),
                     "games":len(f),"mean_model_probability":f.model_prob.mean(),
                     "observed_rate":f.home_or_over_win.mean(),
                     "mean_book_no_vig_probability":f.market_no_vig_prob.mean()})
    return pd.DataFrame(per_year),pd.DataFrame(bins)
