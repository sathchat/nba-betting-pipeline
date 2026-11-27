"""Walk-forward, point-in-time model fits for 3 linked NBA markets.

Validation 2019 is a calibration seed. Report seasons 2020-2024 only.
Calibration of home-win probs and margin/total uncertainty uses solely
previous out-of-sample validation folds. No 2025 data or odds used.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.special import logit, expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, brier_score_loss, mean_absolute_error, mean_squared_error
from xgboost import XGBClassifier, XGBRegressor

@dataclass(frozen=True)
class Settings:
    first_train: int = 2015
    first_validation: int = 2019
    first_report: int = 2020
    last_report: int = 2024
    n_estimators: int = 250
    max_depth: int = 2
    learning_rate: float = 0.04
    min_child_weight: int = 15
    n_jobs: int = 4


def model_params(s: Settings) -> dict:
    return dict(n_estimators=s.n_estimators, max_depth=s.max_depth,
                learning_rate=s.learning_rate, min_child_weight=s.min_child_weight,
                subsample=.85, colsample_bytree=.85, reg_lambda=15,
                reg_alpha=.1, tree_method="hist", n_jobs=s.n_jobs,
                random_state=42)


def make_numeric(data: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return data[cols].apply(pd.to_numeric, errors="coerce").astype("float32")


def run_walkforward(data: pd.DataFrame, columns: list[str], group: str,
                    s: Settings | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    s = s or Settings()
    if data.season.max() > 2024:
        raise AssertionError("Reserved 2025+ season must not enter training")
    if len(columns) != len(set(columns)):
        raise ValueError("Duplicate features")
    if not columns or any(c not in data.columns for c in columns):
        raise ValueError("Missing or empty predictor list")
    if any(c in ("home_win", "home_margin", "total_points", "home_score", "away_score") for c in columns):
        raise ValueError("Detected postgame target among predictors")
    years = sorted(int(x) for x in data.season.unique())
    if s.first_validation not in years:
        raise ValueError(f"Cannot validate season {s.first_validation}; available {years}")
    X = make_numeric(data, columns)
    y_cls = data.home_win.to_numpy(int)
    y_margin = data.home_margin.to_numpy(float)
    y_total = data.total_points.to_numpy(float)
    record = []
    for year in range(s.first_validation, s.last_report+1):
        train_idx = np.flatnonzero((data.season >= s.first_train) & (data.season < year))
        valid_idx = np.flatnonzero(data.season == year)
        if not len(valid_idx):
            raise ValueError(f"No games for validation season {year}")
        if len(train_idx) < 1000:
            raise ValueError(f"Insufficient training history for {year}: {len(train_idx)}")
        cls = XGBClassifier(**model_params(s), objective="binary:logistic", eval_metric="logloss")
        margin = XGBRegressor(**model_params(s), objective="reg:squarederror")
        total = XGBRegressor(**model_params(s), objective="reg:squarederror")
        cls.fit(X.iloc[train_idx], y_cls[train_idx])
        margin.fit(X.iloc[train_idx], y_margin[train_idx])
        total.fit(X.iloc[train_idx], y_total[train_idx])
        p_raw = np.clip(cls.predict_proba(X.iloc[valid_idx])[:,1], 1e-5, 1-1e-5)
        m_pred = margin.predict(X.iloc[valid_idx]); t_pred = total.predict(X.iloc[valid_idx])
        # CALIBRATION: only previous validation predictions, NEVER this year.
        prior = pd.DataFrame(record)
        prior = prior[prior.season < year] if not prior.empty else prior
        if len(prior) >= 400 and prior.home_win.nunique() == 2:
            cal = LogisticRegression(C=1.0, solver="lbfgs", random_state=42)
            cal.fit(logit(np.clip(prior.p_home_raw.to_numpy(float),1e-5,1-1e-5)).reshape(-1,1),
                    prior.home_win.to_numpy(int))
            p_cal = cal.predict_proba(logit(p_raw).reshape(-1,1))[:,1]
            margin_sigma = float(np.sqrt(np.mean((prior.home_margin - prior.margin_pred)**2)))
            total_sigma = float(np.sqrt(np.mean((prior.total_points - prior.total_pred)**2)))
        else:
            p_cal = p_raw.copy()
            margin_sigma, total_sigma = float("nan"), float("nan")
        pred = data.iloc[valid_idx][["game_id", "season", "tipoff_utc",
                                     "home_team", "away_team", "home_score", "away_score",
                                     "home_win", "home_margin", "total_points"]].copy()
        pred["group"] = group
        pred["p_home_raw"] = p_raw
        pred["p_home"] = np.clip(p_cal, 1e-5, 1-1e-5)
        pred["margin_pred"] = m_pred
        pred["total_pred"] = t_pred
        pred["margin_sigma"] = margin_sigma
        pred["total_sigma"] = total_sigma
        record.extend(pred.to_dict("records"))
    preds = pd.DataFrame(record)
    scored = preds[preds.season >= s.first_report].copy()
    results = []
    for (group, season), sub in scored.groupby(["group", "season"]):
        results.append({"group": group, "season": season, "games": len(sub),
            "winner_logloss": log_loss(sub.home_win, sub.p_home, labels=[0,1]),
            "winner_brier": brier_score_loss(sub.home_win, sub.p_home),
            "winner_accuracy": np.mean((sub.p_home >= .5) == sub.home_win),
            "margin_mae": mean_absolute_error(sub.home_margin, sub.margin_pred),
            "margin_rmse": np.sqrt(mean_squared_error(sub.home_margin, sub.margin_pred)),
            "total_mae": mean_absolute_error(sub.total_points, sub.total_pred),
            "total_rmse": np.sqrt(mean_squared_error(sub.total_points, sub.total_pred)),
            "margin_sigma": sub.margin_sigma.iloc[0],
            "total_sigma": sub.total_sigma.iloc[0]})
    return preds, pd.DataFrame(results)
