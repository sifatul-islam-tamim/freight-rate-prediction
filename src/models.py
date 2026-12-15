"""Models. All of them predict log(rate per mile)."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

SEED = 0
MARKET_COLS = ["days", "market_index", "market_index_day"]
# Daily spread of quote_signal around the baseline (see features.build_features):
# ~0.03 on days where quote equals the true price, ~0.15 on strongly noisy days,
# 0.08-0.13 on mildly noisy days (August and all of Nov-Dec, max 0.128). Daily
# values of the two noisy regimes overlap slightly (0.123-0.13); weekly they do not.
MILD_REGIME = (0.06, 0.13)
# Correlation of log(daily market_index) with time in the training window. Above
# this, market level and time rise or fall together, so a time trend cannot be
# told apart from the market (Jan-Jun: 0.86; Jan-Jul: 0.73; Jan-Oct: -0.11).
MAX_MARKET_TIME_CORR = 0.8

DEFAULT_PARAMS = {
    "hgb": dict(max_iter=600, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20),
    "lgb": dict(n_estimators=800, learning_rate=0.03, num_leaves=31, min_child_samples=20,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8),
}


def target(df: pd.DataFrame) -> pd.Series:
    """Model log($/mile): distance is handled exactly, and errors become relative."""
    return np.log(df["posted_rate"] / df["distance"])


def to_rate(log_rpm: np.ndarray, df: pd.DataFrame) -> np.ndarray:
    return np.exp(log_rpm) * df["distance"].to_numpy()


def fit_predict(kind: str, X_train: pd.DataFrame, y_train, X_test: pd.DataFrame,
                params: dict | None = None) -> np.ndarray:
    p = {**DEFAULT_PARAMS[kind], **(params or {})}
    if kind == "hgb":
        model = HistGradientBoostingRegressor(categorical_features="from_dtype", random_state=SEED, **p)
    else:
        model = lgb.LGBMRegressor(random_state=SEED, verbose=-1, **p)
    return model.fit(X_train, y_train).predict(X_test)


def trend_identifiable(X_train: pd.DataFrame) -> bool:
    """False when market level and time move together in the training window."""
    corr = np.corrcoef(np.log(X_train["market_index_day"]), X_train["days"])[0, 1]
    return corr <= MAX_MARKET_TIME_CORR


def _market_design(X: pd.DataFrame, use_time: bool = True) -> np.ndarray:
    """log(daily market_index) and time in years: the columns the linear layer extrapolates."""
    market = np.log(X["market_index_day"].to_numpy())[:, None]
    return np.c_[market, X["days"].to_numpy() / 365] if use_time else market


def _controls(X: pd.DataFrame) -> np.ndarray:
    """Equipment intercepts and log(distance), so the market/trend slopes are not
    confounded by which loads happen to be in the data on a given day."""
    equipment = pd.get_dummies(X["equipment"]).to_numpy(float)
    return np.c_[equipment, np.log(X["distance"].to_numpy())]


def fit_predict_trend(kind: str, X_train: pd.DataFrame, y_train, X_test: pd.DataFrame,
                      params: dict | None = None, use_time: bool = True) -> np.ndarray:
    """Linear market + time-trend layer, gradient boosting for everything else.

    Trees cannot extrapolate: after October they hold the last level they saw.
    log($/mile) = b*log(daily market_index) + c*years + GBM(lane, equipment,
    distance, weight). The linear part carries the market level and the ~8%/yr
    drift into Nov-Dec; the GBM never sees time or market columns.
    use_time=False drops the trend term (see trend_identifiable).
    """
    y = np.asarray(y_train)
    design = lambda X: _market_design(X, use_time)
    # 1. Least squares on market, trend and simple controls; keep the slopes.
    n_slopes = design(X_train).shape[1]
    coef, *_ = np.linalg.lstsq(np.c_[design(X_train), _controls(X_train)], y, rcond=None)
    slopes = coef[:n_slopes]
    # 2. Boosting learns everything else from what the linear layer leaves.
    structure = lambda X: X.drop(columns=MARKET_COLS)
    rest = fit_predict(kind, structure(X_train), y - design(X_train) @ slopes, structure(X_test), params)
    return rest + design(X_test) @ slopes


def is_mild_regime(X_quote: pd.DataFrame) -> np.ndarray:
    lo, hi = MILD_REGIME
    return X_quote["quote_dev_day_mad"].between(lo, hi).to_numpy()
