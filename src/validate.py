"""Time-based cross-validation.

The loads to predict (Nov-Dec) all come after the training data (Jan-Oct), so
every fold trains on the past and tests on the future; a random split would leak
market conditions from the test period into training.

Run: python -m src.validate [lgb|hgb] [--cities]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import Baseline, build_features, clean, flag_outliers, load
from src.models import fit_predict, fit_predict_trend, is_mild_regime, target, to_rate, trend_identifiable

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def folds(df: pd.DataFrame) -> dict[str, tuple[pd.Series, pd.Series]]:
    """(train mask, test mask) per fold, expanding window.

    Monthly folds test a full unseen month. Half-month folds let the model see
    the first half of a month's quote_signal regime, like the final model sees
    August, whose regime matches Nov-Dec. Two-months-ahead folds skip a month
    between train and test, like December is two months after October;
    ahead2_08 (train Jan-Jun, test the mild-regime August) is the closest analogue.
    """
    d = df["date"]
    out = {}
    for m in (7, 8, 9, 10):
        out[f"month_{m:02d}"] = (d.dt.month < m, d.dt.month == m)
    for m in (8, 9, 10):
        out[f"ahead2_{m:02d}"] = (d.dt.month < m - 1, d.dt.month == m)
    for m, last in ((8, 31), (9, 30), (10, 31)):
        mid = pd.Timestamp(2025, m, 15)
        out[f"late_{m:02d}"] = (d <= mid, (d > mid) & (d <= pd.Timestamp(2025, m, last)))
    return out


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    err = p - y
    return {"MAE": np.mean(np.abs(err)), "RMSE": np.sqrt(np.mean(err**2)),
            "MAPE": 100 * np.mean(np.abs(err) / y), "bias%": 100 * np.mean(err / y)}


def predict_fold(train: pd.DataFrame, test: pd.DataFrame, kind: str = "lgb",
                 params: dict | None = None) -> dict[str, np.ndarray]:
    """Fit every candidate on `train` (outliers already removed), predict `test`.

    "final" is what gets submitted: on mildly-noisy quote days (all of Nov-Dec)
    quote_signal adds nothing, so those loads use the no-quote ensemble; on
    exact or strongly-noisy days the quote-aware model is far better.
    """
    base = Baseline().fit(train)
    y = target(train)
    X_tr, X_te = build_features(train, base, False), build_features(test, base, False)
    Xq_tr, Xq_te = build_features(train, base, True), build_features(test, base, True)
    p = {"baseline": base.predict(test)}
    # If market and time move together in the training window (e.g. Jan-Jun),
    # a time trend is not identifiable: the no-quote models then leave time out.
    timed = trend_identifiable(X_tr)
    drop = [] if timed else ["days"]
    p["gbm"] = to_rate(fit_predict(kind, X_tr.drop(columns=drop), y, X_te.drop(columns=drop), params), test)
    p["trend_gbm"] = to_rate(fit_predict_trend(kind, X_tr, y, X_te, params, use_time=timed), test)
    p["noquote"] = (p["gbm"] + p["trend_gbm"]) / 2
    p["quote"] = to_rate(fit_predict(kind, Xq_tr, y, Xq_te, params), test)
    p["final"] = np.where(is_mild_regime(Xq_te), p["noquote"], p["quote"])
    return p


def split(df: pd.DataFrame, tr_mask: pd.Series, te_mask: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Outliers are flagged inside each fold: training rows on training data only
    (no test labels shape the training set). Test rows get a flag too, used only
    to also report error without the 1.4% label noise."""
    train, test = df[tr_mask], df[te_mask].copy()
    test["outlier"] = flag_outliers(test)
    return train[~flag_outliers(train)], test


def segments(test: pd.DataFrame) -> dict[str, pd.Series]:
    """Groups for the error breakdown: equipment and distance quartile."""
    quartile = pd.qcut(test["distance"], 4, labels=["Q1 shortest", "Q2", "Q3", "Q4 longest"])
    return {"equipment": test["equipment"].astype(str), "distance": quartile.astype(str)}


def run(kind: str = "lgb", params: dict | None = None,
        only: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-fold metrics for every model, and the final model's error by segment."""
    df = clean(load("train_test.csv"))
    rows, seg_rows = [], []
    for name, (tr_mask, te_mask) in folds(df).items():
        if only and name not in only:
            continue
        train, test = split(df, tr_mask, te_mask)
        preds = predict_fold(train, test, kind, params)
        for model, p in preds.items():
            for subset, keep in (("clean", ~test["outlier"]), ("all", test["outlier"] | True)):
                y = test.loc[keep, "posted_rate"].to_numpy()
                rows.append({"fold": name, "model": model, "test_rows": subset, **metrics(y, p[keep.to_numpy()])})
        clean_test = ~test["outlier"].to_numpy()
        for by, groups in segments(test[clean_test]).items():
            for group in groups.unique():
                g = (groups == group).to_numpy()
                y = test.loc[clean_test, "posted_rate"].to_numpy()[g]
                for model in ("baseline", "final"):
                    seg_rows.append({"fold": name, "by": by, "group": group, "model": model, "n": int(g.sum()),
                                     **metrics(y, preds[model][clean_test][g])})
        print(f"done {name}", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(seg_rows)


def unseen_city_check(kind: str = "lgb", n_cities: int = 8, seed: int = 0,
                      params: dict | None = None) -> pd.DataFrame:
    """12% of validation loads touch a city never seen in training. Mimic that:
    hide 8 random cities from Jan-Aug training, then compare Sep-Oct error on
    loads that touch a hidden city with loads that do not."""
    df = clean(load("train_test.csv"))
    cities = sorted(set(df["pickup"]) | set(df["delivery"]))
    hidden = set(np.random.default_rng(seed).choice(cities, n_cities, replace=False))
    touches = df["pickup"].isin(hidden) | df["delivery"].isin(hidden)
    is_train = df["date"].dt.month <= 8
    train, test = split(df, is_train & ~touches, ~is_train)
    preds = predict_fold(train, test, kind, params)
    rows = []
    for model, p in preds.items():
        for group, keep in (("unseen city", touches[~is_train] & ~test["outlier"]),
                            ("seen cities", ~touches[~is_train] & ~test["outlier"])):
            rows.append({"model": model, "group": group,
                         **metrics(test.loc[keep, "posted_rate"].to_numpy(), p[keep.to_numpy()])})
    return pd.DataFrame(rows)


def main() -> None:
    kind = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "lgb"
    REPORTS.mkdir(exist_ok=True)
    if "--cities" in sys.argv:
        res = unseen_city_check(kind)
        res.to_csv(REPORTS / "unseen_city_check.csv", index=False)
        print(res.pivot(index="model", columns="group", values="MAE").round(1).to_string())
        return
    res, seg = run(kind)
    res.to_csv(REPORTS / f"cv_results_{kind}.csv", index=False)
    seg.to_csv(REPORTS / f"error_by_segment_{kind}.csv", index=False)
    clean_rows = res[res.test_rows == "clean"]
    print(clean_rows.pivot(index="model", columns="fold", values="MAE").round(1).to_string())
    print(clean_rows.groupby("model")[["MAE", "RMSE", "MAPE", "bias%"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
