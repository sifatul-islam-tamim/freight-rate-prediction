"""Exploratory data analysis: prints key facts and saves figures for the report.

Run: python -m src.eda
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.features import Baseline, build_features, clean, flag_outliers, load

FIG = Path(__file__).resolve().parents[1] / "reports" / "figures"


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    raw = load("train_test.csv")
    val = load("validation.csv")
    tr = clean(raw)
    tr["rpm"] = tr["posted_rate"] / tr["distance"]
    tr["outlier"] = flag_outliers(tr)

    print(f"train {tr.shape}, {tr.date.min():%Y-%m-%d} to {tr.date.max():%Y-%m-%d}")
    print(f"validation {val.shape}, {val.date.min():%Y-%m-%d} to {val.date.max():%Y-%m-%d}")
    print("missing (train):", raw.isna().sum()[lambda s: s > 0].to_dict())
    print("negative weights:", int((raw.weight < 0).sum()), "| capped at 47,500:", int(tr.weight_capped.sum()))
    print(f"price outliers: {tr.outlier.sum()} rows ({tr.outlier.mean():.1%})")
    print("corr(posted_rate, distance):", round(tr.posted_rate.corr(tr.distance), 3))
    print("median $/mile by equipment:", tr[~tr.outlier].groupby("equipment").rpm.median().round(2).to_dict())
    near = ((tr.quote_signal / tr.rpm - 1).abs() < 0.03).mean()
    print(f"quote_signal within 3% of true $/mile: {near:.0%} of rows")
    seen = set(tr.pickup) | set(tr.delivery)
    new_rows = ~val.pickup.isin(seen) | ~val.delivery.isin(seen)
    print(f"validation rows touching a city never seen in training: {new_rows.sum()} ({new_rows.mean():.0%})")

    # 1. Price vs distance, outliers highlighted
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    ok = tr[~tr.outlier]
    ax.scatter(ok.distance, ok.posted_rate, s=2, alpha=0.25, label="normal")
    ax.scatter(tr[tr.outlier].distance, tr[tr.outlier].posted_rate, s=6, c="crimson", label="flagged outlier")
    ax.set(xlabel="distance (mi)", ylabel="posted_rate ($)", title="Price is mostly distance x rate per mile")
    ax.legend(markerscale=3)
    fig.tight_layout()
    fig.savefig(FIG / "price_vs_distance.png")
    plt.close(fig)

    # 2. Seasonality: market_index vs median $/mile, plus validation months
    tr_m = tr[~tr.outlier].groupby(tr.date.dt.to_period("M")).agg(mi=("market_index", "mean"), rpm=("rpm", "median"))
    va_m = val.groupby(val.date.dt.to_period("M")).market_index.mean()
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    ax.plot(tr_m.index.astype(str), tr_m.mi, "o-", label="market_index (train)")
    ax.plot(va_m.index.astype(str), va_m.values, "o--", label="market_index (validation)")
    ax.set_ylabel("mean market_index")
    ax2 = ax.twinx()
    ax2.plot(tr_m.index.astype(str), tr_m.rpm, "s-", color="gray", label="median $/mile (train)")
    ax2.set_ylabel("median $/mile")
    ax.set_title("Market index is seasonal; Nov-Dec are low-season months")
    fig.legend(loc="lower left", bbox_to_anchor=(0.1, 0.15), fontsize=8)
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(FIG / "seasonality.png")
    plt.close(fig)

    # 3. quote_signal / true $/mile: a spike at 1 plus noise
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    (tr.quote_signal / tr.rpm).clip(0.3, 1.8).hist(bins=120, ax=ax)
    ax.set(xlabel="quote_signal / true $/mile", ylabel="loads", title="quote_signal is exact on ~half the loads, noisy on the rest")
    fig.tight_layout()
    fig.savefig(FIG / "quote_signal.png")
    plt.close(fig)

    # 4. quote_signal regimes: daily spread of quote vs baseline price, by week
    base = Baseline().fit(tr[~tr.outlier])
    val = clean(val)
    spread = []
    for name, df in (("train", tr), ("validation", val)):
        mad = build_features(df, base, with_quote=True).groupby(df.date)["quote_dev_day_mad"].first()
        spread.append(mad.groupby(mad.index.to_period("W").start_time).mean().rename(name))
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    for s_ in spread:
        ax.plot(s_.index, s_.values, "o-", ms=3, label=s_.name)
    bands = ((0, 0.05, "green", "exact: quote = true $/mile"),
             (0.06, 0.13, "orange", "mild noise (Aug, Nov-Dec)"),
             (0.13, 0.2, "red", "strong noise"))
    for lo, hi, color, label in bands:
        ax.axhspan(lo, hi, alpha=0.08, color=color)
        ax.text(spread[0].index[0], (lo + hi) / 2, label, fontsize=7, va="center")
    ax.set(ylabel="daily spread of log(quote / baseline), weekly mean", title="quote_signal switches regime; Nov-Dec match August")
    ax.legend(loc="upper right", fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(FIG / "quote_regimes.png")
    plt.close(fig)
    print(f"figures saved to {FIG}")


if __name__ == "__main__":
    main()
