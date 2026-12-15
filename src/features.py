"""Data loading, cleaning and feature building for the freight-rate model."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
WEIGHT_CAP = 47_500.0
START = pd.Timestamp("2025-01-01")
EQUIPMENT = pd.CategoricalDtype(["Dry Van", "Flatbed", "Reefer"])


def load(name: str) -> pd.DataFrame:
    """Read one of the CSVs in data/ and parse the date column."""
    return pd.read_csv(DATA / name, parse_dates=["date"])


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix data-quality issues found in EDA. Never drops rows."""
    df = df.copy()
    # 292 train / 145 validation weights are negative; their prices match the
    # positive ones, so this is a sign error, not a different kind of load.
    df["weight"] = df["weight"].abs()
    # 1,204 rows sit exactly on 47,500 lb: a cap, the true weight is unknown.
    df["weight_capped"] = (df["weight"] == WEIGHT_CAP).astype(int)
    return df


def flag_outliers(df: pd.DataFrame, low: float = 0.6, high: float = 1.6) -> pd.Series:
    """Mark rows whose rate per mile is far from similar loads.

    "Similar" = same equipment and distance decile. Clean rows sit within
    0.9-1.12x of that median; the outliers are 2.5-5x or 0.15-0.5x and cannot be
    predicted from any feature (classifier AUC 0.50), so they are label noise.
    """
    rpm = df["posted_rate"] / df["distance"]
    dist_bin = pd.qcut(df["distance"], 10, labels=False)
    expected = rpm.groupby([df["equipment"], dist_bin]).transform("median")
    ratio = rpm / expected
    return (ratio < low) | (ratio > high)


def city_table(*frames: pd.DataFrame) -> pd.DataFrame:
    """One (lat, lon) per city, taken from pickup and delivery columns."""
    parts = []
    for df in frames:
        for side in ("pickup", "delivery"):
            part = df[[side, f"{side}_lat", f"{side}_lon"]]
            parts.append(part.set_axis(["city", "lat", "lon"], axis=1))
    return pd.concat(parts).drop_duplicates("city").set_index("city")


def haversine_miles(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 3958.8 * np.arcsin(np.sqrt(h))


class Baseline:
    """Median rate per mile by equipment and distance band, times distance.

    Used as the benchmark model and as the reference price that quote_signal is
    compared with. Fitted on training rows only.
    """

    def fit(self, df: pd.DataFrame) -> "Baseline":
        rpm = np.log(df["posted_rate"] / df["distance"])
        self.edges = np.quantile(df["distance"], np.linspace(0, 1, 21))[1:-1]
        self.median = rpm.groupby([df["equipment"], self._band(df)]).median()
        return self

    def _band(self, df: pd.DataFrame) -> np.ndarray:
        return np.digitize(df["distance"], self.edges)

    def rate_per_mile(self, df: pd.DataFrame) -> np.ndarray:
        key = pd.MultiIndex.from_arrays([df["equipment"], self._band(df)])
        return np.exp(self.median.reindex(key).to_numpy())

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.rate_per_mile(df) * df["distance"].to_numpy()


def _mad(s: pd.Series) -> float:
    return (s - s.median()).abs().median()


def build_features(df: pd.DataFrame, baseline: Baseline, with_quote: bool) -> pd.DataFrame:
    """Model inputs. Day-level stats use only feature columns, never prices,
    so they can be computed the same way for validation loads."""
    X = pd.DataFrame(index=df.index)
    X["equipment"] = df["equipment"].astype(EQUIPMENT)
    X["distance"] = df["distance"]
    X["weight"] = df["weight"]
    X["weight_capped"] = df["weight_capped"]
    for col in ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"):
        X[col] = df[col]
    straight = haversine_miles(df["pickup_lat"], df["pickup_lon"], df["delivery_lat"], df["delivery_lon"])
    X["circuity"] = df["distance"] / np.clip(straight, 1, None)
    X["days"] = (df["date"] - START).dt.days
    # market_index has load-level noise (sd 0.025) around a daily level (sd 0.17);
    # the daily mean is a cleaner market signal and fills missing values.
    X["market_index"] = df["market_index"]
    X["market_index_day"] = df.groupby("date")["market_index"].transform("mean")
    if with_quote:
        # quote_signal switches regime over time: on some days it equals the true
        # $/mile, on others it is mostly noise. Its daily spread around the
        # baseline tells the model which regime a day is in.
        dev = pd.Series(np.log(df["quote_signal"] / baseline.rate_per_mile(df)), index=df.index)
        X["quote_signal"] = df["quote_signal"]
        X["quote_dev"] = dev
        X["quote_dev_day_mad"] = dev.groupby(df["date"]).transform(_mad)
        X["quote_dev_day_median"] = dev.groupby(df["date"]).transform("median")
    return X
