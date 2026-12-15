"""Fit the final models on all of Jan-Oct and write the two submission files.

Run: python -m src.predict
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.features import DATA, city_table, clean, flag_outliers, load
from src.validate import predict_fold

ROOT = Path(__file__).resolve().parents[1]


def december_rows(val: pd.DataFrame, cities: pd.DataFrame) -> pd.DataFrame:
    """The 31 chart rows lack coordinates, market_index and quote_signal.

    Coordinates come from the city table. market_index comes from the
    validation loads of the same day: it is a market-wide daily level, and
    validation.csv gives it for every December day. quote_signal stays absent,
    so these rows are priced by the no-quote ensemble only.
    """
    dec = clean(load("december_chart_inputs.csv").drop(columns="predicted_rate"))
    for side in ("pickup", "delivery"):
        dec[f"{side}_lat"] = dec[side].map(cities["lat"])
        dec[f"{side}_lon"] = dec[side].map(cities["lon"])
    dec["market_index"] = dec["date"].map(val.groupby("date")["market_index"].mean())
    assert dec[["pickup_lat", "delivery_lat", "market_index"]].notna().all().all()
    return dec


def main() -> None:
    train = clean(load("train_test.csv"))
    train = train[~flag_outliers(train)]
    val = clean(load("validation.csv"))
    dec = december_rows(val, city_table(train, val))
    # One fit for both files: the December rows join the test set. Their
    # market_index equals the day's mean and their quote is empty, so they do not
    # change any day-level feature of the validation loads.
    test = pd.concat([val, dec], ignore_index=True)
    pred = predict_fold(train, test, "lgb")
    is_val = test["load_id"].notna().to_numpy()

    out = pd.read_csv(DATA / "validation_predictions_template.csv")[["load_id"]]
    out["predicted_rate"] = out["load_id"].map(pd.Series(pred["final"][is_val], index=val["load_id"])).round(2)
    assert len(out) == 12_000 and out["predicted_rate"].gt(0).all()
    out.to_csv(ROOT / "validation_predictions.csv", index=False)
    on_noquote = np.mean(pred["final"][is_val] == pred["noquote"][is_val])
    print(f"wrote validation_predictions.csv: {on_noquote:.0%} of loads on mild-quote days "
          f"-> no-quote ensemble; median ${out.predicted_rate.median():,.0f}")

    chart = pd.read_csv(DATA / "december_chart_inputs.csv")
    chart["predicted_rate"] = np.round(pred["noquote"][~is_val], 2)   # no quote_signal for these rows
    chart.to_csv(DATA / "december_chart_inputs.csv", index=False)
    print(f"December chart: ${chart.predicted_rate.min():,.0f} - ${chart.predicted_rate.max():,.0f}")


if __name__ == "__main__":
    main()
