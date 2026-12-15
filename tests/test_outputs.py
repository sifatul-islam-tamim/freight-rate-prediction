"""Checks the two submission files with Spotter's own validators (score.py),
plus a few things score.py does not check.

Run after `python run.py`:  python -m pytest tests   (or: python tests/test_outputs.py)
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import score  # noqa: E402  Spotter's scorer, unmodified


def test_validation_predictions():
    pred = pd.read_csv(ROOT / "validation_predictions.csv")
    score.validate_predictions(pred)  # raises SystemExit on any format error
    template = pd.read_csv(ROOT / "data" / "validation_predictions_template.csv")
    assert pred["load_id"].tolist() == template["load_id"].tolist(), "row order differs from template"
    # Plausibility: about $0.5-$10 per mile, like the training data.
    loads = pred.merge(pd.read_csv(ROOT / "data" / "validation.csv"), on="load_id")
    assert (loads["predicted_rate"] / loads["distance"]).between(0.5, 10).all()


def test_december_chart():
    dec = score.validate_december(pd.read_csv(ROOT / "data" / "december_chart_inputs.csv"))
    # Same lane every day, so the price should move smoothly with the market.
    assert dec["predicted_rate"].pct_change().abs().max() < 0.05


if __name__ == "__main__":
    test_validation_predictions()
    test_december_chart()
    print("outputs OK")
