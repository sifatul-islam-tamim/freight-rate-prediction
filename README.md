# Freight rate prediction

Predicts the posted rate (USD) of US truckload shipments for Nov-Dec 2025 from
Jan-Oct 2025 history.

## Run it

Python 3.12. Put the four Spotter CSVs in `data/` with these names (they are not
committed to this repo):

```
data/train_test.csv
data/validation.csv
data/validation_predictions_template.csv
data/december_chart_inputs.csv
```

Then:

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python run.py                   # EDA + CV + final fit + predictions + scorer + checks (~10 min, CPU)
python run.py --fast            # skip CV (~1 min)
```

Outputs: `validation_predictions.csv`, the filled `data/december_chart_inputs.csv`,
`scorer_results/candidate_december.png` (from Spotter's `score.py`), and
`reports/` (figures, CV tables). The last step, `tests/test_outputs.py`, re-checks both
submission files with Spotter's own validators plus plausibility and smoothness checks.

## Code map

| File | What it does |
|---|---|
| `src/features.py` | load, clean (weight sign, cap flag), outlier flag, baseline, features |
| `src/models.py` | LightGBM, the market+trend hybrid, the trend safeguard, the quote-regime rule |
| `src/validate.py` | time-based CV folds, metrics, error by segment, unseen-city check |
| `src/tune.py` | Optuna search on the early folds only (result not adopted, see docstring) |
| `src/predict.py` | final fit on Jan-Oct, writes both submission files |
| `src/eda.py` | key facts and the report figures |
| `tests/test_outputs.py` | format and sanity checks of the two submission files |

## Approach in short

- **Target:** log(rate per mile). Distance is handled exactly and errors become relative.
- **Cleaning:** negative weights are a sign error (abs); 47,500 lb is a cap (flagged);
  1.4% of prices are 2.5-5x or 0.15-0.5x similar loads and are unpredictable from any
  feature (classifier AUC 0.50), so they are dropped from training but kept in test metrics.
- **quote_signal switches regime.** On some days it equals the true $/mile, on others it is
  noise. The daily spread of quote vs. a baseline price, computed from features only,
  identifies the regime: exact (~0.03), strong noise (~0.15), mild noise (~0.10).
  Nov-Dec match August, the mild regime, where quote adds nothing (even near-exact quotes
  are less accurate than the model). So:
  - mild-regime days (all of Nov-Dec) use the **no-quote ensemble**;
  - exact / strong-noise days use the **quote-aware model**.
- **No-quote ensemble** = average of
  1. LightGBM with time and daily market level, which tracks recent levels well;
  2. a hybrid: linear layer `log(daily market_index) + time trend` plus LightGBM on the
     rest (lane, equipment, distance, weight). Trees cannot extrapolate past October;
     the linear layer (fitted first, with equipment/distance controls) carries the market
     level and the ~8%/yr drift into Nov-Dec.
- **Safeguard:** a trend is only learnable when market level and time do not move
  together in the training window. If their correlation is above 0.8 (Jan-Jun: 0.86),
  the no-quote models leave time out. Jan-Oct: -0.11, so the submitted model keeps its trend.
- **Validation:** expanding-window, time-ordered folds: train on the past, test the next
  month, the month after next (a one-month gap, like Oct -> Dec) or the second half of a
  month. Outliers are flagged inside each fold from its training rows only.
  Optuna tuning on the Jul/Aug folds only gained 4.6% there but 0.7% on the untouched
  Sep/Oct folds at 12x the run time, so defaults are kept.
  Plus an unseen-city check, since 12% of validation loads touch a new city.
- **December chart:** the 31 rows lack coordinates, market_index and quote_signal.
  Coordinates come from the city table, market_index from the daily mean of the
  validation loads on the same date, and the no-quote ensemble prices them.

## Results (time-based CV, 10 folds, mean over clean test rows)

| Model | MAE | RMSE | MAPE |
|---|---|---|---|
| Baseline (median $/mile by equipment x distance band) | $78.4 | $107.9 | 3.53% |
| No-quote ensemble | $46.2 | $66.7 | 1.97% |
| Quote-aware LightGBM | $50.0 | $72.3 | 2.20% |
| **Final (regime-routed)** | **$36.6** | **$52.9** | **1.52%** |

- **Nov-Dec regime (August folds):** final MAE $34.1 and $31.4 when trained through July or
  mid-August, $60.6 when trained on Jan-Jun only; baseline $75.4, $77.1, $73.3.
- **Safeguard effect:** without it, the Jan-Jun -> August fold scored $124.8 (worse than the
  baseline); the July fold from the same window also improves; no other fold changes.
- **Segments:** MAPE 1.4-1.6% for every equipment type and distance quartile
  (`reports/error_by_segment_lgb.csv`).
- **Unseen cities:** $49.4 on loads touching a city hidden from training vs $47.7 on the rest.

Per-fold tables: `reports/cv_results_lgb.csv` (and `cv_results_hgb.csv`: the same pipeline with
HistGradientBoosting, slightly worse on every model); unseen-city check: `reports/unseen_city_check.csv`;
full write-up: `reports/report.pdf`.

## Limitations and next steps

- Only August of the mild quote regime is in training.
- The trend is extrapolated 1-2 months; a seasonal price hump the market index does not show
  (as in June) cannot be learned from ten months of data, and the holiday season may hold one.
- Per-load error is ~1.5%, but a whole month's level can be off by up to ~2.4%, so a
  fixed-width interval would be overconfident. Next: quantile models with a month-level term,
  learned regime routing, an alert when the daily quote spread changes regime, monthly retraining.

## AI use

I used Claude as an AI pair-programmer to move faster on implementation, experiment
runs and drafting. I reviewed all code, verified every result with time-ordered
validation and Spotter's scorer, and own every modelling decision.
