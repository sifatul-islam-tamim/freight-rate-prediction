"""Optuna search for LightGBM settings on the EARLY time folds only.

Tuning uses the July and August folds; September and October stay untouched.
Result (12 trials): 4.6% lower MAE on the tuning folds but only 0.7% on the
untouched folds, worse on the late-August fold that matches Nov-Dec, and 12x
slower. So the pipeline keeps DEFAULT_PARAMS; the best settings are saved to
reports/optuna_best_params.json for reference only.

Run: python -m src.tune [n_trials]
"""
from __future__ import annotations

import json
import sys

import optuna

from src.features import clean, load
from src.validate import REPORTS, folds, metrics, predict_fold, split

TUNE_FOLDS = ("month_07", "month_08")


def main() -> None:
    n_trials = int(sys.argv[1]) if len(sys.argv) > 1 else 25
    df = clean(load("train_test.csv"))
    splits = [split(df, tr, te) for name, (tr, te) in folds(df).items() if name in TUNE_FOLDS]
    splits = [(train, test[~test.outlier]) for train, test in splits]

    def objective(trial: optuna.Trial) -> float:
        params = dict(
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            n_estimators=trial.suggest_int("n_estimators", 300, 1500, step=100),
            num_leaves=trial.suggest_int("num_leaves", 15, 127, log=True),
            min_child_samples=trial.suggest_int("min_child_samples", 10, 200, log=True),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
        )
        maes = [metrics(test.posted_rate.to_numpy(), predict_fold(train, test, "lgb", params)["final"])["MAE"]
                for train, test in splits]
        return sum(maes) / len(maes)

    def save_best(study: optuna.Study, _trial) -> None:
        # Saved after every trial, so stopping the search early keeps the best so far.
        (REPORTS / "optuna_best_params.json").write_text(json.dumps(study.best_params, indent=2))

    REPORTS.mkdir(exist_ok=True)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0))
    study.optimize(objective, n_trials=n_trials, callbacks=[save_best])
    print("best MAE", round(study.best_value, 2), study.best_params)


if __name__ == "__main__":
    main()
