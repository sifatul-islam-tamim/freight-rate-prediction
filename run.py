"""One command: EDA figures, time-based CV, final fit + predictions, Spotter scorer, output checks.

Run: python run.py            (full: about 10-15 min on a laptop CPU)
     python run.py --fast     (skip CV; only fit and predict)
"""
import subprocess
import sys


def step(*args: str) -> None:
    print(f"\n$ python {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, *args], check=True)


if __name__ == "__main__":
    step("-m", "src.eda")
    if "--fast" not in sys.argv:
        step("-m", "src.validate")
        step("-m", "src.validate", "--cities")
    step("-m", "src.predict")
    step("score.py", "--predictions", "validation_predictions.csv",
         "--december-predictions", "data/december_chart_inputs.csv")
    step("tests/test_outputs.py")
