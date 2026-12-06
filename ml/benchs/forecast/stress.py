import argparse
import json
import warnings
from dataclasses import replace
from pathlib import Path
from statistics import fmean, pstdev

import numpy as np
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning

from benchs.forecast.candidates import MODELS
from benchs.forecast.dataset import History, labelled_rows, labels, load_history, matrix
from benchs.forecast.evaluation import SPLIT_AT, development, folds, holdout, score
from benchs.forecast.features import FEATURE_SETS

LEVELS = (0.5, 1.0, 2.0)
SEEDS = tuple(range(10))
PERFECT = 0.99995
WARNING_FLIP = 0.1
NORMAL_WARNINGS = 2


def noise_scale(history: History) -> tuple[float, float]:
    calm = [
        r
        for r in history.readings
        if r.state == "RUN" and r.warning_count < NORMAL_WARNINGS and r.taken_at < SPLIT_AT
    ]
    return (
        pstdev(r.spindle_temp_c for r in calm),
        pstdev(r.vibration_rms_mm_s for r in calm),
    )


def perturbed(history: History, level: float, seed: int) -> History:
    rng = np.random.default_rng(seed)
    temp_sd, vib_sd = noise_scale(history)
    readings = []
    for reading in history.readings:
        flip = rng.random() < WARNING_FLIP * level
        readings.append(
            replace(
                reading,
                spindle_temp_c=reading.spindle_temp_c + rng.normal(0, temp_sd * level),
                vibration_rms_mm_s=max(
                    0.0, reading.vibration_rms_mm_s + rng.normal(0, vib_sd * level)
                ),
                warning_count=max(
                    0, reading.warning_count + (int(rng.choice((-1, 1))) if flip else 0)
                ),
            )
        )
    return History(readings=tuple(readings), events=history.events)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("../data"))
    parser.add_argument("--grid", type=Path, default=Path("../.local/forecast/grid.json"))
    parser.add_argument("--out", type=Path, default=Path("../.local/forecast/stress.json"))
    args = parser.parse_args()
    warnings.simplefilter("ignore", ConvergenceWarning)
    history = load_history(args.data)
    print("noise sd (temp, vibration):", noise_scale(history))
    clean = labelled_rows(history)
    dev = development(clean)
    noisy = {
        (level, seed): labelled_rows(perturbed(history, level, seed))
        for level in LEVELS
        for seed in SEEDS
    }
    grid = json.loads(args.grid.read_text())["results"]
    chosen = [r for r in grid if r["cv_pooled"]["pr_auc"] >= PERFECT or r["features"] == "base"]
    results: list[tuple[str, str, dict[str, float]]] = []
    for entry in chosen:
        names = FEATURE_SETS[entry["features"]]
        estimator = MODELS[entry["model"]]
        fitted = [clone(estimator).fit(matrix(t, names), labels(t)) for t, _ in folds(dev)]
        final = clone(estimator).fit(matrix(dev, names), labels(dev))
        row: dict[str, float] = {}
        for level in LEVELS:
            cv, held = [], []
            for seed in SEEDS:
                rows = noisy[(level, seed)]
                valid = [v for _, v in folds(development(rows))]
                y = np.concatenate([labels(v) for v in valid])
                p = np.concatenate(
                    [m.predict_proba(matrix(v, names))[:, 1] for m, v in zip(fitted, valid)]
                )
                cv.append(score(y, p))
                out = holdout(rows)
                held.append(score(labels(out), final.predict_proba(matrix(out, names))[:, 1]))
            row[f"cv_pr_{level}"] = fmean(s.pr_auc for s in cv)
            row[f"cv_brier_{level}"] = fmean(s.brier for s in cv)
            row[f"cv_errors_{level}"] = fmean(s.false_alarms + s.missed for s in cv)
            row[f"holdout_pr_{level}"] = fmean(s.pr_auc for s in held)
            row[f"holdout_errors_{level}"] = fmean(s.false_alarms + s.missed for s in held)
        row["cv_pr_mean"] = fmean(row[f"cv_pr_{level}"] for level in LEVELS)
        results.append((entry["model"], entry["features"], row))
        print(_line(*results[-1]), flush=True)
    results.sort(key=lambda r: -r[2]["cv_pr_mean"])
    args.out.write_text(
        json.dumps(
            {
                "levels": LEVELS,
                "seeds": SEEDS,
                "results": [{"model": m, "features": f, **row} for m, f, row in results],
            },
            indent=1,
        )
    )
    print("\nTop 30 by mean noisy CV PR-AUC")
    for result in results[:30]:
        print(_line(*result))


def _line(model: str, features: str, row: dict[str, float]) -> str:
    cells = " ".join(
        f"x{level}: pr {row[f'cv_pr_{level}']:.4f} err {row[f'cv_errors_{level}']:5.1f}"
        f" hold {row[f'holdout_pr_{level}']:.4f}/{row[f'holdout_errors_{level}']:4.1f} |"
        for level in LEVELS
    )
    return f"{features:<25}{model:<22}{cells} mean {row['cv_pr_mean']:.4f}"


if __name__ == "__main__":
    main()
