import argparse
import json
import warnings
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from statistics import fmean, pstdev

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.tree import DecisionTreeClassifier

from app.domain.forecast import FAILURE
from benchs.forecast.audit import audit, failure_intervals
from benchs.forecast.candidates import SEED, logreg
from benchs.forecast.dataset import History, labelled_rows, labels, load_history, matrix
from benchs.forecast.evaluation import development, holdout, score
from benchs.forecast.features import FEATURE_SETS
from benchs.forecast.purged import Fit, pr_auc_cv, purged_cv
from benchs.forecast.stress import perturbed

NOISE_LEVELS = (1.0, 2.0)
NOISE_SEEDS = tuple(range(5))
NULL_SEEDS = tuple(range(10))
SELECT_ON = "noise_1.0"
READINGS_PER_DAY = 8
PRODUCT = FEATURE_SETS["product"]
SCHEDULED = FEATURE_SETS["product+schedule"]
INSTANT = FEATURE_SETS["instant"]

LADDER: tuple[tuple[str, BaseEstimator, tuple[str, ...]], ...] = (
    ("logreg_c0.1_instant4", logreg(0.1), INSTANT),
    ("logreg_c0.1_sensor14", logreg(0.1), PRODUCT),
    ("logreg_c1_sensor14", logreg(1.0), PRODUCT),
    ("logreg_c10_sensor14", logreg(10.0), PRODUCT),
    ("logreg_c1000_sensor14", logreg(1000.0), PRODUCT),
    ("logreg_c10_sensor14+schedule", logreg(10.0), SCHEDULED),
    ("tree_d1_sensor14", DecisionTreeClassifier(max_depth=1, random_state=SEED), PRODUCT),
    (
        "hgb_d2_sensor14",
        HistGradientBoostingClassifier(
            max_depth=2, max_iter=100, learning_rate=0.05, min_samples_leaf=20, random_state=SEED
        ),
        PRODUCT,
    ),
)
NULL_CANDIDATES = ("logreg_c10_sensor14", "logreg_c10_sensor14+schedule")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("../data"))
    parser.add_argument("--out", type=Path, default=Path("../.local/forecast/overfit.json"))
    args = parser.parse_args()
    warnings.simplefilter("ignore", ConvergenceWarning)
    history = load_history(args.data)
    rows = labelled_rows(history)
    report: dict[str, object] = {
        "ran_at": datetime.now(UTC).isoformat(),
        "audit": audit(history, rows),
    }
    print(json.dumps(report["audit"], indent=1, default=str))
    datasets = {"clean": [rows]} | {
        f"noise_{level}": [labelled_rows(perturbed(history, level, seed)) for seed in NOISE_SEEDS]
        for level in NOISE_LEVELS
    }
    ladder: dict[str, dict[str, dict[str, float]]] = {}
    for name, estimator, names in LADDER:
        ladder[name] = {
            label: _mean_fit([purged_cv(estimator, names, d) for d in sets])
            for label, sets in datasets.items()
        }
        print(_line(name, ladder[name]), flush=True)
    chosen = select(ladder)
    print(f"\nselected by the 1-SE rule on {SELECT_ON}: {chosen}")
    nulls = {name: null_test(history, name) for name in NULL_CANDIDATES}
    for name, result in nulls.items():
        print(f"null {name:<30} pr-auc {result['mean']:.3f} ± {result['sd']:.3f}")
    final = {name: holdout_once(rows, name) for name in (chosen, "logreg_c10_sensor14+schedule")}
    for name, result in final.items():
        print(f"holdout {name:<30} {result}")
    report |= {"ladder": ladder, "selected": chosen, "null": nulls, "holdout": final}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, default=str))


def select(ladder: dict[str, dict[str, dict[str, float]]]) -> str:
    scores = {name: result[SELECT_ON] for name, result in ladder.items()}
    best = min(scores.values(), key=lambda s: s["valid_log_loss"])
    limit = best["valid_log_loss"] + best["valid_log_loss_se"]
    return next(name for name, s in scores.items() if s["valid_log_loss"] <= limit)


def null_test(history: History, name: str) -> dict[str, float]:
    estimator, names = _candidate(name)
    periods = {m: s["mean"] for m, s in failure_intervals(history).items()}
    start = min(r.taken_at for r in history.readings)
    span = max(r.taken_at for r in history.readings) - start
    values = []
    for seed in NULL_SEEDS:
        rng = np.random.default_rng(seed)
        offsets = {
            machine: timedelta(
                hours=3
                * (
                    round(READINGS_PER_DAY * period * (int(rng.integers(0, 3)) + 0.5))
                    + int(rng.integers(-2, 3))
                )
            )
            for machine, period in periods.items()
        }
        events = tuple(
            replace(
                e,
                started_at=(moved := start + (e.started_at - start + offsets[e.machine_id]) % span),
                ended_at=moved + (e.ended_at - e.started_at),
            )
            if e.event_type == FAILURE
            else e
            for e in history.events
        )
        values.append(pr_auc_cv(estimator, names, labelled_rows(replace(history, events=events))))
    return {"mean": fmean(values), "sd": pstdev(values), "max": max(values)}


def holdout_once(rows: list, name: str) -> dict[str, float]:
    estimator, names = _candidate(name)
    dev, test = development(rows), holdout(rows)
    fitted = clone(estimator).fit(matrix(dev, names), labels(dev))
    result = score(labels(test), fitted.predict_proba(matrix(test, names))[:, 1])
    return {k: round(v, 4) for k, v in asdict(result).items()}


def _candidate(name: str) -> tuple[BaseEstimator, tuple[str, ...]]:
    return next((e, n) for label, e, n in LADDER if label == name)


def _mean_fit(fits: list[Fit]) -> dict[str, float]:
    return {k: fmean(asdict(f)[k] for f in fits) for k in asdict(fits[0])}


def _line(name: str, result: dict[str, dict[str, float]]) -> str:
    cells = " | ".join(
        f"{label} val {s['valid_log_loss']:.4f}±{s['valid_log_loss_se']:.4f} "
        f"train {s['train_log_loss']:.4f} err {s['errors']:5.1f}"
        for label, s in result.items()
    )
    return f"{name:<30}{cells}"


if __name__ == "__main__":
    main()
