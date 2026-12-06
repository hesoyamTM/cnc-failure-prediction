import argparse
import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean

import numpy as np

from app.adapter.ml.sklearn_forecast import SklearnForecastTrainer
from app.domain.day_ahead import day_ahead_samples
from app.domain.reference import Reading
from app.usecase.dto import DayAheadMetrics
from app.usecase.forecast import DAY_AHEAD_FOLDS
from benchs.forecast.dataset import History, load_history

SCATTER = {"steady_cutting": 0.07, "entry_and_exit": 0.50}
SEEDS = tuple(range(5))
FIELDS = (
    "pr_auc",
    "roc_auc",
    "permutation_p95",
    "precision",
    "recall",
    "false_alarm_rate",
    "failures_warned",
    "failures_total",
)


def scattered(readings: tuple[Reading, ...], variation: float, seed: int) -> tuple[Reading, ...]:
    rng = np.random.default_rng(seed)
    sigma = float(np.sqrt(np.log1p(variation**2)))
    factors = rng.lognormal(-(sigma**2) / 2, sigma, len(readings))
    return tuple(
        replace(reading, vibration_rms_mm_s=reading.vibration_rms_mm_s * float(factor))
        for reading, factor in zip(readings, factors)
    )


def evaluate(history: History, readings: tuple[Reading, ...]) -> DayAheadMetrics:
    known_until = max(r.taken_at for r in readings)
    samples = day_ahead_samples(readings, history.events, known_until)
    return asyncio.run(SklearnForecastTrainer().walk_forward(samples, DAY_AHEAD_FOLDS))


def row(metrics: DayAheadMetrics) -> dict[str, float]:
    return {name: float(getattr(metrics, name)) for name in FIELDS}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("../data"))
    parser.add_argument("--out", type=Path, default=Path("../.local/forecast/day_ahead_noise.json"))
    args = parser.parse_args()
    history = load_history(args.data)
    report: dict[str, object] = {
        "computed_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "seeds": SEEDS,
        "clean": row(evaluate(history, history.readings)),
    }
    print("clean", report["clean"], flush=True)
    for name, variation in SCATTER.items():
        runs = [
            row(evaluate(history, scattered(history.readings, variation, seed))) for seed in SEEDS
        ]
        report[name] = {
            "variation": variation,
            "mean": {field: round(fmean(run[field] for run in runs), 4) for field in FIELDS},
            "min_pr_auc": round(min(run["pr_auc"] for run in runs), 4),
            "max_pr_auc": round(max(run["pr_auc"] for run in runs), 4),
        }
        print(name, report[name], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
