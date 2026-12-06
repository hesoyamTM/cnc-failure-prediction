import argparse
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from app.domain.forecast import FAILURE, by_machine, operating
from benchs.forecast.dataset import History, load_history

STEP_H = 3.0
STEPS = 5
TOLERANCE_H = 0.25
BASELINE_H = 24.0
BASELINE_READINGS = 8
HORIZON_H = 24.0
RECALL_WEIGHT = 2.0
FEATURES = ("last", "mean", "max", "min", "slope_per_h")
RUNNING = "RUN"


def level_features(hours: np.ndarray, level: np.ndarray, base: float) -> list[float]:
    slope = float(np.polyfit(hours, level, 1)[0]) if len(level) >= 3 else 0.0
    return [
        float(level[-1] / base),
        float(level.mean() / base),
        float(level.max() / base),
        float(level.min() / base),
        slope / base,
    ]


def bearing_windows(cache: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    stored = np.load(cache)
    rms, labels, runs = stored["features"][:, 0], stored["labels"], stored["runs"]
    bearings, left = stored["bearings"], stored["hours_left"]
    base_ratio = stored["features"][:, 13]
    x, y, groups = [], [], []
    for run in np.unique(runs):
        for bearing in np.unique(bearings[runs == run]):
            part = np.flatnonzero((runs == run) & (bearings == bearing))
            order = part[np.argsort(-left[part])]
            hours = -left[order]
            base = float(np.median(rms[order] / base_ratio[order]))
            for position, index in enumerate(order):
                wanted = hours[position] - STEP_H * np.arange(STEPS - 1, -1, -1)
                nearest = np.searchsorted(hours, wanted).clip(0, len(hours) - 1)
                found = nearest[np.abs(hours[nearest] - wanted) <= TOLERANCE_H]
                x.append(level_features(hours[found], rms[order][found], base))
                y.append(int(labels[index]))
                groups.append(run)
    return np.array(x), np.array(y), np.array(groups)


def case_windows(history: History) -> tuple[np.ndarray, np.ndarray, list[tuple[str, datetime]]]:
    known_until = max(r.taken_at for r in history.readings)
    failures = [e for e in history.events if e.event_type == FAILURE]
    x, y, upcoming = [], [], []
    for machine_id, readings in by_machine(history.readings).items():
        running = [r for r in readings if r.state == RUNNING and operating(r, history.events)]
        starts = sorted(e.started_at for e in failures if e.machine_id == machine_id)
        base = float(np.median([r.vibration_rms_mm_s for r in running[:BASELINE_READINGS]]))
        for reading in running[BASELINE_READINGS:]:
            at = reading.taken_at
            if at + timedelta(hours=HORIZON_H) > known_until:
                continue
            window = [
                r
                for r in running
                if timedelta(0) <= at - r.taken_at <= timedelta(hours=STEP_H * (STEPS - 1))
            ]
            hours = np.array([(r.taken_at - at).total_seconds() / 3600 for r in window])
            level = np.array([r.vibration_rms_mm_s for r in window])
            ahead = [s for s in starts if at < s <= at + timedelta(hours=HORIZON_H)]
            x.append(level_features(hours, level, base))
            y.append(int(bool(ahead)))
            upcoming.append((machine_id, ahead[0] if ahead else at))
    return np.array(x), np.array(y), upcoming


def forest() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300, min_samples_leaf=5, class_weight="balanced", random_state=0, n_jobs=-1
    )


def best_threshold(y: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y, scores)
    weight = RECALL_WEIGHT**2
    quality = (1 + weight) * precision * recall / np.maximum(weight * precision + recall, 1e-30)
    quality = quality[:-1]
    return float(thresholds[np.flatnonzero(quality == quality.max())[-1]])


def held_out_runs(x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    scores = np.zeros(len(y))
    for run in np.unique(groups):
        test = groups == run
        scores[test] = forest().fit(x[~test], y[~test]).predict_proba(x[test])[:, 1]
    return scores


def case_summary(
    y: np.ndarray, scores: np.ndarray, threshold: float, upcoming: list[tuple[str, datetime]]
) -> dict[str, object]:
    alarms = scores >= threshold
    calm = y == 0
    events: dict[tuple[str, datetime], bool] = {}
    for label, alarm, event in zip(y, alarms, upcoming):
        if label:
            events[event] = events.get(event, False) or bool(alarm)
    return {
        "windows": len(y),
        "positive": int(y.sum()),
        "prevalence": round(float(y.mean()), 4),
        "roc_auc": round(float(roc_auc_score(y, scores)), 4),
        "pr_auc": round(float(average_precision_score(y, scores)), 4),
        "threshold": round(threshold, 4),
        "precision": round(float((alarms & (y == 1)).sum() / max(alarms.sum(), 1)), 4),
        "recall": round(float((alarms & (y == 1)).sum() / max(y.sum(), 1)), 4),
        "false_alarms": int((alarms & calm).sum()),
        "calm_windows": int(calm.sum()),
        "false_alarm_rate": round(float((alarms & calm).sum() / max(calm.sum(), 1)), 4),
        "failures_with_windows": len(events),
        "failures_warned": sum(events.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("../data"))
    parser.add_argument("--cache", type=Path, default=Path("../.local/bearing/ims_features.npz"))
    parser.add_argument("--out", type=Path, default=Path("../.local/bearing/case_transfer.json"))
    args = parser.parse_args()
    x, y, groups = bearing_windows(args.cache)
    inner = held_out_runs(x, y, groups)
    threshold = best_threshold(y, inner)
    history = load_history(args.data)
    case_x, case_y, upcoming = case_windows(history)
    model = forest().fit(x, y)
    report = {
        "computed_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "features": FEATURES,
        "bearing_windows": len(y),
        "bearing_positive": int(y.sum()),
        "bearing_held_out_runs": {
            run: {
                "roc_auc": round(float(roc_auc_score(y[groups == run], inner[groups == run])), 4),
                "pr_auc": round(
                    float(average_precision_score(y[groups == run], inner[groups == run])), 4
                ),
            }
            for run in np.unique(groups)
        },
        "case_failures_total": sum(1 for e in history.events if e.event_type == FAILURE),
        "case_forest": case_summary(case_y, model.predict_proba(case_x)[:, 1], threshold, upcoming),
        "case_last_level_only": case_summary(
            case_y, case_x[:, 0], best_threshold(y, x[:, 0]), upcoming
        ),
    }
    print(json.dumps(report, indent=1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
