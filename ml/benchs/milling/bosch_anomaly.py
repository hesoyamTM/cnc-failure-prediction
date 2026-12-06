import argparse
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import h5py
import numpy as np
from scipy.stats import kurtosis
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

RATE_HZ = 2000.0
BANDS_HZ = ((5.0, 100.0), (100.0, 300.0), (300.0, 600.0), (600.0, 1000.0))
PERIODS = ("Feb_2019", "Aug_2019", "Feb_2020", "Aug_2020", "Feb_2021", "Aug_2021")
TRAIN_PERIODS = PERIODS[:3]
TREES = 300
PERMUTATIONS = 100
RECALL_WEIGHT = 2.0
INNER_FOLDS = 5
DEFAULT_THRESHOLD = 0.5


@dataclass(frozen=True, slots=True, kw_only=True)
class Recordings:
    features: np.ndarray
    process: np.ndarray
    labels: np.ndarray
    machines: np.ndarray
    periods: np.ndarray


def axis_features(values: np.ndarray) -> list[float]:
    centred = values - values.mean()
    spread = float(centred.std())
    power = np.abs(np.fft.rfft(centred)) ** 2
    frequency = np.fft.rfftfreq(len(centred), 1.0 / RATE_HZ)
    total = power[frequency >= BANDS_HZ[0][0]].sum()
    shares = [
        float(power[(frequency >= low) & (frequency < high)].sum() / max(total, 1e-30))
        for low, high in BANDS_HZ
    ]
    magnitude = np.abs(centred)
    return [
        spread,
        float(np.percentile(magnitude, 95)),
        float(magnitude.max() / max(spread, 1e-30)),
        float(kurtosis(centred)),
        *shares,
    ]


def load(root: Path) -> Recordings:
    features, process, labels, machines, periods = [], [], [], [], []
    for path in sorted(root.glob("M*/OP*/*/*.h5")):
        machine, period_month, period_year, operation = path.stem.split("_")[:4]
        with h5py.File(path, "r") as file:
            values = np.asarray(file["vibration_data"], dtype=float)
        row = [len(values) / RATE_HZ]
        for axis in range(values.shape[1]):
            row.extend(axis_features(values[:, axis]))
        features.append(row)
        process.append(int(operation.removeprefix("OP")))
        labels.append(int(path.parent.name == "bad"))
        machines.append(machine)
        periods.append(f"{period_month}_{period_year}")
    return Recordings(
        features=np.array(features),
        process=np.array(process, dtype=float).reshape(-1, 1),
        labels=np.array(labels),
        machines=np.array(machines),
        periods=np.array(periods),
    )


def forest() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=TREES,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=0,
        n_jobs=-1,
    )


def threshold_from(x: np.ndarray, y: np.ndarray) -> float:
    if y.sum() < INNER_FOLDS:
        return DEFAULT_THRESHOLD
    folds = StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=0)
    scores = cross_val_predict(forest(), x, y, cv=folds, method="predict_proba")[:, 1]
    best, chosen = -1.0, DEFAULT_THRESHOLD
    for candidate in np.unique(scores):
        quality = fbeta_score(y, scores >= candidate, beta=RECALL_WEIGHT, zero_division=0)
        if quality >= best:
            best, chosen = quality, float(candidate)
    return chosen


def scores_for(
    x: np.ndarray, y: np.ndarray, splits: list[tuple[np.ndarray, np.ndarray]], with_alarms: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, float]]]:
    truth, scores, alarms, folds = [], [], [], []
    for train, test in splits:
        probability = forest().fit(x[train], y[train]).predict_proba(x[test])[:, 1]
        threshold = threshold_from(x[train], y[train]) if with_alarms else DEFAULT_THRESHOLD
        truth.append(y[test])
        scores.append(probability)
        alarms.append(probability >= threshold)
        folds.append(
            {
                "test_size": int(test.sum()),
                "test_bad": int(y[test].sum()),
                "train_bad": int(y[train].sum()),
                "threshold": round(threshold, 4),
                "roc_auc": round(float(roc_auc_score(y[test], probability)), 4),
                "pr_auc": round(float(average_precision_score(y[test], probability)), 4),
            }
        )
    return np.concatenate(truth), np.concatenate(scores), np.concatenate(alarms), folds


def summary(truth: np.ndarray, scores: np.ndarray, alarms: np.ndarray) -> dict[str, float]:
    calm = truth == 0
    return {
        "size": len(truth),
        "bad": int(truth.sum()),
        "prevalence": round(float(truth.mean()), 4),
        "roc_auc": round(float(roc_auc_score(truth, scores)), 4),
        "pr_auc": round(float(average_precision_score(truth, scores)), 4),
        "precision": round(float(precision_score(truth, alarms, zero_division=0)), 4),
        "recall": round(float(recall_score(truth, alarms, zero_division=0)), 4),
        "bad_caught": int((alarms & (truth == 1)).sum()),
        "false_alarms": int((alarms & calm).sum()),
        "false_alarm_rate": round(float((alarms & calm).sum() / max(calm.sum(), 1)), 4),
    }


def permutation_null(
    x: np.ndarray, y: np.ndarray, splits: list[tuple[np.ndarray, np.ndarray]]
) -> dict[str, float]:
    rng = np.random.default_rng(0)
    roc, pr = [], []
    for _ in range(PERMUTATIONS):
        truth, scores = [], []
        for train, test in splits:
            mixed = y.copy()
            mixed[train] = rng.permutation(y[train])
            scores.append(forest().fit(x[train], mixed[train]).predict_proba(x[test])[:, 1])
            truth.append(y[test])
        roc.append(roc_auc_score(np.concatenate(truth), np.concatenate(scores)))
        pr.append(average_precision_score(np.concatenate(truth), np.concatenate(scores)))
    return {
        "permutations": PERMUTATIONS,
        "roc_auc_p95": round(float(np.percentile(roc, 95)), 4),
        "pr_auc_p95": round(float(np.percentile(pr, 95)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("../.local/open/bosch-cnc/repo/data"))
    parser.add_argument("--out", type=Path, default=Path("../.local/milling/bosch_anomaly.json"))
    args = parser.parse_args()
    data = load(args.data)
    y = data.labels
    by_machine = [(data.machines != m, data.machines == m) for m in sorted(set(data.machines))]
    early = np.isin(data.periods, TRAIN_PERIODS)
    forward = [(early, ~early)]
    feature_sets = {
        "process_only": data.process,
        "vibration_and_process": np.hstack([data.features, data.process]),
    }
    report: dict[str, object] = {
        "computed_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "recordings": len(y),
        "bad": int(y.sum()),
        "machines": sorted(set(data.machines)),
        "train_periods": TRAIN_PERIODS,
    }
    for name, x in feature_sets.items():
        for plan, splits in (("leave_one_machine_out", by_machine), ("time_forward", forward)):
            truth, scores, alarms, folds = scores_for(x, y, splits, with_alarms=True)
            report[f"{name}/{plan}"] = {**summary(truth, scores, alarms), "folds": folds}
            print(name, plan, report[f"{name}/{plan}"], flush=True)
    vibration = feature_sets["vibration_and_process"]
    report["null/leave_one_machine_out"] = permutation_null(vibration, y, by_machine)
    report["null/time_forward"] = permutation_null(vibration, y, forward)
    print(report["null/leave_one_machine_out"], report["null/time_forward"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
