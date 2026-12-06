import argparse
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from benchs.bearing.ims_features import FEATURE_NAMES, RUNS, Windows, load

PERMUTATIONS = 100
RECALL_WEIGHT = 2.0
RMS_ONLY = "current_rms"


def logistic() -> Pipeline:
    return make_pipeline(
        StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)
    )


def forest() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300, min_samples_leaf=5, class_weight="balanced", random_state=0, n_jobs=-1
    )


MODELS = {"logistic_regression": logistic, "random_forest": forest}


def scores_of(kind: str, x: np.ndarray, y: np.ndarray, target: np.ndarray) -> np.ndarray:
    if kind == RMS_ONLY:
        return np.asarray(target[:, 0])
    return np.asarray(MODELS[kind]().fit(x, y).predict_proba(target)[:, 1])


def best_threshold(y: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y, scores)
    weight = RECALL_WEIGHT**2
    quality = (1 + weight) * precision * recall / np.maximum(weight * precision + recall, 1e-30)
    quality = quality[:-1]
    return float(thresholds[np.flatnonzero(quality == quality.max())[-1]])


def training_threshold(kind: str, data: Windows, train: np.ndarray) -> float:
    names = sorted(set(data.runs[train]))
    truth, scores = [], []
    for name in names:
        inner_test = train & (data.runs == name)
        inner_train = train & (data.runs != name)
        truth.append(data.labels[inner_test])
        scores.append(
            scores_of(
                kind,
                data.features[inner_train],
                data.labels[inner_train],
                data.features[inner_test],
            )
        )
    return best_threshold(np.concatenate(truth), np.concatenate(scores))


@dataclass(frozen=True, slots=True, kw_only=True)
class Fold:
    windows: int
    positive: int
    prevalence: float
    roc_auc: float
    pr_auc: float
    threshold: float
    true_alarms: int
    false_alarms: int
    calm_windows: int
    false_alarms_healthy_bearings: int
    healthy_bearing_windows: int
    first_alarm_lead_h: tuple[float | None, ...]


def fold(kind: str, data: Windows, name: str) -> Fold:
    test = data.runs == name
    train = ~test
    y = data.labels[test]
    scores = scores_of(kind, data.features[train], data.labels[train], data.features[test])
    threshold = training_threshold(kind, data, train)
    alarms = scores >= threshold
    calm = y == 0
    bearings, left = data.bearings[test], data.hours_left[test]
    failed = RUNS[name].failed
    healthy = ~np.isin(bearings, failed)
    leads = []
    for bearing in failed:
        raised = alarms & (y == 1) & (bearings == bearing)
        leads.append(round(float(left[raised].max()), 2) if raised.any() else None)
    return Fold(
        windows=len(y),
        positive=int(y.sum()),
        prevalence=round(float(y.mean()), 4),
        roc_auc=round(float(roc_auc_score(y, scores)), 4),
        pr_auc=round(float(average_precision_score(y, scores)), 4),
        threshold=round(threshold, 4),
        true_alarms=int((alarms & (y == 1)).sum()),
        false_alarms=int((alarms & calm).sum()),
        calm_windows=int(calm.sum()),
        false_alarms_healthy_bearings=int((alarms & healthy).sum()),
        healthy_bearing_windows=int(healthy.sum()),
        first_alarm_lead_h=tuple(leads),
    )


def pooled(folds: list[Fold]) -> dict[str, object]:
    leads = [lead for f in folds for lead in f.first_alarm_lead_h]
    warned = [lead for lead in leads if lead is not None]
    true_alarms = sum(f.true_alarms for f in folds)
    false_alarms = sum(f.false_alarms for f in folds)
    return {
        "mean_roc_auc": round(float(np.mean([f.roc_auc for f in folds])), 4),
        "mean_pr_auc": round(float(np.mean([f.pr_auc for f in folds])), 4),
        "precision": round(true_alarms / max(true_alarms + false_alarms, 1), 4),
        "recall": round(true_alarms / sum(f.positive for f in folds), 4),
        "false_alarm_rate": round(false_alarms / sum(f.calm_windows for f in folds), 4),
        "false_alarm_rate_healthy_bearings": round(
            sum(f.false_alarms_healthy_bearings for f in folds)
            / sum(f.healthy_bearing_windows for f in folds),
            4,
        ),
        "failures_total": len(leads),
        "failures_warned": len(warned),
        "median_first_alarm_lead_h": round(float(np.median(warned)), 2) if warned else None,
    }


def permutation_null(kind: str, data: Windows) -> dict[str, float]:
    rng = np.random.default_rng(0)
    roc, pr = [], []
    for _ in range(PERMUTATIONS):
        fold_roc, fold_pr = [], []
        for name in RUNS:
            test = data.runs == name
            mixed = data.labels.copy()
            for other in RUNS:
                part = data.runs == other
                mixed[part] = rng.permutation(data.labels[part])
            scores = scores_of(kind, data.features[~test], mixed[~test], data.features[test])
            fold_roc.append(roc_auc_score(data.labels[test], scores))
            fold_pr.append(average_precision_score(data.labels[test], scores))
        roc.append(np.mean(fold_roc))
        pr.append(np.mean(fold_pr))
    return {
        "permutations": PERMUTATIONS,
        "mean_roc_auc_p95": round(float(np.percentile(roc, 95)), 4),
        "mean_pr_auc_p95": round(float(np.percentile(pr, 95)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("../.local/open/ims-bearing/extracted"))
    parser.add_argument("--cache", type=Path, default=Path("../.local/bearing/ims_features.npz"))
    parser.add_argument("--out", type=Path, default=Path("../.local/bearing/ims_failure.json"))
    args = parser.parse_args()
    data = load(args.data, args.cache)
    report: dict[str, object] = {
        "computed_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "windows": len(data.labels),
        "positive": int(data.labels.sum()),
        "features": FEATURE_NAMES,
    }
    for kind in (RMS_ONLY, *MODELS):
        folds = {name: fold(kind, data, name) for name in RUNS}
        report[kind] = {
            "pooled": pooled(list(folds.values())),
            "folds": {name: asdict(result) for name, result in folds.items()},
        }
        print(kind, json.dumps(report[kind]), flush=True)
    for kind in MODELS:
        report[f"null/{kind}"] = permutation_null(kind, data)
        print(kind, report[f"null/{kind}"], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
