"""Score the trained classifier on a genuinely later A08/A09 batch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_score, recall_score)

from comparison import warning_lead_times
from ml import HOURS, add_labels, make_features, make_x
from prepare_data import clean_data, load_data


ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(
        description="External temporal validation on later readings and known outcomes")
    parser.add_argument("readings_csv", type=Path)
    parser.add_argument("events_csv", type=Path)
    parser.add_argument("--period-start", required=True,
                        help="First timestamp of the untouched external period")
    parser.add_argument("--known-through", required=True,
                        help="Timestamp through which failure outcomes are complete")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "results" / "external_validation")
    args = parser.parse_args()

    equipment, history, old_events = load_data(ROOT / "data" / "raw")
    later = pd.read_csv(args.readings_csv, encoding="utf-8-sig")
    later_events = pd.read_csv(args.events_csv, encoding="utf-8-sig")
    readings = pd.concat([history, later], ignore_index=True).drop_duplicates(
        ["machine_id", "timestamp"], keep="last")
    events = pd.concat([old_events, later_events], ignore_index=True).drop_duplicates(
        ["event_id"], keep="last")
    equipment, readings, events = clean_data(equipment, readings, events)

    period_start = pd.Timestamp(args.period_start)
    known_through = pd.Timestamp(args.known_through)
    if period_start.tzinfo is None or known_through.tzinfo is None:
        raise ValueError("Use ISO timestamps with a UTC offset, for example +03:00")
    period_start = period_start.tz_convert("Europe/Moscow")
    known_through = known_through.tz_convert("Europe/Moscow")

    table = add_labels(make_features(readings), events)
    external = table[(table["timestamp"] >= period_start) &
                     (table["timestamp"] + HOURS <= known_through) &
                     (~table["active_failure"])].copy()
    if external.empty:
        raise ValueError("No rows have a complete 24-hour outcome window")

    bundle = joblib.load(ROOT / "models" / "failure_model.joblib")
    trained_through = pd.Timestamp(bundle.get("trained_through"))
    if pd.isna(trained_through):
        raise ValueError("The saved model does not record its training boundary; retrain it first")
    if period_start <= trained_through:
        raise ValueError(
            f"External period must start after the model training boundary {trained_through}; "
            "otherwise the estimate is not independent"
        )
    x, _ = make_x(external, bundle["medians"], bundle["columns"])
    risk = bundle["model"].predict_proba(x)[:, 1]
    threshold = float(bundle.get("threshold", 0.5))
    prediction = (risk >= threshold).astype(int)
    y = external["failure_next_24h"].astype(int).to_numpy()
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    metrics = {
        "period_start": str(period_start),
        "known_through": str(known_through),
        "model_trained_through": str(trained_through),
        "rows": int(len(external)),
        "positive_rows": int(y.sum()),
        "negative_rows": int((y == 0).sum()),
        "threshold": threshold,
        "precision": round(float(precision_score(y, prediction, zero_division=0)), 4),
        "recall": round(float(recall_score(y, prediction, zero_division=0)), 4),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "average_precision": (round(float(average_precision_score(y, risk)), 4)
                              if len(np.unique(y)) == 2 else None),
        "note": "External period was not used for model fitting or threshold selection.",
    }
    predictions = external[["machine_id", "timestamp", "failure_next_24h"]].copy()
    predictions["risk"] = risk
    predictions["prediction"] = prediction
    leads = warning_lead_times(predictions, events, threshold)
    metrics["detected_failure_events"] = int(leads["detected"].sum()) if len(leads) else 0
    metrics["eligible_failure_events"] = int(len(leads))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output_dir / "external_predictions.csv", index=False,
                       encoding="utf-8-sig")
    leads.to_csv(args.output_dir / "external_warning_lead_times.csv", index=False,
                 encoding="utf-8-sig")
    (args.output_dir / "external_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
