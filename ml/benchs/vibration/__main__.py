import argparse
import itertools
import json
import warnings
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from benchs.vibration.cleaning import (
    CleaningReport,
    Window,
    clean_windows,
    common_steps,
    idle_reference,
    raw_windows,
)
from benchs.vibration.evaluation import Table, leave_one_recording_out
from benchs.vibration.features import window_features
from benchs.vibration.models import MODELS
from benchs.vibration.signals import load_recordings
from benchs.vibration.trends import monotone_trends

FEATURE_SETS = {
    "gost": ("accel_rms", "velocity_rms", "displacement", "crest", "kurtosis", "skewness"),
    "spectrum": ("over_spindle", "centroid", "flatness", "high_to_low"),
    "envelope": ("envelope",),
    "all": ("",),
}
TRUE_ORDER = (0, 1, 2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("../data/vibration/telemetry"))
    parser.add_argument("--out", type=Path, default=Path("../.local/vibration/dat_models.json"))
    parser.add_argument("--models", nargs="*", default=list(MODELS))
    args = parser.parse_args()
    warnings.simplefilter("ignore")
    recordings = load_recordings(args.data)
    idle = next(r for r in recordings if r.idle and r.machine == "MAHO-500")
    labelled = [r for r in recordings if r.stage is not None]
    steps = common_steps(recordings)
    idle_rms, idle_psd = idle_reference(idle, steps)
    report = CleaningReport(common_step_v=steps, idle_rms_ms2=idle_rms.round(3).tolist())
    clean = [w for r in labelled for w in clean_windows(r, steps, idle_rms, report)]
    raw = [w for r in labelled for w in raw_windows(r, len(steps))]
    cleaned = _table(clean, lambda w: window_features(w, idle_psd))
    tables = {"uncleaned_all": _table(raw, lambda w: window_features(w, None))}
    tables |= {f"clean_{n}": _subset(cleaned, keys) for n, keys in FEATURE_SETS.items()}
    by_order = {}
    for order in itertools.permutations(range(3)):
        grid = _grid(args.models, tables, np.array(order))
        by_order[order] = grid
        best = grid[0]
        print(
            f"order {order}: best {best['features']} {best['model']} "
            f"extrapolation C {best['extrapolation_c_index']}"
        )
    results = by_order[TRUE_ORDER]
    best = next(r for r in results if str(r["features"]).startswith("clean_"))
    null_best = {
        "".join(map(str, o)): g[0]["extrapolation_c_index"]
        for o, g in by_order.items()
        if o != TRUE_ORDER
    }
    same_pipeline = {
        "".join(map(str, o)): next(
            r["extrapolation_c_index"]
            for r in g
            if r["model"] == best["model"] and r["features"] == best["features"]
        )
        for o, g in by_order.items()
    }
    output = {
        "ran_at": datetime.now(UTC).isoformat(),
        "validation": "leave one recording out, wear-order concordance against time-held-out "
        "windows of the two training recordings",
        "windows_clean": _counts(cleaned),
        "cleaning": asdict(report),
        "best": best,
        "null_best_by_stage_order": null_best,
        "best_pipeline_by_stage_order": same_pipeline,
        "trends": monotone_trends(cleaned),
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=1, ensure_ascii=False, default=str))
    for result in results:
        print(_line(result))
    print("null best by order", null_best)
    print("best pipeline by order", same_pipeline)


def _grid(
    models: list[str], tables: dict[str, Table], order: np.ndarray
) -> list[dict[str, object]]:
    results = []
    for name, table in tables.items():
        stage = order[table.stage]
        for model in models:
            scores = leave_one_recording_out(MODELS[model], table, stage)
            results.append({"model": model, "features": name, **asdict(scores)})
    results.sort(key=lambda r: (-r["extrapolation_c_index"], -r["c_index"]))  # type: ignore[operator]
    return results


def _table(windows: list[Window], extract: object) -> Table:
    rows = [extract(w) for w in windows]  # type: ignore[operator]
    names = tuple(sorted(rows[0]))
    return Table(
        recording=np.array([w.recording for w in windows]),
        position=np.array([w.index for w in windows]),
        stage=np.array([w.stage for w in windows]),
        x=np.nan_to_num(np.array([[row[n] for n in names] for row in rows], dtype=float)),
        names=names,
    )


def _subset(table: Table, keys: tuple[str, ...]) -> Table:
    chosen = [i for i, name in enumerate(table.names) if any(k in name for k in keys)]
    return Table(
        recording=table.recording,
        position=table.position,
        stage=table.stage,
        x=table.x[:, chosen],
        names=tuple(table.names[i] for i in chosen),
    )


def _counts(table: Table) -> dict[str, int]:
    names, counts = np.unique(table.recording, return_counts=True)
    return {str(n): int(c) for n, c in zip(names, counts, strict=True)}


def _line(result: dict[str, object]) -> str:
    folds = " ".join(f"{f['held_out_stage']}:{f['c_index']:.3f}" for f in result["folds"])  # type: ignore[attr-defined]
    return (
        f"{result['features']:<18}{result['model']:<24}"
        f"extrap C {result['extrapolation_c_index']:.3f} C {result['c_index']:.3f} "
        f"worst {result['worst_fold']:.3f} orders {result['orders_correct']}/3 | {folds}"
    )


if __name__ == "__main__":
    main()
