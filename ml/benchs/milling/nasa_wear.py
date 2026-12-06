import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.stats import kurtosis, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)

SIGNALS = ("smcAC", "smcDC", "vib_table", "vib_spindle", "AE_table", "AE_spindle")
VIBRATION = ("vib_table", "vib_spindle")
REGIME = ("DOC", "feed", "material")
STEADY = slice(2000, 7000)
RATE_HZ = 250.0
BANDS_HZ = ((1.0, 20.0), (20.0, 60.0), (60.0, 125.0))
WORN_VB_MM = 0.3
TREES = 300
PERMUTATIONS = 100
FEATURE_SETS = {
    "regime_only": (),
    "time_and_regime": ("time",),
    "vibration_and_regime": VIBRATION,
    "all_sensors_and_regime": SIGNALS,
}


def signal_features(values: np.ndarray) -> list[float]:
    steady = values[STEADY]
    centred = steady - steady.mean()
    power = np.abs(np.fft.rfft(centred)) ** 2
    frequency = np.fft.rfftfreq(len(centred), 1.0 / RATE_HZ)
    total = power[frequency >= BANDS_HZ[0][0]].sum()
    shares = [
        float(power[(frequency >= low) & (frequency < high)].sum() / max(total, 1e-30))
        for low, high in BANDS_HZ
    ]
    return [
        float(steady.mean()),
        float(steady.std()),
        float(np.percentile(np.abs(steady), 95)),
        float(kurtosis(steady)),
        *shares,
    ]


def load(path: Path) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    runs = loadmat(str(path))["mill"][0]
    columns: dict[str, list[list[float]]] = {name: [] for name in (*SIGNALS, *REGIME, "time")}
    wear, cases = [], []
    for run in runs:
        value = float(run["VB"].squeeze()) if run["VB"].size else float("nan")
        if np.isnan(value):
            continue
        wear.append(value)
        cases.append(int(run["case"].squeeze()))
        for name in (*REGIME, "time"):
            columns[name].append([float(run[name].squeeze())])
        for name in SIGNALS:
            columns[name].append(signal_features(run[name].ravel().astype(float)))
    return {k: np.array(v) for k, v in columns.items()}, np.array(wear), np.array(cases)


def held_out_cases(x: np.ndarray, y: np.ndarray, cases: np.ndarray) -> np.ndarray:
    predicted = np.zeros_like(y)
    for case in np.unique(cases):
        test = cases == case
        forest = RandomForestRegressor(
            n_estimators=TREES, min_samples_leaf=3, random_state=0, n_jobs=-1
        )
        predicted[test] = forest.fit(x[~test], y[~test]).predict(x[test])
    return predicted


def scores(y: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    worn = y >= WORN_VB_MM
    return {
        "mae_mm": round(float(mean_absolute_error(y, predicted)), 4),
        "r2": round(float(r2_score(y, predicted)), 4),
        "spearman": round(float(spearmanr(y, predicted)[0]), 4),
        "worn_roc_auc": round(float(roc_auc_score(worn, predicted)), 4),
        "worn_pr_auc": round(float(average_precision_score(worn, predicted)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("../.local/open/nasa-mill/mill.mat"))
    parser.add_argument("--out", type=Path, default=Path("../.local/milling/nasa_wear.json"))
    args = parser.parse_args()
    columns, wear, cases = load(args.data)
    results: dict[str, object] = {
        "ran_at": datetime.now(UTC).isoformat(),
        "runs": len(wear),
        "cases": len(np.unique(cases)),
        "worn_share": round(float((wear >= WORN_VB_MM).mean()), 4),
        "mean_only_mae_mm": round(float(np.abs(wear - wear.mean()).mean()), 4),
    }
    matrices = {
        name: np.hstack([columns[c] for c in (*extra, *REGIME)])
        for name, extra in FEATURE_SETS.items()
    }
    for name, x in matrices.items():
        results[name] = scores(wear, held_out_cases(x, wear, cases))
        print(name, x.shape, results[name], flush=True)
    rng = np.random.default_rng(0)
    null = [
        scores(shuffled, held_out_cases(matrices["vibration_and_regime"], shuffled, cases))
        for shuffled in (rng.permutation(wear) for _ in range(PERMUTATIONS))
    ]
    results["vibration_permutation_p95"] = {
        key: round(float(np.percentile([n[key] for n in null], 95)), 4)
        for key in ("r2", "spearman", "worn_roc_auc", "worn_pr_auc")
    }
    print("permutation p95", results["vibration_permutation_p95"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
