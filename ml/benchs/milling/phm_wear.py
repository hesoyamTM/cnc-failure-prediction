import argparse
import io
import json
import re
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)

CUTTERS = (1, 4, 6)
CHANNELS = ("force_x", "force_y", "force_z", "vib_x", "vib_y", "vib_z", "ae_rms")
VIBRATION = ("vib_x", "vib_y", "vib_z")
RATE_HZ = 50000.0
BANDS_HZ = (
    (10.0, 400.0),
    (400.0, 700.0),
    (700.0, 2500.0),
    (2500.0, 10000.0),
    (10000.0, 25000.0),
)
PER_CHANNEL = 4 + len(BANDS_HZ)
WORN_MM = 0.15
TREES = 300
PERMUTATIONS = 100
CUT_FILE = re.compile(r"c_?(\d)_(\d{3})\.csv$")
WEAR_FILE = re.compile(r"c(\d)_wear\.csv$")
FEATURE_SETS = {
    "cut_number_only": ((), True),
    "vibration": (VIBRATION, False),
    "all_sensors": (CHANNELS, False),
    "vibration_and_cut_number": (VIBRATION, True),
}


def channel_features(values: np.ndarray) -> list[float]:
    centred = values - values.mean()
    power = np.abs(np.fft.rfft(centred)) ** 2
    frequency = np.fft.rfftfreq(len(centred), 1.0 / RATE_HZ)
    total = power[frequency >= BANDS_HZ[0][0]].sum()
    shares = [
        float(power[(frequency >= low) & (frequency < high)].sum() / max(total, 1e-30))
        for low, high in BANDS_HZ
    ]
    return [
        float(values.mean()),
        float(centred.std()),
        float(np.percentile(np.abs(centred), 95)),
        float(kurtosis(centred)),
        *shares,
    ]


def cut_features(raw: bytes) -> list[float]:
    values = pd.read_csv(io.BytesIO(raw), header=None).to_numpy(dtype=float)
    quarter = len(values) // 4
    steady = values[quarter : len(values) - quarter]
    row: list[float] = []
    for channel in range(len(CHANNELS)):
        row.extend(channel_features(steady[:, channel]))
    return row


def load(archive: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    features, cuts, cutters, wear = [], [], [], {}
    with zipfile.ZipFile(archive) as bundle:
        for name in sorted(bundle.namelist()):
            found = WEAR_FILE.search(name)
            if found and int(found.group(1)) in CUTTERS:
                table = pd.read_csv(io.BytesIO(bundle.read(name)))
                wear[int(found.group(1))] = table.iloc[:, 1:4].to_numpy(dtype=float).max(axis=1)
        for name in sorted(bundle.namelist()):
            found = CUT_FILE.search(name)
            if not found or int(found.group(1)) not in CUTTERS:
                continue
            features.append(cut_features(bundle.read(name)))
            cutters.append(int(found.group(1)))
            cuts.append(int(found.group(2)))
            if len(features) % 100 == 0:
                print("read", len(features), flush=True)
    cutter = np.array(cutters)
    cut = np.array(cuts)
    target = np.array([wear[c][n - 1] / 1000.0 for c, n in zip(cutters, cuts)])
    return np.array(features), cut, cutter, target


def matrix(
    features: np.ndarray, cut: np.ndarray, channels: tuple[str, ...], with_cut: bool
) -> np.ndarray:
    columns = [
        features[:, CHANNELS.index(name) * PER_CHANNEL : (CHANNELS.index(name) + 1) * PER_CHANNEL]
        for name in channels
    ]
    if with_cut:
        columns.append(cut.reshape(-1, 1).astype(float))
    return np.hstack(columns)


def held_out(x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    predicted = np.zeros(len(y))
    for group in np.unique(groups):
        test = groups == group
        model = RandomForestRegressor(
            n_estimators=TREES, min_samples_leaf=3, random_state=0, n_jobs=-1
        )
        predicted[test] = model.fit(x[~test], y[~test]).predict(x[test])
    return predicted


def score(y: np.ndarray, predicted: np.ndarray, groups: np.ndarray) -> dict[str, object]:
    worn = (y >= WORN_MM).astype(int)
    return {
        "mae_mm": round(float(mean_absolute_error(y, predicted)), 4),
        "r2": round(float(r2_score(y, predicted)), 4),
        "spearman": round(float(spearmanr(y, predicted).statistic), 4),
        "roc_auc": round(float(roc_auc_score(worn, predicted)), 4),
        "pr_auc": round(float(average_precision_score(worn, predicted)), 4),
        "by_cutter": {
            f"c{group}": {
                "mae_mm": round(
                    float(mean_absolute_error(y[groups == group], predicted[groups == group])), 4
                ),
                "r2": round(float(r2_score(y[groups == group], predicted[groups == group])), 4),
            }
            for group in np.unique(groups)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--archive", type=Path, default=Path("../.local/open/phm2010/kaggle/archive.zip")
    )
    parser.add_argument("--cache", type=Path, default=Path("../.local/milling/phm_features.npz"))
    parser.add_argument("--out", type=Path, default=Path("../.local/milling/phm_wear.json"))
    args = parser.parse_args()
    if args.cache.exists():
        stored = np.load(args.cache)
        features, cut, cutter, y = (stored[k] for k in ("features", "cut", "cutter", "wear"))
    else:
        features, cut, cutter, y = load(args.archive)
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.cache, features=features, cut=cut, cutter=cutter, wear=y)
    mean_only = np.zeros(len(y))
    for group in np.unique(cutter):
        mean_only[cutter == group] = y[cutter != group].mean()
    report: dict[str, object] = {
        "computed_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "cuts": len(y),
        "cutters": [int(c) for c in np.unique(cutter)],
        "wear_mm_range": [round(float(y.min()), 4), round(float(y.max()), 4)],
        "worn_share": round(float((y >= WORN_MM).mean()), 4),
        "mean_only_mae_mm": round(float(mean_absolute_error(y, mean_only)), 4),
    }
    for name, (channels, with_cut) in FEATURE_SETS.items():
        x = matrix(features, cut, channels, with_cut)
        report[name] = score(y, held_out(x, y, cutter), cutter)
        print(name, report[name], flush=True)
    rng = np.random.default_rng(0)
    x = matrix(features, cut, VIBRATION, False)
    worn = (y >= WORN_MM).astype(int)
    null_r2, null_roc = [], []
    for _ in range(PERMUTATIONS):
        shuffled = y.copy()
        for group in np.unique(cutter):
            shuffled[cutter == group] = rng.permutation(y[cutter == group])
        predicted = held_out(x, shuffled, cutter)
        null_r2.append(r2_score(y, predicted))
        null_roc.append(roc_auc_score(worn, predicted))
    report["null_vibration"] = {
        "permutations": PERMUTATIONS,
        "r2_p95": round(float(np.percentile(null_r2, 95)), 4),
        "roc_auc_p95": round(float(np.percentile(null_roc, 95)), 4),
    }
    print(report["null_vibration"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
