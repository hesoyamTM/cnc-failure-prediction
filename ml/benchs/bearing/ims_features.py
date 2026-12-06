import argparse
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis

RATE_HZ = 20000.0
BANDS_HZ = ((10.0, 1000.0), (1000.0, 3000.0), (3000.0, 6000.0), (6000.0, 10000.0))
HORIZON_H = 24.0
WARM_UP_H = 24.0
HISTORY_H = 6.0
STAMP = "%Y.%m.%d.%H.%M.%S"
FEATURE_NAMES = (
    "rms",
    "kurtosis",
    "crest",
    "p95",
    "share_10_1000",
    "share_1000_3000",
    "share_3000_6000",
    "share_6000_10000",
    "rms_mean_6h",
    "rms_max_6h",
    "rms_slope_6h",
    "kurtosis_mean_6h",
    "kurtosis_max_6h",
    "rms_to_first_day",
    "kurtosis_minus_first_day",
    "rms_mean_6h_to_first_day",
)


@dataclass(frozen=True, slots=True, kw_only=True)
class Run:
    folder: str
    channels: tuple[int, ...]
    failed: tuple[int, ...]


RUNS = {
    "set1": Run(folder="1st_test", channels=(0, 2, 4, 6), failed=(3, 4)),
    "set2": Run(folder="2nd_test", channels=(0, 1, 2, 3), failed=(1,)),
    "set3": Run(folder="4th_test/txt", channels=(0, 1, 2, 3), failed=(3,)),
}


@dataclass(frozen=True, slots=True, kw_only=True)
class Windows:
    features: np.ndarray
    labels: np.ndarray
    runs: np.ndarray
    bearings: np.ndarray
    hours_left: np.ndarray


def snapshot_features(values: np.ndarray) -> list[float]:
    centred = values - values.mean()
    spread = float(centred.std())
    magnitude = np.abs(centred)
    power = np.abs(np.fft.rfft(centred)) ** 2
    frequency = np.fft.rfftfreq(len(centred), 1.0 / RATE_HZ)
    total = power[frequency >= BANDS_HZ[0][0]].sum()
    shares = [
        float(power[(frequency >= low) & (frequency < high)].sum() / max(total, 1e-30))
        for low, high in BANDS_HZ
    ]
    return [
        spread,
        float(kurtosis(centred)),
        float(magnitude.max() / max(spread, 1e-30)),
        float(np.percentile(magnitude, 95)),
        *shares,
    ]


def read_run(root: Path, run: Run) -> tuple[np.ndarray, np.ndarray]:
    files = sorted(p for p in (root / run.folder).iterdir() if p.is_file())
    stamps = [datetime.strptime(p.name, STAMP) for p in files]
    hours = np.array([(s - stamps[0]).total_seconds() / 3600.0 for s in stamps])
    snapshots = []
    for count, path in enumerate(files, start=1):
        values = pd.read_csv(path, sep="\t", header=None).to_numpy(dtype=float)
        snapshots.append([snapshot_features(values[:, channel]) for channel in run.channels])
        if count % 1000 == 0:
            print(run.folder, count, flush=True)
    return hours, np.array(snapshots)


def with_history(hours: np.ndarray, snapshot: np.ndarray) -> np.ndarray:
    rms, peakedness = snapshot[:, 0], snapshot[:, 1]
    early = hours < WARM_UP_H
    base_rms, base_peakedness = float(np.median(rms[early])), float(np.median(peakedness[early]))
    rows = []
    start = 0
    for index, at in enumerate(hours):
        while hours[start] < at - HISTORY_H:
            start += 1
        span = slice(start, index + 1)
        slope = float(np.polyfit(hours[span], rms[span], 1)[0]) if index - start >= 2 else 0.0
        rows.append(
            [
                *snapshot[index],
                float(rms[span].mean()),
                float(rms[span].max()),
                slope,
                float(peakedness[span].mean()),
                float(peakedness[span].max()),
                float(rms[index] / base_rms),
                float(peakedness[index] - base_peakedness),
                float(rms[span].mean() / base_rms),
            ]
        )
    return np.array(rows)


def build(root: Path) -> Windows:
    features, labels, runs, bearings, hours_left = [], [], [], [], []
    for name, run in RUNS.items():
        hours, snapshots = read_run(root, run)
        kept = hours >= WARM_UP_H
        left = hours[-1] - hours
        for position in range(len(run.channels)):
            bearing = position + 1
            rows = with_history(hours, snapshots[:, position, :])
            failing = bearing in run.failed
            features.append(rows[kept])
            labels.append(((left <= HORIZON_H) & failing)[kept].astype(int))
            runs.append(np.full(int(kept.sum()), name))
            bearings.append(np.full(int(kept.sum()), bearing))
            hours_left.append(left[kept])
    return Windows(
        features=np.vstack(features),
        labels=np.concatenate(labels),
        runs=np.concatenate(runs),
        bearings=np.concatenate(bearings),
        hours_left=np.concatenate(hours_left),
    )


def load(root: Path, cache: Path) -> Windows:
    if cache.exists():
        stored = np.load(cache)
        return Windows(**{name: stored[name] for name in Windows.__slots__})
    windows = build(root)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **{name: getattr(windows, name) for name in Windows.__slots__})
    return windows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("../.local/open/ims-bearing/extracted"))
    parser.add_argument("--cache", type=Path, default=Path("../.local/bearing/ims_features.npz"))
    args = parser.parse_args()
    windows = load(args.data, args.cache)
    print(len(windows.labels), int(windows.labels.sum()))


if __name__ == "__main__":
    main()
