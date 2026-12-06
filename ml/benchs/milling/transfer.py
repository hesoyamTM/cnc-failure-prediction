import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import loadmat
from scipy.stats import kurtosis, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, roc_auc_score

from app.adapter.vibration.dat_reader import read_dat

ENVELOPE_RATE_HZ = 250.0
RMS_WINDOW_S = 0.008
VIBRATION_BAND_HZ = (10.0, 400.0)
STEADY = slice(2000, 7000)
BANDS_HZ = ((1.0, 20.0), (20.0, 60.0), (60.0, 125.0))
WORN_VB_MM = 0.3
TREES = 300
STAGES = ("новые пластины", "средний износ", "предельный износ")


def shape_features(envelope: np.ndarray) -> list[float]:
    centred = envelope - envelope.mean()
    power = np.abs(np.fft.rfft(centred)) ** 2
    frequency = np.fft.rfftfreq(len(centred), 1.0 / ENVELOPE_RATE_HZ)
    total = power[frequency >= BANDS_HZ[0][0]].sum()
    shares = [
        float(power[(frequency >= low) & (frequency < high)].sum() / max(total, 1e-30))
        for low, high in BANDS_HZ
    ]
    level = envelope.mean()
    return [
        float(envelope.std() / level),
        float(np.percentile(envelope, 95) / level),
        float(kurtosis(envelope)),
        *shares,
    ]


def rms_envelope(volts: np.ndarray, rate: float) -> np.ndarray:
    sos = signal.butter(4, VIBRATION_BAND_HZ, "bandpass", fs=rate, output="sos")
    band = signal.sosfiltfilt(sos, volts - np.median(volts))
    size = max(1, round(RMS_WINDOW_S * rate))
    smooth = np.sqrt(np.convolve(band**2, np.ones(size) / size, mode="valid"))
    step = rate / ENVELOPE_RATE_HZ
    return smooth[np.arange(0, len(smooth), step).astype(int)]


def nasa_spindle(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows, wear, cases = [], [], []
    for run in loadmat(str(path))["mill"][0]:
        value = float(run["VB"].squeeze()) if run["VB"].size else float("nan")
        if np.isnan(value):
            continue
        rows.append(shape_features(run["vib_spindle"].ravel().astype(float)[STEADY]))
        wear.append(value)
        cases.append(int(run["case"].squeeze()))
    return np.array(rows), np.array(wear), np.array(cases)


def forest() -> RandomForestRegressor:
    return RandomForestRegressor(n_estimators=TREES, min_samples_leaf=3, random_state=0, n_jobs=-1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nasa", type=Path, default=Path("../.local/open/nasa-mill/mill.mat"))
    parser.add_argument("--dat", type=Path, default=Path("../data/vibration/telemetry"))
    parser.add_argument("--out", type=Path, default=Path("../.local/milling/transfer.json"))
    args = parser.parse_args()
    x, wear, cases = nasa_spindle(args.nasa)
    held_out = np.zeros_like(wear)
    for case in np.unique(cases):
        test = cases == case
        held_out[test] = forest().fit(x[~test], wear[~test]).predict(x[test])
    nasa = {
        "mae_mm": round(float(mean_absolute_error(wear, held_out)), 4),
        "spearman": round(float(spearmanr(wear, held_out)[0]), 4),
        "worn_roc_auc": round(float(roc_auc_score(wear >= WORN_VB_MM, held_out)), 4),
    }
    print("nasa spindle shape features, held-out cases:", nasa)
    model = forest().fit(x, wear)
    predicted: dict[str, list[float]] = {}
    for path in sorted(args.dat.glob("MAHO*.dat")):
        telemetry = read_dat(path.read_bytes())
        rows = [shape_features(rms_envelope(c, telemetry.rate_hz)) for c in telemetry.channels]
        predicted[path.stem] = [round(float(v), 3) for v in model.predict(np.array(rows))]
        print(path.stem, predicted[path.stem])
    ordered = [
        [next(v[channel] for name, v in predicted.items() if stage in name) for stage in STAGES]
        for channel in range(2)
    ]
    monotone = [bool(o[0] < o[1] < o[2]) for o in ordered]
    print("stage order per channel:", ordered, "monotone:", monotone)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "ran_at": datetime.now(UTC).isoformat(),
                "nasa_held_out": nasa,
                "maho_predicted_vb_mm": predicted,
                "maho_stage_order": ordered,
                "maho_monotone": monotone,
            },
            ensure_ascii=False,
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
