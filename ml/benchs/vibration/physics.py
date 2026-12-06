import argparse
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy import ndimage, signal

from app.adapter.vibration.dat_reader import read_dat
from app.domain.vibration import SENSITIVITY_V_PER_MS2

PASSPORT: dict[str, tuple[float, int | None]] = {
    "AXILE_G6": (1300.0, 4),
    "MAHO-500-(02)": (1600.0, None),
    "MAHO-500-(09-2)": (1600.0, 2),
    "MAHO-500-(09-6)": (1600.0, 2),
    "MAHO-500-(10-1)": (1600.0, 2),
    "Фреза_20мм": (1300.0, 4),
    "Фреза_40мм": (800.0, 4),
}
TARGET_RATE_HZ = 4000.0
WINDOW_S = 0.5
CUT_SHARE_OF_P90 = 0.5
CLIPPED_LIMIT = 0.005
VELOCITY_LIMIT_MM_S = 71.0
SEARCH_HZ = (5.0, 60.0)
SEARCH_STEP_HZ = 0.01
TOP_HZ = 1000.0
BACKGROUND_HZ = 10.0
PEAK_FLOOR = float(np.log(4.0))
LINE_HALF_WIDTH_HZ = 1.0
RPM_TOLERANCE = 0.02
MAX_TEETH = 8


@dataclass(frozen=True, slots=True, kw_only=True)
class ChannelResult:
    recording: str
    channel: int
    excluded: str | None
    windows: int
    cutting_windows: int
    longest_run_s: float
    rpm_passport: float | None
    rpm_estimate: float | None
    rpm_error: float | None
    teeth_passport: int | None
    teeth_estimate: int | None
    periodic_share: float | None


def acceleration(volts: np.ndarray, rate: float) -> tuple[np.ndarray, float]:
    accel = (volts - np.median(volts)) / SENSITIVITY_V_PER_MS2
    ratio = Fraction(TARGET_RATE_HZ / rate).limit_denominator(1000)
    resampled = signal.resample_poly(accel, ratio.numerator, ratio.denominator)
    return resampled, rate * ratio.numerator / ratio.denominator


def exclusion(volts: np.ndarray, accel: np.ndarray, rate: float) -> str | None:
    clipped = float(np.mean((volts == volts.max()) | (volts == volts.min())))
    if clipped > CLIPPED_LIMIT:
        return f"clipped {clipped:.3f}"
    sos = signal.butter(4, (10.0, TOP_HZ), "bandpass", fs=rate, output="sos")
    band = signal.sosfiltfilt(sos, accel)
    spectrum = np.fft.rfft(band)
    frequency = np.fft.rfftfreq(len(band), 1.0 / rate)
    spectrum[1:] /= 2j * np.pi * frequency[1:]
    spectrum[frequency < 10.0] = 0
    velocity = float(np.sqrt(np.mean(np.fft.irfft(spectrum, n=len(band)) ** 2)) * 1000.0)
    return f"velocity {velocity:.0f} mm/s" if velocity > VELOCITY_LIMIT_MM_S else None


def longest_cut(accel: np.ndarray, rate: float) -> tuple[np.ndarray, int, int]:
    size = int(WINDOW_S * rate)
    count = len(accel) // size
    rms = np.sqrt((accel[: count * size].reshape(count, size) ** 2).mean(axis=1))
    cutting = rms > CUT_SHARE_OF_P90 * np.percentile(rms, 90)
    best, start = (0, 0), None
    for index, flag in enumerate([*cutting.tolist(), False]):
        if flag and start is None:
            start = index
        if not flag and start is not None:
            best = max(best, (index - start, start))
            start = None
    length, first = best
    return accel[first * size : (first + length) * size], count, int(cutting.sum())


def whitened(run: np.ndarray, rate: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    padded = 1 << int(np.ceil(np.log2(len(run) * 8)))
    power = np.abs(np.fft.rfft(run * np.hanning(len(run)), n=padded)) ** 2
    frequency = np.fft.rfftfreq(padded, 1.0 / rate)
    width = max(3, int(BACKGROUND_HZ / (frequency[1] - frequency[0])) | 1)
    background = ndimage.median_filter(power, size=width, mode="nearest")
    return frequency, power, np.log(power / np.maximum(background, 1e-30))


def rotation_hz(frequency: np.ndarray, peaks: np.ndarray) -> float:
    candidates = np.arange(SEARCH_HZ[0], SEARCH_HZ[1], SEARCH_STEP_HZ)
    scores = [
        np.clip(np.interp(np.arange(f, TOP_HZ, f), frequency, peaks) - PEAK_FLOOR, 0, None).sum()
        for f in candidates
    ]
    return float(candidates[int(np.argmax(scores))])


def strongest_harmonic(frequency: np.ndarray, power: np.ndarray, base: float) -> int:
    levels = [
        power[np.abs(frequency - k * base) <= LINE_HALF_WIDTH_HZ].max()
        for k in range(1, MAX_TEETH + 1)
    ]
    return int(np.argmax(levels)) + 1


def periodic_share(frequency: np.ndarray, power: np.ndarray, base: float) -> float:
    band = (frequency >= 10.0) & (frequency <= TOP_HZ)
    nearest = np.abs(frequency / base - np.round(frequency / base)) * base
    lines = band & (nearest <= LINE_HALF_WIDTH_HZ)
    return float(power[lines].sum() / power[band].sum())


def analyse(name: str, channel: int, volts: np.ndarray, source_rate: float) -> ChannelResult:
    passport = next((v for k, v in PASSPORT.items() if name.startswith(k)), None)
    accel, rate = acceleration(volts, source_rate)
    run, windows, cutting = longest_cut(accel, rate)
    excluded = exclusion(volts, accel, rate)
    estimate = teeth = share = None
    if excluded is None:
        frequency, power, peaks = whitened(run, rate)
        base = rotation_hz(frequency, peaks)
        estimate = base * 60.0
        teeth = strongest_harmonic(frequency, power, base)
        if passport is not None:
            share = periodic_share(frequency, power, passport[0] / 60.0)
    return ChannelResult(
        recording=name,
        channel=channel,
        excluded=excluded,
        windows=windows,
        cutting_windows=cutting,
        longest_run_s=round(len(run) / rate, 2),
        rpm_passport=passport[0] if passport else None,
        rpm_estimate=round(estimate, 1) if estimate else None,
        rpm_error=round(abs(estimate - passport[0]) / passport[0], 4)
        if estimate and passport
        else None,
        teeth_passport=passport[1] if passport else None,
        teeth_estimate=teeth,
        periodic_share=round(share, 3) if share is not None else None,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("../data/vibration/telemetry"))
    parser.add_argument("--out", type=Path, default=Path("../.local/vibration/physics.json"))
    args = parser.parse_args()
    results = []
    for path in sorted(args.data.glob("*.dat")):
        telemetry = read_dat(path.read_bytes())
        for index, volts in enumerate(telemetry.channels, start=1):
            results.append(analyse(path.stem, index, volts, telemetry.rate_hz))
            print(results[-1])
    primary = [r for r in results if r.channel == 1 and r.rpm_error is not None]
    cutting = [r for r in primary if r.teeth_passport is not None]
    summary = {
        "rpm_within_tolerance": sum((r.rpm_error or 0.0) <= RPM_TOLERANCE for r in primary),
        "rpm_recordings": len(primary),
        "teeth_matched": sum(r.teeth_estimate == r.teeth_passport for r in cutting),
        "teeth_recordings": len(cutting),
    }
    print(summary)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "ran_at": datetime.now(UTC).isoformat(),
                "summary": summary,
                "channels": [asdict(r) for r in results],
            },
            ensure_ascii=False,
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
