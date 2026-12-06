from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np
from scipy import signal

from benchs.vibration.signals import Recording, adc_step

SENSITIVITY_V_PER_MS2 = 0.0039
TARGET_RATE_HZ = 20_000
SENSOR_BAND_HZ = (5.0, 7000.0)
WINDOW_S = 0.25
CUT_FACTOR = 1.25
SPIKE_MADS = 5.0


@dataclass(frozen=True, slots=True, kw_only=True)
class Window:
    recording: str
    machine: str
    stage: int
    index: int
    channels: tuple[np.ndarray, ...]


@dataclass(slots=True, kw_only=True)
class CleaningReport:
    windows_total: dict[str, int] = field(default_factory=dict)
    dropped_idle: dict[str, int] = field(default_factory=dict)
    dropped_boundary: dict[str, int] = field(default_factory=dict)
    dropped_spike: dict[str, int] = field(default_factory=dict)
    adc_step_v: dict[str, list[float]] = field(default_factory=dict)
    common_step_v: list[float] = field(default_factory=list)
    idle_rms_ms2: list[float] = field(default_factory=list)


def common_steps(recordings: list[Recording]) -> list[float]:
    labelled = [r for r in recordings if r.stage is not None]
    count = min(len(r.channels) for r in labelled)
    return [max(adc_step(r.channels[i]) for r in labelled) for i in range(count)]


def to_acceleration(values: np.ndarray, rate_hz: float, step: float | None) -> np.ndarray:
    volts = np.round(values / step) * step if step else values
    accel = (volts - np.median(volts)) / SENSITIVITY_V_PER_MS2
    ratio = Fraction(TARGET_RATE_HZ / rate_hz).limit_denominator(1000)
    if ratio != 1:
        accel = signal.resample_poly(accel, ratio.numerator, ratio.denominator)
    sos = signal.butter(4, SENSOR_BAND_HZ, "bandpass", fs=TARGET_RATE_HZ, output="sos")
    return signal.sosfiltfilt(sos, accel)


def split_windows(channels: list[np.ndarray]) -> np.ndarray:
    size = int(WINDOW_S * TARGET_RATE_HZ)
    count = min(len(c) for c in channels) // size
    return np.stack([c[: count * size].reshape(count, size) for c in channels], axis=1)


def idle_reference(idle: Recording, steps: list[float]) -> tuple[np.ndarray, np.ndarray]:
    channels = [to_acceleration(c, idle.rate_hz, None) for c in idle.channels[: len(steps)]]
    windows = split_windows(channels)
    rms = np.sqrt((windows**2).mean(axis=2))
    spinning = rms[:, 0] > 0.3 * np.median(rms[:, 0])
    _, psd = signal.welch(windows[spinning], fs=TARGET_RATE_HZ, nperseg=1024, axis=2)
    return np.median(rms[spinning], axis=0), np.median(psd, axis=0)


def clean_windows(
    recording: Recording, steps: list[float], idle_rms: np.ndarray, report: CleaningReport
) -> list[Window]:
    if recording.stage is None:
        return []
    raw = recording.channels[: len(steps)]
    report.adc_step_v[recording.name] = [adc_step(c) for c in raw]
    channels = [to_acceleration(c, recording.rate_hz, s) for c, s in zip(raw, steps, strict=True)]
    windows = split_windows(channels)
    rms = np.sqrt((windows**2).mean(axis=2))
    cutting = rms[:, 0] > CUT_FACTOR * idle_rms[0]
    boundary = np.zeros_like(cutting)
    changes = np.flatnonzero(np.diff(cutting.astype(int)) != 0)
    for change in changes:
        boundary[max(change - 1, 0) : change + 3] = True
    boundary &= cutting
    keep = cutting & ~boundary
    level = np.log(rms[:, 0])
    centre = np.median(level[keep])
    mad = 1.4826 * np.median(np.abs(level[keep] - centre))
    spike = keep & (np.abs(level - centre) > SPIKE_MADS * mad)
    keep &= ~spike
    report.windows_total[recording.name] = len(windows)
    report.dropped_idle[recording.name] = int((~cutting).sum())
    report.dropped_boundary[recording.name] = int(boundary.sum())
    report.dropped_spike[recording.name] = int(spike.sum())
    return [
        Window(
            recording=recording.name,
            machine=recording.machine,
            stage=recording.stage,
            index=int(i),
            channels=tuple(windows[i]),
        )
        for i in np.flatnonzero(keep)
    ]


def requantized_windows(recording: Recording, steps: list[float]) -> list[Window]:
    windows = raw_windows(recording, len(steps))
    centres = [np.median(c) for c in recording.channels[: len(steps)]]
    return [
        Window(
            recording=w.recording,
            machine=w.machine,
            stage=w.stage,
            index=w.index,
            channels=tuple(
                np.round(c / s) * s - np.round(m / s) * s
                for c, s, m in zip(w.channels, steps, centres, strict=True)
            ),
        )
        for w in windows
    ]


def raw_windows(recording: Recording, channels: int) -> list[Window]:
    if recording.stage is None:
        return []
    size = int(WINDOW_S * recording.rate_hz)
    data = recording.channels[:channels]
    count = min(len(c) for c in data) // size
    return [
        Window(
            recording=recording.name,
            machine=recording.machine,
            stage=recording.stage,
            index=i,
            channels=tuple(c[i * size : (i + 1) * size] for c in data),
        )
        for i in range(count)
    ]
