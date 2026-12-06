import asyncio

import numpy as np

from app.adapter.vibration.anomaly import ALARM_LEVEL, fit_anomaly, window_features
from app.adapter.vibration.dat_reader import read_dat
from app.domain.errors import InvalidVibrationFile
from app.domain.vibration import (
    BAND_HZ,
    SENSITIVITY_V_PER_MS2,
    NormModel,
    VelocityAnalysis,
    VelocityChannel,
    VelocityPoint,
    zone_of,
)

MIN_WINDOW_S = 0.1
MAX_POINTS = 600
MIN_SAMPLES = 1024


class NumpyVelocityAnalyzer:
    async def analyze(
        self, name: str, data: bytes, norm: tuple[str, bytes] | None = None
    ) -> VelocityAnalysis:
        return await asyncio.to_thread(_analyze, name, data, norm)


def _analyze(name: str, data: bytes, norm: tuple[str, bytes] | None) -> VelocityAnalysis:
    telemetry = read_dat(data)
    rate = telemetry.rate_hz
    length = min(len(c) for c in telemetry.channels)
    if length < MIN_SAMPLES:
        raise InvalidVibrationFile("Signal is too short to integrate")
    duration = length / rate
    window_s = max(MIN_WINDOW_S, duration / MAX_POINTS)
    window = round(window_s * rate)
    norms = _norm_features(norm[1], window / rate) if norm is not None else ()
    channels = tuple(
        _channel(
            index,
            values[:length],
            rate,
            window,
            norms[index] if index < len(norms) else None,
            norm[0] if norm is not None and index < len(norms) else None,
        )
        for index, values in enumerate(telemetry.channels)
    )
    return VelocityAnalysis(
        name=name,
        sample_rate_hz=round(rate, 3),
        duration_s=round(duration, 4),
        window_s=round(window / rate, 4),
        band_hz=BAND_HZ,
        channels=channels,
    )


def _velocity(acceleration: np.ndarray, rate: float) -> np.ndarray:
    spectrum = np.fft.rfft(acceleration)
    frequency = np.fft.rfftfreq(len(acceleration), 1.0 / rate)
    low, high = BAND_HZ
    inside = (frequency >= low) & (frequency <= high)
    velocity = np.zeros_like(spectrum)
    velocity[inside] = spectrum[inside] / (2j * np.pi * frequency[inside])
    return np.fft.irfft(velocity, n=len(acceleration)) * 1000.0


def _norm_features(data: bytes, window_s: float) -> tuple[np.ndarray, ...]:
    telemetry = read_dat(data)
    window = round(window_s * telemetry.rate_hz)
    return tuple(
        window_features(*_frames(values, telemetry.rate_hz, window), telemetry.rate_hz)
        for values in telemetry.channels
    )


def _frames(volts: np.ndarray, rate: float, window: int) -> tuple[np.ndarray, np.ndarray]:
    acceleration = (volts - volts.mean()) / SENSITIVITY_V_PER_MS2
    velocity = _velocity(acceleration, rate)
    count = len(velocity) // window
    return (
        velocity[: count * window].reshape(count, window),
        acceleration[: count * window].reshape(count, window),
    )


def _channel(
    index: int,
    volts: np.ndarray,
    rate: float,
    window: int,
    norm: np.ndarray | None,
    norm_name: str | None,
) -> VelocityChannel:
    frames, accel_frames = _frames(volts, rate, window)
    velocity = frames.reshape(-1)
    fit = fit_anomaly(window_features(frames, accel_frames, rate), norm)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    peak = np.max(np.abs(frames), axis=1)
    total_rms = float(np.sqrt(np.mean(velocity**2)))
    total_peak = float(np.max(np.abs(velocity)))
    points = tuple(
        VelocityPoint(
            time_s=round((i + 0.5) * window / rate, 4),
            rms_mm_s=round(float(r), 4),
            peak_mm_s=round(float(p), 4),
            crest=round(float(p / r), 3) if r > 0 else 0.0,
            anomaly=None if fit is None else round(float(fit.scores[i]), 3),
            alarm=False if fit is None else bool(fit.alarms[i]),
        )
        for i, (r, p) in enumerate(zip(rms, peak, strict=True))
    )
    return VelocityChannel(
        index=index,
        rms_mm_s=round(total_rms, 4),
        peak_mm_s=round(total_peak, 4),
        crest=round(total_peak / total_rms, 3) if total_rms > 0 else 0.0,
        zone=zone_of(total_rms),
        points=points,
        norm=None
        if fit is None
        else NormModel(
            method="isolation_forest",
            reference=norm_name,
            train_until_s=round(fit.train_windows * window / rate, 3),
            calibration_until_s=round(
                (fit.train_windows + fit.calibration_windows) * window / rate, 3
            ),
            alarm_level=ALARM_LEVEL,
            expected_alarm_share=round(fit.expected_alarm_share, 4),
            alarm_share=round(fit.alarm_share, 4),
        ),
    )
