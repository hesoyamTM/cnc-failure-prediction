import itertools

import numpy as np
from scipy import signal, stats

from benchs.vibration.cleaning import TARGET_RATE_HZ, Window
from benchs.vibration.signals import NOMINAL_TOOTH_HZ

GOST_BAND_HZ = (10.0, 1000.0)
BAND_EDGES_HZ = np.geomspace(10.0, 7000.0, 13)
ENVELOPE_BAND_HZ = (1000.0, 7000.0)
TOOTH_SEARCH = 0.15
NPERSEG = 1024


def window_features(
    window: Window, idle_psd: np.ndarray | None, rate_hz: float = TARGET_RATE_HZ
) -> dict[str, float]:
    values: dict[str, float] = {}
    for index, accel in enumerate(window.channels):
        prefix = "ab"[index]
        values |= _time_domain(prefix, accel, rate_hz)
        values |= _spectrum(prefix, accel, rate_hz, None if idle_psd is None else idle_psd[index])
        values |= _envelope(prefix, accel, rate_hz, NOMINAL_TOOTH_HZ[window.machine])
    if len(window.channels) > 1:
        values["b_to_a_rms_log"] = values["b_accel_rms_log"] - values["a_accel_rms_log"]
        values["ab_correlation"] = float(np.corrcoef(window.channels[0], window.channels[1])[0, 1])
    return values


def adc_features(window: Window) -> dict[str, float]:
    values: dict[str, float] = {}
    for index, raw in enumerate(window.channels):
        levels = np.unique(raw)
        prefix = "ab"[index]
        values[f"{prefix}_adc_step"] = float(np.diff(levels).min()) if len(levels) > 1 else 0.0
        values[f"{prefix}_dc_offset"] = float(np.mean(raw))
    return values


def _time_domain(prefix: str, accel: np.ndarray, rate_hz: float) -> dict[str, float]:
    rms = float(np.sqrt(np.mean(accel**2)))
    peak = float(np.max(np.abs(accel)))
    velocity = _integrate(accel, rate_hz, 1) * 1000.0
    displacement = _integrate(accel, rate_hz, 2) * 1e6
    return {
        f"{prefix}_accel_rms_log": float(np.log(rms)),
        f"{prefix}_crest_factor": peak / rms,
        f"{prefix}_kurtosis": float(stats.kurtosis(accel)),
        f"{prefix}_skewness": float(stats.skew(accel)),
        f"{prefix}_velocity_rms_mm_s": float(np.sqrt(np.mean(velocity**2))),
        f"{prefix}_displacement_pp_um": float(np.ptp(displacement)),
    }


def _integrate(accel: np.ndarray, rate_hz: float, order: int) -> np.ndarray:
    spectrum = np.fft.rfft(accel)
    freqs = np.fft.rfftfreq(len(accel), 1.0 / rate_hz)
    inside = (freqs >= GOST_BAND_HZ[0]) & (freqs <= GOST_BAND_HZ[1])
    result = np.zeros_like(spectrum)
    result[inside] = spectrum[inside] / (2j * np.pi * freqs[inside]) ** order
    return np.fft.irfft(result, n=len(accel))


def _spectrum(
    prefix: str, accel: np.ndarray, rate_hz: float, idle: np.ndarray | None
) -> dict[str, float]:
    freqs, psd = signal.welch(accel, fs=rate_hz, nperseg=NPERSEG)
    values: dict[str, float] = {}
    for low, high in itertools.pairwise(BAND_EDGES_HZ):
        band = (freqs >= low) & (freqs < high)
        power = float(psd[band].sum()) + 1e-12
        name = f"{prefix}_band_{int(low)}_{int(high)}"
        values[f"{name}_log"] = float(np.log10(power))
        if idle is not None:
            values[f"{name}_over_spindle"] = float(
                np.log10(power) - np.log10(float(idle[band].sum()) + 1e-12)
            )
    inside = (freqs >= 5) & (freqs <= 7000)
    weights = psd[inside] / psd[inside].sum()
    values[f"{prefix}_spectral_centroid_hz"] = float((freqs[inside] * weights).sum())
    values[f"{prefix}_spectral_flatness"] = float(
        np.exp(np.mean(np.log(psd[inside] + 1e-20))) / np.mean(psd[inside])
    )
    high = psd[freqs >= 2000].sum()
    values[f"{prefix}_high_to_low_log"] = float(np.log10(high / psd[inside & (freqs < 2000)].sum()))
    return values


def _envelope(prefix: str, accel: np.ndarray, rate_hz: float, tooth_hz: float) -> dict[str, float]:
    sos = signal.butter(4, ENVELOPE_BAND_HZ, "bandpass", fs=rate_hz, output="sos")
    envelope = np.abs(signal.hilbert(signal.sosfiltfilt(sos, accel)))
    centred = envelope - envelope.mean()
    freqs, psd = signal.welch(centred, fs=rate_hz, nperseg=min(len(centred), 8192))
    total = float(psd[(freqs > 2) & (freqs < 500)].sum()) + 1e-20
    values = {f"{prefix}_envelope_kurtosis": float(stats.kurtosis(envelope))}
    for harmonic in (1, 2):
        centre = tooth_hz * harmonic
        band = np.abs(freqs - centre) <= centre * TOOTH_SEARCH
        values[f"{prefix}_envelope_tooth_{harmonic}x_share"] = float(psd[band].max() / total)
    return values
