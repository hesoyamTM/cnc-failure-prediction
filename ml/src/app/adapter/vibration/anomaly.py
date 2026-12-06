import math
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

TRAIN_SHARE = 0.25
CALIBRATION_SHARE = 0.25
MIN_TRAIN = 12
MIN_CALIBRATION = 19
ALARM_LEVEL = 0.95
TREES = 300
VELOCITY_BANDS_HZ = ((10.0, 100.0), (100.0, 300.0), (300.0, 1000.0))


@dataclass(frozen=True, slots=True, kw_only=True)
class AnomalyFit:
    scores: np.ndarray
    train_windows: int
    calibration_windows: int
    alarm_share: float
    expected_alarm_share: float
    alarms: np.ndarray


def window_features(velocity: np.ndarray, acceleration: np.ndarray, rate: float) -> np.ndarray:
    rms = np.sqrt(np.mean(velocity**2, axis=1)) + 1e-9
    peak = np.max(np.abs(velocity), axis=1)
    centred = acceleration - acceleration.mean(axis=1, keepdims=True)
    accel_rms = np.sqrt(np.mean(centred**2, axis=1)) + 1e-9
    kurtosis = np.mean(centred**4, axis=1) / accel_rms**4
    power = np.abs(np.fft.rfft(velocity, axis=1)) ** 2
    frequency = np.fft.rfftfreq(velocity.shape[1], 1.0 / rate)
    total = power.sum(axis=1) + 1e-18
    shares = [
        power[:, (frequency >= low) & (frequency < high)].sum(axis=1) / total
        for low, high in VELOCITY_BANDS_HZ
    ]
    accel_power = np.abs(np.fft.rfft(centred, axis=1)) ** 2
    accel_frequency = np.fft.rfftfreq(centred.shape[1], 1.0 / rate)
    centroid = (accel_power * accel_frequency).sum(axis=1) / (accel_power.sum(axis=1) + 1e-18)
    return np.column_stack(
        [
            np.log(rms),
            np.log(peak + 1e-9),
            peak / rms,
            np.log(accel_rms),
            np.log(kurtosis),
            *[np.log(s + 1e-9) for s in shares],
            np.log(centroid + 1.0),
        ]
    )


def fit_anomaly(features: np.ndarray, norm: np.ndarray | None = None) -> AnomalyFit | None:
    if norm is None:
        count = len(features)
        train = int(count * TRAIN_SHARE)
        calibration = int(count * CALIBRATION_SHARE)
        fitted, calibrated = features[:train], features[train : train + calibration]
    else:
        train, calibration = 0, 0
        half = len(norm) // 2
        fitted, calibrated = norm[:half], norm[half:]
    if len(fitted) < MIN_TRAIN or len(calibrated) < MIN_CALIBRATION:
        return None
    scaler = RobustScaler().fit(fitted)
    forest = IsolationForest(n_estimators=TREES, random_state=0)
    forest.fit(scaler.transform(fitted))
    raw = -forest.score_samples(scaler.transform(features))
    reference = np.sort(-forest.score_samples(scaler.transform(calibrated)))
    calibration_size = len(reference)
    rank = min(math.ceil(ALARM_LEVEL * (calibration_size + 1)), calibration_size)
    threshold = reference[rank - 1]
    scores = np.searchsorted(reference, raw, side="right") / calibration_size
    alarms = raw > threshold
    after = alarms[train + calibration :]
    return AnomalyFit(
        scores=scores,
        train_windows=train,
        calibration_windows=calibration,
        alarm_share=float(np.mean(after)) if len(after) else 0.0,
        expected_alarm_share=(calibration_size + 1 - rank) / (calibration_size + 1),
        alarms=alarms,
    )
