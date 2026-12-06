import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum

from app.domain.reference import MachineEvent, Reading

FAILURE = "FAILURE"
OPERATING_STATES = ("RUN", "IDLE")
WINDOW = 8
HALF_WINDOW = 4
FEATURE_NAMES = (
    "spindle_temp_c",
    "vibration_rms_mm_s",
    "warning_count",
    "spindle_load_pct",
    "temp_mean_24h",
    "vibration_mean_24h",
    "warnings_mean_24h",
    "vibration_delta_24h",
    "temp_delta_24h",
    "temp_mean_12h",
    "vibration_mean_12h",
    "warnings_mean_12h",
    "vibration_min_12h",
    "warnings_min_12h",
)


class RiskLevel(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


MEDIUM_FROM = 0.3
HIGH_FROM = 0.6


@dataclass(frozen=True, slots=True, kw_only=True)
class Sample:
    machine_id: str
    taken_at: datetime
    features: tuple[float, ...]
    label: int | None


@dataclass(frozen=True, slots=True, kw_only=True)
class LogisticModel:
    feature_names: tuple[str, ...]
    means: tuple[float, ...]
    scales: tuple[float, ...]
    weights: tuple[float, ...]
    bias: float

    def probability(self, features: Sequence[float]) -> float:
        z = self.bias
        for value, mean, scale, weight in zip(
            features, self.means, self.scales, self.weights, strict=True
        ):
            z += weight * (value - mean) / (scale or 1.0)
        return 1.0 / (1.0 + math.exp(-z))

    def contributions(self, features: Sequence[float]) -> tuple[tuple[str, float], ...]:
        parts = [
            (name, weight * (value - mean) / (scale or 1.0))
            for name, value, mean, scale, weight in zip(
                self.feature_names, features, self.means, self.scales, self.weights, strict=True
            )
        ]
        return tuple(sorted(parts, key=lambda p: -p[1]))


def level_of(probability: float) -> RiskLevel:
    if probability >= HIGH_FROM:
        return RiskLevel.HIGH
    if probability >= MEDIUM_FROM:
        return RiskLevel.MEDIUM
    return RiskLevel.LOW


def failure_active(machine_id: str, at: datetime, events: Sequence[MachineEvent]) -> bool:
    return any(
        e.machine_id == machine_id and e.event_type == FAILURE and e.started_at <= at < e.ended_at
        for e in events
    )


def operating(reading: Reading, events: Sequence[MachineEvent]) -> bool:
    return reading.state in OPERATING_STATES and not failure_active(
        reading.machine_id, reading.taken_at, events
    )


def label_at(
    machine_id: str, at: datetime, horizon: timedelta, events: Sequence[MachineEvent]
) -> int:
    return int(
        any(
            e.machine_id == machine_id
            and e.event_type == FAILURE
            and at < e.started_at <= at + horizon
            for e in events
        )
    )


def features_at(history: Sequence[Reading], index: int) -> tuple[float, ...]:
    current = history[index]
    window = history[max(0, index - WINDOW + 1) : index + 1]
    half = history[max(0, index - HALF_WINDOW + 1) : index + 1]
    return (
        current.spindle_temp_c,
        current.vibration_rms_mm_s,
        float(current.warning_count),
        current.spindle_load_pct,
        _mean([r.spindle_temp_c for r in window]),
        _mean([r.vibration_rms_mm_s for r in window]),
        _mean([float(r.warning_count) for r in window]),
        current.vibration_rms_mm_s - window[0].vibration_rms_mm_s,
        current.spindle_temp_c - window[0].spindle_temp_c,
        _mean([r.spindle_temp_c for r in half]),
        _mean([r.vibration_rms_mm_s for r in half]),
        _mean([float(r.warning_count) for r in half]),
        min(r.vibration_rms_mm_s for r in half),
        float(min(r.warning_count for r in half)),
    )


def build_samples(
    readings: Sequence[Reading],
    events: Sequence[MachineEvent],
    horizon: timedelta,
    known_until: datetime,
) -> tuple[Sample, ...]:
    samples: list[Sample] = []
    for history in by_machine(readings).values():
        for index, reading in enumerate(history):
            if not operating(reading, events):
                continue
            complete = reading.taken_at + horizon <= known_until
            label = label_at(reading.machine_id, reading.taken_at, horizon, events)
            samples.append(
                Sample(
                    machine_id=reading.machine_id,
                    taken_at=reading.taken_at,
                    features=features_at(history, index),
                    label=label if complete else None,
                )
            )
    return tuple(samples)


def by_machine(readings: Sequence[Reading]) -> dict[str, list[Reading]]:
    grouped: dict[str, list[Reading]] = {}
    for reading in sorted(readings, key=lambda r: (r.machine_id, r.taken_at)):
        grouped.setdefault(reading.machine_id, []).append(reading)
    return grouped


def hour_gaps(readings: Sequence[Reading], joint_at: datetime) -> tuple[str, ...]:
    gaps: list[str] = []
    for machine_id, history in by_machine(readings).items():
        before = [r for r in history if r.taken_at < joint_at]
        after = [r for r in history if r.taken_at >= joint_at]
        if before and after and after[0].operating_hours < before[-1].operating_hours:
            gaps.append(machine_id)
    return tuple(gaps)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0
