import math
from collections.abc import Sequence
from datetime import datetime, timedelta
from statistics import median

from app.domain.forecast import Sample, label_at, operating
from app.domain.reference import MachineEvent, Reading

LEVEL_FEATURES = ("level_last_log", "level_mean_12h_log")
RUNNING = "RUN"
BASELINE_READINGS = 8
HISTORY = timedelta(hours=12)
SMALLEST_LEVEL = 1e-6


def level_features(levels: Sequence[float], baseline: float) -> tuple[float, ...]:
    relative = [max(value / baseline, SMALLEST_LEVEL) for value in levels]
    return (math.log(relative[-1]), math.log(sum(relative) / len(relative)))


def baseline_of(running: Sequence[Reading]) -> float:
    first = [r.vibration_rms_mm_s for r in running[:BASELINE_READINGS]]
    return max(median(first), SMALLEST_LEVEL)


def level_features_at(history: Sequence[Reading], index: int) -> tuple[float, ...] | None:
    at = history[index].taken_at
    running = [r for r in history[: index + 1] if r.state == RUNNING]
    if not running:
        return None
    window = [r for r in running if at - r.taken_at <= HISTORY] or running[-1:]
    return level_features([r.vibration_rms_mm_s for r in window], baseline_of(running))


def level_samples(
    readings: Sequence[Reading],
    events: Sequence[MachineEvent],
    horizon: timedelta,
    known_until: datetime,
) -> tuple[Sample, ...]:
    grouped: dict[str, list[Reading]] = {}
    for reading in sorted(readings, key=lambda r: (r.machine_id, r.taken_at)):
        grouped.setdefault(reading.machine_id, []).append(reading)
    samples: list[Sample] = []
    for history in grouped.values():
        seen = 0
        for index, reading in enumerate(history):
            if reading.state != RUNNING:
                continue
            seen += 1
            features = level_features_at(history, index)
            if seen <= BASELINE_READINGS or features is None or not operating(reading, events):
                continue
            complete = reading.taken_at + horizon <= known_until
            label = label_at(reading.machine_id, reading.taken_at, horizon, events)
            samples.append(
                Sample(
                    machine_id=reading.machine_id,
                    taken_at=reading.taken_at,
                    features=features,
                    label=label if complete else None,
                )
            )
    return tuple(samples)
