from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from app.domain.forecast import FAILURE, by_machine
from app.domain.reference import MachineEvent, Reading

LEAD = timedelta(hours=24)
SPAN = timedelta(hours=24)
WINDOWS = (4, 8, 16, 24)
NO_FAILURE_YET_H = 720.0


@dataclass(frozen=True, slots=True, kw_only=True)
class DayAheadSample:
    machine_id: str
    taken_at: datetime
    features: tuple[float, ...]
    label: int
    hours_since_failure: float
    failure_at: datetime | None = None


def day_ahead_samples(
    readings: Sequence[Reading], events: Sequence[MachineEvent], known_until: datetime
) -> tuple[DayAheadSample, ...]:
    failures = [e for e in events if e.event_type == FAILURE]
    samples: list[DayAheadSample] = []
    for machine_id, history in by_machine(readings).items():
        starts = sorted(e.started_at for e in failures if e.machine_id == machine_id)
        for index, reading in enumerate(history):
            at = reading.taken_at
            if reading.state == FAILURE or at + LEAD + SPAN > known_until:
                continue
            past = [s for s in starts if s <= at]
            ahead = [s for s in starts if at + LEAD < s <= at + LEAD + SPAN]
            samples.append(
                DayAheadSample(
                    machine_id=machine_id,
                    taken_at=at,
                    features=window_statistics(history, index),
                    label=int(bool(ahead)),
                    failure_at=ahead[0] if ahead else None,
                    hours_since_failure=(
                        (at - past[-1]).total_seconds() / 3600 if past else NO_FAILURE_YET_H
                    ),
                )
            )
    return tuple(samples)


def window_statistics(history: Sequence[Reading], index: int) -> tuple[float, ...]:
    values: list[float] = []
    for size in WINDOWS:
        window = history[max(0, index - size + 1) : index + 1]
        vibration = [r.vibration_rms_mm_s for r in window]
        temperature = [r.spindle_temp_c for r in window]
        warnings = [float(r.warning_count) for r in window]
        running = [r.vibration_rms_mm_s for r in window if r.state == "RUN"]
        values.extend(
            (
                _mean(vibration),
                max(vibration),
                min(vibration),
                _slope(vibration),
                _mean(temperature),
                _slope(temperature),
                _mean(warnings),
                _slope(warnings),
                _mean(running) if running else _mean(vibration),
            )
        )
    return tuple(values)


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _slope(values: Sequence[float]) -> float:
    count = len(values)
    if count < 3:
        return 0.0
    middle = (count - 1) / 2
    mean = _mean(values)
    spread = sum((i - middle) ** 2 for i in range(count))
    return sum((i - middle) * (v - mean) for i, v in enumerate(values)) / spread
