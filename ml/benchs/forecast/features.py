import math
from collections.abc import Sequence
from datetime import datetime
from statistics import fmean, pstdev

from app.domain.forecast import FAILURE, FEATURE_NAMES, features_at
from app.domain.reference import MachineEvent, Reading

RUN = "RUN"
MAINTENANCE = "PLANNED_MAINT"
GAP_CAP_DAYS = 30.0
LAGS = (1, 2, 3, 4, 5, 6, 7)
STREAK_LEVELS = (2, 3, 4)


def wide_features(
    history: Sequence[Reading], index: int, events: Sequence[MachineEvent]
) -> dict[str, float]:
    current = history[index]
    values = dict(zip(FEATURE_NAMES, features_at(history, index), strict=True))
    known = [e for e in events if e.machine_id == current.machine_id]
    day = history[max(0, index - 7) : index + 1]
    half = history[max(0, index - 3) : index + 1]
    run = float(current.state == RUN)
    hour = current.taken_at.hour + current.taken_at.minute / 60
    vib = [r.vibration_rms_mm_s for r in day]
    temp = [r.spindle_temp_c for r in day]
    warn = [float(r.warning_count) for r in day]
    values.update(
        {
            "days_since_failure": _days_since(current.taken_at, known, FAILURE),
            "days_since_maintenance": _days_since(current.taken_at, known, MAINTENANCE),
            "is_run": run,
            "vibration_run": current.vibration_rms_mm_s * run,
            "vibration_idle": current.vibration_rms_mm_s * (1 - run),
            "temp_run": current.spindle_temp_c * run,
            "temp_idle": current.spindle_temp_c * (1 - run),
            "hour_sin": math.sin(2 * math.pi * hour / 24),
            "hour_cos": math.cos(2 * math.pi * hour / 24),
            "vibration_max_24h": max(vib),
            "vibration_min_24h": min(vib),
            "vibration_std_24h": pstdev(vib),
            "temp_max_24h": max(temp),
            "temp_min_24h": min(temp),
            "temp_std_24h": pstdev(temp),
            "warnings_max_24h": max(warn),
            "warnings_min_24h": min(warn),
            "warnings_sum_24h": sum(warn),
            "vibration_mean_12h": fmean(r.vibration_rms_mm_s for r in half),
            "temp_mean_12h": fmean(r.spindle_temp_c for r in half),
            "warnings_mean_12h": fmean(float(r.warning_count) for r in half),
            "vibration_min_12h": min(r.vibration_rms_mm_s for r in half),
            "warnings_min_12h": min(float(r.warning_count) for r in half),
            "vibration_slope_24h": _slope(vib),
            "temp_slope_24h": _slope(temp),
            "warnings_slope_24h": _slope(warn),
        }
    )
    for lag in LAGS:
        past = history[max(0, index - lag)]
        values[f"vibration_lag{lag}"] = past.vibration_rms_mm_s
        values[f"temp_lag{lag}"] = past.spindle_temp_c
        values[f"warnings_lag{lag}"] = float(past.warning_count)
        values[f"run_lag{lag}"] = float(past.state == RUN)
    for level in STREAK_LEVELS:
        values[f"warning_streak_ge{level}"] = float(_streak(history, index, level))
    return values


def _slope(series: Sequence[float]) -> float:
    count = len(series)
    if count < 2:
        return 0.0
    mean_x = (count - 1) / 2
    mean_y = fmean(series)
    spread = sum((x - mean_x) ** 2 for x in range(count))
    return sum((x - mean_x) * (y - mean_y) for x, y in enumerate(series)) / spread


def _days_since(at: datetime, events: Sequence[MachineEvent], kind: str) -> float:
    started = [e.started_at for e in events if e.event_type == kind and e.started_at <= at]
    if not started:
        return GAP_CAP_DAYS
    return min((at - max(started)).total_seconds() / 86400, GAP_CAP_DAYS)


def _streak(history: Sequence[Reading], index: int, level: int) -> int:
    length = 0
    while index - length >= 0 and history[index - length].warning_count >= level:
        length += 1
    return length


SCHEDULE = ("days_since_failure", "days_since_maintenance")
BASE = (*FEATURE_NAMES[:9], *SCHEDULE)
STATE = ("is_run", "vibration_run", "vibration_idle", "temp_run", "temp_idle")
CLOCK = ("hour_sin", "hour_cos")
SPREAD = (
    "vibration_max_24h",
    "vibration_min_24h",
    "vibration_std_24h",
    "temp_max_24h",
    "temp_min_24h",
    "temp_std_24h",
    "warnings_max_24h",
    "warnings_min_24h",
    "warnings_sum_24h",
)
HALF_DAY = (
    "vibration_mean_12h",
    "temp_mean_12h",
    "warnings_mean_12h",
    "vibration_min_12h",
    "warnings_min_12h",
)
SLOPES = ("vibration_slope_24h", "temp_slope_24h", "warnings_slope_24h")
LAGGED = tuple(
    f"{name}_lag{lag}" for lag in LAGS for name in ("vibration", "temp", "warnings", "run")
)
STREAKS = tuple(f"warning_streak_ge{level}" for level in STREAK_LEVELS)
INSTANT = BASE[:4]

FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "instant": INSTANT,
    "base": BASE,
    "base_no_gaps": FEATURE_NAMES[:9],
    "base+state": BASE + STATE,
    "base+clock": BASE + CLOCK,
    "base+spread": BASE + SPREAD,
    "base+half": BASE + HALF_DAY,
    "base+slopes": BASE + SLOPES,
    "base+streak3": (*BASE, "warning_streak_ge3"),
    "base+streaks": BASE + STREAKS,
    "base+lags": BASE + LAGGED,
    "base+state+streaks": BASE + STATE + STREAKS,
    "base+state+clock+streaks": BASE + STATE + CLOCK + STREAKS,
    "base+state+spread+half": BASE + STATE + SPREAD + HALF_DAY,
    "lags_only": INSTANT + ("is_run",) + LAGGED,
    "all": BASE + STATE + CLOCK + SPREAD + HALF_DAY + SLOPES + LAGGED + STREAKS,
    "product": FEATURE_NAMES,
    "product+schedule": FEATURE_NAMES + SCHEDULE,
    "all_no_clock": BASE + STATE + SPREAD + HALF_DAY + SLOPES + LAGGED + STREAKS,
}
