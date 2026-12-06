import itertools
from collections import Counter
from datetime import timedelta
from statistics import fmean

from app.domain.forecast import FAILURE, OPERATING_STATES, by_machine, failure_active
from benchs.forecast.dataset import History, Row

STEP = timedelta(hours=3)
RULE_FEATURE = "warnings_min_12h"
RULE_LEVEL = 2


def audit(history: History, rows: list[Row]) -> dict[str, object]:
    readings = history.readings
    keys = Counter((r.machine_id, r.taken_at) for r in readings)
    grouped = by_machine(readings)
    steps = Counter(
        b.taken_at - a.taken_at for h in grouped.values() for a, b in itertools.pairwise(h)
    )
    hours_back = sum(
        1
        for h in grouped.values()
        for a, b in itertools.pairwise(h)
        if b.operating_hours < a.operating_hours
    )
    state_mismatch = sum(
        1
        for r in readings
        if (r.state == FAILURE) != failure_active(r.machine_id, r.taken_at, history.events)
    )
    stopped = [
        r
        for r in readings
        if r.state not in OPERATING_STATES
        and not failure_active(r.machine_id, r.taken_at, history.events)
    ]
    rule_disagree = sum(
        1 for row in rows if int(row.values[RULE_FEATURE] >= RULE_LEVEL) != row.label
    )
    return {
        "readings": len(readings),
        "duplicate_keys": sum(n - 1 for n in keys.values() if n > 1),
        "step_hours": {f"{s.total_seconds() / 3600:g}": n for s, n in steps.items()},
        "operating_hours_decreasing": hours_back,
        "failure_state_vs_event_log_mismatch": state_mismatch,
        "stopped_readings_dropped": len(stopped),
        "stopped_states": dict(Counter(r.state for r in stopped)),
        "training_rows": len(rows),
        "positive_rows": sum(row.label for row in rows),
        "label_disagrees_with_generator_rule": rule_disagree,
        "failure_interval_days": failure_intervals(history),
    }


def failure_intervals(history: History) -> dict[str, dict[str, float]]:
    result = {}
    for machine in sorted({e.machine_id for e in history.events}):
        starts = sorted(
            e.started_at
            for e in history.events
            if e.machine_id == machine and e.event_type == FAILURE
        )
        gaps = [(b - a).total_seconds() / 86400 for a, b in itertools.pairwise(starts)]
        if gaps:
            result[machine] = {
                "failures": len(starts),
                "mean": round(fmean(gaps), 3),
                "min": min(gaps),
                "max": max(gaps),
            }
    return result
