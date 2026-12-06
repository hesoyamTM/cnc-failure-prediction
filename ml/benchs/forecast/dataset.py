from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from app.adapter.casefiles.reader import CaseFiles
from app.domain.forecast import by_machine, label_at, operating
from app.domain.reference import MachineEvent, Reading
from benchs.forecast.features import wide_features

READINGS = "!A08_История_показаний.csv"
EVENTS = "!A09_Журнал_событий.csv"
DEFENSE = "defense/np-k/initial/04_Данные_ML/!A10_01_Показания_на_защите.csv"
HORIZON = timedelta(hours=24)


@dataclass(frozen=True, slots=True, kw_only=True)
class Row:
    machine_id: str
    taken_at: datetime
    label: int
    values: dict[str, float]


@dataclass(frozen=True, slots=True, kw_only=True)
class History:
    readings: tuple[Reading, ...]
    events: tuple[MachineEvent, ...]


def load_history(data_dir: Path) -> History:
    files = CaseFiles()
    return History(
        readings=files.readings((data_dir / "reference" / READINGS).read_bytes()),
        events=files.events((data_dir / "reference" / EVENTS).read_bytes()),
    )


def load_defense(data_dir: Path) -> tuple[Reading, ...]:
    return CaseFiles().readings((data_dir / DEFENSE).read_bytes())


def labelled_rows(history: History) -> list[Row]:
    known_until = max(r.taken_at for r in history.readings)
    rows: list[Row] = []
    for machine in by_machine(history.readings).values():
        for index, reading in enumerate(machine):
            if not operating(reading, history.events):
                continue
            if reading.taken_at + HORIZON > known_until:
                continue
            rows.append(
                Row(
                    machine_id=reading.machine_id,
                    taken_at=reading.taken_at,
                    label=label_at(reading.machine_id, reading.taken_at, HORIZON, history.events),
                    values=wide_features(machine, index, history.events),
                )
            )
    return sorted(rows, key=lambda r: (r.taken_at, r.machine_id))


def latest_rows(history: History, extra: tuple[Reading, ...], at: datetime) -> list[Row]:
    readings = [r for r in (*history.readings, *extra) if r.taken_at <= at]
    return [
        Row(
            machine_id=machine[-1].machine_id,
            taken_at=machine[-1].taken_at,
            label=-1,
            values=wide_features(machine, len(machine) - 1, history.events),
        )
        for machine in by_machine(readings).values()
    ]


def matrix(rows: list[Row], names: tuple[str, ...]) -> np.ndarray:
    return np.array([[row.values[name] for name in names] for row in rows], dtype=float)


def labels(rows: list[Row]) -> np.ndarray:
    return np.array([row.label for row in rows], dtype=int)
