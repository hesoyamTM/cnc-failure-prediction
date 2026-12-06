import csv
from datetime import datetime
from pathlib import Path

from app.domain.errors import ForecastNotTrained
from app.domain.forecast import Sample
from app.domain.vibration_level import LEVEL_FEATURES

EXAMPLES = Path("open") / "ims_bearing_levels.csv"


class BearingFailureExamples:
    def __init__(self, data_dir: Path) -> None:
        self._path = data_dir / EXAMPLES

    def examples(self) -> tuple[Sample, ...]:
        if not self._path.is_file():
            raise ForecastNotTrained(f"Real failure examples are missing: {EXAMPLES}")
        with self._path.open(newline="", encoding="utf-8") as file:
            return tuple(
                Sample(
                    machine_id=f"{row['run']}-bearing{row['bearing']}",
                    taken_at=datetime.fromisoformat(row["taken_at"]),
                    features=tuple(float(row[name]) for name in LEVEL_FEATURES),
                    label=int(row["failure_within_24h"]),
                )
                for row in csv.DictReader(file)
            )
