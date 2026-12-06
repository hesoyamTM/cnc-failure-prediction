import argparse
import csv
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from app.domain.vibration_level import LEVEL_FEATURES, level_features

STEP_H = 3.0
STEPS = 5
TOLERANCE_H = 0.25
RUN_ENDS = {
    "set1": datetime(2003, 11, 25, 23, 39, 56),
    "set2": datetime(2004, 2, 19, 6, 22, 39),
    "set3": datetime(2004, 4, 18, 2, 42, 55),
}
COLUMNS = ("run", "bearing", "taken_at", "failure_within_24h", *LEVEL_FEATURES)


def rows(cache: Path) -> list[tuple[object, ...]]:
    stored = np.load(cache)
    rms, labels, runs = stored["features"][:, 0], stored["labels"], stored["runs"]
    bearings, left = stored["bearings"], stored["hours_left"]
    base_ratio = stored["features"][:, 13]
    table: list[tuple[object, ...]] = []
    for run in np.unique(runs):
        for bearing in np.unique(bearings[runs == run]):
            part = np.flatnonzero((runs == run) & (bearings == bearing))
            order = part[np.argsort(-left[part])]
            hours = -left[order]
            level = rms[order]
            base = float(np.median(level / base_ratio[order]))
            for position, index in enumerate(order):
                wanted = hours[position] - STEP_H * np.arange(STEPS - 1, -1, -1)
                nearest = np.searchsorted(hours, wanted).clip(0, len(hours) - 1)
                found = nearest[np.abs(hours[nearest] - wanted) <= TOLERANCE_H]
                features = level_features(level[found].tolist(), base)
                taken_at = RUN_ENDS[str(run)] - timedelta(hours=float(left[index]))
                table.append(
                    (
                        str(run),
                        int(bearing),
                        taken_at.isoformat(timespec="seconds"),
                        int(labels[index]),
                        *(round(value, 5) for value in features),
                    )
                )
    return table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path("../.local/bearing/ims_features.npz"))
    parser.add_argument("--out", type=Path, default=Path("../data/open/ims_bearing_levels.csv"))
    args = parser.parse_args()
    table = rows(args.cache)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)
        writer.writerows(table)
    print(len(table), sum(int(str(row[3])) for row in table))


if __name__ == "__main__":
    main()
