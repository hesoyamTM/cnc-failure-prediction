from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from benchs.vibration.models import WearScorer

HOLDOUT_SHARE = 0.2
PURGE = 1


@dataclass(frozen=True, slots=True, kw_only=True)
class Table:
    recording: np.ndarray
    position: np.ndarray
    stage: np.ndarray
    x: np.ndarray
    names: tuple[str, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class Fold:
    held_out: str
    held_out_stage: int
    c_index: float
    pairs: int
    order_correct: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class Scores:
    extrapolation_c_index: float
    c_index: float
    worst_fold: float
    orders_correct: int
    folds: tuple[Fold, ...]


def time_split(table: Table, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    early: list[int] = []
    late: list[int] = []
    for name in np.unique(table.recording[rows]):
        mine = rows[table.recording[rows] == name]
        mine = mine[np.argsort(table.position[mine])]
        cut = round(len(mine) * (1 - HOLDOUT_SHARE))
        early.extend(mine[: cut - PURGE])
        late.extend(mine[cut:])
    return np.array(early), np.array(late)


def leave_one_recording_out(
    build: Callable[[], WearScorer], table: Table, stage: np.ndarray
) -> Scores:
    folds = []
    for name in np.unique(table.recording):
        held = np.flatnonzero(table.recording == name)
        train, reference = time_split(table, np.flatnonzero(table.recording != name))
        model = build().fit(table.x[train], stage[train])
        folds.append(
            _fold(
                name,
                int(stage[held][0]),
                model.score(table.x[held]),
                model.score(table.x[reference]),
                stage[reference],
            )
        )
    values = [f.c_index for f in folds]
    extremes = (int(stage.min()), int(stage.max()))
    outer = [f.c_index for f in folds if f.held_out_stage in extremes]
    return Scores(
        extrapolation_c_index=round(float(np.mean(outer)), 4),
        c_index=round(float(np.mean(values)), 4),
        worst_fold=round(float(np.min(values)), 4),
        orders_correct=sum(f.order_correct for f in folds),
        folds=tuple(folds),
    )


def _fold(
    name: str,
    held_stage: int,
    held_scores: np.ndarray,
    reference_scores: np.ndarray,
    reference_stage: np.ndarray,
) -> Fold:
    expected = np.sign(held_stage - reference_stage)
    observed = np.sign(held_scores[:, None] - reference_scores[None, :])
    agreement = np.where(observed == 0, 0.5, (observed == expected[None, :]).astype(float))
    held_median = float(np.median(held_scores))
    order_correct = all(
        np.sign(held_median - float(np.median(reference_scores[reference_stage == s])))
        == np.sign(held_stage - s)
        for s in np.unique(reference_stage)
    )
    return Fold(
        held_out=name,
        held_out_stage=held_stage,
        c_index=round(float(agreement.mean()), 4),
        pairs=int(agreement.size),
        order_correct=bool(order_correct),
    )
