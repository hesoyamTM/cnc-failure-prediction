import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FIRST_BLOCK = 15236
BLOCK_HEADER = 9
RATE_CODE_OFFSET = 18
SAMPLE_PERIOD_S = {0x32: 50e-6, 0x36: 10e-6, 0x37: 9e-6}
STAGES = {"новые пластины": 0, "средний износ": 1, "предельный износ": 2}
IDLE_MARK = "холостой ход"
NOMINAL_TOOTH_HZ = {"MAHO-500": 1600 / 60 * 2, "AXILE_G6": 1300 / 60 * 4}


@dataclass(frozen=True, slots=True, kw_only=True)
class Recording:
    name: str
    machine: str
    stage: int | None
    idle: bool
    rate_hz: float
    channels: tuple[np.ndarray, ...]


def read_recording(path: Path) -> Recording:
    raw = path.read_bytes()
    period = SAMPLE_PERIOD_S[raw[RATE_CODE_OFFSET]]
    channels = []
    offset = FIRST_BLOCK
    while offset + BLOCK_HEADER <= len(raw):
        _, _, count = struct.unpack_from("<BII", raw, offset)
        start = offset + BLOCK_HEADER
        end = start + count * 8
        if count == 0 or end > len(raw):
            break
        channels.append(np.frombuffer(raw[start:end], dtype="<f8").copy())
        offset = end
    return Recording(
        name=path.stem,
        machine=next(m for m in NOMINAL_TOOTH_HZ if path.stem.startswith(m)),
        stage=next((s for key, s in STAGES.items() if key in path.stem), None),
        idle=IDLE_MARK in path.stem,
        rate_hz=1.0 / period,
        channels=tuple(channels),
    )


def load_recordings(folder: Path) -> list[Recording]:
    return [read_recording(path) for path in sorted(folder.glob("*.dat"))]


def adc_step(values: np.ndarray) -> float:
    levels = np.unique(values)
    return float(np.diff(levels).min()) if len(levels) > 1 else 0.0
