import struct
from dataclasses import dataclass

import numpy as np

from app.domain.errors import InvalidVibrationFile

FIRST_BLOCK = 15236
BLOCK_HEADER = 9
RATE_CODE_OFFSET = 18
SLOWEST_CODE = 0x2E
SLOWEST_PERIOD_S = 90e-6
PERIOD_STEP_S = 10e-6
FASTEST_PERIOD_S = 9e-6


@dataclass(frozen=True, slots=True, kw_only=True)
class Telemetry:
    rate_hz: float
    channels: tuple[np.ndarray, ...]


def read_dat(data: bytes) -> Telemetry:
    if len(data) <= FIRST_BLOCK + BLOCK_HEADER:
        raise InvalidVibrationFile("File is shorter than the oscilloscope header")
    period = _period(data[RATE_CODE_OFFSET])
    channels: list[np.ndarray] = []
    offset = FIRST_BLOCK
    while offset + BLOCK_HEADER <= len(data):
        _, _, count = struct.unpack_from("<BII", data, offset)
        start = offset + BLOCK_HEADER
        end = start + count * 8
        if count == 0 or end > len(data):
            break
        channels.append(np.frombuffer(data[start:end], dtype="<f8"))
        offset = end
    if not channels:
        raise InvalidVibrationFile("No signal blocks in the file")
    if not all(np.isfinite(c).all() for c in channels):
        raise InvalidVibrationFile("Signal holds non-numeric samples")
    return Telemetry(rate_hz=1.0 / period, channels=tuple(channels))


def _period(code: int) -> float:
    steps = code - SLOWEST_CODE
    if 0 <= steps <= 8:
        return SLOWEST_PERIOD_S - steps * PERIOD_STEP_S
    if steps == 9:
        return FASTEST_PERIOD_S
    raise InvalidVibrationFile(f"Unknown sample period code {code:#x}")
