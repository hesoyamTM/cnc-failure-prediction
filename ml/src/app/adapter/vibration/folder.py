from pathlib import Path

from app.domain.errors import RecordingNotFound

SUFFIX = ".dat"


class FolderVibrationRecordings:
    def __init__(self, folder: Path) -> None:
        self._folder = folder

    def names(self) -> tuple[str, ...]:
        if not self._folder.is_dir():
            return ()
        return tuple(sorted(p.stem for p in self._folder.glob(f"*{SUFFIX}")))

    def read(self, name: str) -> bytes:
        if name not in self.names():
            raise RecordingNotFound()
        return (self._folder / f"{name}{SUFFIX}").read_bytes()
