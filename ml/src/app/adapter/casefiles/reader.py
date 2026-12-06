import zipfile
from collections.abc import Callable
from xml.etree.ElementTree import ParseError

from app.adapter.casefiles import documents, tables
from app.domain.errors import InvalidCaseFile
from app.domain.part import Requirement
from app.domain.reference import (
    CuttingMode,
    Machine,
    MachineEvent,
    Operation,
    Reading,
    Resource,
    Transition,
)

UNREADABLE = (ValueError, KeyError, IndexError, zipfile.BadZipFile, ParseError)


def _read[T](label: str, parse: Callable[[bytes], T], data: bytes) -> T:
    try:
        return parse(data)
    except UNREADABLE as exc:
        raise InvalidCaseFile(f"{label}: {exc}") from exc


class CaseFiles:
    def requirements(self, data: bytes) -> tuple[Requirement, ...]:
        return _read("requirements", tables.requirements, data)

    def readings(self, data: bytes) -> tuple[Reading, ...]:
        return _read("readings", tables.readings, data)

    def events(self, data: bytes) -> tuple[MachineEvent, ...]:
        return _read("events", tables.events, data)

    def availability(self, data: bytes) -> dict[str, bool]:
        return _read("availability", tables.availability, data)

    def machines(self, data: bytes) -> tuple[Machine, ...]:
        return _read("machines", tables.machines, data)

    def operations(self, data: bytes) -> tuple[Operation, ...]:
        return _read("operations", tables.operations, data)

    def transitions(self, data: bytes) -> tuple[Transition, ...]:
        return _read("transitions", tables.transitions, data)

    def resources(self, data: bytes) -> tuple[Resource, ...]:
        return _read("resources", tables.resources, data)

    def modes(self, data: bytes) -> tuple[CuttingMode, ...]:
        return _read("modes", tables.modes, data)

    def document_text(self, data: bytes) -> str:
        return _read("document", documents.document_text, data)
