import csv
import io
from collections.abc import Iterator

from app.domain.errors import InvalidCaseFile

TRUE_VALUES = ("yes", "true", "1")
FALSE_VALUES = ("no", "false", "0")

type Row = dict[str, str]


def rows(data: bytes, required: tuple[str, ...], label: str) -> Iterator[Row]:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise InvalidCaseFile(f"{label}: file is not UTF-8") from exc
    reader = csv.DictReader(io.StringIO(text))
    missing = [c for c in required if c not in (reader.fieldnames or [])]
    if missing:
        raise InvalidCaseFile(f"{label}: missing columns {', '.join(missing)}")
    for row in reader:
        yield {k: (v or "").strip() for k, v in row.items() if k is not None}


def ids(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in value.split("|") if part.strip())


def number(value: str) -> float | None:
    cleaned = value.replace("\u00a0", "").replace(" ", "").replace(",", ".")
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError as exc:
        raise InvalidCaseFile(f"table value is not a number: {value!r}") from exc


def required_number(row: Row, column: str) -> float:
    value = number(row.get(column, ""))
    if value is None:
        raise InvalidCaseFile(f"table value is missing: {column}")
    return value


def flag(value: str, label: str) -> bool:
    lowered = value.strip().lower()
    if lowered in TRUE_VALUES:
        return True
    if lowered in FALSE_VALUES:
        return False
    raise InvalidCaseFile(f"{label}: expected yes or no, got {value!r}")
