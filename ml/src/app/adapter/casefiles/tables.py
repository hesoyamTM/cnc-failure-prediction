from datetime import datetime

from app.adapter.casefiles.cells import flag, ids, number, required_number, rows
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


def requirements(data: bytes) -> tuple[Requirement, ...]:
    needed = ("requirement_id", "element_id", "feature_type", "parameter", "nominal_or_limit")
    result = []
    for row in rows(data, needed, "requirements"):
        raw = row["nominal_or_limit"].strip()
        if not raw:
            continue
        if not row["element_id"]:
            raise InvalidCaseFile(f"requirements: {row['requirement_id']} has no element_id")
        try:
            nominal, designation = number(raw) or 0.0, None
        except InvalidCaseFile:
            nominal, designation = 0.0, raw
        result.append(
            Requirement(
                requirement_id=row["requirement_id"],
                part_id=row.get("part_id", ""),
                element_id=row["element_id"],
                feature_type=row["feature_type"],
                locator=row.get("locator", ""),
                x_mm=number(row.get("x_mm", "")),
                y_mm=number(row.get("y_mm", "")),
                z_mm=number(row.get("z_mm", "")),
                parameter=row["parameter"],
                nominal=nominal,
                lower_deviation=number(row.get("lower_deviation", "")),
                upper_deviation=number(row.get("upper_deviation", "")),
                unit=row.get("unit", ""),
                reference_bases=ids(row.get("reference_bases", "")),
                measurement_id=row.get("measurement_id") or None,
                note=row.get("note", ""),
                designation=designation,
            )
        )
    if not result:
        raise InvalidCaseFile("requirements: no rows")
    return tuple(result)


def machines(data: bytes) -> tuple[Machine, ...]:
    needed = ("machine_id", "available", "operation_ids")
    return tuple(
        Machine(
            machine_id=r["machine_id"],
            model=r.get("model", ""),
            equipment_type=r.get("equipment_type", ""),
            cnc_type=r.get("cnc_type", ""),
            available=flag(r["available"], f"machine {r['machine_id']} available"),
            operation_ids=ids(r["operation_ids"]),
            capacity_mm=(
                number(r.get("capacity_x_mm", "")) or 0.0,
                number(r.get("capacity_y_mm", "")) or 0.0,
                number(r.get("capacity_z_mm", "")) or 0.0,
            ),
            tool_slots=int(number(r.get("tool_slots", "")) or 0),
            max_spindle_rpm=number(r.get("max_spindle_rpm", "")),
            max_feed_mm_min=number(r.get("max_feed_mm_min", "")),
            positioning_limit_mm=number(r.get("positioning_limit_mm", "")),
            constraints=r.get("constraints", ""),
        )
        for r in rows(data, needed, "machines")
    )


def operations(data: bytes) -> tuple[Operation, ...]:
    needed = ("operation_id", "operation_name", "machine_ids", "transition_ids")
    return tuple(
        Operation(
            operation_id=r["operation_id"],
            name=r["operation_name"],
            method=r.get("method", ""),
            machine_ids=ids(r["machine_ids"]),
            transition_ids=ids(r["transition_ids"]),
            control=r.get("control", ""),
            measurement_ids=ids(r.get("measurement_ids", "")),
            setup_min=number(r.get("setup_min_per_batch", "")) or 0.0,
            piece_min=number(r.get("piece_min", "")) or 0.0,
            note=r.get("note", ""),
        )
        for r in rows(data, needed, "operations")
    )


def transitions(data: bytes) -> tuple[Transition, ...]:
    needed = ("transition_id", "operation_id", "action")
    return tuple(
        Transition(
            transition_id=r["transition_id"],
            operation_id=r["operation_id"],
            action=r["action"],
            tool_id=r.get("tool_id") or None,
            fixture_ids=ids(r.get("fixture_ids", "")),
            cutting_mode_id=r.get("cutting_resource_id") or None,
        )
        for r in rows(data, needed, "transitions")
    )


def resources(data: bytes) -> tuple[Resource, ...]:
    needed = ("resource_id", "category", "description")
    return tuple(
        Resource(
            resource_id=r["resource_id"],
            category=r["category"],
            description=r["description"],
            diameter_mm=number(r.get("diameter_mm", "")),
            work_length_mm=number(r.get("work_length_mm", "")),
            machine_ids=ids(r.get("machine_ids", "")),
            note=r.get("note", ""),
        )
        for r in rows(data, needed, "resources")
    )


def modes(data: bytes) -> tuple[CuttingMode, ...]:
    needed = ("cutting_resource_id", "material", "tool_id", "n_min_rpm", "n_max_rpm")
    result = []
    for r in rows(data, needed, "cutting modes"):
        ap_min, ap_max = number(r.get("ap_min_mm", "")), number(r.get("ap_max_mm", ""))
        result.append(
            CuttingMode(
                cutting_mode_id=r["cutting_resource_id"],
                material=r["material"],
                tool_id=r["tool_id"],
                machine_ids=ids(r.get("machine_ids", "")),
                rpm=(required_number(r, "n_min_rpm"), required_number(r, "n_max_rpm")),
                feed=(required_number(r, "feed_min_mm_min"), required_number(r, "feed_max_mm_min")),
                depth=(ap_min, ap_max) if ap_min is not None and ap_max is not None else None,
                note=r.get("note", ""),
            )
        )
    return tuple(result)


def readings(data: bytes) -> tuple[Reading, ...]:
    needed = ("machine_id", "timestamp", "state", "spindle_temp_c", "vibration_rms_mm_s")
    return tuple(
        Reading(
            machine_id=r["machine_id"],
            taken_at=datetime.fromisoformat(r["timestamp"]),
            state=r["state"],
            operating_hours=number(r.get("operating_hours_h", "")) or 0.0,
            spindle_load_pct=number(r.get("spindle_load_pct", "")) or 0.0,
            spindle_temp_c=required_number(r, "spindle_temp_c"),
            vibration_rms_mm_s=required_number(r, "vibration_rms_mm_s"),
            warning_count=int(number(r.get("warning_count", "")) or 0),
        )
        for r in rows(data, needed, "readings")
    )


def events(data: bytes) -> tuple[MachineEvent, ...]:
    needed = ("event_id", "machine_id", "started_at", "event_type")
    return tuple(
        MachineEvent(
            event_id=r["event_id"],
            machine_id=r["machine_id"],
            started_at=datetime.fromisoformat(r["started_at"]),
            ended_at=datetime.fromisoformat(r.get("ended_at") or r["started_at"]),
            event_type=r["event_type"],
            cause_code=r.get("cause_code", ""),
        )
        for r in rows(data, needed, "events")
    )


def availability(data: bytes) -> dict[str, bool]:
    return {
        r["machine_id"]: flag(r["available"], f"availability of {r['machine_id']}")
        for r in rows(data, ("machine_id", "available"), "availability")
        if r["machine_id"]
    }
