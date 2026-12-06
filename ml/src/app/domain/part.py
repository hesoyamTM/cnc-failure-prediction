from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from app.domain.policy import Precision


class Strategy(StrEnum):
    BASE = "base"
    ENVELOPE = "envelope"
    HOLE = "hole"
    POCKET = "pocket"
    STEP = "step"
    ABSENT = "absent"


class Measure(StrEnum):
    DESIGNATION = "designation"
    SIZE_X = "size_x"
    SIZE_Y = "size_y"
    SIZE_Z = "size_z"
    DIAMETER = "diameter"
    AXIS_X = "axis_x"
    AXIS_Y = "axis_y"
    WIDTH_X = "width_x"
    LENGTH_Y = "length_y"
    DEPTH_FROM_TOP = "depth_from_top"
    DEPTH_FROM_BOTTOM = "depth_from_bottom"
    CENTER_X = "center_x"
    CENTER_Y = "center_y"
    WIDTH_FROM_XMAX = "width_from_xmax"
    CORNER_RADIUS = "corner_radius"
    ROUGHNESS = "roughness"
    FORM = "form"
    POSITION = "position"
    OTHER = "other"


@dataclass(frozen=True, slots=True, kw_only=True)
class Requirement:
    requirement_id: str
    part_id: str
    element_id: str
    feature_type: str
    locator: str
    x_mm: float | None
    y_mm: float | None
    z_mm: float | None
    parameter: str
    nominal: float
    lower_deviation: float | None
    upper_deviation: float | None
    unit: str
    reference_bases: tuple[str, ...]
    measurement_id: str | None
    note: str
    designation: str | None = None
    measure: Measure = Measure.OTHER
    upper_limit: bool = False

    @property
    def is_designation(self) -> bool:
        return self.designation is not None

    @property
    def is_upper_limit(self) -> bool:
        return self.upper_limit

    @property
    def limits(self) -> tuple[float | None, float]:
        if self.is_upper_limit:
            return None, self.nominal
        low = self.nominal + (self.lower_deviation or 0.0)
        high = self.nominal + (self.upper_deviation or 0.0)
        return round(low, 4), round(high, 4)

    @property
    def tolerance(self) -> float | None:
        low, high = self.limits
        return None if low is None else round(high - low, 4)


@dataclass(frozen=True, slots=True, kw_only=True)
class PartTask:
    part_id: str
    name: str
    material: str
    blank_mm: tuple[float, float, float]
    part_mm: tuple[float, float, float]
    batch: int
    elements: str
    forecast_at: datetime
    horizon_h: int


@dataclass(frozen=True, slots=True, kw_only=True)
class Element:
    element_id: str
    feature_type: str
    requirements: tuple[Requirement, ...]
    strategy: Strategy = Strategy.ABSENT
    precise: bool = False

    @property
    def anchor(self) -> tuple[float | None, float | None, float | None]:
        first = self.requirements[0]
        return first.x_mm, first.y_mm, first.z_mm

    def value(self, measure: Measure) -> float | None:
        return next((r.nominal for r in self.requirements if r.measure == measure), None)

    @property
    def is_base(self) -> bool:
        return self.strategy == Strategy.BASE


def is_precise(element: Element, precision: Precision) -> bool:
    band, roughness = precision.diameter_tolerance_mm, precision.roughness_um
    for requirement in element.requirements:
        tolerance = requirement.tolerance
        if (
            band is not None
            and requirement.measure == Measure.DIAMETER
            and tolerance is not None
            and tolerance <= band
        ):
            return True
        if (
            roughness is not None
            and requirement.measure == Measure.ROUGHNESS
            and requirement.nominal <= roughness
        ):
            return True
    return False


def group_elements(requirements: tuple[Requirement, ...]) -> tuple[Element, ...]:
    order: list[str] = []
    grouped: dict[str, list[Requirement]] = {}
    for requirement in requirements:
        if requirement.element_id not in grouped:
            order.append(requirement.element_id)
            grouped[requirement.element_id] = []
        grouped[requirement.element_id].append(requirement)
    return tuple(
        Element(
            element_id=element_id,
            feature_type=_primary_type(grouped[element_id]),
            requirements=tuple(grouped[element_id]),
        )
        for element_id in order
    )


def _primary_type(requirements: list[Requirement]) -> str:
    return requirements[0].feature_type
