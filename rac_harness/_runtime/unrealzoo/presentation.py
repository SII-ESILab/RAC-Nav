"""Typed presentation-camera settings, independent of policy-camera contracts."""

from dataclasses import dataclass, fields, replace
import math


def validate_camera_values(values, *, optional=False):
    for field in fields(values):
        value = getattr(values, field.name)
        if optional and value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{field.name} must be a finite number")
        if field.name == "horizontal_fov_deg" and not 0 < value < 180:
            raise ValueError("horizontal_fov_deg must be between 0 and 180")
        if field.name in {"rear_offset_cm", "margin_cm", "minimum_height_cm"} and value < 0:
            raise ValueError(f"{field.name} must be non-negative")
        if field.name == "framing_scale" and value < 1:
            raise ValueError("framing_scale must be at least 1")
        if field.name == "pitch_deg" and not -90 <= value <= 90:
            raise ValueError("pitch_deg must be in -90..90")


@dataclass(frozen=True, slots=True)
class ThirdPersonCameraConfig:
    rear_offset_cm: float
    lateral_offset_cm: float
    height_cm: float
    pitch_deg: float
    yaw_offset_deg: float
    horizontal_fov_deg: float

    def __post_init__(self):
        validate_camera_values(self)


@dataclass(frozen=True, slots=True)
class TopdownCameraConfig:
    margin_cm: float = 600.0  # Total padding added to each XY span.
    minimum_height_cm: float = 800.0
    horizontal_fov_deg: float = 90.0
    framing_scale: float = 1.05

    def __post_init__(self):
        validate_camera_values(self)


@dataclass(frozen=True, slots=True)
class ThirdPersonCameraOverrides:
    rear_offset_cm: float | None = None
    lateral_offset_cm: float | None = None
    height_cm: float | None = None
    pitch_deg: float | None = None
    yaw_offset_deg: float | None = None
    horizontal_fov_deg: float | None = None

    def __post_init__(self):
        validate_camera_values(self, optional=True)

    def resolve(self, defaults: ThirdPersonCameraConfig) -> ThirdPersonCameraConfig:
        return replace(defaults, **{
            f.name: getattr(self, f.name) for f in fields(self)
            if getattr(self, f.name) is not None
        })


@dataclass(frozen=True, slots=True)
class PresentationCameraConfig:
    third_person: ThirdPersonCameraConfig
    topdown: TopdownCameraConfig
