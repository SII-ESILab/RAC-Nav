"""Frozen sensor, coordinate, and action bridges for UnrealZoo evaluation."""

from __future__ import annotations

import hashlib
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np


SOURCE_HEIGHT = 360
SOURCE_WIDTH = 640
SOURCE_CX = (SOURCE_WIDTH - 1.0) / 2.0
SOURCE_CY = (SOURCE_HEIGHT - 1.0) / 2.0
MAX_MACRO_TRANSLATION_M = 0.600001
MAX_MACRO_YAW_RAD = 0.600001
# X-NavDP/NavDP recovery must run until native success or the episode budget.
# The generic evaluator stuck heuristic is not part of either policy contract.
EXTERNAL_POINTGOAL_STUCK_EARLY_STOP_ENABLED = False
BENCHMARK_PATH_BUDGET_MULTIPLIER = 2.0
BENCHMARK_MAX_TRAVEL_CM_PER_STEP = 5.0
# Shared Go2 collection limits; historical episode budgets stay unchanged.
BENCHMARK_MAX_LINEAR_SPEED_MPS = 1.0
BENCHMARK_MAX_ANGULAR_SPEED_RPS = 1.0
DEFAULT_SERVER_TIMEOUT_S = 240.0
DEFAULT_EPISODE_STARTUP_SLEEP_S = 15
DEFAULT_DASHBOARD_MAX_FRAMES = 120
# Keep enough frames for the capped per-episode dashboard without capturing
# presentation views and writing raw depth on every policy control tick.
DEFAULT_PRESENTATION_RECORD_EVERY = 5
# UE Character set_move converts its raw turn input from degrees to radians,
# then applies a 200 degree/second rotation rate. Measured on the packaged
# runtime: raw inputs +/-1, +/-5, +/-10 yield +/-0.349, +/-1.745,
# +/-3.490 degrees during the unchanged 0.1 second motion window.
UNREAL_CHARACTER_TURN_RATE_DEG_S = 200.0


def yaw_rate_to_unreal_turn_input(yaw_left_rad_s: float, *, max_turn_input: float) -> float:
    """Convert a physical left-positive yaw rate to Character's raw input."""
    yaw_rate = float(yaw_left_rad_s)
    limit = float(max_turn_input)
    if not math.isfinite(yaw_rate) or not math.isfinite(limit) or limit <= 0:
        raise ValueError("yaw rate and positive turn input limit must be finite")
    raw = -math.degrees(math.degrees(yaw_rate)) / UNREAL_CHARACTER_TURN_RATE_DEG_S
    return float(np.clip(raw, -limit, limit))


def benchmark_max_steps(nominal_max_steps: int, reference_path_length_cm: float) -> int:
    """Return the adapter-independent route-aware episode timeout."""
    nominal = int(nominal_max_steps)
    reference_length = float(reference_path_length_cm)
    if nominal <= 0:
        raise ValueError("nominal_max_steps must be positive")
    if not math.isfinite(reference_length) or reference_length < 0.0:
        raise ValueError(f"invalid reference path length: {reference_path_length_cm!r}")
    route_budget = math.ceil(
        BENCHMARK_PATH_BUDGET_MULTIPLIER
        * reference_length
        / BENCHMARK_MAX_TRAVEL_CM_PER_STEP
    )
    return max(nominal, int(route_budget))


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def array_sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def unreal_render_intrinsic(horizontal_fov_deg: float = 90.0) -> np.ndarray:
    """Return Unreal's centered intrinsic for a complete 640x360 RGB-D frame."""
    horizontal_fov_deg = float(horizontal_fov_deg)
    if not math.isfinite(horizontal_fov_deg) or not 0.0 < horizontal_fov_deg < 180.0:
        raise ValueError("horizontal_fov_deg must be finite and in (0, 180)")
    focal_px = (SOURCE_WIDTH / 2.0) / math.tan(
        math.radians(horizontal_fov_deg) / 2.0
    )
    return np.array(
        [
            [focal_px, 0.0, SOURCE_CX],
            [0.0, focal_px, SOURCE_CY],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def source_intrinsic(horizontal_fov_deg: float = 90.0) -> np.ndarray:
    """Backward-compatible alias for :func:`unreal_render_intrinsic`."""
    return unreal_render_intrinsic(horizontal_fov_deg)


@lru_cache(maxsize=32)
def _point_to_plane_scale(
    height: int, width: int, horizontal_fov_deg: float
) -> np.ndarray:
    if (height, width) != (SOURCE_HEIGHT, SOURCE_WIDTH):
        raise ValueError(f"expected UnrealZoo depth 360x640, got {(height, width)}")
    intrinsic = unreal_render_intrinsic(float(horizontal_fov_deg)).astype(np.float64)
    columns = np.arange(width, dtype=np.float64) - float(intrinsic[0, 2])
    rows = np.arange(height, dtype=np.float64) - float(intrinsic[1, 2])
    ray_norm = np.sqrt(
        1.0
        + (columns[None, :] / float(intrinsic[0, 0])) ** 2
        + (rows[:, None] / float(intrinsic[1, 1])) ** 2
    )
    scale = (1.0 / ray_norm).astype(np.float32)
    scale.setflags(write=False)
    return scale


def point_depth_to_plane_depth(
    point_depth: np.ndarray, horizontal_fov_deg: float
) -> np.ndarray:
    """Convert explicitly radial distance to optical-axis depth, in the same units.

    UnrealCV /depth and /depth_shared already return optical-axis depth and
    must not use this conversion. Retained for callers with actual radial data.
    """
    point = np.asarray(point_depth, dtype=np.float32).squeeze()
    if point.shape != (SOURCE_HEIGHT, SOURCE_WIDTH):
        raise ValueError(f"expected UnrealZoo depth 360x640, got {point.shape}")
    return point * _point_to_plane_scale(
        point.shape[0], point.shape[1], float(horizontal_fov_deg)
    )


def depth_cm_to_full_m(
    depth_cm: np.ndarray,
    horizontal_fov_deg: float = 90.0,
    max_depth_m: float = 6.5535,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Convert UnrealCV optical-axis centimetres to policy metres.

    X-NavDP's released preprocessing performs its own aspect-preserving resize
    and padding.  Keeping the complete aligned frame here preserves the lower
    near field and the full horizontal field of view.
    """
    point_raw = np.asarray(depth_cm, dtype=np.float32).squeeze()
    raw = point_raw
    if raw.shape != (SOURCE_HEIGHT, SOURCE_WIDTH):
        raise ValueError(f"expected UnrealZoo depth 360x640, got {raw.shape}")
    finite = np.isfinite(raw)
    positive = finite & (raw > 0.0)
    source_positive = np.isfinite(point_raw) & (point_raw > 0.0)
    if not np.any(positive):
        raise ValueError("UnrealZoo raw metric depth has no positive finite sample")
    depth_m = raw / 100.0
    depth_m[~np.isfinite(depth_m)] = 0.0
    depth_m[depth_m < 0.0] = 0.0
    full = np.clip(depth_m, 0.0, float(max_depth_m))
    return full, {
        "source_shape": list(raw.shape),
        "source_unit": "centimeters",
        "source_depth_semantics": "distance_to_image_plane",
        "source_positive_fraction": float(
            np.count_nonzero(source_positive) / point_raw.size
        ),
        "source_min_positive_cm": float(point_raw[source_positive].min()),
        "source_max_positive_cm": float(point_raw[source_positive].max()),
        "source_sha256": array_sha256(point_raw),
        "plane_depth_min_positive_cm": float(raw[positive].min()),
        "plane_depth_max_positive_cm": float(raw[positive].max()),
        "plane_depth_cm_sha256": array_sha256(raw),
        "request_shape": list(full.shape),
        "request_unit": "meters",
        "request_depth_semantics": "distance_to_image_plane",
        "request_min_m": float(full.min()),
        "request_max_m": float(full.max()),
        "request_positive_fraction": float(np.count_nonzero(full > 0.0) / full.size),
        "request_sha256": array_sha256(full),
        "clip_max_m": float(max_depth_m),
        "horizontal_fov_deg": float(horizontal_fov_deg),
        "depth_transform": "centimeters_to_meters",
        "spatial_transform": "none_full_frame",
    }


def goal_world_to_forward_left(robot_pose_cm: list[float], goal_cm: list[float]) -> np.ndarray:
    """Convert Unreal world XY to the model's local [forward,left] meters."""
    if len(robot_pose_cm) < 5 or len(goal_cm) < 2:
        raise ValueError("robot pose and goal are incomplete")
    dx = float(goal_cm[0]) - float(robot_pose_cm[0])
    dy = float(goal_cm[1]) - float(robot_pose_cm[1])
    yaw = math.radians(float(robot_pose_cm[4]))
    forward_cm = dx * math.cos(yaw) + dy * math.sin(yaw)
    right_cm = -dx * math.sin(yaw) + dy * math.cos(yaw)
    return np.array([forward_cm / 100.0, -right_cm / 100.0], dtype=np.float32)


def macro_state_to_unreal_action(
    macro_state_forward_left_yaw: np.ndarray,
    *,
    max_turn_deg: float,
    max_forward_cm: float,
) -> tuple[tuple[tuple[int, int], int, int], dict[str, Any]]:
    """Bridge one bounded local unicycle macro state to one Unreal action tick."""
    state = np.asarray(macro_state_forward_left_yaw, dtype=np.float64)
    if state.shape != (3,) or not np.isfinite(state).all():
        raise ValueError(f"invalid macro state: {state}")
    translation_m = float(np.linalg.norm(state[:2]))
    yaw_left_rad = float(state[2])
    if translation_m > MAX_MACRO_TRANSLATION_M or abs(yaw_left_rad) > MAX_MACRO_YAW_RAD:
        raise ValueError(
            f"macro state exceeds frozen bound: translation={translation_m}, yaw={yaw_left_rad}"
        )

    requested_forward_cm = translation_m * 100.0
    requested_turn_right_deg = -math.degrees(yaw_left_rad)
    applied_forward_cm = float(np.clip(requested_forward_cm, 0.0, float(max_forward_cm)))
    applied_turn_right_deg = float(
        np.clip(requested_turn_right_deg, -float(max_turn_deg), float(max_turn_deg))
    )
    turn_cmd = int(round(applied_turn_right_deg))
    forward_cmd = int(round(applied_forward_cm))
    action = ((turn_cmd, forward_cmd), 0, 0)
    return action, {
        "macro_state_forward_left_yaw": state.tolist(),
        "macro_translation_m": translation_m,
        "requested_turn_right_deg": requested_turn_right_deg,
        "requested_forward_cm": requested_forward_cm,
        "applied_turn_right_deg": applied_turn_right_deg,
        "applied_forward_cm": applied_forward_cm,
        "turn_clipped_by_unreal_action_space": not math.isclose(
            requested_turn_right_deg, applied_turn_right_deg, abs_tol=1e-9
        ),
        "forward_clipped_by_unreal_action_space": not math.isclose(
            requested_forward_cm, applied_forward_cm, abs_tol=1e-9
        ),
        "unreal_action": repr(action),
        "unreal_turn_sign": "positive_is_right",
    }
