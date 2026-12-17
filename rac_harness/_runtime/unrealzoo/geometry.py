"""Coordinate transforms between Unreal and X-NavDP."""

from __future__ import annotations

import math

import numpy as np

from rac_harness._runtime.coordinates import (
    x_navdp_local_xy_to_unreal_world_cm,
)


def unreal_pose_to_x_navdp_pointgoal(
    actor_pose_cm: np.ndarray,
    target_pose_cm: np.ndarray,
) -> np.ndarray:
    """Convert world poses to local ``(forward, left, up)`` metres."""
    actor = np.asarray(actor_pose_cm, dtype=np.float64)
    target = np.asarray(target_pose_cm, dtype=np.float64)
    if actor.shape[0] < 5 or target.shape[0] < 3:
        raise ValueError("actor pose needs at least 5 values and target pose at least 3")
    delta_m = (target[:3] - actor[:3]) * 0.01
    yaw = np.deg2rad(actor[4])
    forward = np.cos(yaw) * delta_m[0] + np.sin(yaw) * delta_m[1]
    right = -np.sin(yaw) * delta_m[0] + np.cos(yaw) * delta_m[1]
    return np.asarray((forward, -right, 0.0), dtype=np.float32)


def unreal_pose_to_x_navdp_world_state(
    actor_pose_cm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Reflect Unreal's left-handed world pose into policy coordinates."""
    actor = np.asarray(actor_pose_cm, dtype=np.float64).reshape(-1)
    if actor.size < 5:
        raise ValueError("actor pose must contain Unreal XYZ and yaw")
    policy_yaw = -math.radians(float(actor[4]))
    position = np.asarray((actor[0], -actor[1], actor[2]), dtype=np.float64) * 0.01
    quaternion = np.asarray(
        (0.0, 0.0, math.sin(policy_yaw / 2.0), math.cos(policy_yaw / 2.0)),
        dtype=np.float64,
    )
    return position, quaternion


def unreal_pose_to_x_navdp_plan_state(
    plan_anchor_pose_cm: np.ndarray,
    actor_pose_cm: np.ndarray,
) -> np.ndarray:
    """Express the current pose as ``(forward, left, yaw-left)``."""
    anchor = np.asarray(plan_anchor_pose_cm, dtype=np.float64).reshape(-1)
    actor = np.asarray(actor_pose_cm, dtype=np.float64).reshape(-1)
    if anchor.size < 5 or actor.size < 5:
        raise ValueError("anchor and actor poses must contain Unreal XY and yaw")
    delta_m = (actor[:2] - anchor[:2]) * 0.01
    anchor_yaw = math.radians(float(anchor[4]))
    forward = math.cos(anchor_yaw) * delta_m[0] + math.sin(anchor_yaw) * delta_m[1]
    right = -math.sin(anchor_yaw) * delta_m[0] + math.cos(anchor_yaw) * delta_m[1]
    unreal_yaw_delta = (float(actor[4] - anchor[4]) + 180.0) % 360.0 - 180.0
    return np.asarray((forward, -right, -math.radians(unreal_yaw_delta)))


def x_navdp_trajectory_to_unreal_world(
    trajectory_m: np.ndarray,
    anchor_pose_cm: np.ndarray,
    *,
    include_anchor: bool = False,
) -> np.ndarray:
    """Transform a local ``(forward, left)`` path into Unreal world cm."""
    trajectory = np.asarray(trajectory_m, dtype=np.float64)
    anchor = np.asarray(anchor_pose_cm, dtype=np.float64).reshape(-1)
    if trajectory.ndim != 2 or trajectory.shape[1] < 2:
        raise ValueError(f"trajectory must have shape [T,C>=2], got {trajectory.shape}")
    if anchor.size < 5:
        raise ValueError("anchor pose must contain Unreal XY and yaw")

    world_xy = x_navdp_local_xy_to_unreal_world_cm(trajectory, anchor)
    world = np.empty((len(trajectory), 3), dtype=np.float64)
    world[:, :2] = world_xy
    world[:, 2] = anchor[2]
    if include_anchor:
        return np.vstack((anchor[:3], world))
    return world
