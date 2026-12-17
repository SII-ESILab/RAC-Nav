"""Planar transforms between X-NavDP local and Unreal world coordinates."""

from __future__ import annotations

import math

import numpy as np


def x_navdp_local_xy_to_unreal_world_cm(
    local_xy_m: np.ndarray,
    anchor_pose_cm: np.ndarray,
) -> np.ndarray:
    local = np.asarray(local_xy_m, dtype=np.float64)
    anchor = np.asarray(anchor_pose_cm, dtype=np.float64).reshape(-1)
    if local.ndim < 2 or local.shape[-1] < 2:
        raise ValueError(f"local path must have shape [...,T,C>=2], got {local.shape}")
    if anchor.size < 5 or not np.isfinite(anchor[:5]).all():
        raise ValueError("anchor pose must contain finite Unreal XYZ and yaw")
    if not np.isfinite(local[..., :2]).all():
        raise ValueError("local path contains NaN or Inf")

    yaw = math.radians(float(anchor[4]))
    forward = local[..., 0]
    left = local[..., 1]
    world = np.empty(local.shape[:-1] + (2,), dtype=np.float64)
    world[..., 0] = anchor[0] + 100.0 * (
        math.cos(yaw) * forward + math.sin(yaw) * left
    )
    world[..., 1] = anchor[1] + 100.0 * (
        math.sin(yaw) * forward - math.cos(yaw) * left
    )
    return world


def unreal_world_xy_cm_to_x_navdp_local_m(
    world_xy_cm: np.ndarray,
    anchor_pose_cm: np.ndarray,
) -> np.ndarray:
    world = np.asarray(world_xy_cm, dtype=np.float64)
    anchor = np.asarray(anchor_pose_cm, dtype=np.float64).reshape(-1)
    if world.ndim < 2 or world.shape[-1] < 2:
        raise ValueError(f"world path must have shape [...,T,C>=2], got {world.shape}")
    if anchor.size < 5 or not np.isfinite(anchor[:5]).all():
        raise ValueError("anchor pose must contain finite Unreal XYZ and yaw")
    if not np.isfinite(world[..., :2]).all():
        raise ValueError("world path contains NaN or Inf")

    delta = world[..., :2] - anchor[:2]
    yaw = math.radians(float(anchor[4]))
    return np.stack(
        (
            (math.cos(yaw) * delta[..., 0] + math.sin(yaw) * delta[..., 1])
            / 100.0,
            (math.sin(yaw) * delta[..., 0] - math.cos(yaw) * delta[..., 1])
            / 100.0,
        ),
        axis=-1,
    )
