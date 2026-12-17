"""Unreal proxy appearance and policy-camera contracts."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
import time

import numpy as np

from .presentation import ThirdPersonCameraConfig
from .policy_camera import mount_policy_camera


@dataclass(frozen=True, slots=True)
class EmbodimentProfile:
    token_id: int | None
    appearance_id: int
    appearance_family: str
    mpc_horizon_steps: int
    mpc_timestep_s: float
    policy_camera_target_actor_local_cm: tuple[float, float, float]
    policy_camera_rotation_deg: tuple[float, float, float]
    policy_camera_horizontal_fov_deg: float
    third_person_camera: ThirdPersonCameraConfig


EMBODIMENT_PROFILES = {
    "unitree_g1": EmbodimentProfile(
        token_id=1,
        appearance_id=18,
        appearance_family="humanoid",
        mpc_horizon_steps=75,
        mpc_timestep_s=0.04,
        # Fixed first-person settings selected in local UE by the user, 2026-09-05.
        policy_camera_target_actor_local_cm=(20.0, 0.0, 90.0),
        policy_camera_rotation_deg=(0.0, -10.0, 0.0),
        policy_camera_horizontal_fov_deg=90.0,
        third_person_camera=ThirdPersonCameraConfig(250.0, 0.0, 140.0, -18.0, 0.0, 90.0),
    ),
    "unitree_go2": EmbodimentProfile(
        token_id=2,
        appearance_id=33,
        appearance_family="robot_dog",
        mpc_horizon_steps=75,
        mpc_timestep_s=0.04,
        policy_camera_target_actor_local_cm=(30.0, 0.0, 6.0),
        policy_camera_rotation_deg=(0.0, -10.0, 0.0),
        policy_camera_horizontal_fov_deg=90.0,
        third_person_camera=ThirdPersonCameraConfig(250.0, 0.0, 140.0, -18.0, 0.0, 90.0),
    ),
}

# Wheel profiles are benchmark bodies, without a pretrained model token.
WHEELED_BODIES = {"unitree_go2w": "go2w", "dingo_o": "dingo_o"}
for _body, _offset, _family in (
    ("unitree_go2w", (23., 0., 19.5), "wheel_legged"),
    ("dingo_o", (24., 0., 2.5), "omnidirectional_wheels"),
):
    EMBODIMENT_PROFILES[_body] = EmbodimentProfile(None, 33, _family, 30, .10,
        _offset, (0., -10., 0.), 90., EMBODIMENT_PROFILES["unitree_go2"].third_person_camera)

CAMERA_ANGLE_READBACK_TOLERANCE_DEG = 1.0
CAMERA_FOV_READBACK_TOLERANCE_DEG = 1e-3
# G1 attachment drift lasted 0.6--1.0s in repeated live captures on 2026-09-05.
# These are a measured stability window and a failure deadline, not a startup sleep.
CAMERA_STABILITY_WINDOW_S = 0.5
CAMERA_STABILITY_SAMPLES = 5
CAMERA_STABILITY_RANGE_CM = 0.5
CAMERA_INITIALIZATION_TIMEOUT_S = 8.0
# Appearance changes rebuild the controlled skeletal component asynchronously.
# The same 0.30 s render-settle interval is already used by the X-NavDP runtime;
# without it, the first lit capture can race the old scene proxy on heavy maps.
CAMERA_APPEARANCE_SETTLE_S = 0.30


def embodiment_profile(embodiment: str) -> EmbodimentProfile:
    try:
        return EMBODIMENT_PROFILES[embodiment]
    except KeyError as exc:
        choices = ", ".join(EMBODIMENT_PROFILES)
        raise ValueError(
            f"unsupported UnrealZoo embodiment {embodiment!r}; expected {choices}"
        ) from exc


def actor_local_camera_position(
    actor_pose_cm: np.ndarray,
    camera_pose_cm: np.ndarray,
) -> np.ndarray:
    actor = np.asarray(actor_pose_cm, dtype=np.float64).reshape(-1)
    camera = np.asarray(camera_pose_cm, dtype=np.float64).reshape(-1)
    if actor.size < 5 or camera.size < 3:
        raise ValueError("actor/camera poses must contain XYZ and Actor yaw")
    yaw_rad = np.deg2rad(actor[4])
    dx = camera[0] - actor[0]
    dy = camera[1] - actor[1]
    return np.asarray(
        (
            np.cos(yaw_rad) * dx + np.sin(yaw_rad) * dy,
            -np.sin(yaw_rad) * dx + np.cos(yaw_rad) * dy,
            camera[2] - actor[2],
        ),
        dtype=np.float64,
    )


def _angle_error_deg(measured: np.ndarray, target: np.ndarray) -> np.ndarray:
    return (measured - target + 180.0) % 360.0 - 180.0


def expected_camera_world_rotation_deg(
    actor_pose_cm: np.ndarray,
    actor_local_rotation_deg: np.ndarray,
) -> np.ndarray:
    """Map actor-local [roll,pitch,yaw] to UnrealCV [pitch,yaw,roll].

    The controlled character is upright; its world heading is the yaw entry.
    """
    actor = np.asarray(actor_pose_cm, dtype=np.float64).reshape(-1)
    local = np.asarray(actor_local_rotation_deg, dtype=np.float64).reshape(-1)
    if actor.size < 6 or local.size != 3:
        raise ValueError("actor pose and actor-local camera rotation are malformed")
    return actor[3:6] + local[[1, 2, 0]]


def _camera_target(profile, scale, override):
    target = np.asarray(
        profile.policy_camera_target_actor_local_cm if override is None else override,
        dtype=np.float64,
    )
    if target.shape != (3,) or not np.isfinite(target).all():
        raise ValueError("camera target must contain three finite physical offsets")
    return target * scale if override is None else target


def validate_policy_camera_readback(
    embodiment: str,
    actor_pose_cm: np.ndarray,
    camera_pose_cm: np.ndarray,
    horizontal_fov_deg: float,
    *,
    position_tolerance_cm: float = 2.0,
    expected_world_rotation_deg: np.ndarray | None = None,
    camera_offset_scale: float = 1.0,
    camera_target_actor_local_cm=None,
) -> dict:
    if not np.isfinite(camera_offset_scale) or camera_offset_scale <= 0:
        raise ValueError("camera_offset_scale must be finite and positive")
    profile = embodiment_profile(embodiment)
    actor_pose = np.asarray(actor_pose_cm, dtype=np.float64)
    camera_pose = np.asarray(camera_pose_cm, dtype=np.float64)
    measured_position = actor_local_camera_position(actor_pose, camera_pose)
    if not np.isfinite(measured_position).all():
        raise RuntimeError(f"{embodiment} policy camera position is not finite")
    position_error = (
        _camera_target(profile, camera_offset_scale, camera_target_actor_local_cm) - measured_position
    )
    if float(np.max(np.abs(position_error))) > position_tolerance_cm:
        raise RuntimeError(
            f"{embodiment} policy camera position readback differs from target: "
            f"error_cm={position_error.tolist()}"
        )
    measured_rotation = camera_pose[3:6]
    if not np.isfinite(measured_rotation).all():
        raise RuntimeError(f"{embodiment} policy camera rotation is not finite")
    target_rotation = (
        measured_rotation.copy()
        if expected_world_rotation_deg is None
        else np.asarray(expected_world_rotation_deg, dtype=np.float64)
    )
    rotation_error = _angle_error_deg(measured_rotation, target_rotation)
    if float(np.max(np.abs(rotation_error))) > CAMERA_ANGLE_READBACK_TOLERANCE_DEG:
        raise RuntimeError(
            f"{embodiment} policy camera rotation readback differs from target: "
            f"target={target_rotation.tolist()}, measured={measured_rotation.tolist()}"
        )
    measured_fov = float(horizontal_fov_deg)
    if not np.isfinite(measured_fov) or abs(
        measured_fov - profile.policy_camera_horizontal_fov_deg
    ) > CAMERA_FOV_READBACK_TOLERANCE_DEG:
        raise RuntimeError(
            f"{embodiment} policy camera FOV readback differs from target: "
            f"target={profile.policy_camera_horizontal_fov_deg}, measured={measured_fov}"
        )
    return {
        "measured_actor_local_cm": measured_position.tolist(),
        "position_error_cm": position_error.tolist(),
        "measured_rotation_deg": measured_rotation.tolist(),
        "rotation_error_deg": rotation_error.tolist(),
        "horizontal_fov_deg": measured_fov,
    }


def configure_actor_appearance(
    env,
    embodiment: str,
    *,
    camera_tolerance_cm: float = 2.0,
    camera_max_iterations: int = 8,
    diagnostics: dict | None = None,
    camera_offset_scale: float = 1.0,
    camera_target_actor_local_cm=None,
) -> dict:
    if not np.isfinite(camera_offset_scale) or camera_offset_scale <= 0:
        raise ValueError("camera_offset_scale must be finite and positive")
    if camera_tolerance_cm <= 0.0:
        raise ValueError("camera_tolerance_cm must be positive")
    if camera_max_iterations < 1:
        raise ValueError("camera_max_iterations must be positive")
    profile = embodiment_profile(embodiment)
    base = env.unwrapped
    api = base.unrealcv
    actor_name = base.player_list[base.protagonist_id]
    appearance_changed = (
        getattr(base, "_rac_applied_appearance_id", None) != profile.appearance_id
    )
    if appearance_changed:
        api.set_appearance(actor_name, profile.appearance_id)
        base._rac_applied_appearance_id = profile.appearance_id
        time.sleep(CAMERA_APPEARANCE_SETTLE_S)
    metadata = diagnostics if diagnostics is not None else {}
    collision_geometry = None
    if embodiment == "unitree_g1":
        from .robot_geometry import configure_g1_collision
        collision_geometry = configure_g1_collision(
            getattr(base, "_sim", None) or SimpleNamespace(api=api, robot_name=actor_name))
        metadata["collision_geometry"] = collision_geometry
        camera_offset_scale = collision_geometry["camera_offset_scale"]
        if camera_target_actor_local_cm is None:
            camera_target_actor_local_cm = collision_geometry["policy_camera_offset_cm"]
    mount = mount_policy_camera(base, actor_name)
    camera_id = mount.camera_id
    api.set_cam_fov(camera_id, profile.policy_camera_horizontal_fov_deg)
    if getattr(base, "swept_box_drive", None) is None and embodiment not in WHEELED_BODIES:
        api.set_move_bp(actor_name, [0.0, 0.0])

    target = _camera_target(profile, camera_offset_scale, camera_target_actor_local_cm)
    command = np.asarray(base.agents[actor_name]["relative_location"], dtype=np.float64)
    rotation = list(profile.policy_camera_rotation_deg)
    iterations = []
    samples = []
    metadata.update({
        "embodiment": embodiment,
        "policy_camera": {
            "target_actor_local_cm": target.tolist(),
            "camera_offset_scale": float(camera_offset_scale),
            "position_tolerance_cm": float(camera_tolerance_cm),
            "stability_window_s": CAMERA_STABILITY_WINDOW_S,
            "stability_min_samples": CAMERA_STABILITY_SAMPLES,
            "stability_range_cm": CAMERA_STABILITY_RANGE_CM,
            "timeout_s": CAMERA_INITIALIZATION_TIMEOUT_S,
            "samples": samples,
            "iterations": iterations,
            "initialization_complete": False,
        },
    })
    started = time.monotonic()

    def stable_readback():
        window = []
        while time.monotonic() - started < CAMERA_INITIALIZATION_TIMEOUT_S:
            # Camera calibration needs paired transforms, not RGB-D. Keeping this
            # pose-only avoids the legacy bmp/npy capture path before a direct
            # collector's first explicit shared-memory vbatch.
            actors, cameras, _, _, _ = api.get_pose_img_batch(
                [actor_name], [camera_id], img_flag=(True, False, False, False)
            )
            actor = np.asarray(actors[0], dtype=np.float64)
            camera = np.asarray(cameras[0], dtype=np.float64)
            local = actor_local_camera_position(actor, camera)
            if not np.isfinite(local).all():
                raise RuntimeError(f"{embodiment} camera initialization returned nonfinite pose")
            elapsed = time.monotonic() - started
            samples.append({
                "elapsed_s": elapsed,
                "iteration": len(iterations) + 1,
                "command_offset_cm": command.tolist(),
                "actor_world_pose_cm": actor.tolist(),
                "camera_world_pose_cm": camera.tolist(),
                "measured_actor_local_cm": local.tolist(),
            })
            window.append((elapsed, local))
            if float(np.max(np.ptp([row[1] for row in window], axis=0))) > CAMERA_STABILITY_RANGE_CM:
                window = [(elapsed, local)]
            if (len(window) >= CAMERA_STABILITY_SAMPLES
                    and elapsed - window[0][0] >= CAMERA_STABILITY_WINDOW_S):
                within_target = all(
                    float(np.max(np.abs(target - row[1]))) <= camera_tolerance_cm
                    for row in window
                )
                return actor, camera, local, within_target
            time.sleep(0.05)
        raise RuntimeError(f"{embodiment} camera attachment did not stabilize within {CAMERA_INITIALIZATION_TIMEOUT_S:g}s")

    for iteration in range(camera_max_iterations):
        mount.set_pose(command.tolist(), rotation)
        actor_pose, camera_pose, measured, within_target = stable_readback()
        error = target - measured
        iterations.append(
            {
                "iteration": iteration + 1,
                "command_offset_cm": command.tolist(),
                "measured_actor_local_cm": measured.tolist(),
                "error_cm": error.tolist(),
            }
        )
        if within_target:
            break
        command += error
    else:
        raise RuntimeError(
            f"{embodiment} policy camera calibration did not converge: "
            f"target={target.tolist()}, final={measured.tolist()}, "
            f"iterations={camera_max_iterations}"
        )

    measured_fov = float(api.get_cam_fov(camera_id))
    readback = validate_policy_camera_readback(
        embodiment,
        actor_pose,
        camera_pose,
        measured_fov,
        position_tolerance_cm=camera_tolerance_cm,
        camera_offset_scale=camera_offset_scale,
        camera_target_actor_local_cm=camera_target_actor_local_cm,
        expected_world_rotation_deg=expected_camera_world_rotation_deg(
            actor_pose, np.asarray(rotation)
        ),
    )

    protection = {}
    if collision_geometry is not None:
        from .robot_geometry import validate_camera_inside_capsule, exclude_self_from_policy_camera
        protection["capsule_clearance_cm"] = validate_camera_inside_capsule(
            measured, collision_geometry["radius_cm"], collision_geometry["half_height_cm"])
        protection["self_visibility"] = exclude_self_from_policy_camera(
            api, mount.camera_actor, actor_name)

    agent = base.agents[actor_name]
    agent["relative_location"] = command.tolist()
    agent["relative_rotation"] = rotation
    metadata.update({
        "embodiment": embodiment,
        "model_token_id": profile.token_id,
        "actor_name": actor_name,
        "appearance_id": profile.appearance_id,
        "appearance_changed": appearance_changed,
        "appearance_settle_s": (
            CAMERA_APPEARANCE_SETTLE_S if appearance_changed else 0.0
        ),
        "appearance_family": profile.appearance_family,
        "mpc_profile": {
            "horizon_steps": profile.mpc_horizon_steps,
            "timestep_s": profile.mpc_timestep_s,
        },
        "policy_camera": {
            **metadata["policy_camera"],
            **protection,
            "initialization_complete": True,
            "source": "embodiment_actor_local_feedback_calibration",
            **mount.metadata,
            "camera_id": camera_id,
            "collision_contract": "optical_offset_from_actor_collision_root",
            "target_actor_local_cm": target.tolist(),
            "command_offset_cm": command.tolist(),
            "rotation_deg": rotation,
            "command_rotation_actor_local_deg": rotation,
            "measured_world_rotation_deg": readback["measured_rotation_deg"],
            "rotation_error_deg": readback["rotation_error_deg"],
            "rotation_tolerance_deg": CAMERA_ANGLE_READBACK_TOLERANCE_DEG,
            "horizontal_fov_deg": measured_fov,
            "fov_tolerance_deg": CAMERA_FOV_READBACK_TOLERANCE_DEG,
            "actor_world_pose_cm": actor_pose.tolist(),
            "camera_world_pose_cm": camera_pose.tolist(),
            "measured_actor_local_cm": measured.tolist(),
            "position_error_cm": error.tolist(),
            "position_tolerance_cm": float(camera_tolerance_cm),
            "iterations": iterations,
        },
    })
    return metadata
