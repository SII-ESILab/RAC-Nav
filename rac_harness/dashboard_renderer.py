#!/usr/bin/env python3
"""Render standard OpenCV dashboard videos from one evaluated episode.

The renderer is presentation-only. It consumes synchronized Python RGB frames,
raw depth arrays, step logs, and metadata that were already produced by the
online evaluation run. Legacy C++ RGB recordings remain supported. It does not
start UE and does not re-run or alter the planner.
"""

from __future__ import annotations

import base64
import json
import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rac_harness.simulation.presentation_contracts import (
    DASHBOARD_LAYOUT,
    DASHBOARD_PANELS,
    DASHBOARD_VERSION,
)


RENDER_BACKEND = "opencv_rawvideo_ffmpeg_pipe"
TRACK_PLAYER_CAPSULE_HALF_HEIGHT_CM = 88.0
TRAJECTORY_GROUND_LIFT_CM = 2.0
TRAJECTORY_Z_FROM_ROBOT_ORIGIN_CM = (
    -TRACK_PLAYER_CAPSULE_HALF_HEIGHT_CM + TRAJECTORY_GROUND_LIFT_CM
)
SEMANTIC_MODEL_DEFAULT = "facebook/mask2former-swin-large-ade-semantic"
DASHBOARD_STYLE_SOURCE = ""
BEV_DISPLAY_TRANSFORMS = {"metadata_north_up", "flip_y_topdown", "flip_x", "rotate180"}
GLOBAL_BEV_ARRAY_SUFFIXES = {
    "observed_mask": "_global_observed_mask.npy",
    "blocked_mask": "_global_blocked_mask.npy",
    "semantic_group_map": "_global_semantic_group_map.npy",
    "cost_floor_map": "_global_cost_floor_map.npy",
    "global_cost": "_global_cost.npy",
    "social_dynamic_risk": "_social_dynamic_risk.npy",
}


@dataclass
class FrameRef:
    index: int
    path: Path
    time_s: float | None


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            text = line.strip()
            if text:
                rows.append(json.loads(text))
    return rows


def frame_index(path: Path) -> int:
    digits = []
    for token in path.stem.replace("_", " ").split():
        if token.isdigit():
            digits.append(int(token))
    if digits:
        return digits[0]
    text = "".join(ch for ch in path.stem if ch.isdigit())
    return int(text) if text else -1


def sorted_image_paths(path: Path) -> list[Path]:
    if not path.exists():
        return []
    return sorted(
        [p for p in path.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}],
        key=frame_index,
    )


def load_frame_refs(image_dir: Path, metadata_dir: Path | None = None) -> list[FrameRef]:
    refs = []
    for image in sorted_image_paths(image_dir):
        idx = frame_index(image)
        meta_path = metadata_dir / f"{idx}_metadata.json" if metadata_dir is not None else None
        time_s = None
        if meta_path is not None and meta_path.exists():
            try:
                meta = load_json(meta_path)
                value = meta.get("SimulationWallDurationSeconds")
                if value is not None:
                    time_s = float(value)
            except Exception:
                time_s = None
        refs.append(FrameRef(index=idx, path=image, time_s=time_s))
    return refs


def nearest_frame(refs: list[FrameRef], target_s: float) -> FrameRef | None:
    if not refs:
        return None
    timed = [ref for ref in refs if ref.time_s is not None]
    if timed:
        return min(timed, key=lambda ref: abs(float(ref.time_s) - target_s))
    idx = max(0, min(len(refs) - 1, int(round(target_s))))
    return refs[idx]


def nearest_indexed_frame(refs: list[FrameRef], target_index: int) -> FrameRef | None:
    """Return the direct Python capture closest to a logged control step."""
    if not refs:
        return None
    return min(refs, key=lambda ref: abs(ref.index - int(target_index)))


def image_to_base64(path: Path) -> str:
    suffix = path.suffix.lower().lstrip(".")
    mime = "jpeg" if suffix in {"jpg", "jpeg"} else "png"
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is not None and image.ndim == 3 and image.shape[2] == 4:
        # Unreal's third-person recorder writes RGBA PNGs with partially
        # transparent pixels. Browsers composite those pixels onto the dark
        # dashboard background, producing the apparent black/shadow flicker.
        # The recorded RGB channels are valid, so discard alpha before embed.
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        ok, encoded = cv2.imencode(".png", image)
        if ok:
            data = encoded.tobytes()
        else:
            data = path.read_bytes()
    else:
        data = path.read_bytes()
    return f"data:image/{mime};base64," + base64.b64encode(data).decode("ascii")


def image_path_to_bgr(path: Path) -> np.ndarray | None:
    """Load a dashboard RGB source and discard Unreal's unreliable alpha."""
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        return None
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.ndim == 3 and image.shape[2] >= 3:
        return image[:, :, :3].copy()
    return None


def xnavdp_prediction_rows(adapter_trace_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return trace rows that contain a renderable selected X-NavDP path."""
    predictions = []
    for row in adapter_trace_rows:
        if row.get("event") != "prediction":
            continue
        mpc = row.get("mpc") if isinstance(row.get("mpc"), dict) else {}
        points = mpc.get("selected_trajectory_xy_forward_left_m")
        pose = row.get("robot_pose_cm")
        try:
            array = np.asarray(points, dtype=np.float64)
            pose_array = np.asarray(pose, dtype=np.float64)
        except (TypeError, ValueError):
            continue
        if (
            array.ndim != 2
            or array.shape[0] < 2
            or array.shape[1] < 2
            or pose_array.size < 5
            or not np.isfinite(array[:, :2]).all()
            or not np.isfinite(pose_array[:5]).all()
        ):
            continue
        predictions.append(row)
    return sorted(predictions, key=_prediction_activation_step)


def attach_legacy_prediction_install_poses(
    predictions: list[dict[str, Any]],
    step_rows: list[dict[str, Any]],
) -> None:
    """Recover install-time anchors for recordings made before they were traced."""
    pose_by_step = {
        int(row.get("step", index)): row.get("robot_pose")
        for index, row in enumerate(step_rows)
        if row.get("robot_pose") is not None
    }
    for prediction in predictions:
        if prediction.get("installed_robot_pose_cm") is not None:
            continue
        pose = pose_by_step.get(_prediction_activation_step(prediction))
        try:
            pose_array = np.asarray(pose, dtype=np.float64)
        except (TypeError, ValueError):
            continue
        if pose_array.size >= 5 and np.isfinite(pose_array[:5]).all():
            prediction["_renderer_installed_robot_pose_cm"] = pose_array.tolist()


def xnavdp_prediction_anchor_pose(
    prediction: dict[str, Any],
) -> tuple[np.ndarray, str]:
    """Return the fixed SE(2) pose from which an installed plan is displayed."""
    for key, source in (
        ("trajectory_anchor_robot_pose_cm", "logged_fixed_policy_request_plan_frame"),
        ("installed_robot_pose_cm", "logged_prediction_install_robot_pose"),
        ("_renderer_installed_robot_pose_cm", "recovered_install_step_robot_pose"),
        ("robot_pose_cm", "prediction_request_robot_pose_legacy_fallback"),
    ):
        try:
            pose = np.asarray(prediction.get(key), dtype=np.float64)
        except (TypeError, ValueError):
            continue
        if pose.size >= 5 and np.isfinite(pose[:5]).all():
            return pose, source
    raise ValueError("prediction has no finite request/install robot pose")


def _prediction_activation_step(prediction: dict[str, Any]) -> int:
    """Return when an asynchronous prediction actually became executable."""
    installed_step = prediction.get("installed_step")
    if installed_step is not None:
        try:
            return int(installed_step)
        except (TypeError, ValueError):
            pass
    return int(prediction.get("step", -1))


def latest_xnavdp_prediction(
    predictions: list[dict[str, Any]],
    step: int,
    *,
    terminal_start_step: int | None = None,
) -> dict[str, Any] | None:
    """Select the active model plan, suppressing it after terminal control starts."""
    if terminal_start_step is not None and int(step) > int(terminal_start_step):
        return None
    active = None
    for row in predictions:
        if _prediction_activation_step(row) > int(step):
            break
        active = row
    return active


def xnavdp_local_world_points(
    prediction: dict[str, Any],
    local_xy_forward_left_m: Any,
    *,
    anchor_pose_cm: Any | None = None,
    ground_z_cm: float | None = None,
) -> np.ndarray:
    """Lift an overhead local trajectory onto an Unreal world ground plane."""
    pose = np.asarray(
        prediction["robot_pose_cm"] if anchor_pose_cm is None else anchor_pose_cm,
        dtype=np.float64,
    )
    local = np.asarray(local_xy_forward_left_m, dtype=np.float64)
    if local.ndim != 2 or local.shape[0] < 2 or local.shape[1] < 2:
        raise ValueError(f"invalid local X-NavDP trajectory: {local.shape}")
    local = local[:, :2]
    if not np.isfinite(local).all() or pose.size < 5 or not np.isfinite(pose[:5]).all():
        raise ValueError("non-finite local X-NavDP trajectory or robot pose")
    local = np.concatenate((np.zeros((1, 2), dtype=np.float64), local), axis=0)
    yaw = math.radians(float(pose[4]))
    forward = np.asarray([math.cos(yaw), math.sin(yaw)], dtype=np.float64)
    # rac_harness.simulation.utils.geometry defines robot right as [-sin,+cos].
    # X-NavDP's second coordinate is left, hence the negated basis below.
    left = np.asarray([math.sin(yaw), -math.cos(yaw)], dtype=np.float64)
    world_xy = pose[:2] + 100.0 * (
        local[:, :1] * forward[None, :] + local[:, 1:2] * left[None, :]
    )
    # BP_Character reports the center of its standard 88 cm half-height
    # capsule.  Using that Z directly paints the trajectory through the
    # robot's torso.  Project onto the capsule base and retain a 2 cm lift so
    # the presentation stroke remains visible without appearing airborne.
    ground_stroke_z_cm = (
        float(pose[2]) + TRAJECTORY_Z_FROM_ROBOT_ORIGIN_CM
        if ground_z_cm is None
        else float(ground_z_cm)
    )
    if not math.isfinite(ground_stroke_z_cm):
        raise ValueError("non-finite trajectory ground plane")
    world_z = np.full(
        (world_xy.shape[0], 1), ground_stroke_z_cm, dtype=np.float64
    )
    return np.concatenate((world_xy, world_z), axis=1)


def xnavdp_prediction_world_points(prediction: dict[str, Any]) -> np.ndarray:
    """Transform the selected local trajectory to Unreal world cm."""
    return xnavdp_local_world_points(
        prediction,
        prediction["mpc"]["selected_trajectory_xy_forward_left_m"],
    )


def default_third_camera_pose(robot_pose_cm: list[float]) -> list[float]:
    """Reconstruct the fixed rear/overhead camera when logs lack its pose."""
    pose = np.asarray(robot_pose_cm, dtype=np.float64)
    yaw = math.radians(float(pose[4]))
    forward = np.asarray([math.cos(yaw), math.sin(yaw)], dtype=np.float64)
    location_xy = pose[:2] - 250.0 * forward
    return [
        float(location_xy[0]),
        float(location_xy[1]),
        float(pose[2] + 140.0),
        -18.0,
        float(pose[4]),
        0.0,
    ]


def reconstruct_first_camera_pose(
    episode_metadata: dict[str, Any],
    robot_pose_cm: list[float],
) -> tuple[list[float], str]:
    """Move the measured first-camera mount rigidly with the current robot.

    Runtime calibration records one synchronized actor/camera world-pose pair
    after the embodiment is spawned. Recovering that relative transform avoids
    guessing G1/Go2 body heights or camera mount offsets during offline render.
    """
    proxy_camera = episode_metadata.get("proxy_camera")
    runtime = (
        proxy_camera.get("runtime_calibration")
        if isinstance(proxy_camera, dict)
        else None
    )
    actor_pose = runtime.get("actor_world_pose") if isinstance(runtime, dict) else None
    camera_pose = (
        runtime.get("measured_camera_world_pose")
        if isinstance(runtime, dict)
        else None
    )
    # Embodiment calibration keeps its synchronized physical poses one level down.
    if isinstance(runtime, dict) and (actor_pose is None or camera_pose is None):
        measured = runtime.get("policy_camera") or {}
        actor_pose = measured.get("actor_world_pose_cm")
        camera_pose = measured.get("camera_world_pose_cm")
    actor = np.asarray(actor_pose, dtype=np.float64)
    camera = np.asarray(camera_pose, dtype=np.float64)
    robot = np.asarray(robot_pose_cm, dtype=np.float64)
    if (
        actor.size < 6
        or camera.size < 6
        or robot.size < 6
        or not np.isfinite(actor[:6]).all()
        or not np.isfinite(camera[:6]).all()
        or not np.isfinite(robot[:6]).all()
    ):
        raise ValueError("missing finite runtime actor/first-camera calibration poses")

    calibration_yaw = math.radians(float(actor[4]))
    calibration_forward = np.asarray(
        [math.cos(calibration_yaw), math.sin(calibration_yaw)], dtype=np.float64
    )
    calibration_right = np.asarray(
        [-math.sin(calibration_yaw), math.cos(calibration_yaw)], dtype=np.float64
    )
    calibration_delta_xy = camera[:2] - actor[:2]
    local_forward_cm = float(calibration_delta_xy @ calibration_forward)
    local_right_cm = float(calibration_delta_xy @ calibration_right)

    current_yaw = math.radians(float(robot[4]))
    current_forward = np.asarray(
        [math.cos(current_yaw), math.sin(current_yaw)], dtype=np.float64
    )
    current_right = np.asarray(
        [-math.sin(current_yaw), math.cos(current_yaw)], dtype=np.float64
    )
    location_xy = (
        robot[:2]
        + local_forward_cm * current_forward
        + local_right_cm * current_right
    )

    def relative_angle(current: float, reference: float) -> float:
        return (float(current) - float(reference) + 180.0) % 360.0 - 180.0

    reconstructed = [
        float(location_xy[0]),
        float(location_xy[1]),
        float(robot[2] + camera[2] - actor[2]),
        float(robot[3] + relative_angle(camera[3], actor[3])),
        float(robot[4] + relative_angle(camera[4], actor[4])),
        float(robot[5] + relative_angle(camera[5], actor[5])),
    ]
    return reconstructed, "runtime_measured_mount_rigid_transform"


def project_world_points_to_third_camera(
    world_points_cm: np.ndarray,
    camera_pose: list[float],
    image_size: tuple[int, int],
    *,
    horizontal_fov_deg: float = 90.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Project Unreal world points using the logged chase-camera pose."""
    points = np.asarray(world_points_cm, dtype=np.float64)
    pose = np.asarray(camera_pose, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or pose.size < 6:
        raise ValueError("invalid world points or third-camera pose")
    height, width = (int(image_size[0]), int(image_size[1]))
    pitch = math.radians(float(pose[3]))
    yaw = math.radians(float(pose[4]))
    horizontal_forward = np.asarray(
        [math.cos(yaw), math.sin(yaw), 0.0], dtype=np.float64
    )
    camera_forward = (
        math.cos(pitch) * horizontal_forward
        + np.asarray([0.0, 0.0, math.sin(pitch)], dtype=np.float64)
    )
    camera_right = np.asarray([-math.sin(yaw), math.cos(yaw), 0.0], dtype=np.float64)
    camera_up = (
        -math.sin(pitch) * horizontal_forward
        + np.asarray([0.0, 0.0, math.cos(pitch)], dtype=np.float64)
    )
    delta = points - pose[None, :3]
    depth = delta @ camera_forward
    horizontal = delta @ camera_right
    vertical = delta @ camera_up
    focal = (width / 2.0) / math.tan(math.radians(horizontal_fov_deg) / 2.0)
    valid = np.isfinite(depth) & np.isfinite(horizontal) & np.isfinite(vertical) & (depth > 1.0)
    pixels = np.full((points.shape[0], 2), np.nan, dtype=np.float64)
    pixels[valid, 0] = (width - 1.0) / 2.0 + focal * horizontal[valid] / depth[valid]
    pixels[valid, 1] = (height - 1.0) / 2.0 - focal * vertical[valid] / depth[valid]
    return pixels, valid


def _prediction_candidate_set(
    prediction: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, int, int] | None:
    payload = prediction.get("candidate_set")
    if not isinstance(payload, dict):
        return None
    try:
        candidates = np.asarray(
            payload.get("trajectories_forward_left_up_m", payload.get("trajectories_xy_forward_left_m")),
            dtype=np.float64,
        )
        scores = np.asarray(payload.get("scores"), dtype=np.float64).reshape(-1)
        q_best_index = int(payload.get("q_best_index", int(np.argmax(scores))))
        selected_index = int(payload.get("selected_index", q_best_index))
    except (TypeError, ValueError):
        return None
    if (
        candidates.ndim != 3
        or candidates.shape[0] == 0
        or candidates.shape[1] < 2
        or candidates.shape[2] < 2
        or len(scores) != len(candidates)
        or not np.isfinite(candidates[:, :, :2]).all()
        or not np.isfinite(scores).all()
        or not 0 <= q_best_index < len(candidates)
        or not 0 <= selected_index < len(candidates)
    ):
        return None
    return candidates[:, :, :2], scores, q_best_index, selected_index


def _project_world_trajectory_runs(
    world: np.ndarray,
    camera_pose: list[float],
    image_shape: tuple[int, ...],
    *,
    horizontal_fov_deg: float = 90.0,
) -> tuple[list[list[tuple[int, int]]], int]:
    pixels, valid = project_world_points_to_third_camera(
        world,
        camera_pose,
        image_shape[:2],
        horizontal_fov_deg=horizontal_fov_deg,
    )
    height, width = image_shape[:2]
    runs: list[list[tuple[int, int]]] = []
    active: list[tuple[int, int]] = []
    for index in range(1, len(world)):
        if not (valid[index - 1] and valid[index]):
            if len(active) >= 2:
                runs.append(active)
            active = []
            continue
        point_a = tuple(np.rint(np.clip(pixels[index - 1], -1e7, 1e7)).astype(int))
        point_b = tuple(np.rint(np.clip(pixels[index], -1e7, 1e7)).astype(int))
        visible, clipped_a, clipped_b = cv2.clipLine(
            (0, 0, int(width), int(height)), point_a, point_b
        )
        if not visible:
            if len(active) >= 2:
                runs.append(active)
            active = []
            continue
        clipped_a = (int(clipped_a[0]), int(clipped_a[1]))
        clipped_b = (int(clipped_b[0]), int(clipped_b[1]))
        if active and active[-1] == clipped_a:
            active.append(clipped_b)
        else:
            if len(active) >= 2:
                runs.append(active)
            active = [clipped_a, clipped_b]
    if len(active) >= 2:
        runs.append(active)
    return runs, int(sum(len(run) - 1 for run in runs))


def _stroke_trajectory_runs(
    image: np.ndarray,
    runs: list[list[tuple[int, int]]],
    color: tuple[int, int, int],
    thickness: int,
    *,
    endpoint: bool = False,
) -> None:
    for run in runs:
        polyline = np.asarray(run, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(image, [polyline], False, color, thickness, cv2.LINE_AA)
        if endpoint:
            cv2.circle(
                image, run[-1], max(2, (thickness + 1) // 2),
                color, -1, cv2.LINE_AA,
            )


def _arrow_segment(
    run: list[tuple[int, int]],
    *,
    length_px: float = 24.0,
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """Return a stable terminal screen segment for a navigation arrowhead."""
    if len(run) < 2:
        return None
    tip = np.asarray(run[-1], dtype=np.float64)
    remaining = max(8.0, float(length_px))
    cursor = tip.copy()
    for index in range(len(run) - 2, -1, -1):
        previous = np.asarray(run[index], dtype=np.float64)
        segment = cursor - previous
        distance = float(np.linalg.norm(segment))
        if distance <= 1e-6:
            cursor = previous
            continue
        if distance >= remaining:
            tail = cursor - segment * (remaining / distance)
            return tuple(np.rint(tail).astype(int)), tuple(np.rint(tip).astype(int))
        remaining -= distance
        cursor = previous
    if float(np.linalg.norm(tip - cursor)) < 8.0:
        return None
    return tuple(np.rint(cursor).astype(int)), tuple(np.rint(tip).astype(int))


def _stroke_navigation_arrow_runs(
    image: np.ndarray,
    runs: list[list[tuple[int, int]]],
    color: tuple[int, int, int],
    thickness: int,
) -> bool:
    """Draw a clean route stroke and one arrowhead at its visible endpoint."""
    _stroke_trajectory_runs(image, runs, color, thickness)
    for run in reversed(runs):
        arrow = _arrow_segment(run, length_px=max(22.0, 8.0 * thickness))
        if arrow is None:
            continue
        cv2.arrowedLine(
            image,
            arrow[0],
            arrow[1],
            color,
            max(2, int(thickness)),
            cv2.LINE_AA,
            tipLength=0.42,
        )
        return True
    return False


def _blend_trajectory_runs(
    canvas: np.ndarray,
    runs: list[list[tuple[int, int]]],
    color: tuple[int, int, int],
    thickness: int,
    opacity: float,
    *,
    endpoint: bool = False,
) -> None:
    if not runs or opacity <= 0.0:
        return
    overlay = canvas.copy()
    _stroke_trajectory_runs(overlay, runs, color, thickness, endpoint=endpoint)
    cv2.addWeighted(
        overlay, float(np.clip(opacity, 0.0, 1.0)),
        canvas, 1.0 - float(np.clip(opacity, 0.0, 1.0)),
        0.0, dst=canvas,
    )


def _blend_navigation_arrow_runs(
    canvas: np.ndarray,
    runs: list[list[tuple[int, int]]],
    color: tuple[int, int, int],
    thickness: int,
    opacity: float,
) -> bool:
    if not runs or opacity <= 0.0:
        return False
    overlay = canvas.copy()
    arrow_rendered = _stroke_navigation_arrow_runs(
        overlay, runs, color, thickness
    )
    alpha = float(np.clip(opacity, 0.0, 1.0))
    cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0.0, dst=canvas)
    return arrow_rendered


def _render_xnavdp_prediction_on_camera_rgb(
    image: np.ndarray,
    prediction: dict[str, Any] | None,
    step: dict[str, Any],
    *,
    camera_pose: list[float],
    horizontal_fov_deg: float,
    camera_pose_source: str,
    candidate_color: tuple[int, int, int] = (245, 205, 150),
    selected_color: tuple[int, int, int] = (238, 145, 38),
) -> tuple[np.ndarray, dict[str, Any]]:
    """Project raw model paths through one explicit presentation camera."""
    canvas = np.asarray(image).copy()
    record: dict[str, Any] = {
        "prediction_trajectory_rendered": False,
        "candidate_trajectories_available": False,
        "candidate_trajectories_rendered": False,
        "candidate_count": 0,
        "rendered_candidate_count": 0,
        "prediction_source_step": None,
        "prediction_age_steps": None,
        "projection_occlusion_aware": False,
        "projection_role": "presentation_only",
        "prediction_ground_projection": "current_robot_tangent_ground_plane_plus_lift",
        "track_player_capsule_half_height_cm": TRACK_PLAYER_CAPSULE_HALF_HEIGHT_CM,
        "trajectory_ground_lift_cm": TRAJECTORY_GROUND_LIFT_CM,
        "trajectory_z_from_robot_origin_cm": TRAJECTORY_Z_FROM_ROBOT_ORIGIN_CM,
    }
    if prediction is None or canvas.ndim != 3 or canvas.shape[2] != 3:
        return canvas, record
    try:
        camera_pose_array = np.asarray(camera_pose, dtype=np.float64)
        third_camera_horizontal_fov_deg = float(horizontal_fov_deg)
        if camera_pose_array.size < 6 or not np.isfinite(camera_pose_array[:6]).all():
            raise ValueError("invalid presentation camera pose")
        if not 1.0 < third_camera_horizontal_fov_deg < 179.0:
            raise ValueError("invalid presentation camera horizontal FOV")
    except (TypeError, ValueError):
        record["prediction_projection_error"] = "invalid_presentation_camera"
        return canvas, record

    candidate_payload = _prediction_candidate_set(prediction)
    q_best_index = selected_index = None
    if candidate_payload is not None:
        candidates, scores, q_best_index, selected_index = candidate_payload

    # Candidate trajectories are raw policy outputs in the request-time robot
    # frame. The MPC trace is a latency-trimmed trajectory rebased into the
    # install-time frame. Mixing the rebased MPC path with the request-time
    # anchor rotates/translates it twice, so use one coherent source/frame pair.
    try:
        current_robot_pose = np.asarray(step.get("robot_pose"), dtype=np.float64)
        if current_robot_pose.size < 5 or not np.isfinite(current_robot_pose[:5]).all():
            raise ValueError("invalid current robot pose")
        if candidate_payload is not None:
            selected_local = np.asarray(candidates[int(selected_index)], dtype=np.float64)
            anchor_pose_array, anchor_pose_source = xnavdp_prediction_anchor_pose(
                prediction
            )
            selected_trajectory_source = "raw_policy_selected_candidate"
        else:
            selected_local = np.asarray(
                prediction["mpc"]["selected_trajectory_xy_forward_left_m"],
                dtype=np.float64,
            )[:, :2]
            install_pose = prediction.get("installed_robot_pose_cm")
            if install_pose is None:
                install_pose = prediction.get("_renderer_installed_robot_pose_cm")
            anchor_pose_array = np.asarray(install_pose, dtype=np.float64)
            if anchor_pose_array.size < 5 or not np.isfinite(anchor_pose_array[:5]).all():
                anchor_pose_array, anchor_pose_source = xnavdp_prediction_anchor_pose(
                    prediction
                )
            else:
                anchor_pose_source = "logged_mpc_install_robot_pose"
            selected_trajectory_source = "install_rebased_mpc_fallback"
    except (KeyError, TypeError, ValueError):
        return canvas, record
    ground_z_cm = float(current_robot_pose[2]) + TRAJECTORY_Z_FROM_ROBOT_ORIGIN_CM

    try:
        selected_world = xnavdp_local_world_points(
            prediction,
            selected_local,
            anchor_pose_cm=anchor_pose_array,
            ground_z_cm=ground_z_cm,
        )
    except (KeyError, TypeError, ValueError):
        return canvas, record

    # Display the model geometry exactly as recorded in candidate_set.
    selected_runs, selected_segments = _project_world_trajectory_runs(
        selected_world,
        camera_pose,
        canvas.shape,
        horizontal_fov_deg=third_camera_horizontal_fov_deg,
    )

    rendered_candidate_count = int(
        candidate_payload is not None and selected_segments > 0
    )
    score_low = score_high = float("nan")
    candidate_opacity_range = None
    if candidate_payload is not None:
        score_low = float(scores.min())
        score_high = float(scores.max())
        candidate_opacity = 0.30
        candidate_opacity_range = [candidate_opacity, candidate_opacity]
        for candidate_index in range(len(candidates)):
            # The selected candidate was already transformed and projected.
            if int(candidate_index) == int(selected_index):
                continue
            try:
                candidate_world = xnavdp_local_world_points(
                    prediction,
                    candidates[int(candidate_index)],
                    anchor_pose_cm=anchor_pose_array,
                    ground_z_cm=ground_z_cm,
                )
                runs, segment_count = _project_world_trajectory_runs(
                    candidate_world,
                    camera_pose,
                    canvas.shape,
                    horizontal_fov_deg=third_camera_horizontal_fov_deg,
                )
            except (TypeError, ValueError):
                continue
            if segment_count <= 0:
                continue
            rendered_candidate_count += 1
            _blend_trajectory_runs(
                canvas,
                runs,
                candidate_color,
                1,
                candidate_opacity,
            )

    # Draw the authoritative selection as the clean navigation cue used in the
    # qualitative reference: a subtle ground shadow, saturated blue centerline,
    # and a single terminal arrowhead.  Candidates remain visible but recede.
    selected_arrow_rendered = False
    if selected_segments > 0:
        _blend_trajectory_runs(canvas, selected_runs, (85, 55, 20), 5, 0.24)
        selected_arrow_rendered = _blend_navigation_arrow_runs(
            canvas,
            selected_runs,
            selected_color,
            3,
            0.96,
        )

    if selected_segments <= 0 and rendered_candidate_count <= 0:
        return canvas, record
    source_step = int(prediction.get("step", -1))
    activation_step = _prediction_activation_step(prediction)
    current_step = int(step.get("step", source_step))
    request_pose = np.asarray(prediction.get("robot_pose_cm"), dtype=np.float64)
    anchor_translation_m = float(
        np.linalg.norm(anchor_pose_array[:2] - request_pose[:2]) / 100.0
    )
    anchor_yaw_delta_deg = float(
        (float(anchor_pose_array[4]) - float(request_pose[4]) + 180.0) % 360.0
        - 180.0
    )
    record.update({
        "prediction_trajectory_rendered": selected_segments > 0,
        "candidate_trajectories_available": candidate_payload is not None,
        "candidate_trajectories_rendered": rendered_candidate_count > 0,
        "candidate_count": 0 if candidate_payload is None else int(len(candidates)),
        "rendered_candidate_count": int(rendered_candidate_count),
        "candidate_score_min": None if not np.isfinite(score_low) else float(score_low),
        "candidate_score_max": None if not np.isfinite(score_high) else float(score_high),
        "candidate_opacity_range": candidate_opacity_range,
        "candidate_score_visual_encoding": (
            "scores_recorded_only_uniform_faint_pale_blue_candidates"
            if candidate_payload is not None else None
        ),
        "q_best_candidate_index": q_best_index,
        "selected_candidate_index": selected_index,
        "selected_matches_q_best": (
            None if candidate_payload is None else bool(selected_index == q_best_index)
        ),
        "prediction_source_step": source_step,
        "prediction_installed_step": activation_step,
        "prediction_age_steps": max(0, current_step - activation_step),
        "prediction_point_count": int(len(selected_local)),
        "prediction_segment_count": int(selected_segments),
        "prediction_visual_style": (
            "raw_faint_blue_candidates_blue_selected_ground_arrow"
            if candidate_payload is not None
            else "raw_blue_selected_ground_arrow"
        ),
        "selected_navigation_arrow_rendered": bool(selected_arrow_rendered),
        "prediction_curve_smoothing": "none_raw_model_polyline",
        "selected_trajectory_source": selected_trajectory_source,
        "prediction_coordinate_frame": "x_navdp_local_forward_left_m_to_unreal_world_cm",
        "prediction_display_anchor": anchor_pose_source,
        "prediction_request_to_display_anchor_translation_m": round(anchor_translation_m, 6),
        "prediction_request_to_display_anchor_yaw_delta_deg": round(anchor_yaw_delta_deg, 6),
        "prediction_ground_projection": "current_robot_tangent_ground_plane_plus_lift",
        "track_player_capsule_half_height_cm": TRACK_PLAYER_CAPSULE_HALF_HEIGHT_CM,
        "trajectory_ground_lift_cm": TRAJECTORY_GROUND_LIFT_CM,
        "trajectory_z_from_robot_origin_cm": TRAJECTORY_Z_FROM_ROBOT_ORIGIN_CM,
        "third_camera_pose_source": camera_pose_source,
        "third_camera_horizontal_fov_deg": third_camera_horizontal_fov_deg,
    })
    return canvas, record


def render_xnavdp_prediction_on_third_rgb(
    image: np.ndarray,
    prediction: dict[str, Any] | None,
    step: dict[str, Any],
    *,
    candidate_color: tuple[int, int, int] = (245, 205, 150),
    selected_color: tuple[int, int, int] = (238, 145, 38),
) -> tuple[np.ndarray, dict[str, Any]]:
    """Project raw model paths onto the synchronized chase-camera RGB."""
    multiview = step.get("synchronized_multiview")
    camera_pose = (
        multiview.get("third_camera_pose")
        if isinstance(multiview, dict)
        else None
    )
    camera_pose_source = "logged_synchronized_third_camera_pose"
    if camera_pose is None:
        robot_pose = step.get("robot_pose")
        if robot_pose is None:
            return np.asarray(image).copy(), {
                "prediction_trajectory_rendered": False,
                "prediction_projection_error": "missing_robot_and_third_camera_pose",
            }
        camera_pose = default_third_camera_pose(robot_pose)
        camera_pose_source = "reconstructed_default_chase_camera_pose"
    try:
        horizontal_fov_deg = float(
            multiview.get("third_camera_horizontal_fov_deg", 90.0)
            if isinstance(multiview, dict)
            else 90.0
        )
    except (TypeError, ValueError):
        horizontal_fov_deg = 90.0
    return _render_xnavdp_prediction_on_camera_rgb(
        image,
        prediction,
        step,
        camera_pose=camera_pose,
        horizontal_fov_deg=horizontal_fov_deg,
        camera_pose_source=camera_pose_source,
        candidate_color=candidate_color,
        selected_color=selected_color,
    )


def render_xnavdp_prediction_on_first_rgb(
    image: np.ndarray,
    prediction: dict[str, Any] | None,
    step: dict[str, Any],
    episode_metadata: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Project the active X-NavDP plan onto its synchronized policy RGB."""
    canvas = np.asarray(image).copy()
    empty_record: dict[str, Any] = {
        "prediction_trajectory_rendered": False,
        "candidate_trajectories_rendered": False,
        "prediction_projection_surface": "first_person_rgb",
    }
    if prediction is None or canvas.ndim != 3 or canvas.shape[2] != 3:
        return canvas, empty_record
    try:
        camera_pose, camera_pose_source = reconstruct_first_camera_pose(
            episode_metadata,
            step["robot_pose"],
        )
        proxy_camera = episode_metadata.get("proxy_camera") or {}
        horizontal_fov_deg = float(proxy_camera.get("horizontal_fov_deg", 90.0))
        if not math.isfinite(horizontal_fov_deg) or not 1.0 < horizontal_fov_deg < 179.0:
            raise ValueError("invalid first-camera horizontal FOV")
    except (KeyError, TypeError, ValueError) as exc:
        empty_record["prediction_projection_error"] = str(exc)
        return canvas, empty_record

    rendered, record = _render_xnavdp_prediction_on_camera_rgb(
        canvas,
        prediction,
        step,
        camera_pose=camera_pose,
        horizontal_fov_deg=horizontal_fov_deg,
        camera_pose_source=camera_pose_source,
        candidate_color=(220, 150, 230),
        selected_color=(220, 40, 240),
    )
    record.update({
        "prediction_projection_surface": "first_person_rgb",
        "prediction_camera_pose_source": camera_pose_source,
        "first_camera_pose_cm_pitch_yaw_roll_deg": camera_pose,
        "prediction_camera_horizontal_fov_deg": horizontal_fov_deg,
        "prediction_visual_style": (
            "raw_faint_magenta_candidates_bright_magenta_selected_arrow"
        ),
        "candidate_score_visual_encoding": (
            "scores_recorded_only_uniform_faint_magenta_candidates"
            if record.get("candidate_trajectories_available") else None
        ),
    })
    return rendered, record


def render_xnavdp_prediction_on_local_topdown_rgb(
    image: np.ndarray,
    prediction: dict[str, Any] | None,
    step: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Project the active plan onto the synchronized live overhead camera."""
    multiview = step.get("synchronized_multiview")
    camera_pose = (
        multiview.get("local_topdown_camera_pose")
        if isinstance(multiview, dict)
        else None
    )
    if not isinstance(camera_pose, list) or len(camera_pose) < 6:
        return np.asarray(image).copy(), {
            "prediction_trajectory_rendered": False,
            "candidate_trajectories_rendered": False,
            "prediction_projection_surface": "live_robot_local_topdown_rgb",
            "prediction_projection_error": "missing_live_local_topdown_camera_pose",
        }
    try:
        horizontal_fov_deg = float(
            multiview.get("local_topdown_camera_horizontal_fov_deg", 90.0)
        )
    except (TypeError, ValueError):
        horizontal_fov_deg = 90.0
    rendered, record = _render_xnavdp_prediction_on_camera_rgb(
        image,
        prediction,
        step,
        camera_pose=camera_pose,
        horizontal_fov_deg=horizontal_fov_deg,
        camera_pose_source="logged_synchronized_local_topdown_camera_pose",
        candidate_color=(220, 150, 230),
        selected_color=(220, 40, 240),
    )
    record.update({
        "prediction_projection_surface": "live_robot_local_topdown_rgb",
        "prediction_camera_pose_source": "logged_synchronized_local_topdown_camera_pose",
        "prediction_camera_horizontal_fov_deg": horizontal_fov_deg,
        "orientation": "robot_forward_up",
        "background_source": "live_unrealcv_local_topdown_lit_rgb",
        "presentation_only": True,
    })
    return rendered, record


def array_png_base64(image: np.ndarray) -> str:
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("failed to encode dashboard image")
    return "data:image/png;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")


def placeholder_png_base64(label: str, detail: str, width: int = 480, height: int = 270) -> str:
    image = np.full((height, width, 3), (9, 12, 19), dtype=np.uint8)
    cv2.rectangle(image, (0, 0), (width - 1, height - 1), (42, 51, 70), 2)
    label_scale = 0.62
    detail_scale = 0.42
    label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, label_scale, 2)[0]
    detail_text = detail[:58]
    detail_size = cv2.getTextSize(detail_text, cv2.FONT_HERSHEY_SIMPLEX, detail_scale, 1)[0]
    label_x = max(12, (width - label_size[0]) // 2)
    detail_x = max(12, (width - detail_size[0]) // 2)
    cv2.putText(image, label, (label_x, height // 2 - 12), cv2.FONT_HERSHEY_SIMPLEX, label_scale, (235, 188, 84), 2, cv2.LINE_AA)
    cv2.putText(image, detail_text, (detail_x, height // 2 + 28), cv2.FONT_HERSHEY_SIMPLEX, detail_scale, (165, 176, 194), 1, cv2.LINE_AA)
    return array_png_base64(image)


def debug_step_from_path(path: Path) -> int:
    text = path.stem
    marker = "step_"
    if marker in text:
        start = text.index(marker) + len(marker)
        digits = []
        for char in text[start:]:
            if char.isdigit():
                digits.append(char)
            else:
                break
        if digits:
            return int("".join(digits))
    return frame_index(path)


def indexed_debug_images(debug_dir: Path, suffix: str, max_step: int | None = None) -> dict[int, Path]:
    if not debug_dir.exists():
        return {}
    indexed = {}
    for path in sorted(debug_dir.glob(f"step_*{suffix}"), key=debug_step_from_path):
        step = debug_step_from_path(path)
        if max_step is not None and step > max_step:
            continue
        indexed[step] = path
    return indexed


def indexed_debug_files(debug_dir: Path, suffix: str, max_step: int | None = None) -> dict[int, Path]:
    if not debug_dir.exists():
        return {}
    indexed = {}
    for path in sorted(debug_dir.glob(f"step_*{suffix}"), key=debug_step_from_path):
        step = debug_step_from_path(path)
        if max_step is not None and step > max_step:
            continue
        indexed[step] = path
    return indexed


def nearest_debug_path(paths_by_step: dict[int, Path], step: int) -> Path | None:
    if not paths_by_step:
        return None
    if step in paths_by_step:
        return paths_by_step[step]
    return paths_by_step[min(paths_by_step, key=lambda value: abs(value - step))]


def metadata_total_steps(metadata: dict[str, Any], step_rows: list[dict[str, Any]]) -> int:
    candidates = [
        metadata.get("total_steps"),
        metadata.get("steps"),
        (metadata.get("result_row") or {}).get("steps") if isinstance(metadata.get("result_row"), dict) else None,
    ]
    for value in candidates:
        try:
            steps = int(value)
        except (TypeError, ValueError):
            continue
        if steps > 0:
            return steps
    return len(step_rows)


def debug_paths_for_suffix(debug_dir: Path, suffix: str, max_step: int | None = None) -> list[Path]:
    if not debug_dir.exists():
        return []
    paths = []
    for path in sorted(debug_dir.glob(f"step_*{suffix}"), key=debug_step_from_path):
        step = debug_step_from_path(path)
        if max_step is not None and step > max_step:
            continue
        paths.append(path)
    return paths


def debug_step_range(paths: list[Path]) -> dict[str, int | None]:
    steps = [debug_step_from_path(path) for path in paths]
    return {
        "min": min(steps) if steps else None,
        "max": max(steps) if steps else None,
    }


def stale_debug_summary(debug_dir: Path, max_step: int) -> dict[str, Any]:
    if not debug_dir.exists():
        return {
            "count": 0,
            "min_step": None,
            "max_step": None,
            "sample": [],
        }
    stale = [
        path
        for path in sorted(debug_dir.glob("step_*"), key=debug_step_from_path)
        if debug_step_from_path(path) > max_step
    ]
    steps = [debug_step_from_path(path) for path in stale]
    return {
        "count": len(stale),
        "min_step": min(steps) if steps else None,
        "max_step": max(steps) if steps else None,
        "sample": [str(path) for path in stale[:20]],
    }


def collect_semantic_provenance(metadata: dict[str, Any], episode_dir: Path, step_rows: list[dict[str, Any]]) -> dict[str, Any]:
    debug_dir = episode_dir / "racnav_debug"
    semantic_enabled = bool(metadata.get("semantic_enabled", True))
    total_steps = metadata_total_steps(metadata, step_rows)
    max_valid_step = max(0, total_steps - 1)
    semantic_frames = (
        debug_paths_for_suffix(debug_dir, "_first_person_mask2former_semantic.png", max_valid_step)
        if semantic_enabled
        else []
    )
    global_maps = debug_paths_for_suffix(debug_dir, "_global_astar.png", max_valid_step)
    global_metadata = debug_paths_for_suffix(debug_dir, "_global_map_metadata.json", max_valid_step)
    global_arrays = {
        name: len(debug_paths_for_suffix(debug_dir, suffix, max_valid_step))
        for name, suffix in GLOBAL_BEV_ARRAY_SUFFIXES.items()
    }
    raw_depth = list((episode_dir / "frames" / "raw_depth").glob("*.npy"))
    debug_rgb = debug_paths_for_suffix(debug_dir, "_rgb.png", max_valid_step)
    raw_debug_files = list(debug_dir.glob("step_*")) if debug_dir.exists() else []
    valid_debug_files = [
        path for path in raw_debug_files
        if debug_step_from_path(path) <= max_valid_step
    ]
    stale_summary = stale_debug_summary(debug_dir, max_valid_step)
    gaps = []
    if semantic_enabled and not semantic_frames:
        gaps.append("mask2former_semantic_frames_missing")
    if not global_metadata:
        gaps.append("global_map_metadata_missing")
    for name, count in global_arrays.items():
        if count == 0 and name != "social_dynamic_risk":
            gaps.append(f"{name}_missing")
    if not raw_depth:
        gaps.append("raw_depth_frames_missing")
    warnings = []
    if stale_summary["count"]:
        warnings.append("stale_debug_files_ignored")
    status = "complete" if not gaps else "gap"
    return {
        "status": status,
        "gaps": gaps,
        "warnings": warnings,
        "semantic_enabled": semantic_enabled,
        "semantic_model": metadata.get("semantic_model") or SEMANTIC_MODEL_DEFAULT if semantic_enabled else None,
        "semantic_cache_dir": metadata.get("semantic_cache_dir"),
        "semantic_frames_count": len(semantic_frames),
        "global_maps_count": len(global_maps),
        "global_map_metadata_count": len(global_metadata),
        "global_array_counts": global_arrays,
        "raw_depth_frames_count": len(raw_depth),
        "debug_rgb_count": len(debug_rgb),
        "metadata_total_steps": total_steps,
        "max_valid_debug_step": max_valid_step,
        "debug_step_min": debug_step_range(valid_debug_files)["min"],
        "debug_step_max": debug_step_range(valid_debug_files)["max"],
        "raw_debug_step_min": debug_step_range(raw_debug_files)["min"],
        "raw_debug_step_max": debug_step_range(raw_debug_files)["max"],
        "stale_debug_files_ignored": stale_summary,
        "semantic_visualization_source": (
            "racnav_debug_dump" if semantic_frames else "disabled"
            if not semantic_enabled else "missing_racnav_debug_dump"
        ),
        "racnav_map_source": "racnav_debug_global_arrays"
        if global_metadata and all(global_arrays.get(k, 0) > 0 for k in ("observed_mask", "blocked_mask", "semantic_group_map", "cost_floor_map", "global_cost"))
        else "missing_racnav_debug_global_arrays",
        "dashboard_style_source": DASHBOARD_STYLE_SOURCE,
        "bev_presentation_source": "global_arrays_with_metadata_cell_overlays"
        if global_metadata and all(global_arrays.get(k, 0) > 0 for k in ("observed_mask", "blocked_mask", "semantic_group_map", "cost_floor_map", "global_cost"))
        else "fallback_global_array_placeholder",
        "debug_dump_dir": str(debug_dir) if debug_dir.exists() else None,
    }


def render_depth_bgr(
    path: Path | None,
    width: int = 320,
    height: int = 240,
    *,
    horizontal_fov_deg: float = 90.0,
    max_depth_m: float = 6.5535,
) -> np.ndarray:
    """Render the same plane-depth convention and fixed range sent to policy."""
    if path is None or not path.exists():
        image = np.zeros((height, width, 3), dtype=np.uint8)
        cv2.putText(image, "depth unavailable", (20, height // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
        return image
    # Native UnrealCV depth is already optical-axis depth at every resolution.
    plane_depth_cm = np.asarray(np.load(path), dtype=np.float32).squeeze()
    depth_m = plane_depth_cm / 100.0
    valid = np.isfinite(depth_m) & (depth_m > 0.0)
    if not np.any(valid):
        norm = np.zeros(depth_m.shape[:2], dtype=np.uint8)
    else:
        clipped = np.clip(depth_m / float(max_depth_m), 0.0, 1.0)
        # Near surfaces are warm and far/clipped surfaces are cool. A fixed
        # range prevents per-frame percentile flicker and preserves distance
        # comparability across the validation video.
        norm = ((1.0 - clipped) * 255.0).astype(np.uint8)
        norm[~valid] = 0
    color = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
    color[~valid] = 0
    cv2.putText(
        color,
        f"plane depth 0-{float(max_depth_m):.2f}m",
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return color


def pose_xy(row: dict[str, Any]) -> tuple[float, float] | None:
    pose = row.get("robot_pose")
    if not pose or len(pose) < 2:
        return None
    return float(pose[0]), float(pose[1])


def draw_circle(image: np.ndarray, point: tuple[int, int], radius: int, color: tuple[int, int, int], thickness: int = -1) -> None:
    cv2.circle(image, point, radius, color, thickness, lineType=cv2.LINE_AA)


def render_bev_png(metadata: dict[str, Any], rows: list[dict[str, Any]], step_idx: int, size: int = 720) -> str:
    image = np.full((size, size, 3), (239, 242, 235), dtype=np.uint8)
    points: list[tuple[float, float]] = []
    reference = metadata.get("episode_reference_path") or metadata.get("sampled_navmesh_path") or []
    for point in reference:
        if isinstance(point, (list, tuple)) and len(point) >= 2:
            points.append((float(point[0]), float(point[1])))
    robot_points = [pose_xy(row) for row in rows[: step_idx + 1]]
    robot_points = [p for p in robot_points if p is not None]
    points.extend(robot_points)
    goal = metadata.get("robot_goal") or metadata.get("goal_pose")
    start = metadata.get("robot_start") or metadata.get("start_pose")
    for point in (goal, start):
        if isinstance(point, (list, tuple)) and len(point) >= 2:
            points.append((float(point[0]), float(point[1])))
    for agent in rows[min(step_idx, max(0, len(rows) - 1))].get("nearby_agents", []) if rows else []:
        pose = agent.get("pose")
        if pose and len(pose) >= 2:
            points.append((float(pose[0]), float(pose[1])))

    if not points:
        cv2.putText(image, "BEV data unavailable", (170, size // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (86, 94, 110), 2)
        return array_png_base64(image)

    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    pad = 180.0
    xmin, xmax = min(xs) - pad, max(xs) + pad
    ymin, ymax = min(ys) - pad, max(ys) + pad
    scale = min((size - 80) / max(1.0, xmax - xmin), (size - 80) / max(1.0, ymax - ymin))

    def project(point: tuple[float, float]) -> tuple[int, int]:
        x, y = point
        px = int(40 + (x - xmin) * scale)
        py = int(size - 40 - (y - ymin) * scale)
        return px, py

    for x in range(40, size, 80):
        cv2.line(image, (x, 20), (x, size - 20), (218, 224, 214), 1)
    for y in range(40, size, 80):
        cv2.line(image, (20, y), (size - 20, y), (218, 224, 214), 1)

    if len(reference) >= 2:
        ref_xy = [(float(p[0]), float(p[1])) for p in reference if len(p) >= 2]
        ref_pts = np.array([project(p) for p in ref_xy], dtype=np.int32)
        cv2.polylines(image, [ref_pts], False, (255, 199, 56), 5, lineType=cv2.LINE_AA)

    if len(robot_points) >= 2:
        traj_pts = np.array([project(p) for p in robot_points], dtype=np.int32)
        cv2.polylines(image, [traj_pts], False, (52, 143, 235), 5, lineType=cv2.LINE_AA)

    current = robot_points[-1] if robot_points else None
    if start and len(start) >= 2:
        draw_circle(image, project((float(start[0]), float(start[1]))), 9, (92, 184, 116), -1)
    if goal and len(goal) >= 2:
        draw_circle(image, project((float(goal[0]), float(goal[1]))), 11, (74, 222, 128), -1)
        draw_circle(image, project((float(goal[0]), float(goal[1]))), 16, (74, 222, 128), 2)
    if rows:
        step = rows[min(step_idx, len(rows) - 1)]
        for agent in step.get("nearby_agents", []) or []:
            pose = agent.get("pose")
            if pose and len(pose) >= 2:
                draw_circle(image, project((float(pose[0]), float(pose[1]))), 8, (239, 83, 80), -1)
    if current:
        draw_circle(image, project(current), 12, (245, 158, 11), -1)
        yaw = 0.0
        pose = rows[min(step_idx, len(rows) - 1)].get("robot_pose") if rows else None
        if pose and len(pose) >= 5:
            yaw = math.radians(float(pose[4]))
        p = project(current)
        q = (int(p[0] + math.cos(yaw) * 32), int(p[1] - math.sin(yaw) * 32))
        cv2.arrowedLine(image, p, q, (28, 38, 52), 3, line_type=cv2.LINE_AA, tipLength=0.35)

    cv2.putText(image, "N", (size - 56, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (90, 100, 114), 2, cv2.LINE_AA)
    cv2.arrowedLine(image, (size - 48, 82), (size - 48, 44), (90, 100, 114), 2, line_type=cv2.LINE_AA, tipLength=0.25)
    return array_png_base64(image)


def _finite_world_points(raw_points: Any) -> np.ndarray:
    points = []
    for point in raw_points or []:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            continue
        xyz = [float(point[0]), float(point[1]), float(point[2]) if len(point) >= 3 else 0.0]
        if np.isfinite(xyz).all():
            points.append(xyz)
    return np.asarray(points, dtype=np.float64).reshape((-1, 3))


def _visible_topdown_pixels(
    world_points: np.ndarray,
    camera_pose: list[float],
    image_shape: tuple[int, ...],
    horizontal_fov_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    pixels, valid = project_world_points_to_third_camera(
        world_points,
        camera_pose,
        image_shape[:2],
        horizontal_fov_deg=horizontal_fov_deg,
    )
    if len(valid):
        valid &= (
            (pixels[:, 0] >= 0.0)
            & (pixels[:, 0] < image_shape[1])
            & (pixels[:, 1] >= 0.0)
            & (pixels[:, 1] < image_shape[0])
        )
    return pixels, valid


def _draw_projected_world_polyline(
    image: np.ndarray,
    world_points: np.ndarray,
    camera_pose: list[float],
    horizontal_fov_deg: float,
    color: tuple[int, int, int],
    thickness: int,
) -> tuple[bool, int]:
    if world_points.shape[0] < 2:
        return False, 0
    pixels, valid = _visible_topdown_pixels(
        world_points, camera_pose, image.shape, horizontal_fov_deg,
    )
    rendered_segments = 0
    run = []
    for pixel, is_valid in zip(pixels, valid):
        if is_valid:
            run.append(tuple(np.rint(pixel).astype(np.int32)))
        else:
            if len(run) >= 2:
                cv2.polylines(image, [np.asarray(run, dtype=np.int32)], False,
                              (18, 24, 32), thickness + 4, cv2.LINE_AA)
                cv2.polylines(image, [np.asarray(run, dtype=np.int32)], False,
                              color, thickness, cv2.LINE_AA)
                rendered_segments += len(run) - 1
            run = []
    if len(run) >= 2:
        cv2.polylines(image, [np.asarray(run, dtype=np.int32)], False,
                      (18, 24, 32), thickness + 4, cv2.LINE_AA)
        cv2.polylines(image, [np.asarray(run, dtype=np.int32)], False,
                      color, thickness, cv2.LINE_AA)
        rendered_segments += len(run) - 1
    return rendered_segments > 0, rendered_segments


def render_xnavdp_prediction_on_topdown_rgb(
    image: np.ndarray,
    prediction: dict[str, Any] | None,
    step: dict[str, Any],
    topdown_metadata: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Project the active raw X-NavDP plan onto a calibrated scene map.

    The trajectory geometry is shared with the chase-camera renderer.  Only
    the calibrated camera pose changes, which keeps the policy coordinate
    conversion identical while moving the presentation overlay to the map.
    """
    camera_pose = topdown_metadata.get("camera_pose_cm_pitch_yaw_roll_deg")
    try:
        horizontal_fov_deg = float(topdown_metadata.get("horizontal_fov_deg", 90.0))
    except (TypeError, ValueError):
        horizontal_fov_deg = 90.0
    if not isinstance(camera_pose, list) or len(camera_pose) < 6:
        return np.asarray(image).copy(), {
            "prediction_trajectory_rendered": False,
            "prediction_projection_surface": "unreal_topdown",
            "prediction_projection_error": "missing_calibrated_topdown_camera_pose",
        }

    rendered, record = _render_xnavdp_prediction_on_camera_rgb(
        image,
        prediction,
        step,
        camera_pose=camera_pose,
        horizontal_fov_deg=horizontal_fov_deg,
        camera_pose_source="calibrated_unreal_topdown_camera_pose",
        candidate_color=(220, 150, 230),
        selected_color=(220, 40, 240),
    )
    record.update({
        "prediction_projection_surface": "unreal_topdown",
        "prediction_camera_pose_source": "calibrated_unreal_topdown_camera_pose",
        "prediction_camera_horizontal_fov_deg": horizontal_fov_deg,
        "prediction_visual_style": "raw_faint_magenta_candidates_bright_magenta_selected_arrow",
    })
    return rendered, record


def render_unreal_topdown_map(
    background: np.ndarray,
    topdown_metadata: dict[str, Any],
    episode_metadata: dict[str, Any],
    rows: list[dict[str, Any]],
    step_idx: int,
    prediction: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Overlay route state on one calibrated real Unreal top-down image."""
    image = np.asarray(background).copy()
    if image.ndim != 3 or image.shape[2] < 3:
        raise ValueError("Unreal top-down background must be a BGR image")
    image = image[:, :, :3]
    camera_pose = topdown_metadata.get("camera_pose_cm_pitch_yaw_roll_deg")
    horizontal_fov_deg = float(topdown_metadata.get("horizontal_fov_deg", 90.0))
    if not isinstance(camera_pose, list) or len(camera_pose) < 6:
        raise ValueError("Unreal top-down metadata has no calibrated camera pose")

    # Slightly darken the real scene so bright path strokes remain legible
    # over roofs, roads, grass, and deep shadows without hiding scene detail.
    image = cv2.convertScaleAbs(image, alpha=0.78, beta=0)
    reference = _finite_world_points(
        episode_metadata.get("episode_reference_path")
        or episode_metadata.get("sampled_navmesh_path")
        or []
    )
    trajectory = _finite_world_points([
        row.get("robot_pose")
        for row in rows[: min(step_idx + 1, len(rows))]
        if row.get("robot_pose")
    ])
    reference_rendered, reference_segments = _draw_projected_world_polyline(
        image, reference, camera_pose, horizontal_fov_deg, (255, 202, 56), 3,
    )
    trajectory_rendered, trajectory_segments = _draw_projected_world_polyline(
        image, trajectory, camera_pose, horizontal_fov_deg, (35, 135, 245), 4,
    )

    current_step = rows[min(step_idx, len(rows) - 1)] if rows else {}
    image, prediction_record = render_xnavdp_prediction_on_topdown_rgb(
        image,
        prediction,
        current_step,
        topdown_metadata,
    )

    start = _finite_world_points([
        episode_metadata.get("robot_start") or episode_metadata.get("start_pose")
    ])
    goal = _finite_world_points([
        episode_metadata.get("robot_goal") or episode_metadata.get("goal_pose")
    ])
    marker_records = {}
    for name, points, color, label in (
        ("start", start, (255, 190, 55), "S"),
        ("goal", goal, (128, 222, 74), "G"),
    ):
        pixels, valid = _visible_topdown_pixels(
            points, camera_pose, image.shape, horizontal_fov_deg,
        ) if len(points) else (np.empty((0, 2)), np.empty((0,), dtype=bool))
        rendered = bool(len(valid) and valid[0])
        marker_records[f"{name}_rendered"] = rendered
        if rendered:
            point = tuple(np.rint(pixels[0]).astype(np.int32))
            cv2.circle(image, point, 14, (18, 24, 32), -1, cv2.LINE_AA)
            cv2.circle(image, point, 10, color, -1, cv2.LINE_AA)
            cv2.putText(image, label, (point[0] + 12, point[1] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (245, 248, 252), 2, cv2.LINE_AA)

    robot_rendered = False
    robot_pixel_xy: list[float] | None = None
    robot_heading_screen_vector: list[float] | None = None
    pixels_per_meter: float | None = None
    if len(trajectory):
        current = trajectory[-1:]
        pixels, valid = _visible_topdown_pixels(
            current, camera_pose, image.shape, horizontal_fov_deg,
        )
        if len(valid) and valid[0]:
            robot_rendered = True
            point = tuple(np.rint(pixels[0]).astype(np.int32))
            robot_pixel_xy = [float(pixels[0, 0]), float(pixels[0, 1])]
            cv2.circle(image, point, 11, (20, 26, 34), -1, cv2.LINE_AA)
            cv2.circle(image, point, 8, (11, 158, 245), -1, cv2.LINE_AA)
            pose = rows[min(step_idx, len(rows) - 1)].get("robot_pose") or []
            if len(pose) >= 5:
                yaw = math.radians(float(pose[4]))
                heading_world = current.copy()
                heading_world[0, 0] += 120.0 * math.cos(yaw)
                heading_world[0, 1] += 120.0 * math.sin(yaw)
                heading_pixels, heading_valid = _visible_topdown_pixels(
                    heading_world, camera_pose, image.shape, horizontal_fov_deg,
                )
                if len(heading_valid) and heading_valid[0]:
                    end = tuple(np.rint(heading_pixels[0]).astype(np.int32))
                    heading_delta = heading_pixels[0] - pixels[0]
                    heading_length = float(np.linalg.norm(heading_delta))
                    if heading_length > 1e-6:
                        robot_heading_screen_vector = [
                            float(heading_delta[0] / heading_length),
                            float(heading_delta[1] / heading_length),
                        ]
                        pixels_per_meter = heading_length / 1.2
                    cv2.arrowedLine(image, point, end, (250, 248, 240), 3,
                                    cv2.LINE_AA, tipLength=0.3)

    coordinate_ok = bool(
        marker_records.get("start_rendered")
        and marker_records.get("goal_rendered")
        and robot_rendered
    )
    record = {
        "bev_presentation_source": "unreal_lit_topdown_with_world_overlays",
        "bev_presentation_fallback_used": False,
        "bev_source_arrays": [],
        "bev_coordinate_frame": {
            "coordinate_frame": "unreal_world_cm_projected_to_calibrated_free_camera",
            "camera_pose": camera_pose,
            "horizontal_fov_deg": horizontal_fov_deg,
            "screen_axes": topdown_metadata.get("screen_axes"),
            "north_up": False,
            "display_transform": "camera_native",
        },
        "bev_coordinate_validation": {
            "status": "PASS" if coordinate_ok else "FAIL",
            **marker_records,
            "robot_rendered": robot_rendered,
        },
        "reference_route_rendered": bool(reference_rendered),
        "reference_route_segment_count": int(reference_segments),
        "actual_trajectory_rendered": bool(trajectory_rendered),
        "actual_trajectory_segment_count": int(trajectory_segments),
        "planner_path_rendered": False,
        "pedestrian_overlay_rendered": False,
        "orientation_audit_status": "PASS" if coordinate_ok else "FAIL",
        "orientation_audit": {
            "status": "PASS" if coordinate_ok else "FAIL",
            "projection": "logged_pinhole_camera_pose",
            "screen_axes": topdown_metadata.get("screen_axes"),
            "presentation_only": True,
        },
        "compass_overlap_fixed": True,
        "compass_indicator_style": "camera_native_axes_in_capture_metadata",
        "real_unreal_topdown_background": True,
        "topdown_capture_source": topdown_metadata.get("source"),
        "prediction_overlay": prediction_record,
        "prediction_trajectory_rendered": bool(
            prediction_record.get("prediction_trajectory_rendered")
        ),
        "candidate_trajectories_rendered": bool(
            prediction_record.get("candidate_trajectories_rendered")
        ),
        "robot_local_topdown_calibration": {
            "status": "PASS" if (
                robot_pixel_xy is not None
                and robot_heading_screen_vector is not None
                and pixels_per_meter is not None
            ) else "FAIL",
            "robot_pixel_xy": robot_pixel_xy,
            "robot_heading_screen_vector": robot_heading_screen_vector,
            "pixels_per_meter": pixels_per_meter,
            "source": "calibrated_unreal_topdown_projection",
        },
    }
    return array_png_base64(image), record


def _cell_from_world_xy_m(x_m: float, y_m: float, map_meta: dict[str, Any]) -> tuple[float, float, bool]:
    resolution = float(map_meta.get("resolution_m") or 0.0)
    size_cells = int(map_meta.get("size_cells") or 0)
    origin = map_meta.get("origin_world_xy_m") or [0.0, 0.0]
    if resolution <= 0.0 or size_cells <= 0 or len(origin) < 2:
        return float("nan"), float("nan"), False
    half_cells = size_cells / 2.0
    col = half_cells + (float(x_m) - float(origin[0])) / resolution
    row = half_cells - (float(y_m) - float(origin[1])) / resolution
    return row, col, 0 <= row < size_cells and 0 <= col < size_cells


def _cell_error(cell_a: tuple[float, float] | None, cell_b: dict[str, Any] | None) -> float | None:
    if cell_a is None or cell_b is None:
        return None
    if not (math.isfinite(cell_a[0]) and math.isfinite(cell_a[1])):
        return None
    try:
        return math.hypot(float(cell_a[0]) - float(cell_b["row"]), float(cell_a[1]) - float(cell_b["col"]))
    except (KeyError, TypeError, ValueError):
        return None


def _cell_to_pixel(row: float, col: float, source_size: int, render_size: int) -> tuple[int, int]:
    scale = float(render_size) / max(1.0, float(source_size))
    return int(round((float(col) + 0.5) * scale)), int(round((float(row) + 0.5) * scale))


def _transform_cell(row: float, col: float, source_size: int, transform: str) -> tuple[float, float]:
    if transform == "metadata_north_up":
        return row, col
    if transform == "flip_y_topdown":
        return float(source_size - 1) - row, col
    if transform == "flip_x":
        return row, float(source_size - 1) - col
    if transform == "rotate180":
        return float(source_size - 1) - row, float(source_size - 1) - col
    raise ValueError(f"unsupported BEV display transform: {transform}")


def _transform_vector(drow: float, dcol: float, transform: str) -> tuple[float, float]:
    if transform == "metadata_north_up":
        return drow, dcol
    if transform == "flip_y_topdown":
        return -drow, dcol
    if transform == "flip_x":
        return drow, -dcol
    if transform == "rotate180":
        return -drow, -dcol
    raise ValueError(f"unsupported BEV display transform: {transform}")


def _apply_display_transform(image: np.ndarray, transform: str) -> np.ndarray:
    if transform == "metadata_north_up":
        return image
    if transform == "flip_y_topdown":
        return cv2.flip(image, 0)
    if transform == "flip_x":
        return cv2.flip(image, 1)
    if transform == "rotate180":
        return cv2.rotate(image, cv2.ROTATE_180)
    raise ValueError(f"unsupported BEV display transform: {transform}")


def _draw_bev_compass_indicator(image: np.ndarray, display_transform: str) -> dict[str, Any]:
    size = int(image.shape[0])
    origin = (42, 34)
    north_drow, north_dcol = _transform_vector(-1.0, 0.0, display_transform)
    compass_tip = (
        int(round(origin[0] + north_dcol * 30)),
        int(round(origin[1] + north_drow * 30)),
    )
    cv2.rectangle(image, (10, 10), (78, 78), (250, 251, 248), -1)
    cv2.rectangle(image, (10, 10), (78, 78), (218, 224, 214), 1, lineType=cv2.LINE_AA)
    cv2.putText(image, "N", (34, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 88, 98), 2, cv2.LINE_AA)
    cv2.arrowedLine(image, origin, compass_tip, (90, 100, 114), 2, line_type=cv2.LINE_AA, tipLength=0.25)
    return {
        "compass_overlap_fixed": True,
        "compass_indicator_style": "single_north_arrow_badge_v1",
        "compass_origin_px": [int(origin[0]), int(origin[1])],
        "compass_tip_px": [int(compass_tip[0]), int(compass_tip[1])],
    }


def _world_pose_cell(pose: Any, map_meta: dict[str, Any]) -> tuple[float, float, bool] | None:
    if not pose or len(pose) < 2:
        return None
    return _cell_from_world_xy_m(float(pose[0]) * 0.01, float(pose[1]) * 0.01, map_meta)


def _draw_polyline_cells(
    image: np.ndarray,
    cells: list[tuple[float, float]],
    source_size: int,
    color: tuple[int, int, int],
    thickness: int,
    display_transform: str = "metadata_north_up",
) -> bool:
    pts = [
        _cell_to_pixel(*_transform_cell(row, col, source_size, display_transform), source_size, image.shape[0])
        for row, col in cells
        if math.isfinite(row) and math.isfinite(col) and 0 <= row < source_size and 0 <= col < source_size
    ]
    if len(pts) < 2:
        return False
    cv2.polylines(image, [np.array(pts, dtype=np.int32)], False, color, thickness, lineType=cv2.LINE_AA)
    return True


def _load_optional_array(path: Path | None) -> np.ndarray | None:
    if path is None or not path.exists():
        return None
    try:
        return np.load(path)
    except Exception:
        return None


def _planner_path_cells(step: dict[str, Any], debug_json: dict[str, Any] | None) -> list[tuple[float, float]]:
    planner = step.get("planner") if isinstance(step.get("planner"), dict) else {}
    raw = planner.get("astar_path_head_cells")
    if not raw and debug_json:
        raw = debug_json.get("astar_path_head_cells")
    cells: list[tuple[float, float]] = []
    for cell in raw or []:
        if isinstance(cell, (list, tuple)) and len(cell) >= 2:
            cells.append((float(cell[0]), float(cell[1])))
    return cells


def _render_global_array_bev(
    arrays: dict[str, np.ndarray | None],
    size: int,
) -> tuple[np.ndarray, int]:
    observed = arrays.get("observed_mask")
    source_size = int(observed.shape[0]) if observed is not None and observed.ndim >= 2 else 400
    image = np.full((source_size, source_size, 3), (250, 251, 248), dtype=np.uint8)

    if observed is not None:
        obs = observed.astype(bool)
        image[obs] = (232, 235, 230)

    sem = arrays.get("semantic_group_map")
    if sem is not None:
        image[sem == 1] = (198, 235, 208)  # preferred walkable
        image[sem == 2] = (218, 239, 223)  # normal walkable
        image[sem == 3] = (222, 221, 246)  # discouraged
        image[sem == 4] = (214, 217, 248)  # semantic blocked / risk

    cost = arrays.get("global_cost")
    if cost is not None:
        finite = np.isfinite(cost)
        if np.any(finite):
            high = finite & (cost >= 5.0)
            image[high] = (210, 218, 250)

    cost_floor = arrays.get("cost_floor_map")
    if cost_floor is not None:
        soft_floor = np.isfinite(cost_floor) & (cost_floor > 0.0)
        hard_floor = np.isfinite(cost_floor) & (cost_floor >= 40.0)
        image[soft_floor] = (200, 212, 250)
        image[hard_floor] = (156, 166, 238)

    blocked = arrays.get("blocked_mask")
    if blocked is not None:
        image[blocked.astype(bool)] = (170, 174, 232)

    social_risk = arrays.get("social_dynamic_risk")
    if social_risk is not None and social_risk.shape[:2] == image.shape[:2]:
        risk = np.isfinite(social_risk) & (social_risk > 0.0)
        image[risk] = (198, 178, 236)

    image = cv2.resize(image, (size, size), interpolation=cv2.INTER_NEAREST)
    return image, source_size


def _orientation_audit(
    step: dict[str, Any],
    map_meta: dict[str, Any],
    computed_robot: tuple[float, float, bool] | None,
    computed_goal: tuple[float, float, bool] | None,
    pedestrian_cells: list[dict[str, Any]],
    source_size: int,
    display_transform: str,
) -> dict[str, Any]:
    robot_err = _cell_error((computed_robot[0], computed_robot[1]) if computed_robot else None, map_meta.get("robot_global_cell"))
    goal_err = _cell_error((computed_goal[0], computed_goal[1]) if computed_goal else None, map_meta.get("goal_global_cell"))
    validation_ok = bool(
        robot_err is not None
        and goal_err is not None
        and robot_err <= 2.0
        and goal_err <= 2.0
        and computed_robot
        and computed_robot[2]
        and computed_goal
        and computed_goal[2]
    )
    pose = step.get("robot_pose") or []
    yaw_deg = float(pose[4]) if len(pose) >= 5 else 0.0
    yaw = math.radians(yaw_deg)
    heading_drow, heading_dcol = _transform_vector(-math.sin(yaw), math.cos(yaw), display_transform)
    right_drow, right_dcol = _transform_vector(math.cos(yaw), math.sin(yaw), display_transform)
    heading_screen = [round(float(heading_dcol), 4), round(float(heading_drow), 4)]
    right_screen_vector = [round(float(right_dcol), 4), round(float(right_drow), 4)]
    relative_checks = []
    if computed_robot and math.isfinite(computed_robot[0]) and math.isfinite(computed_robot[1]):
        robot_row, robot_col = _transform_cell(computed_robot[0], computed_robot[1], source_size, display_transform)
        for ped in pedestrian_cells[:8]:
            pose_xy = ped.get("world_xy_m")
            cell = ped.get("cell")
            if not pose_xy or not cell or len(pose) < 2:
                continue
            dx = float(pose_xy[0]) - float(pose[0]) * 0.01
            dy = float(pose_xy[1]) - float(pose[1]) * 0.01
            front_world = dx * math.cos(yaw) + dy * math.sin(yaw)
            right_world = dx * math.sin(yaw) - dy * math.cos(yaw)
            ped_row, ped_col = _transform_cell(float(cell[0]), float(cell[1]), source_size, display_transform)
            screen_dx = ped_col - robot_col
            screen_dy = ped_row - robot_row
            front_screen = screen_dx * heading_screen[0] + screen_dy * heading_screen[1]
            right_screen = screen_dx * right_dcol + screen_dy * right_drow
            relative_checks.append(
                {
                    "id": ped.get("id"),
                    "front_world_m": round(front_world, 3),
                    "right_world_m": round(right_world, 3),
                    "front_screen_cells": round(front_screen, 3),
                    "right_screen_cells": round(right_screen, 3),
                    "front_sign_match": bool(front_world == 0 or front_screen == 0 or (front_world > 0) == (front_screen > 0)),
                    "right_sign_match": bool(right_world == 0 or right_screen == 0 or (right_world > 0) == (right_screen > 0)),
                }
            )
    relative_ok = all(item["front_sign_match"] and item["right_sign_match"] for item in relative_checks)
    status = "PASS" if validation_ok and relative_ok else "FAIL"
    return {
        "status": status,
        "coordinate_validation_status": "PASS" if validation_ok else "FAIL",
        "robot_cell_error": None if robot_err is None else round(float(robot_err), 3),
        "goal_cell_error": None if goal_err is None else round(float(goal_err), 3),
        "heading_yaw_deg": round(float(yaw_deg), 3),
        "heading_screen_vector": heading_screen,
        "right_screen_vector": right_screen_vector,
        "bev_display_transform": display_transform,
        "pedestrian_relative_checks": relative_checks,
        "north_up_note": "BEV is north-up: screen right is +X/east, screen up is +Y/north. Relative left/right is audited against the robot heading arrow, not the third-person camera view.",
    }


def presentation_bev_from_debug(
    debug_paths: dict[str, Path | None],
    metadata: dict[str, Any],
    rows: list[dict[str, Any]],
    step_idx: int,
    size: int = 720,
    display_transform: str = "metadata_north_up",
    unreal_topdown_image_path: Path | None = None,
    unreal_topdown_metadata_path: Path | None = None,
    prediction: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    if display_transform not in BEV_DISPLAY_TRANSFORMS:
        raise ValueError(f"unsupported BEV display transform: {display_transform}")
    if (
        unreal_topdown_image_path is not None
        and unreal_topdown_metadata_path is not None
        and unreal_topdown_image_path.exists()
        and unreal_topdown_metadata_path.exists()
    ):
        topdown_image = image_path_to_bgr(unreal_topdown_image_path)
        topdown_metadata = load_json(unreal_topdown_metadata_path)
        if topdown_image is not None and topdown_metadata.get("status") == "captured":
            return render_unreal_topdown_map(
                topdown_image, topdown_metadata, metadata, rows, step_idx,
                prediction=prediction,
            )
    map_meta_path = debug_paths.get("metadata")
    if map_meta_path is None or not map_meta_path.exists():
        replay_bev = render_bev_png(metadata, rows, step_idx, size)
        return replay_bev, {
            "bev_presentation_source": "fallback_metadata_route_map",
            "bev_presentation_fallback_used": True,
            "bev_source_arrays": [],
            "bev_coordinate_frame": "missing_global_map_metadata",
            "bev_coordinate_validation": {"status": "PASS", "reason": "metadata_route_map_without_global_arrays"},
            "reference_route_rendered": True,
            "actual_trajectory_rendered": True,
            "planner_path_rendered": False,
            "pedestrian_overlay_rendered": True,
            "orientation_audit_status": "PASS",
        }

    map_meta = load_json(map_meta_path)
    arrays = {
        name: _load_optional_array(debug_paths.get(name))
        for name in GLOBAL_BEV_ARRAY_SUFFIXES
    }
    required = ["observed_mask", "blocked_mask", "semantic_group_map", "cost_floor_map", "global_cost"]
    present = [name for name, array in arrays.items() if array is not None]
    missing = [name for name in required if arrays.get(name) is None]
    if missing:
        placeholder = placeholder_png_base64("BEV GLOBAL ARRAYS GAP", "missing: " + ",".join(missing), size, size)
        return placeholder, {
            "bev_presentation_source": "fallback_global_array_placeholder",
            "bev_presentation_fallback_used": True,
            "bev_source_arrays": present,
            "bev_coordinate_frame": map_meta.get("coordinate_frame", "global_memory_grid"),
            "bev_coordinate_validation": {"status": "FAIL", "reason": "missing_required_arrays", "missing_arrays": missing},
            "reference_route_rendered": False,
            "actual_trajectory_rendered": False,
            "planner_path_rendered": False,
            "pedestrian_overlay_rendered": False,
            "orientation_audit_status": "FAIL",
        }

    image, source_size = _render_global_array_bev(arrays, size)
    image = _apply_display_transform(image, display_transform)
    step = rows[min(step_idx, len(rows) - 1)] if rows else {}
    debug_json = load_json(debug_paths["debug_json"]) if debug_paths.get("debug_json") else None

    robot_cell = _world_pose_cell(step.get("robot_pose"), map_meta)
    goal_pose = metadata.get("robot_goal") or metadata.get("goal_pose")
    goal_cell = _world_pose_cell(goal_pose, map_meta)
    robot_error = _cell_error((robot_cell[0], robot_cell[1]) if robot_cell else None, map_meta.get("robot_global_cell"))
    goal_error = _cell_error((goal_cell[0], goal_cell[1]) if goal_cell else None, map_meta.get("goal_global_cell"))
    coordinate_ok = bool(
        robot_error is not None
        and goal_error is not None
        and robot_error <= 2.0
        and goal_error <= 2.0
    )

    planner_cells = _planner_path_cells(step, debug_json)
    planner_path_rendered = _draw_polyline_cells(image, planner_cells, source_size, (255, 202, 40), 5, display_transform)

    trajectory_rendered = False
    pedestrian_rendered = False
    pedestrian_cells: list[dict[str, Any]] = []
    if coordinate_ok:
        traj_cells: list[tuple[float, float]] = []
        for row in rows[: step_idx + 1]:
            cell = _world_pose_cell(row.get("robot_pose"), map_meta)
            if cell and cell[2]:
                traj_cells.append((cell[0], cell[1]))
        trajectory_rendered = _draw_polyline_cells(image, traj_cells, source_size, (232, 132, 38), 3, display_transform)

        for agent in step.get("nearby_agents", []) or []:
            pose = agent.get("pose")
            cell = _world_pose_cell(pose, map_meta)
            if not cell or not cell[2]:
                continue
            pedestrian_cells.append(
                {
                    "id": agent.get("id"),
                    "cell": [round(float(cell[0]), 3), round(float(cell[1]), 3)],
                    "world_xy_m": [round(float(pose[0]) * 0.01, 4), round(float(pose[1]) * 0.01, 4)] if pose else None,
                }
            )
            px = _cell_to_pixel(*_transform_cell(cell[0], cell[1], source_size, display_transform), source_size, size)
            draw_circle(image, px, 8, (203, 88, 159), -1)
            draw_circle(image, px, 12, (120, 62, 120), 2)
            pedestrian_rendered = True

    goal_draw_cell = map_meta.get("goal_global_cell") if not coordinate_ok else {"row": goal_cell[0], "col": goal_cell[1], "in_bounds": goal_cell[2]}
    robot_draw_cell = map_meta.get("robot_global_cell") if not coordinate_ok else {"row": robot_cell[0], "col": robot_cell[1], "in_bounds": robot_cell[2]}
    if goal_draw_cell and goal_draw_cell.get("in_bounds", True):
        goal_px = _cell_to_pixel(*_transform_cell(float(goal_draw_cell["row"]), float(goal_draw_cell["col"]), source_size, display_transform), source_size, size)
        draw_circle(image, goal_px, 12, (86, 211, 111), -1)
        draw_circle(image, goal_px, 18, (86, 211, 111), 2)
    robot_pixel_xy: list[float] | None = None
    robot_heading_screen_vector: list[float] | None = None
    pixels_per_meter: float | None = None
    if robot_draw_cell and robot_draw_cell.get("in_bounds", True):
        robot_px = _cell_to_pixel(*_transform_cell(float(robot_draw_cell["row"]), float(robot_draw_cell["col"]), source_size, display_transform), source_size, size)
        robot_pixel_xy = [float(robot_px[0]), float(robot_px[1])]
        draw_circle(image, robot_px, 13, (38, 147, 245), -1)
        pose = step.get("robot_pose") or []
        yaw = math.radians(float(pose[4])) if len(pose) >= 5 else 0.0
        heading_drow, heading_dcol = _transform_vector(-math.sin(yaw), math.cos(yaw), display_transform)
        heading_length = math.hypot(float(heading_dcol), float(heading_drow))
        if heading_length > 1e-6:
            robot_heading_screen_vector = [
                float(heading_dcol / heading_length),
                float(heading_drow / heading_length),
            ]
        try:
            resolution_m = float(map_meta.get("resolution_m"))
            if resolution_m > 0.0:
                pixels_per_meter = float(size) / (float(source_size) * resolution_m)
        except (TypeError, ValueError, ZeroDivisionError):
            pixels_per_meter = None
        arrow_end = (
            int(robot_px[0] + heading_dcol * 36),
            int(robot_px[1] + heading_drow * 36),
        )
        cv2.arrowedLine(image, robot_px, arrow_end, (30, 42, 60), 3, line_type=cv2.LINE_AA, tipLength=0.32)

    compass_record = _draw_bev_compass_indicator(image, display_transform)

    audit = _orientation_audit(step, map_meta, robot_cell, goal_cell, pedestrian_cells, source_size, display_transform)
    coordinate_validation = {
        "status": "PASS" if coordinate_ok else "FAIL",
        "robot_cell_error": None if robot_error is None else round(float(robot_error), 3),
        "goal_cell_error": None if goal_error is None else round(float(goal_error), 3),
        "threshold_cells": 2.0,
        "computed_robot_cell": None if not robot_cell else [round(float(robot_cell[0]), 3), round(float(robot_cell[1]), 3)],
        "metadata_robot_cell": map_meta.get("robot_global_cell"),
        "computed_goal_cell": None if not goal_cell else [round(float(goal_cell[0]), 3), round(float(goal_cell[1]), 3)],
        "metadata_goal_cell": map_meta.get("goal_global_cell"),
    }
    frame_meta = {
        "bev_presentation_source": "global_arrays_with_metadata_cell_overlays",
        "bev_presentation_fallback_used": False,
        "bev_source_arrays": present,
        "bev_coordinate_frame": {
            "coordinate_frame": map_meta.get("coordinate_frame", "global_memory_grid"),
            "resolution_m": map_meta.get("resolution_m"),
            "size_cells": map_meta.get("size_cells"),
            "half_size_m": map_meta.get("half_size_m"),
            "origin_world_xy_m": map_meta.get("origin_world_xy_m"),
            "row_convention": map_meta.get("row_convention"),
            "north_up": True,
            "display_transform": display_transform,
        },
        "bev_display_transform": display_transform,
        "bev_coordinate_validation": coordinate_validation,
        "reference_route_rendered": False,
        "actual_trajectory_rendered": bool(trajectory_rendered),
        "planner_path_rendered": bool(planner_path_rendered),
        "pedestrian_overlay_rendered": bool(pedestrian_rendered),
        "orientation_audit_status": audit["status"],
        "orientation_audit": audit,
        "robot_local_topdown_calibration": {
            "status": "PASS" if (
                robot_pixel_xy is not None
                and robot_heading_screen_vector is not None
                and pixels_per_meter is not None
            ) else "FAIL",
            "robot_pixel_xy": robot_pixel_xy,
            "robot_heading_screen_vector": robot_heading_screen_vector,
            "pixels_per_meter": pixels_per_meter,
            "source": "global_memory_grid_metadata",
        },
        **compass_record,
    }
    return array_png_base64(image), frame_meta


def _prediction_paths_in_current_robot_frame(
    prediction: dict[str, Any] | None,
    step: dict[str, Any],
) -> tuple[list[np.ndarray], int | None, int | None]:
    """Express active prediction paths as forward/left metres at this frame."""
    if prediction is None:
        return [], None, None
    try:
        current_pose = np.asarray(step.get("robot_pose"), dtype=np.float64)
        if current_pose.size < 5 or not np.isfinite(current_pose[:5]).all():
            raise ValueError("invalid current robot pose")
        candidate_payload = _prediction_candidate_set(prediction)
        if candidate_payload is not None:
            candidates, _scores, q_best_index, selected_index = candidate_payload
            local_paths = [np.asarray(path[:, :2], dtype=np.float64) for path in candidates]
            anchor_pose, _anchor_source = xnavdp_prediction_anchor_pose(prediction)
        else:
            mpc = prediction.get("mpc") if isinstance(prediction.get("mpc"), dict) else {}
            local_paths = [
                np.asarray(
                    mpc["selected_trajectory_xy_forward_left_m"], dtype=np.float64
                )[:, :2]
            ]
            install_pose = prediction.get("installed_robot_pose_cm")
            if install_pose is None:
                install_pose = prediction.get("_renderer_installed_robot_pose_cm")
            anchor_pose = np.asarray(install_pose, dtype=np.float64)
            if anchor_pose.size < 5 or not np.isfinite(anchor_pose[:5]).all():
                anchor_pose, _anchor_source = xnavdp_prediction_anchor_pose(prediction)
            q_best_index = selected_index = 0
    except (KeyError, TypeError, ValueError, IndexError):
        return [], None, None

    yaw = math.radians(float(current_pose[4]))
    current_forward = np.asarray([math.cos(yaw), math.sin(yaw)], dtype=np.float64)
    current_left = np.asarray([math.sin(yaw), -math.cos(yaw)], dtype=np.float64)
    current_paths: list[np.ndarray] = []
    for local_path in local_paths:
        try:
            world = xnavdp_local_world_points(
                prediction,
                local_path,
                anchor_pose_cm=anchor_pose,
                ground_z_cm=float(current_pose[2]),
            )
        except (KeyError, TypeError, ValueError):
            continue
        delta_m = (world[:, :2] - current_pose[None, :2]) / 100.0
        forward_left = np.column_stack(
            (delta_m @ current_forward, delta_m @ current_left)
        )
        if len(forward_left) >= 2 and np.isfinite(forward_left).all():
            current_paths.append(forward_left)
    if not current_paths:
        return [], None, None
    return current_paths, int(q_best_index), int(selected_index)


def render_robot_local_topdown(
    global_bev: str | np.ndarray | None,
    bev_frame_record: dict[str, Any],
    prediction: dict[str, Any] | None,
    step: dict[str, Any],
    *,
    width: int = 960,
    height: int = 540,
    forward_m: float = 7.0,
    behind_m: float = 2.0,
    background_source: str = "global_bev_presentation",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Create a robot-centred, forward-up crop of the existing scene map.

    This is an offline affine view of the already captured scene top-down, so
    it adds no Unreal camera or simulator work. Prediction paths are transformed
    from their request/install frame into the current robot frame before draw.
    """
    width = max(64, int(width))
    height = max(64, int(height))
    forward_m = max(1.0, float(forward_m))
    behind_m = max(0.25, float(behind_m))
    span_m = forward_m + behind_m
    output_pixels_per_meter = float(height) / span_m
    robot_px = np.asarray(
        [float(width) / 2.0, forward_m * output_pixels_per_meter],
        dtype=np.float64,
    )

    source = data_uri_to_bgr(global_bev) if isinstance(global_bev, str) else global_bev
    calibration = bev_frame_record.get("robot_local_topdown_calibration")
    calibrated = False
    calibration_source = None
    if isinstance(source, np.ndarray) and isinstance(calibration, dict):
        try:
            source_robot = np.asarray(calibration["robot_pixel_xy"], dtype=np.float64)
            source_forward = np.asarray(
                calibration["robot_heading_screen_vector"], dtype=np.float64
            )
            source_pixels_per_meter = float(calibration["pixels_per_meter"])
            norm = float(np.linalg.norm(source_forward))
            if (
                source_robot.size >= 2
                and source_forward.size >= 2
                and np.isfinite(source_robot[:2]).all()
                and np.isfinite(source_forward[:2]).all()
                and math.isfinite(source_pixels_per_meter)
                and source_pixels_per_meter > 0.0
                and norm > 1e-6
            ):
                source_forward = source_forward[:2] / norm
                source_right = np.asarray(
                    [-source_forward[1], source_forward[0]], dtype=np.float64
                )
                src = np.float32([
                    source_robot[:2],
                    source_robot[:2] + source_forward * source_pixels_per_meter,
                    source_robot[:2] + source_right * source_pixels_per_meter,
                ])
                dst = np.float32([
                    robot_px,
                    robot_px + [0.0, -output_pixels_per_meter],
                    robot_px + [output_pixels_per_meter, 0.0],
                ])
                transform = cv2.getAffineTransform(src, dst)
                source_image = cv2.convertScaleAbs(
                    np.asarray(source)[:, :, :3], alpha=0.76, beta=0
                )
                canvas = cv2.warpAffine(
                    source_image,
                    transform,
                    (width, height),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(12, 8, 5),
                )
                calibrated = True
                calibration_source = calibration.get("source")
        except (KeyError, TypeError, ValueError, cv2.error):
            calibrated = False
    if not calibrated:
        canvas = np.full((height, width, 3), (18, 17, 16), dtype=np.uint8)

    # One-metre local grid: it makes turn radius, lateral error, and stale-plan
    # displacement directly readable without obscuring the scene photograph.
    grid = canvas.copy()
    lateral_half_m = float(width) / (2.0 * output_pixels_per_meter)
    for lateral_m in np.arange(-math.floor(lateral_half_m), lateral_half_m + 0.01, 1.0):
        x = int(round(robot_px[0] - lateral_m * output_pixels_per_meter))
        cv2.line(grid, (x, 0), (x, height - 1), (210, 205, 198), 1, cv2.LINE_AA)
    for forward_offset_m in np.arange(-behind_m, forward_m + 0.01, 1.0):
        y = int(round(robot_px[1] - forward_offset_m * output_pixels_per_meter))
        cv2.line(grid, (0, y), (width - 1, y), (210, 205, 198), 1, cv2.LINE_AA)
    cv2.addWeighted(grid, 0.16, canvas, 0.84, 0.0, dst=canvas)

    paths, q_best_index, selected_index = _prediction_paths_in_current_robot_frame(
        prediction, step
    )

    def path_pixels(path: np.ndarray) -> np.ndarray:
        return np.rint(np.column_stack((
            robot_px[0] - path[:, 1] * output_pixels_per_meter,
            robot_px[1] - path[:, 0] * output_pixels_per_meter,
        ))).astype(np.int32).reshape((-1, 1, 2))

    if paths:
        candidates_layer = canvas.copy()
        for path in paths:
            cv2.polylines(
                candidates_layer, [path_pixels(path)], False,
                (220, 150, 230), 2, cv2.LINE_AA,
            )
        cv2.addWeighted(candidates_layer, 0.42, canvas, 0.58, 0.0, dst=canvas)
        if q_best_index is not None and 0 <= q_best_index < len(paths):
            cv2.polylines(
                canvas, [path_pixels(paths[q_best_index])], False,
                (245, 210, 70), 3, cv2.LINE_AA,
            )
        if selected_index is not None and 0 <= selected_index < len(paths):
            selected_points = path_pixels(paths[selected_index])
            cv2.polylines(
                canvas, [selected_points], False, (220, 40, 240), 5, cv2.LINE_AA,
            )
            selected_run = [tuple(point[0]) for point in selected_points]
            arrow = _arrow_segment(selected_run, length_px=36.0)
            if arrow is not None:
                cv2.arrowedLine(
                    canvas, arrow[0], arrow[1], (220, 40, 240), 5,
                    cv2.LINE_AA, tipLength=0.42,
                )

    robot_center = tuple(np.rint(robot_px).astype(int))
    cv2.circle(canvas, robot_center, 13, (18, 24, 32), -1, cv2.LINE_AA)
    cv2.circle(canvas, robot_center, 9, (11, 158, 245), -1, cv2.LINE_AA)
    cv2.arrowedLine(
        canvas,
        robot_center,
        (robot_center[0], robot_center[1] - 42),
        (250, 248, 240),
        3,
        cv2.LINE_AA,
        tipLength=0.3,
    )
    cv2.putText(
        canvas, "FWD", (robot_center[0] + 14, max(24, robot_center[1] - 34)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.46, (245, 240, 232), 1, cv2.LINE_AA,
    )
    cv2.putText(
        canvas, "grid 1 m", (14, height - 15), cv2.FONT_HERSHEY_SIMPLEX,
        0.43, (232, 224, 216), 1, cv2.LINE_AA,
    )
    return canvas, {
        "status": "PASS" if calibrated else "FALLBACK",
        "background_calibrated": calibrated,
        "background_source": background_source,
        "calibration_source": calibration_source,
        "orientation": "robot_forward_up",
        "forward_extent_m": forward_m,
        "behind_extent_m": behind_m,
        "lateral_extent_m": lateral_half_m,
        "grid_spacing_m": 1.0,
        "prediction_trajectory_rendered": bool(paths),
        "candidate_count": len(paths),
        "q_best_candidate_index": q_best_index,
        "selected_candidate_index": selected_index,
        "prediction_frame": "active_plan_transformed_to_current_robot_frame",
    }


def planner_field(step: dict[str, Any], key: str, default: Any = None) -> Any:
    planner = step.get("planner")
    if isinstance(planner, dict) and planner.get(key) is not None:
        return planner.get(key)
    return step.get(key, default)


def as_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def check_keyframe_layout(path: Path, width: int, height: int) -> dict[str, Any]:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        return {
            "status": "failed",
            "reason": "keyframe_unreadable",
            "size_ok": False,
            "bottom_metrics_visible_proxy": False,
        }
    h, w = image.shape[:2]
    bottom = image[int(h * 0.88): h, :, :]
    gray = cv2.cvtColor(bottom, cv2.COLOR_BGR2GRAY) if bottom.size else np.array([], dtype=np.uint8)
    std = float(np.std(gray)) if gray.size else 0.0
    mean = float(np.mean(gray)) if gray.size else 0.0
    # A visible metric band has both dark card backgrounds and bright text/icons.
    visible_proxy = bool(std > 10.0 and 8.0 < mean < 245.0)
    return {
        "status": "ok" if (w == int(width) and h == int(height) and visible_proxy) else "warning",
        "width": int(w),
        "height": int(h),
        "expected_width": int(width),
        "expected_height": int(height),
        "size_ok": w == int(width) and h == int(height),
        "bottom_band_mean": round(mean, 3),
        "bottom_band_std": round(std, 3),
        "bottom_metrics_visible_proxy": visible_proxy,
    }


def draw_rounded_rect(
    image: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    radius: int,
    fill: tuple[int, int, int],
    border: tuple[int, int, int],
) -> None:
    overlay = image.copy()
    cv2.rectangle(overlay, (x0 + radius, y0), (x1 - radius, y1), fill, -1)
    cv2.rectangle(overlay, (x0, y0 + radius), (x1, y1 - radius), fill, -1)
    for cx, cy in ((x0 + radius, y0 + radius), (x1 - radius, y0 + radius), (x0 + radius, y1 - radius), (x1 - radius, y1 - radius)):
        cv2.circle(overlay, (cx, cy), radius, fill, -1, lineType=cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.96, image, 0.04, 0, dst=image)
    cv2.line(image, (x0 + radius, y0), (x1 - radius, y0), border, 1, cv2.LINE_AA)
    cv2.line(image, (x0 + radius, y1), (x1 - radius, y1), border, 1, cv2.LINE_AA)
    cv2.line(image, (x0, y0 + radius), (x0, y1 - radius), border, 1, cv2.LINE_AA)
    cv2.line(image, (x1, y0 + radius), (x1, y1 - radius), border, 1, cv2.LINE_AA)
    for cx, cy, a0, a1 in (
        (x0 + radius, y0 + radius, 180, 270),
        (x1 - radius, y0 + radius, 270, 360),
        (x0 + radius, y1 - radius, 90, 180),
        (x1 - radius, y1 - radius, 0, 90),
    ):
        cv2.ellipse(image, (cx, cy), (radius, radius), 0, a0, a1, border, 1, cv2.LINE_AA)


def data_uri_to_bgr(value: str | np.ndarray | None) -> np.ndarray | None:
    """Decode a dashboard image payload without involving a browser."""
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        image = np.asarray(value)
        if image.ndim == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if image.ndim == 3 and image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        if image.ndim == 3 and image.shape[2] >= 3:
            return image[:, :, :3].copy()
        return None
    if not isinstance(value, str) or "," not in value:
        return None
    header, encoded = value.split(",", 1)
    if ";base64" not in header:
        return None
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (ValueError, TypeError):
        return None
    return cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)


def _ascii_text(value: Any, limit: int = 96) -> str:
    text = str(value).encode("ascii", "replace").decode("ascii")
    return text if len(text) <= limit else text[: max(0, limit - 3)] + "..."


def _fit_image(
    image: np.ndarray | None,
    width: int,
    height: int,
    *,
    mode: str,
    background: tuple[int, int, int] = (7, 5, 3),
) -> np.ndarray:
    """Resize with CSS-like cover/contain semantics.

    ``contain_blur`` keeps the complete source image, but fills otherwise empty
    letterbox bands with a dark, blurred cover of the same frame.  It is useful
    for route maps where cropping could hide a start, goal, or trajectory.
    """
    width, height = max(1, int(width)), max(1, int(height))
    if image is None or image.size == 0:
        return np.full((height, width, 3), background, dtype=np.uint8)
    source = data_uri_to_bgr(image)
    if source is None:
        return np.full((height, width, 3), background, dtype=np.uint8)
    source_h, source_w = source.shape[:2]
    if mode in {"contain", "contain_blur"}:
        scale = min(width / source_w, height / source_h)
        resized_w = max(1, int(round(source_w * scale)))
        resized_h = max(1, int(round(source_h * scale)))
        resized = cv2.resize(source, (resized_w, resized_h), interpolation=cv2.INTER_AREA)
        if mode == "contain_blur" and (resized_w < width or resized_h < height):
            # Build the decorative fill at low resolution.  This keeps offline
            # video rendering inexpensive while avoiding solid black pillars.
            cover = _fit_image(source, width, height, mode="cover", background=background)
            preview_w = max(16, width // 12)
            preview_h = max(16, height // 12)
            preview = cv2.resize(cover, (preview_w, preview_h), interpolation=cv2.INTER_AREA)
            preview = cv2.GaussianBlur(preview, (0, 0), sigmaX=3.0, sigmaY=3.0)
            blurred = cv2.resize(preview, (width, height), interpolation=cv2.INTER_LINEAR)
            solid = np.full((height, width, 3), background, dtype=np.uint8)
            canvas = cv2.addWeighted(blurred, 0.68, solid, 0.32, 0.0)
        else:
            canvas = np.full((height, width, 3), background, dtype=np.uint8)
        x0 = (width - resized_w) // 2
        y0 = (height - resized_h) // 2
        canvas[y0:y0 + resized_h, x0:x0 + resized_w] = resized
        return canvas
    if mode != "cover":
        raise ValueError(f"unsupported image fit mode: {mode}")
    scale = max(width / source_w, height / source_h)
    resized_w = max(width, int(math.ceil(source_w * scale)))
    resized_h = max(height, int(math.ceil(source_h * scale)))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(source, (resized_w, resized_h), interpolation=interpolation)
    x0 = max(0, (resized_w - width) // 2)
    y0 = max(0, (resized_h - height) // 2)
    return resized[y0:y0 + height, x0:x0 + width].copy()


def _draw_panel(
    canvas: np.ndarray,
    rect: tuple[int, int, int, int],
    title: str,
    image: str | np.ndarray | None,
    *,
    note: str = "",
    fit: str = "cover",
    body_background: tuple[int, int, int] = (12, 8, 5),
    header_height: int = 44,
) -> tuple[int, int, int, int]:
    x, y, width, height = (int(value) for value in rect)
    border = (72, 50, 38)
    cv2.rectangle(canvas, (x, y), (x + width - 1, y + height - 1), (24, 16, 10), -1)
    cv2.rectangle(canvas, (x, y), (x + width - 1, y + header_height - 1), (37, 23, 16), -1)
    cv2.line(
        canvas,
        (x, y + header_height - 1),
        (x + width - 1, y + header_height - 1),
        border,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        _ascii_text(title.upper(), 48),
        (x + 16, y + 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (221, 204, 194),
        1,
        cv2.LINE_AA,
    )
    if note:
        note_text = _ascii_text(note, 72)
        text_width = cv2.getTextSize(note_text, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)[0][0]
        cv2.putText(
            canvas,
            note_text,
            (max(x + 180, x + width - text_width - 14), y + 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (148, 125, 111),
            1,
            cv2.LINE_AA,
        )
    body = (x, y + header_height, width, height - header_height)
    bx, by, bw, bh = body
    canvas[by:by + bh, bx:bx + bw] = _fit_image(
        data_uri_to_bgr(image) if isinstance(image, str) else image,
        bw,
        bh,
        mode=fit,
        background=body_background,
    )
    cv2.rectangle(canvas, (x, y), (x + width - 1, y + height - 1), border, 1, cv2.LINE_AA)
    return body


def compose_dashboard_frame(
    payload: dict[str, Any],
    *,
    width: int = 1920,
    height: int = 1080,
) -> np.ndarray:
    """Compose a 2+3 dashboard: policy inputs above, scene context below."""
    base_w, base_h = 1920, 1080
    canvas = np.zeros((base_h, base_w, 3), dtype=np.uint8)
    # Subtle vertical background gradient, equivalent to the old CSS canvas.
    for row in range(base_h):
        alpha = row / max(1, base_h - 1)
        canvas[row, :, :] = np.asarray(
            [13 - int(5 * alpha), 12 - int(3 * alpha), 10 - int(3 * alpha)],
            dtype=np.uint8,
        )

    # Header.
    draw_rounded_rect(canvas, 18, 18, 60, 60, 11, (39, 25, 18), (72, 50, 38))
    cv2.rectangle(canvas, (31, 31), (47, 47), (238, 225, 214), 2, cv2.LINE_AA)
    cv2.putText(canvas, "RAC-Nav Navigation", (76, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.86, (251, 245, 241), 2, cv2.LINE_AA)
    protocol_label = _ascii_text(payload.get("protocol_label", "benchmark_260818"), 32)
    scene_label = _ascii_text(payload.get("scene_label", "static scene"), 24)
    subtitle = (
        f"{protocol_label}  |  {_ascii_text(payload.get('replay_mode', 'X-NavDP'), 36)} "
        f"RGB-D rollout  |  {scene_label}"
    )
    cv2.putText(canvas, subtitle, (77, 63), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (232, 188, 77), 1, cv2.LINE_AA)

    status = _ascii_text(payload.get("status", "unknown"), 18)
    success = status == "success"
    pills = [
        ("SUCCESS REPLAY" if success else status.upper(), (34, 74, 41) if success else (22, 34, 48), (131, 223, 80) if success else (35, 166, 245)),
        (f"STEP {int(payload.get('step', 0)):03d} / {int(payload.get('total_steps', 0)):03d}", (43, 28, 21), (214, 196, 186)),
        (scene_label.upper(), (43, 28, 21), (214, 196, 186)),
    ]
    pill_widths = [190, 210, 160]
    cursor = base_w - 18
    for (label, fill, color), pill_w in reversed(list(zip(pills, pill_widths))):
        x0 = cursor - pill_w
        draw_rounded_rect(canvas, x0, 22, cursor, 58, 18, fill, (73, 52, 43))
        text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.43, 1)[0]
        cv2.putText(canvas, label, (x0 + (pill_w - text_size[0]) // 2, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.43, color, 1, cv2.LINE_AA)
        cursor = x0 - 10

    # Two large policy inputs above three synchronized scene-context views.
    # Every source remains uncropped; contain_blur only fills unused panel area.
    margin, gap = 18, 12
    top_y, top_h = 80, 504
    top_w = (base_w - 2 * margin - gap) // 2
    _draw_panel(
        canvas,
        (margin, top_y, top_w, top_h),
        "Policy input RGB + prediction",
        payload.get("first_rgb"),
        note="policy frame",
        fit="contain_blur",
        header_height=32,
    )
    _draw_panel(
        canvas,
        (margin + top_w + gap, top_y, top_w, top_h),
        "Policy input depth",
        payload.get("depth"),
        note="plane depth",
        fit="contain_blur",
        header_height=32,
    )

    bottom_y, bottom_h = top_y + top_h + gap, 380
    bottom_w = (base_w - 2 * margin - 2 * gap) // 3
    bottom_x = [margin + index * (bottom_w + gap) for index in range(3)]
    third_body = _draw_panel(
        canvas,
        (bottom_x[0], bottom_y, bottom_w, bottom_h),
        "Third-person RGB",
        payload.get("third_rgb"),
        note=str(payload.get("third_note", "fixed rear/overhead camera")),
        fit="contain_blur",
        header_height=32,
    )
    _draw_panel(
        canvas,
        (bottom_x[1], bottom_y, bottom_w, bottom_h),
        "Local top-down + prediction",
        payload.get("robot_topdown"),
        note=str(payload.get("robot_topdown_note", "forward up | 1 m grid")),
        fit="contain_blur",
        body_background=(12, 8, 5),
        header_height=32,
    )
    _draw_panel(
        canvas,
        (bottom_x[2], bottom_y, bottom_w, bottom_h),
        str(payload.get("map_title", "Global scene top-down")),
        payload.get("bev"),
        note=str(payload.get("map_note", "S/G | reference | executed trail")),
        fit="contain_blur",
        body_background=(12, 8, 5),
        header_height=32,
    )
    bx, by, _bw, bh = third_body
    chip = f"{_ascii_text(payload.get('map_id', ''), 34)}  {_ascii_text(payload.get('difficulty', ''), 16)} scene"
    chip_width = min(bottom_w - 24, max(260, cv2.getTextSize(chip, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)[0][0] + 48))
    draw_rounded_rect(canvas, bx + 12, by + bh - 44, bx + 12 + chip_width, by + bh - 10, 9, (25, 17, 12), (55, 42, 36))
    cv2.circle(canvas, (bx + 27, by + bh - 27), 5, (128, 222, 74), -1, cv2.LINE_AA)
    cv2.putText(canvas, chip, (bx + 39, by + bh - 21), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (228, 216, 207), 1, cv2.LINE_AA)

    # Final metrics are known at offline-render time and can be shown on every frame.
    cards = [
        ("GOAL DISTANCE", f"{as_float(payload.get('goal_m')):.2f} m"),
        ("PROGRESS", f"{as_float(payload.get('progress_m')):.2f} m"),
        ("REFERENCE LENGTH", f"{as_float(payload.get('reference_m')):.2f} m"),
        ("DYNAMIC ACTORS", str(int(payload.get("dynamic_actors", 0)))),
        ("REPLAY MODE", _ascii_text(payload.get("replay_mode", "X-NavDP"), 22)),
    ]
    margin, gap, y0, card_h = 18, 12, 988, 74
    card_w = int((base_w - margin * 2 - gap * 4) / 5)
    for index, (label, value) in enumerate(cards):
        x0 = margin + index * (card_w + gap)
        draw_rounded_rect(canvas, x0, y0, x0 + card_w, y0 + card_h, 13, (42, 27, 20), (72, 50, 38))
        cv2.putText(canvas, label, (x0 + 15, y0 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (162, 139, 126), 1, cv2.LINE_AA)
        cv2.putText(canvas, value, (x0 + 15, y0 + 57), cv2.FONT_HERSHEY_SIMPLEX, 0.76, (247, 238, 232), 2, cv2.LINE_AA)

    if int(width) != base_w or int(height) != base_h:
        canvas = cv2.resize(canvas, (int(width), int(height)), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(canvas, dtype=np.uint8)


class FFmpegRawVideoWriter:
    """Stream fixed-size BGR frames to ffmpeg without intermediate images."""

    def __init__(
        self,
        ffmpeg: str,
        output_path: Path,
        log_path: Path,
        *,
        width: int,
        height: int,
        fps: float,
    ) -> None:
        self.output_path = Path(output_path)
        self.log_path = Path(log_path)
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self.frame_count = 0
        self._closed = False
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.command = [
            ffmpeg,
            "-y",
            "-loglevel",
            "warning",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-video_size",
            f"{self.width}x{self.height}",
            "-framerate",
            str(self.fps),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(self.output_path),
        ]
        self._log = self.log_path.open("wb")
        self._process = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=self._log,
            stderr=subprocess.STDOUT,
        )

    def write(self, frame: np.ndarray) -> None:
        if self._closed:
            raise RuntimeError("cannot write to a closed ffmpeg rawvideo pipe")
        image = np.asarray(frame)
        if image.shape != (self.height, self.width, 3) or image.dtype != np.uint8:
            raise ValueError(
                f"ffmpeg frame must be uint8 {(self.height, self.width, 3)}, "
                f"got {image.shape} {image.dtype}"
            )
        if self._process.stdin is None:
            raise RuntimeError("ffmpeg stdin is unavailable")
        try:
            self._process.stdin.write(np.ascontiguousarray(image).tobytes())
        except BrokenPipeError as exc:
            returncode = self._process.poll()
            raise RuntimeError(
                f"ffmpeg rawvideo pipe closed early, returncode={returncode}, log={self.log_path}"
            ) from exc
        self.frame_count += 1

    def close(self) -> int:
        if self._closed:
            raise RuntimeError("ffmpeg rawvideo pipe is already closed")
        if self._process.stdin is not None and not self._process.stdin.closed:
            self._process.stdin.close()
        returncode = self._process.wait()
        self._log.close()
        self._closed = True
        if returncode != 0 or not self.output_path.is_file():
            raise RuntimeError(
                f"ffmpeg dashboard video failed, returncode={returncode}, log={self.log_path}"
            )
        return int(returncode)

    def abort(self) -> None:
        if self._closed:
            return
        try:
            if self._process.stdin is not None and not self._process.stdin.closed:
                self._process.stdin.close()
        except BrokenPipeError:
            pass
        if self._process.poll() is None:
            self._process.terminate()
        try:
            self._process.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        if not self._log.closed:
            self._log.close()
        self._closed = True

    def __del__(self) -> None:
        # Best-effort protection for an exception raised while a frame is being
        # assembled (before write()). Explicit close()/abort() remains primary.
        try:
            self.abort()
        except Exception:
            pass


def render_standard_dashboard(
    episode_dir: Path,
    row: dict[str, Any],
    output_video: Path,
    output_keyframe: Path,
    work_dir: Path,
    *,
    width: int = 1920,
    height: int = 1080,
    fps: float = 8.0,
    keep_work: bool = False,
    max_video_frames: int | None = 120,
    bev_display_transform: str = "metadata_north_up",
) -> dict[str, Any]:
    if bev_display_transform not in BEV_DISPLAY_TRANSFORMS:
        raise ValueError(f"unsupported BEV display transform: {bev_display_transform}")
    episode_dir = Path(episode_dir)
    metadata = load_json(episode_dir / "metadata.json")
    step_rows = load_jsonl(episode_dir / "logs" / "step_data.jsonl")
    if not step_rows:
        raise RuntimeError(f"No step_data.jsonl rows in {episode_dir}")
    total_steps_metadata = metadata_total_steps(metadata, step_rows)
    max_valid_debug_step = max(0, total_steps_metadata - 1)
    adapter_trace_rows = load_jsonl(episode_dir / "logs" / "adapter_trace.jsonl")
    prediction_rows = xnavdp_prediction_rows(adapter_trace_rows)
    attach_legacy_prediction_install_poses(prediction_rows, step_rows)
    terminal_start_steps = [
        int(row.get("step", -1))
        for row in adapter_trace_rows
        if row.get("event") == "terminal_pointgoal_approach_started"
        and int(row.get("step", -1)) >= 0
    ]
    terminal_start_step = min(terminal_start_steps) if terminal_start_steps else None
    semantic_provenance = collect_semantic_provenance(metadata, episode_dir, step_rows)
    debug_dir = episode_dir / "racnav_debug"
    semantic_by_step = indexed_debug_images(debug_dir, "_first_person_mask2former_semantic.png", max_valid_debug_step)
    debug_rgb_by_step = indexed_debug_images(debug_dir, "_rgb.png", max_valid_debug_step)
    debug_json_by_step = indexed_debug_files(debug_dir, "_debug.json", max_valid_debug_step)
    global_map_metadata_by_step = indexed_debug_files(debug_dir, "_global_map_metadata.json", max_valid_debug_step)
    global_array_by_step = {
        name: indexed_debug_files(debug_dir, suffix, max_valid_debug_step)
        for name, suffix in GLOBAL_BEV_ARRAY_SUFFIXES.items()
    }

    synchronized_root = episode_dir / "frames" / "synchronized"
    synchronized_first_refs = load_frame_refs(synchronized_root / "first_rgb")
    synchronized_third_refs = load_frame_refs(synchronized_root / "third_rgb")
    synchronized_local_topdown_refs = load_frame_refs(
        synchronized_root / "local_topdown_rgb"
    )
    raw_depth_by_step = {
        frame_index(path): path
        for path in sorted(
            (episode_dir / "frames" / "raw_depth").glob("*.npy"),
            key=frame_index,
        )
    }
    try:
        depth_horizontal_fov_deg = float(
            (metadata.get("proxy_camera") or {}).get("horizontal_fov_deg", 90.0)
        )
    except (TypeError, ValueError):
        depth_horizontal_fov_deg = 90.0
    third_camera_config = metadata.get("third_person_presentation_camera") or {}
    third_camera_offset = third_camera_config.get("offset") or []
    try:
        third_note = (
            f"fixed rear {abs(float(third_camera_offset[0])) / 100.0:.1f} m / "
            f"above {float(third_camera_offset[2]) / 100.0:.1f} m camera"
        )
    except (IndexError, TypeError, ValueError):
        third_note = "fixed rear/overhead camera"
    synchronized_frame_counts = {
        "first_rgb": len(synchronized_first_refs),
        "third_rgb": len(synchronized_third_refs),
        "local_topdown_rgb": len(synchronized_local_topdown_refs),
    }
    unreal_topdown_image_path = episode_dir / "visualization" / "unreal_topdown.png"
    unreal_topdown_metadata_path = episode_dir / "visualization" / "unreal_topdown.json"
    # Reuse one decoded static scene image for the robot-local crop. The global
    # renderer remains responsible for its own overlays and audit metadata.
    unreal_topdown_background = (
        image_path_to_bgr(unreal_topdown_image_path)
        if unreal_topdown_image_path.exists()
        else None
    )

    # Retain support for rendering historical runs made with the C++ recorder.
    cpp_root = episode_dir / "cpp_recording"
    cpp_first_refs = load_frame_refs(cpp_root / "first" / "rgb", episode_dir / "cpp_recording_metadata" / "first_metadata")
    cpp_third_refs = load_frame_refs(cpp_root / "third" / "rgb", episode_dir / "cpp_recording_metadata" / "third_metadata")
    cpp_frame_counts = {
        "first_rgb": len(cpp_first_refs),
        "third_rgb": len(cpp_third_refs),
    }
    first_refs = synchronized_first_refs or cpp_first_refs
    third_refs = synchronized_third_refs or cpp_third_refs
    rgb_frame_counts = {
        "first_rgb": len(first_refs),
        "third_rgb": len(third_refs),
        "local_topdown_rgb": len(synchronized_local_topdown_refs),
    }
    rgb_frame_sources = {
        "first_rgb": (
            "synchronized_python_first_rgb"
            if synchronized_first_refs
            else "cpp_recording_first_rgb"
            if cpp_first_refs
            else "racnav_debug_rgb"
            if debug_rgb_by_step
            else "placeholder_missing_first_rgb"
        ),
        "third_rgb": (
            "synchronized_python_third_rgb"
            if synchronized_third_refs
            else "cpp_recording_third_rgb"
            if cpp_third_refs
            else "placeholder_missing_third_rgb"
        ),
        "local_topdown_rgb": (
            "synchronized_python_live_local_topdown_rgb"
            if synchronized_local_topdown_refs
            else "static_global_topdown_local_crop_legacy_fallback"
        ),
    }

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg executable not found for OpenCV dashboard encoding")

    output_video.parent.mkdir(parents=True, exist_ok=True)
    output_keyframe.parent.mkdir(parents=True, exist_ok=True)

    first_step_ts = float(step_rows[0].get("timestamp", 0.0))
    min_goal_m = float("inf")
    total_steps = max(1, len(step_rows))
    step_index_by_number = {
        int(step.get("step", idx)): idx
        for idx, step in enumerate(step_rows)
    }
    debug_step_sets = [set(semantic_by_step), set(global_map_metadata_by_step)]
    debug_step_sets.extend(set(paths_by_step) for paths_by_step in global_array_by_step.values())
    if synchronized_local_topdown_refs:
        # A live top-down image must be rendered only with the camera pose and
        # prediction active at that exact simulator step. Including its frame
        # indices in the common sampling set prevents nearest-frame reuse and
        # avoids silently mixing live and static-map backgrounds.
        debug_step_sets.append({ref.index for ref in synchronized_local_topdown_refs})
    debug_step_sets = [steps for steps in debug_step_sets if steps]
    aligned_debug_steps = sorted(set.intersection(*debug_step_sets)) if debug_step_sets else []
    aligned_debug_indices = [
        step_index_by_number[step_num]
        for step_num in aligned_debug_steps
        if step_num in step_index_by_number
    ]
    use_debug_aligned_sampling = bool(aligned_debug_indices and len(aligned_debug_indices) < total_steps)
    sampling_candidates = aligned_debug_indices if use_debug_aligned_sampling else list(range(total_steps))
    if (
        max_video_frames is not None
        and int(max_video_frames) > 0
        and len(sampling_candidates) > int(max_video_frames)
    ):
        selected_indices = [
            sampling_candidates[int(round(value))]
            for value in np.linspace(0, len(sampling_candidates) - 1, int(max_video_frames))
        ]
    else:
        selected_indices = sampling_candidates
    selected_steps = []
    rendered_frame_count = 0
    last_dashboard_frame: np.ndarray | None = None
    bev_presentation_sources: list[str] = []
    bev_frame_records: list[dict[str, Any]] = []
    robot_topdown_frame_records: list[dict[str, Any]] = []
    prediction_frame_records: list[dict[str, Any]] = []
    ffmpeg_writer = FFmpegRawVideoWriter(
        ffmpeg,
        output_video,
        work_dir / "logs" / "ffmpeg.log",
        width=width,
        height=height,
        fps=fps,
    )
    frame_iterator = enumerate(selected_indices)
    for output_idx, idx in frame_iterator:
        step = step_rows[idx]
        step_num = int(step.get("step", idx))
        selected_steps.append(step_num)
        step_rel = max(0.0, float(step.get("timestamp", first_step_ts)) - first_step_ts)
        first_ref = (
            nearest_indexed_frame(synchronized_first_refs, step_num)
            if synchronized_first_refs
            else (nearest_frame(first_refs, step_rel) or first_refs[min(idx, len(first_refs) - 1)])
            if first_refs
            else None
        )
        third_ref = (
            nearest_indexed_frame(synchronized_third_refs, step_num)
            if synchronized_third_refs
            else (nearest_frame(third_refs, step_rel) or third_refs[min(idx, len(third_refs) - 1)])
            if third_refs
            else None
        )
        local_topdown_ref = (
            nearest_indexed_frame(synchronized_local_topdown_refs, step_num)
            if synchronized_local_topdown_refs
            else None
        )
        goal_m = float(step.get("goal_distance") or 0.0) / 100.0
        min_goal_m = min(min_goal_m, goal_m)
        # Sparse validation records files by simulator step (0,4,8,...), not
        # by the row index in step_data.jsonl. Reuse the nearest synchronized
        # depth sample exactly as the RGB panels do.
        depth_path = nearest_debug_path(raw_depth_by_step, step_num)
        semantic_path = nearest_debug_path(semantic_by_step, step_num)
        debug_paths = {
            "metadata": nearest_debug_path(global_map_metadata_by_step, step_num),
            "debug_json": nearest_debug_path(debug_json_by_step, step_num),
        }
        for name, paths_by_step in global_array_by_step.items():
            debug_paths[name] = nearest_debug_path(paths_by_step, step_num)
        planner = step.get("planner") if isinstance(step.get("planner"), dict) else {}
        risk_cells = planner_field(step, "cost_floor_count")
        if risk_cells is None:
            risk_cells = planner_field(step, "footprint_height_risk_high_count_0p7")
        if risk_cells is None:
            risk_cells = "n/a"
        progress_m = as_float(row.get("actual_path_length_cm"), 0.0) / 100.0
        reference_m = as_float(row.get("reference_path_length_cm"), 0.0) / 100.0
        debug_rgb_path = nearest_debug_path(debug_rgb_by_step, step_num)
        first_rgb_image = (
            image_path_to_bgr(first_ref.path)
            if first_ref is not None
            else (
                image_path_to_bgr(debug_rgb_path)
                if debug_rgb_path is not None
                else placeholder_png_base64("FIRST RGB GAP", "synchronized/legacy RGB frame missing")
            )
        )
        prediction = latest_xnavdp_prediction(
            prediction_rows,
            step_num,
            terminal_start_step=terminal_start_step,
        )
        if isinstance(first_rgb_image, np.ndarray):
            first_rgb_image, prediction_record = (
                render_xnavdp_prediction_on_first_rgb(
                    first_rgb_image,
                    prediction,
                    step,
                    metadata,
                )
            )
        else:
            prediction_record = {
                "prediction_trajectory_rendered": False,
                "candidate_trajectories_rendered": False,
                "prediction_projection_surface": "first_person_rgb",
                "prediction_projection_error": "first RGB frame unavailable",
            }
        if third_ref is not None:
            third_bgr = image_path_to_bgr(third_ref.path)
            if third_bgr is not None:
                third_rgb_image = third_bgr
            else:
                third_rgb_image = image_to_base64(third_ref.path)
        else:
            third_rgb_image = placeholder_png_base64(
                "THIRD RGB GAP", "synchronized/legacy third-person frame missing"
            )
        racnav_image, bev_frame_record = presentation_bev_from_debug(
            debug_paths,
            metadata,
            step_rows,
            idx,
            display_transform=bev_display_transform,
            unreal_topdown_image_path=unreal_topdown_image_path,
            unreal_topdown_metadata_path=unreal_topdown_metadata_path,
            prediction=prediction,
        )
        live_local_topdown = (
            image_path_to_bgr(local_topdown_ref.path)
            if local_topdown_ref is not None and local_topdown_ref.index == step_num
            else None
        )
        if live_local_topdown is not None:
            robot_topdown_image, robot_topdown_record = (
                render_xnavdp_prediction_on_local_topdown_rgb(
                    live_local_topdown,
                    prediction,
                    step,
                )
            )
            robot_topdown_record.update({
                "status": "REALTIME",
                "live_capture": True,
                "background_calibrated": True,
                "candidate_count": int(robot_topdown_record.get("candidate_count") or 0),
            })
        else:
            local_topdown_background = (
                unreal_topdown_background
                if (
                    unreal_topdown_background is not None
                    and bev_frame_record.get("real_unreal_topdown_background")
                )
                else racnav_image
            )
            robot_topdown_image, robot_topdown_record = render_robot_local_topdown(
                local_topdown_background,
                bev_frame_record,
                prediction,
                step,
                background_source=(
                    "raw_static_unreal_topdown"
                    if local_topdown_background is unreal_topdown_background
                    else "global_bev_presentation_fallback"
                ),
            )
            robot_topdown_record["live_capture"] = False
        robot_topdown_record.update({
            "output_frame_index": int(output_idx),
            "step": int(step_num),
        })
        robot_topdown_frame_records.append(robot_topdown_record)
        prediction_record.setdefault("prediction_trajectory_rendered", False)
        prediction_record.setdefault("prediction_source_step", None)
        prediction_record.setdefault("prediction_age_steps", None)
        prediction_record.update({
            "output_frame_index": int(output_idx),
            "step": int(step_num),
        })
        prediction_frame_records.append(prediction_record)
        bev_presentation_source = bev_frame_record.get("bev_presentation_source", "")
        bev_presentation_sources.append(bev_presentation_source)
        bev_frame_records.append(
            {
                "output_frame_index": int(output_idx),
                "step": int(step_num),
                "bev_presentation_source": bev_presentation_source,
                "bev_presentation_fallback_used": bool(bev_frame_record.get("bev_presentation_fallback_used")),
                "bev_source_arrays": bev_frame_record.get("bev_source_arrays", []),
                "bev_coordinate_frame": bev_frame_record.get("bev_coordinate_frame", {}),
                "bev_coordinate_validation": bev_frame_record.get("bev_coordinate_validation", {}),
                "reference_route_rendered": bool(bev_frame_record.get("reference_route_rendered")),
                "actual_trajectory_rendered": bool(bev_frame_record.get("actual_trajectory_rendered")),
                "planner_path_rendered": bool(bev_frame_record.get("planner_path_rendered")),
                "pedestrian_overlay_rendered": bool(bev_frame_record.get("pedestrian_overlay_rendered")),
                "orientation_audit_status": bev_frame_record.get("orientation_audit_status", ""),
                "orientation_audit": bev_frame_record.get("orientation_audit", {}),
                "compass_overlap_fixed": bool(bev_frame_record.get("compass_overlap_fixed")),
                "compass_indicator_style": bev_frame_record.get("compass_indicator_style", ""),
                "real_unreal_topdown_background": bool(
                    bev_frame_record.get("real_unreal_topdown_background")
                ),
                "topdown_capture_source": bev_frame_record.get("topdown_capture_source"),
                "prediction_trajectory_rendered": bool(
                    bev_frame_record.get("prediction_trajectory_rendered")
                ),
                "candidate_trajectories_rendered": bool(
                    bev_frame_record.get("candidate_trajectories_rendered")
                ),
                "robot_local_topdown_calibration": bev_frame_record.get(
                    "robot_local_topdown_calibration", {}
                ),
            }
        )
        payload = {
            "map_id": row.get("map") or metadata.get("map_id"),
            "difficulty": row.get("difficulty") or metadata.get("difficulty"),
            "status": row.get("status", metadata.get("status", "unknown")),
            "step": step_num,
            "total_steps": total_steps,
            "fps": float(fps),
            "rc": float(row.get("RC") or 0.0),
            "sr": str(row.get("SR")).lower() in {"true", "1", "yes"},
            "goal_m": goal_m,
            "min_m": min_goal_m if math.isfinite(min_goal_m) else goal_m,
            "progress_m": progress_m,
            "reference_m": reference_m,
            "dynamic_actors": int(row.get("ped_count") or len(metadata.get("dynamic_agents") or [])),
            "replay_mode": (
                f"{row.get('method')}/{row.get('robot_type')}"
                if row.get("robot_type")
                else row.get("method") or "baseline"
            ),
            "protocol_label": (
                row.get("protocol_label")
                or metadata.get("protocol_label")
                or "benchmark_260818"
            ),
            "scene_label": (
                row.get("scene_label")
                or metadata.get("scene_label")
                or "static scene"
            ),
            "first_rgb": first_rgb_image,
            "third_rgb": third_rgb_image,
            "third_note": third_note,
            "depth": render_depth_bgr(
                depth_path,
                horizontal_fov_deg=depth_horizontal_fov_deg,
            ),
            "bev": racnav_image,
            "robot_topdown": robot_topdown_image,
            "robot_topdown_note": (
                "live Unreal RGB | forward up"
                if robot_topdown_record.get("live_capture")
                else "static-map fallback | 1 m grid"
            ),
            "map_title": (
                "Global scene top-down"
                if bev_presentation_source == "unreal_lit_topdown_with_world_overlays"
                else "Route BEV"
            ),
            "map_note": (
                "S/G | reference | executed trail"
                if bev_presentation_source == "unreal_lit_topdown_with_world_overlays"
                else semantic_provenance.get("racnav_map_source")
            ),
            "bev_presentation_source": bev_presentation_source,
            "bev_display_transform": bev_display_transform,
        }
        dashboard_frame = compose_dashboard_frame(payload, width=width, height=height)
        try:
            ffmpeg_writer.write(dashboard_frame)
        except Exception:
            ffmpeg_writer.abort()
            raise
        last_dashboard_frame = dashboard_frame
        rendered_frame_count += 1
        if rendered_frame_count == 1 or rendered_frame_count % 25 == 0:
            print(
                f"  [dashboard] rendered {rendered_frame_count}/{len(selected_indices)} "
                "frames via OpenCV -> ffmpeg",
                flush=True,
            )

    if rendered_frame_count <= 0 or last_dashboard_frame is None:
        ffmpeg_writer.abort()
        raise RuntimeError("OpenCV dashboard produced no frames")
    ffmpeg_rc = ffmpeg_writer.close()
    if not cv2.imwrite(str(output_keyframe), last_dashboard_frame):
        raise OSError(f"failed to write dashboard keyframe: {output_keyframe}")
    keyframe_check = check_keyframe_layout(output_keyframe, width, height)
    coordinate_failures = [
        record for record in bev_frame_records
        if (record.get("bev_coordinate_validation") or {}).get("status") != "PASS"
    ]
    orientation_failures = [
        record for record in bev_frame_records
        if record.get("orientation_audit_status") != "PASS"
    ]
    last_bev_record = bev_frame_records[-1] if bev_frame_records else {}
    trajectory_rendered_any = any(record.get("actual_trajectory_rendered") for record in bev_frame_records)
    planner_path_rendered_any = any(record.get("planner_path_rendered") for record in bev_frame_records)
    pedestrian_rendered_any = any(record.get("pedestrian_overlay_rendered") for record in bev_frame_records)
    prediction_rendered_any = any(
        record.get("prediction_trajectory_rendered")
        for record in prediction_frame_records
    )
    prediction_rendered_count = sum(
        bool(record.get("prediction_trajectory_rendered"))
        for record in prediction_frame_records
    )
    candidate_rendered_count = sum(
        bool(record.get("candidate_trajectories_rendered"))
        for record in prediction_frame_records
    )
    max_candidate_count = max(
        (int(record.get("candidate_count") or 0) for record in prediction_frame_records),
        default=0,
    )
    robot_topdown_calibrated_count = sum(
        bool(record.get("background_calibrated"))
        for record in robot_topdown_frame_records
    )
    robot_topdown_prediction_count = sum(
        bool(record.get("prediction_trajectory_rendered"))
        for record in robot_topdown_frame_records
    )
    robot_topdown_live_count = sum(
        bool(record.get("live_capture"))
        for record in robot_topdown_frame_records
    )
    real_unreal_topdown = bool(any(
        record.get("real_unreal_topdown_background")
        for record in bev_frame_records
    ))
    effective_bev_transform = "camera_native" if real_unreal_topdown else bev_display_transform
    effective_bev_coordinate_note = (
        "Real Unreal top-down capture in camera-native orientation; world-axis directions "
        "are recorded in unreal_topdown.json."
        if real_unreal_topdown
        else last_bev_record.get("orientation_audit", {}).get("north_up_note")
    )
    provenance = {
        "version": DASHBOARD_VERSION,
        "presentation_only": True,
        "ue_started": False,
        "mock_canvas_data_used": False,
        "renderer_backend": RENDER_BACKEND,
        "render_backend": RENDER_BACKEND,
        "ffmpeg_path": ffmpeg,
        "ffmpeg_returncode": int(ffmpeg_rc),
        "ffmpeg_command": ffmpeg_writer.command,
        "ffmpeg_input": "stdin_rawvideo_bgr24",
        "intermediate_dashboard_images": False,
        "width": int(width),
        "height": int(height),
        "fps": float(fps),
        "episode_dir": str(episode_dir),
        "metadata_total_steps": int(total_steps_metadata),
        "max_valid_debug_step": int(max_valid_debug_step),
        "source_step_count": int(total_steps),
        "rendered_frame_count": int(rendered_frame_count),
        "max_video_frames": None if max_video_frames is None else int(max_video_frames),
        "frame_sampling": (
            "uniform_debug_snapshot_sampling"
            if use_debug_aligned_sampling and rendered_frame_count < len(aligned_debug_indices)
            else "all_debug_snapshots"
            if use_debug_aligned_sampling
            else "uniform_step_sampling_with_last_frame"
            if rendered_frame_count < total_steps
            else "all_steps"
        ),
        "aligned_debug_snapshot_count": len(aligned_debug_indices),
        "selected_steps": selected_steps,
        "screenshots_generated": 0,
        "ffmpeg_success": True,
        "video_success": True,
        "keyframe_success": output_keyframe.exists(),
        "video_path": str(output_video),
        "keyframe_path": str(output_keyframe),
        "keyframe_layout_check": keyframe_check,
        "dashboard_frames": None,
        "work_retained": bool(keep_work),
        "dashboard_frames_retained": False,
        "uses_mock_canvas_data": False,
        "uses_fallback_step_index": False,
        "rgb_frame_sources": rgb_frame_sources,
        "rgb_frame_counts": rgb_frame_counts,
        "synchronized_frame_counts": synchronized_frame_counts,
        "cpp_frame_counts": cpp_frame_counts,
        "dashboard_style_source": DASHBOARD_STYLE_SOURCE,
        "dashboard_layout": DASHBOARD_LAYOUT,
        "dashboard_panels": list(DASHBOARD_PANELS),
        "dashboard_image_fit": {
            "first_rgb": "contain_full_frame_with_dark_blurred_cover_fill",
            "depth": "contain_full_frame_with_dark_blurred_cover_fill",
            "third_rgb": "contain_full_frame_with_dark_blurred_cover_fill",
            "bev": "contain_with_dark_blurred_cover_fill",
            "robot_topdown": "contain_full_frame_with_dark_blurred_cover_fill",
        },
        "bev_display_transform": effective_bev_transform,
        "bev_presentation_source": "mixed" if len(set(bev_presentation_sources)) > 1 else (bev_presentation_sources[0] if bev_presentation_sources else ""),
        "bev_presentation_sources": sorted(set(bev_presentation_sources)),
        "bev_presentation_fallback_used": any(source.startswith("fallback") for source in bev_presentation_sources),
        "bev_source_arrays": last_bev_record.get("bev_source_arrays", []),
        "bev_coordinate_frame": effective_bev_coordinate_note,
        "bev_coordinate_frame_metadata": last_bev_record.get("bev_coordinate_frame"),
        "bev_coordinate_validation": {
            "status": "PASS" if not coordinate_failures and bev_frame_records else "FAIL",
            "failed_frame_count": len(coordinate_failures),
            "checked_frame_count": len(bev_frame_records),
            "keyframe_validation": last_bev_record.get("bev_coordinate_validation", {}),
        },
        "reference_route_rendered": bool(any(
            record.get("reference_route_rendered") for record in bev_frame_records
        )),
        "real_unreal_topdown_background": real_unreal_topdown,
        "unreal_topdown_capture": metadata.get("unreal_topdown_map"),
        "actual_trajectory_rendered": bool(trajectory_rendered_any),
        "robot_local_topdown": {
            "rendered": bool(robot_topdown_frame_records),
            "orientation": "robot_forward_up",
            "background_source": (
                "live_synchronized_unrealcv_local_topdown_rgb"
                if robot_topdown_live_count
                else "affine_crop_of_existing_global_scene_topdown_legacy_fallback"
            ),
            "starts_additional_unreal_camera": bool(robot_topdown_live_count),
            "live_synchronized_frame_count": int(robot_topdown_live_count),
            "legacy_fallback_frame_count": int(
                len(robot_topdown_frame_records) - robot_topdown_live_count
            ),
            "calibrated_frame_count": int(robot_topdown_calibrated_count),
            "prediction_rendered_frame_count": int(robot_topdown_prediction_count),
            "checked_frame_count": len(robot_topdown_frame_records),
            "frame_audit_samples": (
                robot_topdown_frame_records[:3]
                + ([robot_topdown_frame_records[-1]] if len(robot_topdown_frame_records) > 3 else [])
            ),
        },
        "first_person_prediction_trajectory_rendered": bool(prediction_rendered_any),
        "first_person_prediction_rendered_frame_count": int(prediction_rendered_count),
        "first_person_candidate_trajectories_rendered": bool(candidate_rendered_count),
        "first_person_candidate_rendered_frame_count": int(candidate_rendered_count),
        "first_person_max_candidate_count": int(max_candidate_count),
        "first_person_prediction_source": (
            "adapter_trace.candidate_set raw selected candidate with mpc fallback"
            if prediction_rows
            else None
        ),
        "first_person_prediction_projection": {
            "coordinate_transform": "robot_overhead_forward_left_m_via_fixed_plan_anchor_to_world_ground_plane_cm",
            "plan_activation": "installed_step_with_request_step_fallback_for_legacy_logs",
            "display_anchor": "policy_request_pose_for_raw_candidates_install_pose_for_mpc_fallback",
            "execution_progress": "not_modified_raw_prediction_geometry",
            "camera_pose": "runtime measured first-camera mount rigidly transformed by each robot pose",
            "horizontal_fov_deg": "proxy_camera.horizontal_fov_deg used by policy RGB",
            "occlusion_aware": False,
            "presentation_only": True,
            "visual_style": "raw_faint_magenta_candidates_bright_magenta_selected_arrow",
            "score_visual_encoding": "scores_recorded_in_trace_not_encoded_in_color",
            "candidate_style": "uniform_faint_magenta_1px_0.30_opacity",
            "q_best_style": "metadata_only",
            "selected_style": "bright_magenta_3px_endpoint_arrow_with_subtle_ground_shadow",
            "curve_smoothing": "none_raw_model_polyline",
            "ground_projection": "current_robot_tangent_ground_plane_plus_2cm_lift",
            "track_player_capsule_half_height_cm": TRACK_PLAYER_CAPSULE_HALF_HEIGHT_CM,
            "trajectory_ground_lift_cm": TRAJECTORY_GROUND_LIFT_CM,
            "trajectory_z_from_robot_origin_cm": TRAJECTORY_Z_FROM_ROBOT_ORIGIN_CM,
            "suppressed_after_terminal_controller_step": terminal_start_step,
        },
        "first_person_prediction_frame_audit_samples": (
            prediction_frame_records[:3]
            + ([prediction_frame_records[-1]] if len(prediction_frame_records) > 3 else [])
        ),
        "planner_path_rendered": bool(planner_path_rendered_any),
        "pedestrian_overlay_rendered": bool(pedestrian_rendered_any),
        "orientation_audit_status": "PASS" if not orientation_failures and bev_frame_records else "FAIL",
        "orientation_audit": {
            "status": "PASS" if not orientation_failures and bev_frame_records else "FAIL",
            "failed_frame_count": len(orientation_failures),
            "checked_frame_count": len(bev_frame_records),
            "keyframe_audit": last_bev_record.get("orientation_audit", {}),
            "coordinate_note": effective_bev_coordinate_note,
            "north_up": False if real_unreal_topdown else True,
        },
        "bev_frame_audit_samples": bev_frame_records[:3] + ([last_bev_record] if len(bev_frame_records) > 3 else []),
        "compass_overlap_fixed": bool(last_bev_record.get("compass_overlap_fixed")),
        "compass_indicator_style": last_bev_record.get("compass_indicator_style", ""),
        "alignment": (
            "step_index_synchronized_python_frames"
            if synchronized_first_refs and synchronized_third_refs
            else "step_timestamp_relative_nearest_cpp_frame"
        ),
        "baseline_v0_dynamic_avoidance": False,
        "dynamic_pedestrians_are_benchmark_actors": True,
        "dynamic_pedestrians_used_as_planner_oracle_input": False,
        "semantic_provenance": semantic_provenance,
        "hard_gates": {
            "semantic_frames_count": semantic_provenance["semantic_frames_count"],
            "metadata_total_steps": semantic_provenance["metadata_total_steps"],
            "debug_step_min": semantic_provenance.get("debug_step_min"),
            "debug_step_max": semantic_provenance.get("debug_step_max"),
            "stale_debug_files_ignored": semantic_provenance.get("stale_debug_files_ignored", {}),
            "global_maps_count": semantic_provenance["global_maps_count"],
            "global_map_metadata_count": semantic_provenance.get("global_map_metadata_count", 0),
            "global_array_counts": semantic_provenance.get("global_array_counts", {}),
            "raw_depth_frames_count": semantic_provenance["raw_depth_frames_count"],
            "mock_canvas_data_used": False,
            "uses_fallback_step_index": False,
            "first_rgb_source": rgb_frame_sources["first_rgb"],
            "third_rgb_source": rgb_frame_sources["third_rgb"],
            "local_topdown_rgb_source": rgb_frame_sources["local_topdown_rgb"],
            "first_rgb_frame_count": rgb_frame_counts["first_rgb"],
            "third_rgb_frame_count": rgb_frame_counts["third_rgb"],
            "local_topdown_rgb_frame_count": rgb_frame_counts["local_topdown_rgb"],
            "first_person_prediction_trajectory_rendered": bool(prediction_rendered_any),
            "first_person_prediction_rendered_frame_count": int(prediction_rendered_count),
            "first_person_candidate_trajectories_rendered": bool(candidate_rendered_count),
            "first_person_candidate_rendered_frame_count": int(candidate_rendered_count),
            "first_person_max_candidate_count": int(max_candidate_count),
            "keyframe_1920x1080": keyframe_check.get("size_ok"),
            "bottom_metrics_visible_proxy": keyframe_check.get("bottom_metrics_visible_proxy"),
            "bev_coordinate_validation_pass": not coordinate_failures and bool(bev_frame_records),
            "orientation_audit_pass": not orientation_failures and bool(bev_frame_records),
            "reference_route_rendered": bool(any(
                record.get("reference_route_rendered") for record in bev_frame_records
            )),
            "real_unreal_topdown_background": real_unreal_topdown,
            "robot_local_topdown_rendered": bool(robot_topdown_frame_records),
            "robot_local_topdown_calibrated_frame_count": int(
                robot_topdown_calibrated_count
            ),
            "robot_local_topdown_prediction_rendered_frame_count": int(
                robot_topdown_prediction_count
            ),
            "robot_local_topdown_live_frame_count": int(robot_topdown_live_count),
            "compass_overlap_fixed": bool(last_bev_record.get("compass_overlap_fixed")),
        },
        "gap": ";".join(semantic_provenance["gaps"]) if semantic_provenance["gaps"] else None,
    }
    write_json(work_dir / "render_provenance.json", provenance)
    if not keep_work:
        shutil.rmtree(work_dir, ignore_errors=True)
    return provenance
