"""Shared episode metrics and runtime configuration; no policy implementation."""

from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
from typing import Any
from .dynamic_safety_metrics import compute_dynamic_safety_metrics
from .social_compliance import score_social_navmesh_trajectory, trajectory_samples
from .occupancy_compliance import score_occupancy_trajectory
from .result_integrity import validate_frame_references
from .metric_contract import (METRIC_CONTRACT_VERSION, SUCCESS_REGION, POSE_REFERENCE,
    MetricDataError, goal_success, validate_episode_contract, INFRASTRUCTURE_FAILURES)
from . import episode_setup

RESULT_FIELDS = [
    "map",
    "difficulty",
    "episode_id",
    "route_id", "goal_height_change_cm", "wrong_height_reference_near_goal",
    "ped_count",
    "status",
    "metric_contract_version",
    "run_kind", "reportable", "evaluation_batch_signature", "episode_input_sha256", "frame_reference_audit",
    "runtime_valid",
    "algorithm_valid",
    "exclusion_list_id",
    "scene_category",
    "SR",
    "success_distance_cm",
    "success_criterion",
    "success_region",
    "success_height_tolerance_cm",
    "pose_reference",
    "raw_DCR",
    "raw_TCR",
    "raw_DCR_upper_bound", "raw_TCR_upper_bound",
    "success_contract_consistent",
    "near_success",
    "RC",
    "RC_method",
    "RC_progress_cm",
    "RC_lateral_tolerance_cm",
    "RC_matched_steps",
    "final_dist_cm",
    "min_dist_cm",
    "actual_path_length_cm",
    "reference_path_length_cm",
    "Ref-SPL",
    "SPL",
    "NCT",
    "runtime_s",
    "steps",
    "max_steps",
    "collision_or_contact_events",
    "collision_metric_source",
    "physical_collision_valid",
    "physical_collision_notes",
    "physical_collision_query_steps",
    "physical_collision_invalid_steps",
    "physical_collision_hit_steps",
    "physical_collision_event_count",
    "physical_collision_episode",
    "physical_collision_rate",
    "physical_collision_release_steps",
    "physical_collision_actor_classification",
    "dynamic_agent_contact_events",
    "PSC",
    "PSC_threshold_cm",
    "PSC_violation_steps",
    "PSC_total_steps",
    "PSVR@1m",
    "PSVR@1m_steps",
    "PSVR@1m_threshold_cm",
    "HCR",
    "HCR_event_count",
    "HCR_step_count",
    "min_human_distance_cm",
    "min_human_clearance_cm",
    "dynamic_safety_valid",
    "dynamic_safety_notes",
    "dynamic_safety_expected_humans",
    "dynamic_safety_observed_humans",
    "HCR_metric_source",
    "HCR_robot_radius_cm",
    "HCR_human_radius_cm",
    "HCR_z_threshold_cm",
    "HCR_release_margin_cm",
    "HCR_release_steps",
    "DCR",
    "TCR",
    "DCR_status",
    "TCR_status",
    "social_navmesh_source",
    "social_occupancy_source",
    "noncompliant_distance_by_source_cm",
    "noncompliant_time_by_source_s",
    "social_navmesh_support_height_cm",
    "compliance_distance_cm",
    "valid_distance_cm",
    "compliance_time_s",
    "valid_time_s",
    "unknown_distance_cm",
    "unknown_time_s",
    "manual_review_required",
    "strict_navmesh_validated",
    "provenance",
    "ablation_id",
    "planner_profile",
    "dynamic_social_cost_used",
    "planner_social_risk_input_source",
    "mppi_used",
    "online_mppi_used",
    "attempt_index",
    "source_error",
    "notes",
    "early_stop_triggered",
    "stuck_window_steps",
    "window_displacement_cm",
    "window_goal_improvement_cm",
    "metadata_json",
]

MAP_DEFAULT_STEPS = {
    "Hotel_Corridor": 300,
    "supermarket": 400,
    "DowntownWest": 600,
    "ModularVictorianCity": 800,
}

RC_LATERAL_TOLERANCE_CM = 100.0

RC_MIN_FORWARD_WINDOW_CM = 50.0

RC_FORWARD_WINDOW_DISPLACEMENT_MULTIPLIER = 3.0

RC_BACKTRACK_WINDOW_CM = 200.0

STATIC_SAFETY_NOT_APPLICABLE = "not_applicable_no_dynamic_agents"

PHYSICAL_COLLISION_RELEASE_STEPS = 3

class EvaluationStuckEarlyStopper:
    """Evaluation-only stuck timeout detector; it never changes controller actions."""

    def __init__(
        self,
        *,
        enabled: bool,
        window_steps: int,
        min_displacement_cm: float,
        min_goal_improvement_cm: float,
    ) -> None:
        self.enabled = bool(enabled)
        self.window_steps = max(2, int(window_steps))
        self.min_displacement_cm = float(min_displacement_cm)
        self.min_goal_improvement_cm = float(min_goal_improvement_cm)
        self.rows: list[dict[str, Any]] = []
        self.triggered = False
        self.trigger: dict[str, Any] = {}

    def __call__(self, step_data: dict[str, Any]) -> dict[str, Any] | None:
        if not self.enabled or self.triggered:
            return None
        pose = step_data.get("robot_pose")
        goal_distance = step_data.get("goal_distance")
        if pose is None or goal_distance is None:
            return None
        self.rows.append(
            {
                "step": int(step_data.get("step", len(self.rows))),
                "pose": [float(v) for v in pose[:3]],
                "goal_distance": float(goal_distance),
            }
        )
        if len(self.rows) < self.window_steps:
            return None
        first = self.rows[-self.window_steps]
        last = self.rows[-1]
        displacement = distance_cm(first["pose"], last["pose"])
        goal_improvement = float(first["goal_distance"]) - float(last["goal_distance"])
        if displacement < self.min_displacement_cm and goal_improvement < self.min_goal_improvement_cm:
            self.triggered = True
            self.trigger = {
                "result": "stuck_timeout",
                "reason": "evaluation_only_stuck_window",
                "early_stop_triggered": True,
                "stuck_window_steps": self.window_steps,
                "window_start_step": int(first["step"]),
                "window_end_step": int(last["step"]),
                "window_displacement_cm": round(float(displacement), 3),
                "window_goal_improvement_cm": round(float(goal_improvement), 3),
                "stuck_min_displacement_cm": self.min_displacement_cm,
                "stuck_min_goal_improvement_cm": self.min_goal_improvement_cm,
                "baseline_controller_modified": False,
            }
            return dict(self.trigger)
        return None

    def metadata(self) -> dict[str, Any]:
        payload = {
            "enabled": self.enabled,
            "early_stop_triggered": self.triggered,
            "stuck_window_steps": self.window_steps,
            "stuck_min_displacement_cm": self.min_displacement_cm,
            "stuck_min_goal_improvement_cm": self.min_goal_improvement_cm,
            "baseline_controller_modified": False,
        }
        if self.trigger:
            payload.update(self.trigger)
        return payload

def relpath(path: Path) -> str:
    return episode_setup.relpath(path)

def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y"}

def parse_float(value: Any, default: float = 0.0) -> float:
    try:
        if value == "" or value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default

def max_steps_for_episode(episode: dict[str, Any], args: argparse.Namespace) -> int:
    if args.pilot_max_steps is not None:
        return int(args.pilot_max_steps)
    return int(MAP_DEFAULT_STEPS.get(episode["map_id"], 500))

def build_runtime_config(track_config: dict[str, Any], episode: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    record_video = bool(getattr(args, "record_video", False))
    smoke_args = argparse.Namespace(
        resolution=tuple(args.resolution),
        robot_appearance_id=args.robot_appearance_id,
        human_appearance_ids=args.human_appearance_ids,
        max_steps=max_steps_for_episode(episode, args),
    )
    config = episode_setup.build_runtime_config(track_config, episode, smoke_args)
    validate_episode_contract(episode)
    config["episode"]["success_distance"] = 50.0
    config["episode"]["success_height_tolerance_cm"] = 100.0
    config["episode"]["success_region"] = SUCCESS_REGION
    config.setdefault("dynamic_navigation", {}).update(clock_policy="ue_motion_windows_v1", control_dt_s=0.1)
    config["sensors"].update(
        {
            "first_person_rgb": True,
            "first_person_depth": True,
            "first_person_semantic": False,
            "third_person_rgb": record_video,
            "fps": 8,
            "depth_unit": "centimeters",
            "depth_semantics": "distance_to_image_plane",
            "depth_unrealcv_viewmode": "depth",
            "policy_depth_transform": "centimeters_to_meters",
            "depth_display_min": 30.0,
            "depth_display_max": 1800.0,
            "semantic_indices": {"robot": 1, "human": 2, "car": 3, "animal": 4, "goal": 5},
            "viewer_semantic_mode": "object_mask",
            "third_person": {
                "mode": "chase_camera",
                "cam_id": 0,
                "offset": [-260.0, 0.0, 95.0],
                "rotation": [0.0, -8.0, 0.0],
            },
        }
    )
    config["recording"] = {
        "output_dir": "",
        "save_video": record_video,
        "save_raw_frames": False,
        "save_depth_npy": record_video,
        "save_semantic_index_png": False,
        "keep_intermediate_videos": False,
    }
    config["debug"] = {"show_2x2_viewer": False, "show_navmesh_path": False, "show_agent_boxes": False, "show_goal_marker": True}
    config["sampling"] = {
        "path_endpoint_tolerance": 300.0,
        "path_parse_bounds_margin": 5000.0,
    }
    config["rvo_avoidance"] = {
        "mode": str(getattr(args, "rvo_avoidance", "disable")),
        "scope": str(getattr(args, "rvo_avoidance_scope", "all")),
        "api": "vbp {actor} set_rvoAvoidance {0/1}",
        "source": "UnrealZoo v3.0.2 author-provided API; RAC-Nav project default is RVO-off.",
    }
    config["navmesh"] = {"path_sample_interval": 250.0}
    return config

def runner_episode(episode: dict[str, Any]) -> dict[str, Any]:
    reference_path = reference_points(episode)
    return {
        "episode_id": episode["episode_id"],
        "start": episode["robot"]["start"],
        "start_yaw": episode["robot"].get("yaw", 0.0),
        "goal": episode["robot"]["goal"],
        "path": reference_path,
        "path_length": reference_length_cm(episode),
        "difficulty": episode["difficulty"],
        "split": episode.get("split", "engineering_smoke"),
        "base_episode_id": episode.get("base_episode_id", episode["episode_id"]),
        "benchmark_level": episode.get("benchmark_level", ""),
        "source_run_id": episode.get("source_run_id", ""),
    }

def reference_points(episode: dict[str, Any]) -> list[list[float]]:
    return [[float(v) for v in point[:3]] for point in (episode.get("reference_path", {}).get("points") or [])]

def reference_length_cm(episode: dict[str, Any]) -> float:
    points = reference_points(episode)
    length = polyline_length_cm(points)
    if len(points) < 2 or not math.isfinite(length) or length <= 0:
        raise MetricDataError("A positive frozen XYZ expert reference is required")
    return length

def distance_cm(a: Any, b: Any) -> float:
    return math.sqrt(sum((float(a[i]) - float(b[i])) ** 2 for i in range(3)))

def planar_distance_cm(a: Any, b: Any) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))

def polyline_length_cm(points: list[list[float]]) -> float:
    total = 0.0
    for a, b in zip(points, points[1:]):
        total += distance_cm(a, b)
    return total

def route_completion_metrics(
    poses: list[list[float]],
    path: list[list[float]],
    *,
    lateral_tolerance_cm: float = RC_LATERAL_TOLERANCE_CM,
) -> dict[str, Any]:
    """Continuously map-match a rollout to a reference route.

    Global nearest-segment projection can jump to a distant later segment at a
    route crossing.  This matcher requires every accepted point to remain in a
    fixed route corridor and limits along-route advancement by the robot's
    measured displacement since the previous step.
    """
    if len(path) < 2:
        return {
            "completion": 0.0,
            "progress_cm": 0.0,
            "matched_steps": 0,
            "reference_length_cm": 0.0,
        }
    segments = []
    cumulative = 0.0
    for a, b in zip(path, path[1:]):
        ax, ay, az = map(float, a[:3])
        bx, by, bz = map(float, b[:3])
        dx, dy, dz = bx - ax, by - ay, bz - az
        length = math.sqrt(dx*dx+dy*dy+dz*dz)
        if length <= 1e-9:
            continue
        segments.append((ax, ay, az, dx, dy, dz, length, cumulative))
        cumulative += length
    if not segments or cumulative <= 1e-9:
        return {
            "completion": 0.0,
            "progress_cm": 0.0,
            "matched_steps": 0,
            "reference_length_cm": 0.0,
        }

    current_progress = 0.0
    maximum_progress = 0.0
    matched_steps = 0
    previous_pose: list[float] | None = None
    displacement_since_match = 0.0
    for pose in poses:
        if not isinstance(pose, (list, tuple)) or len(pose) < 3:
            continue
        px, py, pz = map(float, pose[:3])
        if not math.isfinite(px) or not math.isfinite(py) or not math.isfinite(pz):
            continue
        displacement = (
            0.0
            if previous_pose is None
            else distance_cm(pose, previous_pose)
        )
        previous_pose = pose
        displacement_since_match += displacement
        forward_window = max(
            RC_MIN_FORWARD_WINDOW_CM,
            RC_FORWARD_WINDOW_DISPLACEMENT_MULTIPLIER * displacement_since_match,
        )
        candidates = []
        for ax, ay, az, dx, dy, dz, length, segment_start in segments:
            fraction = max(
                0.0,
                min(1.0, ((px - ax) * dx + (py - ay) * dy + (pz - az) * dz) / (length * length)),
            )
            qx, qy = ax + fraction * dx, ay + fraction * dy
            lateral = math.hypot(px - qx, py - qy)
            progress = segment_start + fraction * length
            if lateral > float(lateral_tolerance_cm) or abs(pz-(az+fraction*dz)) > 100.0:
                continue
            if progress > current_progress + forward_window:
                continue
            if progress < current_progress - RC_BACKTRACK_WINDOW_CM:
                continue
            candidates.append((lateral, abs(progress - current_progress), progress))
        if not candidates:
            continue
        _, _, current_progress = min(candidates)
        maximum_progress = max(maximum_progress, current_progress)
        matched_steps += 1
        displacement_since_match = 0.0

    return {
        "completion": max(0.0, min(1.0, maximum_progress / cumulative)),
        "progress_cm": float(maximum_progress),
        "matched_steps": int(matched_steps),
        "reference_length_cm": float(cumulative),
    }

def static_safety_metrics() -> dict[str, Any]:
    """Return explicit N/A values for episodes with no dynamic agents."""
    return {
        "dynamic_safety_valid": False,
        "dynamic_safety_notes": STATIC_SAFETY_NOT_APPLICABLE,
        "dynamic_safety_expected_humans": 0,
        "dynamic_safety_observed_humans": 0,
        "PSC": STATIC_SAFETY_NOT_APPLICABLE,
        "PSC_threshold_cm": "",
        "PSC_violation_steps": "",
        "PSC_total_steps": "",
        "PSVR@1m": STATIC_SAFETY_NOT_APPLICABLE,
        "PSVR@1m_steps": "",
        "PSVR@1m_threshold_cm": "",
        "HCR": STATIC_SAFETY_NOT_APPLICABLE,
        "HCR_event_count": "",
        "HCR_step_count": "",
        "min_human_distance_cm": "",
        "min_human_clearance_cm": "",
        "HCR_metric_source": STATIC_SAFETY_NOT_APPLICABLE,
        "HCR_robot_radius_cm": "",
        "HCR_human_radius_cm": "",
        "HCR_z_threshold_cm": "",
        "HCR_release_margin_cm": "",
        "HCR_release_steps": "",
    }

def compute_physical_collision_metrics(
    step_rows: list[dict[str, Any]],
    *,
    has_dynamic_agents: bool,
    release_steps: int = PHYSICAL_COLLISION_RELEASE_STEPS,
) -> dict[str, Any]:
    """Score Blueprint ``get_hit`` telemetry without converting missing data to zero.

    One valid sample is expected for every recorded control step. Consecutive
    hit samples are grouped into one event, and an active event is released
    after several clear samples so transient false reads do not fragment a
    sustained contact. The Blueprint response has no hit-object identifier;
    only static episodes can therefore classify hits as environment contacts.
    """
    release_steps = max(1, int(release_steps))
    query_steps = 0
    invalid_steps = 0
    hit_steps = 0
    event_count = 0
    active = False
    clear_steps = 0
    for row in step_rows:
        sample = row.get("unreal_hit")
        if not isinstance(sample, dict) or not bool(sample.get("valid", False)):
            invalid_steps += 1
            continue
        query_steps += 1
        hit = bool(sample.get("hit", False))
        if hit:
            hit_steps += 1
            if not active:
                event_count += 1
                active = True
            clear_steps = 0
        elif active:
            clear_steps += 1
            if clear_steps >= release_steps:
                active = False
                clear_steps = 0

    total_steps = len(step_rows)
    valid = bool(total_steps > 0 and query_steps == total_steps and invalid_steps == 0)
    classification = (
        "unclassified_environment_or_dynamic_actor"
        if has_dynamic_agents
        else "static_environment"
    )
    notes = (
        "complete_unreal_blueprint_get_hit_cadence"
        if valid
        else f"incomplete_unreal_get_hit_cadence_{query_steps}_of_{total_steps}"
    )
    return {
        "physical_collision_valid": valid,
        "physical_collision_notes": notes,
        "physical_collision_query_steps": int(query_steps),
        "physical_collision_invalid_steps": int(invalid_steps),
        "physical_collision_hit_steps": int(hit_steps),
        "physical_collision_event_count": int(event_count),
        "physical_collision_episode": bool(hit_steps > 0),
        "physical_collision_rate": (
            "" if query_steps <= 0 else round(float(hit_steps) / float(query_steps), 6)
        ),
        "physical_collision_release_steps": int(release_steps),
        "physical_collision_actor_classification": classification,
        "collision_metric_source": (
            "unreal_blueprint_get_hit_static_environment"
            if not has_dynamic_agents
            else "unreal_blueprint_get_hit_unclassified_physical_contact"
        ),
    }

def load_step_data(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            text = line.strip()
            if text:
                rows.append(json.loads(text))
    return rows

def compute_metrics(
    episode: dict[str, Any],
    status: str,
    result: str,
    episode_dir: Path,
    runtime_s: float,
    max_steps: int,
    error: str | None = None,
    social_navmesh_root: Path | None = None,
    social_occupancy_root: Path | None = None,
    recorded_episode_dir: Path | None = None,
    task_completion=None,
) -> dict[str, Any]:
    validate_episode_contract(episode)
    if status in INFRASTRUCTURE_FAILURES:
        return {"map": episode["map_id"], "difficulty": episode["difficulty"],
                "episode_id": episode["episode_id"], "status": "benchmark_invalid",
                "metric_contract_version": METRIC_CONTRACT_VERSION,
                "runtime_valid": False, "algorithm_valid": False, "notes": error or status}
    step_rows = load_step_data(episode_dir / "logs" / "step_data.jsonl")
    trajectory_samples(step_rows)
    frame_audit = validate_frame_references(step_rows, episode_dir, recorded_episode_dir)
    if max_steps <= 0:
        raise MetricDataError("Missing positive public step budget")
    executed_steps = len(step_rows)-1
    ref_path = reference_points(episode)
    ref_len = reference_length_cm(episode)
    goal = episode["robot"]["goal"]
    success_distance = float(episode.get("success_distance_cm", episode["robot"].get("success_distance_cm", 50.0)))
    near_success_distance = float(episode.get("near_success_distance_cm", episode["robot"].get("near_success_distance_cm", 150.0)))
    poses = [row.get("robot_pose") for row in step_rows if row.get("robot_pose") is not None]
    start_pose = episode["robot"]["start"]
    final_pose = poses[-1] if poses else start_pose
    # Recompute planar PointGoal distance from poses, including for legacy
    # logs whose goal_distance field used XYZ Euclidean distance.
    distances = [planar_distance_cm(pose, goal) for pose in poses]
    final_dist = float(distances[-1]) if distances else float(planar_distance_cm(final_pose, goal))
    min_dist = float(min(distances)) if distances else final_dist
    actual_len = 0.0
    last = poses[0]
    for pose in poses:
        actual_len += float(distance_cm(last, pose))
        last = pose
    route_completion = route_completion_metrics(poses, ref_path)
    rc = float(route_completion["completion"])
    distance_success = (goal_success(final_pose, goal) if task_completion is None
                        else task_completion(final_pose))
    if type(distance_success) is not bool:
        raise MetricDataError('task completion evaluator must return a boolean')
    sr = bool(status == "success")
    success_contract_consistent = bool(sr == distance_success)
    if not success_contract_consistent:
        raise MetricDataError("Online/offline task completion mismatch; requires rerun")
    if sr:
        rc = 1.0
    near = bool(min_dist <= near_success_distance)
    ref_spl = (ref_len / max(ref_len, actual_len)) if sr and max(ref_len, actual_len) > 0 else 0.0
    runtime_valid = True
    algorithm_valid = runtime_valid
    notes = []
    if error:
        notes.append(error)
    if result and result != status:
        notes.append(f"runner_result={result}")
    peds, _ = episode_setup.filter_pedestrians(episode)
    safety = (
        compute_dynamic_safety_metrics(step_rows, expected_human_count=len(peds))
        if peds
        else static_safety_metrics()
    )
    physical_collision = compute_physical_collision_metrics(
        step_rows[1:],
        # Only accepted pedestrians are instantiated by this evaluator; rejected
        # episode actor specifications cannot be collision counterparts.
        has_dynamic_agents=bool(peds),
    )
    if peds and not safety["dynamic_safety_valid"]:
        raise MetricDataError(safety["dynamic_safety_notes"])
    if social_occupancy_root is None:
        raise MetricDataError("v3 metrics require released Social Occupancy; NavMesh is not a scoring substitute")
    compliance = score_occupancy_trajectory(
        step_rows, scene_category=episode.get("scene_category", ""), map_id=episode["map_id"],
        # VLN may STOP inside the radius without translating; 1.0 keeps raw ratios nullable.
        success=sr and task_completion is None, social_occupancy_root=social_occupancy_root)
    dynamic_contact_events = safety.get("HCR_event_count", "")
    nct = min(executed_steps, max_steps) / max_steps if sr else 1.0
    from rac_harness.paired_statistics import episode_analysis_fields
    return {
        **episode_analysis_fields(episode),
        "map": episode["map_id"],
        "scene_category": str(episode.get("scene_category", "outdoor")),
        "difficulty": episode["difficulty"],
        "episode_id": episode["episode_id"],
        "ped_count": len(peds),
        "status": status,
        "metric_contract_version": METRIC_CONTRACT_VERSION,
        "run_kind": "offline_recomputation", "reportable": False,
        "frame_reference_audit": frame_audit,
        "runtime_valid": runtime_valid,
        "algorithm_valid": algorithm_valid,
        "SR": sr,
        "success_distance_cm": round(success_distance, 3),
        "success_criterion": SUCCESS_REGION,
        "success_region": SUCCESS_REGION,
        "success_height_tolerance_cm": 100.0,
        "pose_reference": POSE_REFERENCE,
        "raw_DCR": compliance["raw_DCR"],
        "raw_TCR": compliance["raw_TCR"],
        "raw_DCR_upper_bound": compliance["raw_DCR_upper_bound"],
        "raw_TCR_upper_bound": compliance["raw_TCR_upper_bound"],
        "success_contract_consistent": success_contract_consistent,
        "near_success": near,
        "RC": round(rc, 4),
        "RC_method": "continuous_corridor_3d_v1",
        "RC_progress_cm": round(float(route_completion["progress_cm"]), 3),
        "RC_lateral_tolerance_cm": RC_LATERAL_TOLERANCE_CM,
        "RC_matched_steps": int(route_completion["matched_steps"]),
        "final_dist_cm": round(final_dist, 3),
        "min_dist_cm": round(min_dist, 3),
        "actual_path_length_cm": round(actual_len, 3),
        "reference_path_length_cm": round(ref_len, 3),
        "Ref-SPL": round(ref_spl, 4),
        "SPL": round(ref_spl, 4),
        "NCT": nct,
        "runtime_s": round(runtime_s, 3),
        "steps": executed_steps,
        "max_steps": max_steps,
        "collision_or_contact_events": (
            physical_collision["physical_collision_event_count"]
            if physical_collision["physical_collision_valid"]
            else "not_available_incomplete_unreal_get_hit_cadence"
        ),
        "collision_metric_source": physical_collision["collision_metric_source"],
        "physical_collision_valid": physical_collision["physical_collision_valid"],
        "physical_collision_notes": physical_collision["physical_collision_notes"],
        "physical_collision_query_steps": physical_collision["physical_collision_query_steps"],
        "physical_collision_invalid_steps": physical_collision["physical_collision_invalid_steps"],
        "physical_collision_hit_steps": physical_collision["physical_collision_hit_steps"],
        "physical_collision_event_count": physical_collision["physical_collision_event_count"],
        "physical_collision_episode": physical_collision["physical_collision_episode"],
        "physical_collision_rate": physical_collision["physical_collision_rate"],
        "physical_collision_release_steps": physical_collision["physical_collision_release_steps"],
        "physical_collision_actor_classification": physical_collision[
            "physical_collision_actor_classification"
        ],
        "dynamic_agent_contact_events": dynamic_contact_events,
        "PSC": safety.get("PSC", ""),
        "PSC_threshold_cm": safety.get("PSC_threshold_cm", ""),
        "PSC_violation_steps": safety.get("PSC_violation_steps", ""),
        "PSC_total_steps": safety.get("PSC_total_steps", ""),
        "PSVR@1m": safety.get("PSVR@1m", ""),
        "PSVR@1m_steps": safety.get("PSVR@1m_steps", ""),
        "PSVR@1m_threshold_cm": safety.get("PSVR@1m_threshold_cm", ""),
        "HCR": safety.get("HCR", ""),
        "HCR_event_count": safety.get("HCR_event_count", ""),
        "HCR_step_count": safety.get("HCR_step_count", ""),
        "min_human_distance_cm": safety.get("min_human_distance_cm", ""),
        "min_human_clearance_cm": safety.get("min_human_clearance_cm", ""),
        "dynamic_safety_valid": safety.get("dynamic_safety_valid", False),
        "dynamic_safety_notes": safety.get("dynamic_safety_notes", ""),
        "dynamic_safety_expected_humans": safety.get("dynamic_safety_expected_humans", len(peds)),
        "dynamic_safety_observed_humans": safety.get("dynamic_safety_observed_humans", ""),
        "HCR_metric_source": safety.get("HCR_metric_source", ""),
        "HCR_robot_radius_cm": safety.get("HCR_robot_radius_cm", ""),
        "HCR_human_radius_cm": safety.get("HCR_human_radius_cm", ""),
        "HCR_z_threshold_cm": safety.get("HCR_z_threshold_cm", ""),
        "HCR_release_margin_cm": safety.get("HCR_release_margin_cm", ""),
        "HCR_release_steps": safety.get("HCR_release_steps", ""),
        "DCR": compliance.get("DCR", ""),
        "TCR": compliance.get("TCR", ""),
        "DCR_status": compliance.get("DCR_status", ""),
        "TCR_status": compliance.get("TCR_status", ""),
        "social_navmesh_source": compliance.get("social_navmesh_source", ""),
        "social_occupancy_source": compliance["social_occupancy_source"],
        "noncompliant_distance_by_source_cm": compliance["noncompliant_distance_by_source_cm"],
        "noncompliant_time_by_source_s": compliance["noncompliant_time_by_source_s"],
        "social_navmesh_support_height_cm": compliance.get("social_navmesh_support_height_cm", ""),
        "compliance_distance_cm": compliance.get("compliance_distance_cm", ""),
        "valid_distance_cm": compliance.get("valid_distance_cm", ""),
        "compliance_time_s": compliance.get("compliance_time_s", ""),
        "valid_time_s": compliance.get("valid_time_s", ""),
        "unknown_distance_cm": compliance.get("unknown_distance_cm", ""),
        "unknown_time_s": compliance.get("unknown_time_s", ""),
        "manual_review_required": bool(episode.get("manual_review_required", True)),
        "strict_navmesh_validated": bool(episode.get("strict_navmesh_validated", False)),
        "provenance": "",
        "attempt_index": 0,
        "source_error": "",
        "notes": "; ".join(notes),
        "early_stop_triggered": status == "stuck_timeout",
        "stuck_window_steps": "",
        "window_displacement_cm": "",
        "window_goal_improvement_cm": "",
        "metadata_json": relpath(episode_dir / "metadata.json"),
    }
