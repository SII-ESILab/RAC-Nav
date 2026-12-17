#!/usr/bin/env python3
"""Run a standardized external RGB-D PointGoal policy on UnrealZoo episodes."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = REPOSITORY_ROOT
BENCHMARK_ROOT = REPOSITORY_ROOT / "rac_navbench"
EVALUATION_ROOT = Path(__file__).resolve().parent
SOURCE_ROOT = Path(os.environ.get("RAC_DATA_ROOT", "RAC-NavBench-v1.0"))

from rac_harness import (  # noqa: E402
    episode_metrics as calibrated_runner,
)
from rac_harness import episode_setup  # noqa: E402
from rac_harness.metric_contract import (
    AlgorithmFailure, EvaluatedController, validate_episode_contract, reject_legacy_metrics,
    static_metric_contract, SUCCESS_REGION, validate_result, PRIMARY_METRICS, ALGORITHM_FAILURES)
from rac_harness.aggregate_metrics import aggregate as aggregate_metrics
from rac_harness.result_integrity import batch_binding, object_sha256
from rac_harness.scene_runtime import load_scene_runtime
from rac_navbench.vln.rgb_backends import (
    evaluation_rgb_profile, initialize_release_rgb, transient_mvrc_rgb,
    RELEASE_RGB_PROFILE, map_rgb_settings, transient_histogram_rgb)
from rac_harness.paired_statistics import episode_analysis_fields
from rac_harness import metrics
from rac_navbench.algorithm_source import add_algorithm_source
from rac_navbench.storage_paths import resolve_recording_path
from rac_navbench.data.human_appearance import HUMAN_APPEARANCE_IDS
from rac_harness.simulation.agents.dynamic_agent_spawner import DynamicAgentSpawner  # noqa: E402
from rac_harness.simulation.envs.unrealzoo_track_env import UnrealZooTrackEnv, unrealzoo_package_root
from rac_harness.simulation.envs.unrealcv_client import install_unrealcv_timeout  # noqa: E402
from rac_harness.simulation.envs.episode_loop import run_episode  # noqa: E402
from rac_harness.simulation.recording.episode_recorder import EpisodeRecorder  # noqa: E402
from rac_harness.simulation.sensors.camera_manager import CameraManager  # noqa: E402
from rac_harness.simulation.visualization.viewer_2x2 import Viewer2x2  # noqa: E402
from rac_harness.scene_doors import prepare_scene_doors, ue_binary_sha256, resolve_door_paths
from rac_navbench.scripts.rgb_capture_profile import apply_rgb_profile
from rac_harness.runtime_setup import (
    require_persistent_pedestrians, pause_for_setup, running_world_for_pedestrian_spawn, restore_spawned_actor_initial_poses,
    isolate_auxiliary_pawns, configure_peer_movement, spawn_presentation_camera, setup_world_time,
)

from rac_harness.baseline_contracts import (  # noqa: E402
    BENCHMARK_MAX_TRAVEL_CM_PER_STEP,
    BENCHMARK_PATH_BUDGET_MULTIPLIER,
    DEFAULT_DASHBOARD_MAX_FRAMES,
    DEFAULT_EPISODE_STARTUP_SLEEP_S,
    DEFAULT_PRESENTATION_RECORD_EVERY,
    DEFAULT_SERVER_TIMEOUT_S,
    EXTERNAL_POINTGOAL_STUCK_EARLY_STOP_ENABLED,
    benchmark_max_steps,
    sha256_file,
    unreal_render_intrinsic,
)
from rac_harness.simulation.presentation_contracts import (  # noqa: E402
    DASHBOARD_LAYOUT,
    DASHBOARD_PANELS,
    LOCAL_TOPDOWN_CAMERA_HORIZONTAL_FOV_DEG,
    LOCAL_TOPDOWN_CAMERA_OFFSET_CM,
    X_NAVDP_PRESENTATION_CAMERA_OFFSET_CM,
    X_NAVDP_PRESENTATION_CAMERA_ROTATION_DEG,
)


MAP_MAX_STEPS = {
    "supermarket": 400,
    "DowntownWest": 600,
    "ModularNeighborhood": 600,
}


def metric_version(args):
    return (getattr(args, 'metric_contract_version', None)
            or metrics.package_version(getattr(args, 'source_root', None))
            or calibrated_runner.METRIC_CONTRACT_VERSION)


def metric_definition(args):
    return metrics.contract() if metric_version(args) == metrics.VERSION else static_metric_contract()


def primary_metrics_for(args):
    return metrics.PRIMARY_METRICS if metric_version(args) == metrics.VERSION else PRIMARY_METRICS
DIFFICULTIES = ("static", "standard", "challenge", "dynamic_moderate", "dynamic_high")
# Large UE maps such as ModularVictorianCity can spend more than 30 seconds in
# ``set_map`` before the camera registry becomes queryable.  Keep the socket
# bounded so a dead UE instance remains retryable, but allow genuine cold
# starts to finish instead of turning every attempt into invalid data.
UNREALCV_REQUEST_TIMEOUT_S = 120.0
class ExternalPointGoalEnv(UnrealZooTrackEnv):
    """Execute the base Unreal action/observation step without Track reward metrics.

    The packaged simulator is exposed through a Track Gym task, whose reward
    computes visibility of an unrelated parked target. The standardized
    PointGoal evaluator ignores that reward and termination state. Calling the
    Track superclass preserves the same Unreal action, observation, and pose
    update while avoiding a random mask-bbox failure on the parked target.
    """

    def step(self, robot_action: Any):
        from gym_unrealcv.envs.track import Track

        actions = [None for _ in self.base_env.player_list]
        actions[self.base_env.tracker_id] = robot_action
        if getattr(self.base_env, "swept_box_drive", None) is not None:
            raise RuntimeError("box-driven actions require the timed 1.0 control window")
        return super(Track, self.base_env).step(actions)

    @property
    def supports_optional_gym_rgb(self):
        return (self.base_env.observation_type == 'Color'
                and self.base_env.cam_flag == [False, True, False, False])

    def step_with_dynamic_clock(self, robot_action, clock, duration_s, *, capture_gym_rgb=True,
                                intermediate_sensing_hook=None):
        from rac_harness.simulation.envs.dynamic_clock import step_base_env_with_clock
        actions = [None for _ in self.base_env.player_list]
        actions[self.base_env.tracker_id] = robot_action
        # PointGoal does not consume Track's parked target camera. Preserve its
        # observation slot using Gym's existing negative-camera placeholder,
        # while retaining every actor pose. Robot RGB stays enabled by default;
        # an explicit synchronized-sensor consumer can omit that image too.
        camera_ids = None
        if (self.base_env.observation_type == 'Color'
                and self.base_env.cam_flag == [False, True, False, False]):
            camera_ids = [camera_id if capture_gym_rgb and index == self.base_env.tracker_id else -1
                          for index, camera_id in enumerate(self.base_env.cam_list)]
        options = {"observation_camera_ids": camera_ids}
        if intermediate_sensing_hook is not None:
            options["intermediate_sensing_hook"] = intermediate_sensing_hook
        return step_base_env_with_clock(self.base_env, actions, clock, duration_s, **options)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".writing")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(resolve_recording_path(path).read_text(encoding="utf-8"))
    reject_legacy_metrics(value)
    return value


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")
        handle.flush()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with resolve_recording_path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if text:
                value = json.loads(text)
                reject_legacy_metrics(value)
                rows.append(value)
    return rows


def safe_name(value: str) -> str:
    return "".join(char if char.isalnum() or char in "-_." else "_" for char in value)


def as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes"}


def git_identity(path: Path) -> dict[str, Any]:
    current = path.resolve() if path.is_dir() else path.resolve().parent
    while current != current.parent and not (current / ".git").exists():
        current = current.parent
    if not (current / ".git").exists():
        return {"root": None, "commit": None}
    commit = subprocess.check_output(
        ["git", "-C", str(current), "rev-parse", "HEAD"], text=True
    ).strip()
    return {"root": str(current), "commit": commit}


def proposal_path(source_root: Path, map_id: str, difficulty: str) -> Path:
    return resolve_recording_path(source_root) / "episodes" / f"{map_id}_{difficulty}.jsonl"


def is_dynamic_candidate_package(args) -> bool:
    source = getattr(args, 'source_root', None)
    if source is None:
        return False
    manifest = Path(source) / 'manifest.json'
    return (manifest.is_file() and read_json(manifest).get('schema_version')
            in {'dynamic_benchmark_candidate_package_v1', 'seven_metric_episode_candidate_v1'})


def discover_maps(source_root: Path, difficulty: str) -> list[str]:
    source_root = resolve_recording_path(source_root)
    suffix = f"_{difficulty}.jsonl"
    return sorted(
        path.name[: -len(suffix)]
        for path in (source_root / "episodes").glob(f"*{suffix}")
    )


def load_selection(args: argparse.Namespace) -> list[dict[str, Any]]:
    costs_path = getattr(args, "shard_costs", None)
    costs = None
    if costs_path:
        if sha256_file(costs_path) != getattr(args, "shard_costs_sha256", None):
            raise ValueError("shard cost estimates changed or missing binding")
        costs = read_json(costs_path)["costs"]
    index_path = getattr(args, "selection_index", None)
    if index_path:
        if sha256_file(index_path) != getattr(args, "selection_index_sha256", None):
            raise ValueError("episode selection index changed or missing binding")
        from .episode_selection_cache import load_indexed_selection
        return load_indexed_selection(args, read_json(index_path), validate_episode_contract,
            lambda selection, count, index: partition_selection(selection, count, index, costs=costs))
    selection = []
    for map_id in args.maps:
        for difficulty in args.difficulties:
            source = proposal_path(args.source_root, map_id, difficulty)
            if not source.exists():
                raise FileNotFoundError(
                    f"episode file not found for {map_id}/{difficulty}: {source}"
                )
            episodes = read_jsonl(source)
            if args.episode_index is not None:
                indices = [int(args.episode_index)]
            elif args.canary:
                indices = [0]
            elif args.episodes_per_map is not None:
                indices = list(range(min(len(episodes), int(args.episodes_per_map))))
            else:
                indices = list(range(len(episodes)))
            for index in indices:
                if index < 0 or index >= len(episodes):
                    raise IndexError(
                        f"episode index {index} is out of range for {source} ({len(episodes)} episodes)"
                    )
                episode = episodes[index]
                validate_episode_contract(episode)
                if episode.get("map_id") != map_id or episode.get("difficulty") != difficulty:
                    raise RuntimeError(f"episode metadata mismatch in {source}: index={index}")
                selection.append(
                    {
                        "map_id": map_id,
                        "difficulty": difficulty,
                        "episode_index": index,
                        "episode": episode,
                        "source": str(source),
                    }
                )
    num_shards = int(getattr(args, "num_shards", 1))
    shard_index = int(getattr(args, "shard_index", 0))
    if num_shards < 1 or not 0 <= shard_index < num_shards:
        raise ValueError(
            f"invalid evaluation shard {shard_index}/{num_shards}"
        )
    args.selection_inventory = [[item["map_id"], item["difficulty"], item["episode"]["episode_id"]] for item in selection]
    if len({tuple(key) for key in args.selection_inventory}) != len(selection):
        raise ValueError("duplicate episode identity in selected input")
    if num_shards == 1:
        return selection
    return partition_selection(selection, num_shards, shard_index, costs=costs)


def partition_selection(selection, num_shards, shard_index, *, costs=None):
    if num_shards < 1 or not 0 <= shard_index < num_shards:
        raise ValueError("invalid evaluation shard")

    # Longest-processing-time partitioning keeps route-length-adaptive jobs
    # balanced without copying or rewriting the frozen episode files.
    weighted = []
    if costs is not None:
        identities = {json.dumps([item["map_id"], item["difficulty"], item["episode"]["episode_id"]], separators=(",", ":")) for item in selection}
        if set(costs) != identities:
            raise ValueError("shard cost inventory differs from selected tasks")
    for ordinal, item in enumerate(selection):
        episode = item["episode"]
        reference = episode.get("reference_path", {})
        weight = reference.get("reference_path_length_cm")
        if weight is None:
            weight = episode.get("robot", {}).get("path_distance_cm", 1.0)
        try:
            weight = max(1.0, float(weight))
        except (TypeError, ValueError):
            weight = 1.0
        if costs is not None:
            key = json.dumps([item["map_id"], item["difficulty"], episode["episode_id"]], separators=(",", ":"))
            weight = float(costs[key])
            if not math.isfinite(weight) or weight <= 0:
                raise ValueError("shard cost must be finite and positive")
        weighted.append((ordinal, weight, item))
    shard_loads = [0.0] * num_shards
    shards: list[list[tuple[int, dict[str, Any]]]] = [[] for _ in range(num_shards)]
    for ordinal, weight, item in sorted(weighted, key=lambda value: (-value[1], value[0])):
        lane = min(range(num_shards), key=lambda index: (shard_loads[index], index))
        shard_loads[lane] += weight
        shards[lane].append((ordinal, item))
    return [item for _, item in sorted(shards[shard_index])]


def nominal_max_steps(map_id: str) -> int:
    return int(MAP_MAX_STEPS.get(map_id, 500))


def benchmark_success_distance_cm(episode: dict[str, Any]) -> float:
    validate_episode_contract(episode)
    return 50.0


def episode_max_steps(episode: dict[str, Any], adapter_module: Any) -> int:
    """Resolve one route-aware benchmark budget shared by every adapter.

    The reference route is evaluator-only data.  It is used solely to make a
    physically reachable timeout and is never sent to the policy.  Keeping the
    formula here avoids adapter-specific timeout denominators in NCT.
    """
    del adapter_module
    if episode.get("max_steps") is not None:
        budget = int(episode["max_steps"])
        if budget <= 0 or budget != episode["max_steps"]:
            raise ValueError("Invalid frozen public step budget")
        return budget
    nominal = nominal_max_steps(str(episode["map_id"]))
    return benchmark_max_steps(
        nominal,
        calibrated_runner.reference_length_cm(episode),
    )


def resolved_episode_max_steps(
    episode: dict[str, Any],
    adapter_module: Any,
    args: argparse.Namespace,
) -> int:
    """Apply an optional smoke-test cap without changing formal budgets."""
    formal_budget = episode_max_steps(episode, adapter_module)
    debug_cap = getattr(args, "max_steps", None)
    if debug_cap is None:
        return formal_budget
    return min(formal_budget, int(debug_cap))


def evaluation_run_kind(args: argparse.Namespace) -> str:
    if getattr(args, "max_steps", None) is not None:
        return "smoke"
    source = getattr(args, "source_root", None)
    manifest = Path(source) / "manifest.json" if source else None
    if manifest and manifest.is_file() and read_json(manifest).get("evaluation_scope") == "development":
        return "development"
    if is_candidate_evaluation(args):
        return "candidate"
    if is_validation_package(args):
        return "validation"
    return "canary" if args.canary else "formal"


def is_candidate_evaluation(args: argparse.Namespace) -> bool:
    source = getattr(args, "source_root", None)
    path = Path(source) / "manifest.json" if source is not None else None
    if not path or not path.is_file():
        return False
    manifest = read_json(path)
    return manifest.get("evaluation_scope") == "candidate"


def is_validation_package(args: argparse.Namespace) -> bool:
    source = getattr(args, "source_root", None)
    path = Path(source) / "manifest.json" if source is not None else None
    return bool(path and path.is_file() and read_json(path).get("evaluation_scope") == "validation")


def has_reviewed_lifecycle_receipt(episode: dict[str, Any], args: argparse.Namespace) -> bool:
    """Bind a formally approved package to the unchanged UE-validated input."""
    source = getattr(args, "source_root", None)
    if source is None:
        return False
    root = Path(source).resolve()
    try:
        manifest = read_json(root / "manifest.json")
        if not (manifest.get("evaluation_scope") == "formal"
                and manifest.get("runtime_accepted") is True
                and manifest.get("ready_for_formal_start") is True):
            return False
        receipt_path = (root / manifest["reviewed_lifecycle_receipts"]).resolve()
        if not receipt_path.is_relative_to(root):
            return False
        level = episode["difficulty"].removeprefix("dynamic_")
        if level not in {"moderate", "high"}:
            return False
        map_id, route_id = episode["map_id"], episode["route_id"]
        path = (root / "routes" / map_id / route_id / f"{level}.json").resolve()
        if not path.is_relative_to(root / "routes"):
            return False
        receipt = read_json(receipt_path)[f"{map_id}/{route_id}/{level}"]
        return sha256_file(path) == receipt["input_sha256"] and read_json(path) == episode
    except (OSError, ValueError, KeyError, TypeError):
        return False


def runner_args(
    map_id: str,
    args: argparse.Namespace,
    *,
    max_steps: int | None = None,
) -> argparse.Namespace:
    return argparse.Namespace(
        resolution=(640, 360),
        render_quality=3,
        offscreen=True,
        use_opengl=False,
        gpu_id=None,
        robot_appearance_id=20,
        human_appearance_ids=list(HUMAN_APPEARANCE_IDS),
        rvo_avoidance="disable",
        rvo_avoidance_scope="all",
        pilot_max_steps=nominal_max_steps(map_id) if max_steps is None else int(max_steps),
        agent_state_every=1,
        dashboard_debug_dump=False,
        racnav_semantic_cache_dir=None,
        racnav_allow_download=False,
        record_video=not bool(getattr(args, "no_video", False)),
    )


def configure_proxy_camera(
    config: dict[str, Any],
    robot_type: str,
    episode_seed: int,
    camera_profile: str = "unrealzoo_embodiment_profile_v1",
    *, go2_box: bool = False, go2_compact_capsule: bool = False,
) -> dict[str, Any]:
    """Apply the user's fixed G1/Go2 camera and appearance profile."""
    del episode_seed  # The user-approved calibration is fixed, not sampled.
    if camera_profile != "unrealzoo_embodiment_profile_v1":
        raise ValueError(f"unknown policy camera profile: {camera_profile!r}")
    from rac_harness._runtime.unrealzoo.embodiment import WHEELED_BODIES, embodiment_profile

    profile = embodiment_profile(robot_type)
    camera_offset_cm = [float(value) for value in profile.policy_camera_target_actor_local_cm]
    if robot_type == "unitree_go2":
        from rac_harness._runtime.unrealzoo.robot_geometry import GO2_COMPACT_CAPSULE, GO2_POLICY_CAMERA_CM
        if go2_box:
            from rac_harness.go2_drive import CAMERA_CM
            camera_offset_cm = list(CAMERA_CM)
        elif go2_compact_capsule:
            camera_offset_cm = list(GO2_COMPACT_CAPSULE["camera_offset_cm"])
        else:
            camera_offset_cm = list(GO2_POLICY_CAMERA_CM)
    calibrated_camera_offset_cm = list(camera_offset_cm)
    camera_offset_scale = 1.0
    if robot_type == "unitree_g1":
        from rac_harness._runtime.unrealzoo.robot_geometry import G1_ACTOR_UNIFORM_SCALE
        camera_offset_scale = G1_ACTOR_UNIFORM_SCALE
        camera_offset_cm = [value * camera_offset_scale for value in camera_offset_cm]
    camera_rotation_deg = [float(value) for value in profile.policy_camera_rotation_deg]
    horizontal_fov_deg = float(profile.policy_camera_horizontal_fov_deg)
    intrinsic = unreal_render_intrinsic(horizontal_fov_deg)
    record = {
        "contract": "unrealzoo_embodiment_policy_camera_v1",
        "camera_profile": camera_profile,
        "embodiment": robot_type,
        "mount": "controlled_actor_root_component_v1",
        "target_actor_local_cm": camera_offset_cm,
        "calibrated_unscaled_actor_local_cm": calibrated_camera_offset_cm,
        "camera_offset_scale": camera_offset_scale,
        "rotation_actor_local_roll_pitch_yaw_deg": camera_rotation_deg,
        "horizontal_fov_deg": horizontal_fov_deg,
        "unreal_render_intrinsic_640x360": intrinsic.astype(float).tolist(),
        "intrinsic_640x360": intrinsic.astype(float).tolist(),
        "intrinsic_sent_to_policy": "unreal_render_intrinsic_640x360",
        "principal_point_semantics": "centered Unreal pinhole projection",
        "camera_readback_required": True,
        "track_actor_relative_offset_cm": None,
        "runtime_calibration_required": True,
    }
    config["robot"].update({
        "proxy_robot_type": robot_type,
        "appearance_id": int(profile.appearance_id),
        "proxy_appearance": {
            "contract": "appearance_aware_shared_track_player_v2",
            "appearance_id": int(profile.appearance_id),
            "asset_family": profile.appearance_family,
            "display_label": f"{robot_type} visual proxy",
            "changes_track_motion_model": go2_box or robot_type in WHEELED_BODIES,
            "changes_camera_attachment_anchor": True,
            "camera_calibrated_after_appearance": True,
        },
        "camera_offset": camera_offset_cm,
        "camera_rotation": camera_rotation_deg,
        "horizontal_fov_deg": horizontal_fov_deg,
        "proxy_camera": record,
    })
    return record


class _EvaluationPolicyCameraEnv:
    """Adapt the evaluation wrapper to the already-tested camera calibration."""

    def __init__(self, sim):
        self._sim = sim
        self.unwrapped = self
        self.unrealcv = sim.api
        self._base = sim.base_env
        self.player_list = self._base.player_list
        self.protagonist_id = int(self._base.tracker_id)
        self.cam_list = self._base.cam_list
        self.agents = self._base.agents

    def __getattr__(self, name):
        return getattr(self._base, name)


def refresh_evaluation_cameras(sim, camera, proxy_camera, presentation_actors):
    """Rebind camera indices after pedestrian spawning changes the registry."""
    from rac_harness._runtime.unrealzoo.embodiment import (
        embodiment_profile, expected_camera_world_rotation_deg,
        validate_policy_camera_readback,
    )
    from rac_harness._runtime.unrealzoo.policy_camera import refresh_policy_camera

    record = {}
    if proxy_camera is not None:
        policy = refresh_policy_camera(sim._evaluation_policy_camera_env)
        actor_pose = sim.get_robot_pose()
        profile = embodiment_profile(proxy_camera["embodiment"])
        policy["actor_world_pose_cm"] = actor_pose
        policy["readback"] = validate_policy_camera_readback(
            proxy_camera["embodiment"], actor_pose,
            policy["camera_world_pose_cm"], policy["horizontal_fov_deg"],
            camera_offset_scale=proxy_camera["runtime_calibration"].get(
                "policy_camera", {}).get("camera_offset_scale", 1.0),
            camera_target_actor_local_cm=proxy_camera["runtime_calibration"].get(
                "policy_camera", {}).get("target_actor_local_cm"),
            expected_world_rotation_deg=expected_camera_world_rotation_deg(
                actor_pose, profile.policy_camera_rotation_deg),
        )
        sim.robot_cam_id = int(policy["camera_id"])
        proxy_camera["runtime_calibration"]["post_spawn_camera_binding"] = policy
        record["policy"] = policy
    if presentation_actors:
        names = str(sim.api.client.request("vget /cameras")).split()
        identities = [json.loads(sim.api.client.request(f"vget /camera/{i}/id"))
                      for i in range(len(names))]
        views = {}
        for view, actor in presentation_actors.items():
            matches = [i for i, identity in enumerate(identities)
                       if identity.get("actor_name") == actor]
            if len(matches) != 1:
                raise RuntimeError(f"presentation camera {actor!r} has {len(matches)} registry matches")
            index = matches[0]
            sim.api.register_camera(index, obj_name=actor)
            views[view] = {"camera_id": index, "camera_identity": identities[index]}
        if str(sim.api.client.request("vget /cameras")).split() != names:
            raise RuntimeError("camera registry changed during presentation rebinding")
        ids = [int(sim.robot_cam_id)] + [view["camera_id"] for view in views.values()]
        if len(set(ids)) != len(ids):
            raise RuntimeError("policy and presentation cameras are not distinct")
        camera.set_third_camera_id(views["third"]["camera_id"])
        camera.set_local_topdown_camera_id(views["local_topdown"]["camera_id"])
        record["presentation"] = views
    return record


def status_from_result(result: str) -> str:
    if result == "success":
        return "success"
    if result == "max_steps":
        return "timeout"
    if result == "stuck_timeout":
        return "stuck_timeout"
    return "failed"


def metadata_base(
    item: dict[str, Any],
    args: argparse.Namespace,
    adapter_identity: dict[str, Any],
    config: dict[str, Any],
    episode_dir: Path,
    pedestrians: list[dict[str, Any]],
    rejected: list[dict[str, Any]],
    actors: list[dict[str, Any]],
    nav_events: list[dict[str, Any]],
    max_steps: int,
) -> dict[str, Any]:
    episode = item["episode"]
    policy_state_inputs = list(adapter_identity.get("policy_state_inputs", {}).keys())
    sends_world_pose = bool(policy_state_inputs)
    return {
        "task": (
            "qualitative dynamic-flow RGB-D PointGoal UnrealZoo visualization"
            if getattr(args, "visualization_only", False)
            else "standardized external RGB-D PointGoal UnrealZoo evaluation"
        ),
        "method": args.method,
        "proxy_robot_type": adapter_identity.get("proxy_robot_type"),
        "unreal_physical_agent": adapter_identity.get("unreal_physical_agent"),
        "proxy_appearance": config.get("robot", {}).get("proxy_appearance"),
        "proxy_camera": config.get("robot", {}).get("proxy_camera"),
        "third_person_presentation_camera": (
            config.get("sensors", {}).get("third_person")
        ),
        "local_topdown_presentation_camera": (
            config.get("sensors", {}).get("local_topdown")
        ),
        "adapter": adapter_identity,
        "episode_source": item["source"],
        "episode_index": int(item["episode_index"]),
        "episode_id": episode["episode_id"],
        "episode_seed": int(episode.get("episode_seed", 0)),
        "map_id": episode["map_id"],
        "difficulty": episode["difficulty"],
        "episode_dir": str(episode_dir),
        "controller_evaluated": not bool(getattr(args, "visualization_only", False)),
        "qualitative_visualization_only": bool(
            getattr(args, "visualization_only", False)
        ),
        "metric_contract_version": metric_version(args),
        "sensor_resolution": "640x360",
        "render_quality": 3,
        "agent_state_every": 1,
        "max_steps": int(max_steps),
        "nominal_max_steps": nominal_max_steps(episode["map_id"]),
        "step_budget_contract": "shared_reference_path_adaptive_v1",
        "success_distance_cm": benchmark_success_distance_cm(episode),
        "success_criterion": SUCCESS_REGION,
        "success_region": SUCCESS_REGION,
        "success_height_tolerance_cm": 100.0,
        "adapter_native_success_gate_used": False,
        "online_policy_inputs": [
            "front_rgb",
            "aligned_plane_depth",
            "local_pointgoal",
            *policy_state_inputs,
        ],
        "evaluator_only_inputs": (
            ["human_pose", "reference_path", "success_state", "physical_hit"]
            if sends_world_pose
            else [
                "robot_pose",
                "human_pose",
                "reference_path",
                "success_state",
                "physical_hit",
            ]
        ),
        "world_pose_sent_to_policy": sends_world_pose,
        "world_goal_sent_to_policy": False,
        "human_pose_sent_to_policy": False,
        "reference_path_sent_to_policy": False,
        "collision_feedback_sent_to_policy": False,
        "safety_or_recovery_controller": False,
        "semantic_enabled": False,
        "semantic_visualization_source": "disabled_for_baseline_dashboard",
        "first_action": "idle_until_first_same-step_rgbd_is_available",
        "sim_step_contract": (
            "UnrealCv_base.step action/observation/pose; Track reward, target visibility, "
            "and Track done are bypassed because custom PointGoal metrics do not consume them"
        ),
        "rvo_avoidance": config.get("rvo_avoidance"),
        "rvo_avoidance_events": list(getattr(actors, "rvo_avoidance_events", [])),
        "robot_start": episode["robot"]["start"],
        "robot_yaw": episode["robot"].get("yaw"),
        "robot_goal": episode["robot"]["goal"],
        "reference_path_length_cm": calibrated_runner.reference_length_cm(episode),
        "pedestrian_count": len(pedestrians),
        "rejected_dynamic_agents": rejected,
        "spawned_dynamic_agents": actors,
        "dynamic_nav_events": nav_events,
        "sampled_navmesh_path": calibrated_runner.reference_points(episode),
        "metric_contract": metric_definition(args),
        "DCR": "pending_runtime_trajectory",
        "TCR": "pending_runtime_trajectory",
        "claim_boundary": (
            "qualitative visualization only; not benchmark evaluation"
            if getattr(args, "visualization_only", False)
            else "standardized external RGB-D PointGoal evaluation"
        ),
        "protocol_label": (
            "dynamic_flow_v2_2 qualitative"
            if getattr(args, "visualization_only", False)
            else metric_version(args)
        ),
        "scene_label": (
            f"dynamic {episode['difficulty']} scene"
            if getattr(args, "visualization_only", False)
            else f"{episode['difficulty']} scene"
        ),
    }


def is_indexed_release_episode(episode, root):
    """A v1.0 release binds the original episode to both tasks without rewriting its metadata."""
    from rac_navbench.dataset import Dataset
    data = Dataset(root)
    level = episode['difficulty'].removeprefix('dynamic_')
    if level not in ('moderate', 'high'):
        return False
    matches = [r for r in data.routes() if (r['map_id'], r['route_id']) ==
               (episode['map_id'], episode['route_id'])]
    if len(matches) != 1:
        return False
    refs = matches[0]['levels'][level]
    digest = object_sha256(episode)
    for kind in ('pointgoal', 'vln'):
        task = data.json(refs[kind])
        if (task['source_episode_id'] != episode['episode_id'] or task['episode_sha256'] != digest
                or task['task_type'] != ('sparse_route' if kind == 'vln' else 'pointgoal')):
            return False
    return True


def require_evaluation_episode(episode: dict[str, Any], args: argparse.Namespace) -> None:
    source = getattr(args, 'source_root', None)
    manifest = {}
    manifest_path = Path(source) / 'manifest.json' if source is not None else None
    if manifest_path and manifest_path.is_file():
        manifest = read_json(manifest_path)
        if (manifest.get('evaluation_scope') == 'formal'
                and not (manifest.get('runtime_accepted') is True
                         and manifest.get('ready_for_formal_start') is True)):
            raise ValueError('formal package is not approved for evaluation')
    if not getattr(args, "visualization_only", False):
        require_persistent_pedestrians(episode, max_steps=getattr(args, 'max_steps', None))
    validation = is_validation_package(args)
    if validation and episode.get('is_frozen') is not True:
        raise ValueError('validation requires a frozen episode')
    if ((is_dynamic_candidate_package(args) or (episode.get('schema_version') == 'racnav_social_activity_episode_v2'
                              and not episode.get('runtime_accepted') and not validation))
            and not getattr(args, 'visualization_only', False) and not is_candidate_evaluation(args)
            and not has_reviewed_lifecycle_receipt(episode, args)
            and not (manifest.get('schema') == 'rac_navbench_1_0'
                     and manifest.get('release_id') == 'RAC-NavBench-v1.0'
                     and manifest.get('evaluation_scope') == 'benchmark'
                     and is_indexed_release_episode(episode, source))):
        raise ValueError('dynamic candidates require candidate evaluation or --visualization-only')


def run_one(
    item: dict[str, Any],
    output_dir: Path,
    args: argparse.Namespace,
    adapter_module: Any,
    adapter_identity: dict[str, Any],
) -> dict[str, Any]:
    episode = item["episode"]
    teleop_bridge = os.environ.get("SOCIALNAV_TELEOP_BRIDGE") if args.method == "Human Teleoperation" else None

    def report_loading(phase):
        if teleop_bridge:
            write_json(Path(teleop_bridge).with_name("loading.json"), {"phase": phase})

    require_evaluation_episode(episode, args)
    prepare = getattr(adapter_module, 'prepare_episode', None)
    if callable(prepare):
        args._agent_task = prepare(episode, args)
    candidate_package = is_dynamic_candidate_package(args)
    episode_dir = output_dir / "episodes" / safe_name(
        f"{episode['map_id']}_{episode['difficulty']}_{episode['episode_id']}"
    )
    episode_dir.mkdir(parents=True, exist_ok=False)
    if getattr(args, '_agent_task', None) is not None:
        (episode_dir/'vln_task.json').write_text(json.dumps(args._agent_task, indent=2)+'\n')
    max_steps = resolved_episode_max_steps(episode, adapter_module, args)
    visualization_max_steps = getattr(args, "visualization_max_steps", None)
    if visualization_max_steps is not None:
        max_steps = min(max_steps, int(visualization_max_steps))
    sim = controller = recorder = viewer = spawner = None
    runner_result = "not_started"
    status = "runtime_error"
    error = None
    dynamic_runtime = None
    camera_readiness = None
    cleanup_errors: list[dict[str, str]] = []
    started = time.time()
    lifecycle_started = time.perf_counter()
    initialization_s = None
    early_stopper = calibrated_runner.EvaluationStuckEarlyStopper(
        enabled=EXTERNAL_POINTGOAL_STUCK_EARLY_STOP_ENABLED,
        window_steps=100,
        min_displacement_cm=50.0,
        min_goal_improvement_cm=50.0,
    )
    try:
        track_config = episode_setup.load_json(unrealzoo_package_root() / "envs" / "setting" / "Track" / f"{episode['map_id']}.json")
        config = calibrated_runner.build_runtime_config(
            track_config,
            episode,
            runner_args(episode["map_id"], args, max_steps=max_steps),
        )
        if teleop_bridge:
            config.setdefault('dynamic_navigation', {})['profile_teleop_steps'] = True
        if getattr(args, 'contact_stuck_early_stop', False):
            from rac_harness._runtime.unrealzoo.embodiment import WHEELED_BODIES
            profiles = {'unitree_go2': 'go2', 'unitree_g1': 'g1', **WHEELED_BODIES}
            if args.robot_type not in profiles:
                raise ValueError('Contact stuck termination requires a calibrated body')
            config['episode']['contact_stuck_body_profile'] = profiles[args.robot_type]
        config.setdefault("runtime", {}).update(
            getattr(args, "scene_runtime_settings", {}).get(episode["map_id"], {})
        )
        if candidate_package:
            config.setdefault('dynamic_navigation', {})['clock_policy'] = 'ue_motion_windows_v1'
        if episode.get("schema_version") == "racnav_social_activity_episode_v2":
            if getattr(args, "pedestrian_control_mode", None) not in (None, "scripted"):
                raise ValueError("v2 itineraries require their authored timed activity controller")
            config.setdefault("dynamic_navigation", {})["pedestrian_control_mode"] = "scripted"
            config["dynamic_navigation"]["clock_policy"] = "ue_motion_windows_v1"
        if config.get('dynamic_navigation', {}).get('clock_policy') == 'ue_motion_windows_v1':
            config['dynamic_navigation']['control_dt_s'] = .1
            dynamic_runtime = {
                'clock_policy': 'ue_motion_windows_v1', 'control_dt_s': .1,
                'initialization': 'canonical_navigation_t0_not_measured_preroll',
                'authored_pre_roll_s': episode.get('pre_roll_s', 0.),
                'executed_pre_roll_s': 0.,
            }
        if getattr(args, "pedestrian_control_mode", None):
            config.setdefault("dynamic_navigation", {})[
                "pedestrian_control_mode"
            ] = str(args.pedestrian_control_mode)
        proxy_robot_type = adapter_identity.get("proxy_robot_type")
        camera_profile = str(
            adapter_identity.get("camera_profile", "unrealzoo_embodiment_profile_v1")
        )
        from rac_harness.go2_drive import MODEL as GO2_BOX_MODEL
        from rac_harness._runtime.unrealzoo.robot_geometry import GO2_COMPACT_CAPSULE, GO2_COMPACT_CAPSULE_MODEL
        go2_collision = adapter_identity.get("go2_collision")
        go2_box = go2_collision == GO2_BOX_MODEL
        go2_compact_capsule = go2_collision == GO2_COMPACT_CAPSULE_MODEL
        proxy_camera = None
        if proxy_robot_type:
            if str(args.robot_type) != str(proxy_robot_type):
                raise ValueError(
                    f"runner/adapter robot type mismatch: {args.robot_type} vs {proxy_robot_type}"
                )
            proxy_camera = configure_proxy_camera(
                config,
                str(proxy_robot_type),
                int(episode.get("episode_seed", 0)),
                camera_profile=camera_profile, go2_box=go2_box, go2_compact_capsule=go2_compact_capsule,
            )
            # This camera is presentation-only and is never sent to the
            # policy. It follows one fixed pose directly behind and above the
            # robot; no shoulder offset, arm contraction, or side switching is
            # allowed.
            config["sensors"]["third_person"].update({
                "offset": list(X_NAVDP_PRESENTATION_CAMERA_OFFSET_CM),
                "rotation": list(X_NAVDP_PRESENTATION_CAMERA_ROTATION_DEG),
            })
        success_distance_cm = benchmark_success_distance_cm(episode)
        config["episode"]["success_distance"] = success_distance_cm
        config["episode"]["success_region"] = SUCCESS_REGION
        config["episode"]["success_height_tolerance_cm"] = 100.0
        config.setdefault("dynamic_navigation", {}).update(
            clock_policy="ue_motion_windows_v1", control_dt_s=0.1,
            unrealcv_batch_mode=getattr(args, "unrealcv_batch_mode", "legacy"),
            motion_window_step_mode=getattr(
                args, "motion_window_step_mode", "next_tick_pause_v1"),
        )
        if dynamic_runtime is not None:
            dynamic_runtime.update(
                unrealcv_batch_mode=config["dynamic_navigation"]["unrealcv_batch_mode"],
                motion_window_step_mode=config["dynamic_navigation"]["motion_window_step_mode"],
                consolidated_pause_boundary_readback=(
                    config["dynamic_navigation"]["unrealcv_batch_mode"]
                    == "explicit_vbatch"
                ),
            )
        config["episode"]["max_steps"] = max_steps
        config["robot"]["pointgoal_bootstrap"] = {
            "start_cm": list(episode["robot"]["start"][:3]),
            "yaw_deg": float(episode["robot"].get("yaw", episode["robot"].get("start_yaw", 0.))),
        }
        # X-NavDP/NavDP consume only RGB-D. Object-mask capture and semantic
        # colorization were still running on presentation steps even though
        # the standardized dashboard and metrics never consume them.
        config["sensors"]["first_person_semantic"] = False
        rgb_capture_profile = evaluation_rgb_profile(args.source_root, episode['map_id'])
        if rgb_capture_profile:
            config['sensors']['rgb_capture_profile'] = rgb_capture_profile
            config['sensors']['rgb_map_settings'] = map_rgb_settings(episode['map_id'])
        config["sensors"]["synchronized_multiview"] = (
            bool(rgb_capture_profile)
            or
            not bool(args.no_video)
            or bool(getattr(args, "policy", None))
            or getattr(args, "trajectory_controller", "official") == "shared_mpc_v1")
        config["sensors"].setdefault("local_topdown", {}).update({
            "enabled": not bool(args.no_video),
            "offset": list(LOCAL_TOPDOWN_CAMERA_OFFSET_CM),
            "pitch_deg": -90.0,
            "horizontal_fov_deg": LOCAL_TOPDOWN_CAMERA_HORIZONTAL_FOV_DEG,
            "robot_forward_up": True,
            "presentation_only": True,
            "sent_to_policy": False,
        })
        config["recording"]["save_video"] = not bool(args.no_video)
        # Persist the RGB views returned by the same synchronized Python capture
        # that provides metric depth.  This avoids the separate UnrealCV C++
        # recorder process, whose runtime user may not own the episode directory.
        config["recording"]["save_raw_frames"] = not bool(args.no_video) or bool(args.keep_captures)
        config["recording"]["save_depth_npy"] = not bool(args.no_video) or bool(args.keep_captures)
        config["recording"]["keep_intermediate_videos"] = False
        config["recording"]["output_dir"] = str(episode_dir)
        sim = ExternalPointGoalEnv(
            config,
            resolution=(640, 360),
            render_quality=3,
            offscreen=True,
            use_opengl=False,
            gpu_id=None,
            num_agents=2,
            sleep_time=int(args.sleep_time),
        )
        if proxy_camera:
            from rac_harness._runtime.unrealzoo.robot_geometry import prepare_geometry_endpoint
            prepare_geometry_endpoint(sim)
        sim.reset(seed=int(episode.get("episode_seed", 0)))
        report_loading("scene_setup")
        auxiliary_pawns = isolate_auxiliary_pawns(sim)
        camera_readiness = getattr(sim.api, 'camera_readiness', None)
        door_catalog_path = getattr(args, 'door_instance_catalog', None)
        door_policy_path = getattr(args, 'door_mesh_policy', None)
        if bool(door_catalog_path) != bool(door_policy_path):
            raise ValueError('An explicit scene door catalog requires its matching mesh policy')
        door_catalog = None
        if door_catalog_path:
            from rac_harness.scene_doors import _load_instance_catalog
            door_catalog = _load_instance_catalog(door_catalog_path, door_policy_path)
        door_preopen = prepare_scene_doors(
            sim.api.client, episode['map_id'], robot_name=sim.robot_name,
            binary_sha256=ue_binary_sha256(sim), episode=episode, output_dir=episode_dir,
            catalog=door_catalog, policy_path=door_policy_path,
            source_root=args.source_root,
            scene_navmesh=(Path(args.social_navmesh_root)/episode['map_id']
                           if getattr(args, 'social_navmesh_root', None) else None))
        if not door_preopen.get("door_open_command_success", False):
            raise RuntimeError(f"door_preopen_failed: {door_preopen}")
        if proxy_camera is not None:
            sim.api.set_cam_fov(
                int(sim.robot_cam_id), float(proxy_camera["horizontal_fov_deg"])
            )
        sim.set_robot_pose(episode["robot"]["start"], episode["robot"].get("yaw"))
        if proxy_camera is not None:
            from rac_harness._runtime.unrealzoo.embodiment import configure_actor_appearance

            robot_type = str(proxy_camera["embodiment"])
            appearance_id = int(config["robot"]["appearance_id"])
            # G1 initialization preserves the original capsule bottom while
            # scaling its Actor. Scaling here first would lose that floor.
            from rac_harness._runtime.unrealzoo.embodiment import WHEELED_BODIES
            from rac_harness._runtime.unrealzoo.robot_geometry import configure_go2_collision, validate_camera_inside_capsule, exclude_self_from_policy_camera
            from rac_harness.simulation.envs.navigation_pose import navigation_pose_calibration
            from rac_harness.robot_visuals import load_visual_profile, install_robot_visual, install_go2_box_skin
            wheel_body = robot_type in WHEELED_BODIES
            box_body = wheel_body or go2_box
            visual_profile = (load_visual_profile(args.source_root, robot_type, load_skin=not args.no_video)
                              if wheel_body or not args.no_video else None)
            geometry_calibration = {}
            camera_offset_scale = 1.0
            camera_target_actor_local_cm = None
            if go2_box:
                from rac_harness.go2_drive import EvaluationGo2Drive, CAMERA_CM
                pause_for_setup(sim.api.client)
                drive = EvaluationGo2Drive(sim, episode["robot"]["start"], sim.get_robot_pose()[4])
                camera_target_actor_local_cm = CAMERA_CM
                geometry_calibration = dict(contract=GO2_BOX_MODEL, dimensions_cm=drive.size.tolist(),
                                            center_height_cm=drive.center_height)
            elif wheel_body:
                if visual_profile is None or visual_profile["kind"] != WHEELED_BODIES[robot_type]:
                    raise ValueError(f"package does not declare the selected wheel body {robot_type}")
                from rac_harness.wheeled_drive import EvaluationWheelDrive
                pause_for_setup(sim.api.client)
                drive = EvaluationWheelDrive(sim, visual_profile, episode['robot']['start'], sim.get_robot_pose()[4], load_skin=not args.no_video)
                geometry_calibration = dict(contract="level_floor_swept_box_v1", dimensions_cm=drive.size.tolist(),
                    center_height_cm=drive.center_height, rolling_mode=WHEELED_BODIES[robot_type], skin_loaded=not args.no_video)
            elif robot_type == "unitree_go2":
                collision_geometry = configure_go2_collision(
                    sim, **(GO2_COMPACT_CAPSULE if go2_compact_capsule else {}))
                config["robot"]["navigation_pose_calibration"] = navigation_pose_calibration(collision_geometry["half_height_cm"])
                geometry_calibration["collision_geometry"] = collision_geometry
                camera_offset_scale = collision_geometry["camera_offset_scale"]
                camera_target_actor_local_cm = collision_geometry["policy_camera_offset_cm"]
                geometry_calibration["contract"] = go2_collision or "independent_go2_presentation_and_collision_v1"
                if go2_compact_capsule and getattr(args, "contact_stuck_early_stop", False):
                    config["episode"]["contact_stuck_capsule_cm"] = [
                        collision_geometry["radius_cm"], collision_geometry["half_height_cm"]]
            if box_body:
                sim.base_env.swept_box_drive = drive
                if getattr(args, "contact_stuck_early_stop", False):
                    config["episode"]["contact_stuck_dimensions_cm"] = drive.size.tolist()
                config["robot"]["navigation_pose_calibration"] = navigation_pose_calibration(
                    drive.center_height, wheel_box=wheel_body, ground_box=go2_box)
            camera_env = _EvaluationPolicyCameraEnv(sim)
            # reset() has already applied the appearance from the runtime config.
            # Preserve its verified scale while calibrating the rigid camera.
            camera_env._rac_applied_appearance_id = appearance_id
            runtime_calibration = configure_actor_appearance(
                camera_env, robot_type, camera_offset_scale=camera_offset_scale,
                camera_target_actor_local_cm=camera_target_actor_local_cm,
            )
            if robot_type == "unitree_g1":
                collision_geometry = runtime_calibration["collision_geometry"]
                from rac_harness.simulation.envs.navigation_pose import navigation_pose_calibration
                config["robot"]["navigation_pose_calibration"] = navigation_pose_calibration(
                    collision_geometry["half_height_cm"])
                geometry_calibration["collision_geometry"] = collision_geometry
                geometry_calibration["contract"] = "independent_g1_presentation_and_collision_v1"
            policy_camera = runtime_calibration["policy_camera"]
            config["robot"]["camera_offset"] = list(policy_camera["measured_actor_local_cm"])
            policy_camera["self_visibility"] = exclude_self_from_policy_camera(
                sim.api, policy_camera["camera_actor"], sim.robot_name)
            if args.no_video:
                from rac_harness.robot_visuals import VisualRig
                rig = VisualRig(sim.api.client)
                rig.call(sim.robot_name, "SetActorHiddenInGame", bNewHidden=True)
                if rig.prop(sim.robot_name, "bHidden") is not True:
                    raise RuntimeError("headless robot is still visible")
            if box_body:
                policy_camera["box_clearance_cm"] = drive.camera_clearance(policy_camera["measured_actor_local_cm"])
            else:
                policy_camera["capsule_clearance_cm"] = validate_camera_inside_capsule(
                    policy_camera["measured_actor_local_cm"], collision_geometry["radius_cm"], collision_geometry["half_height_cm"])
            sim._evaluation_policy_camera_env = camera_env
            sim.robot_cam_id = int(camera_env.cam_list[camera_env.protagonist_id])
            runtime_calibration["proxy_geometry"] = geometry_calibration
            proxy_camera["runtime_calibration"] = runtime_calibration
            proxy_camera["track_actor_relative_offset_cm"] = runtime_calibration[
                "policy_camera"
            ]["command_offset_cm"]
            proxy_camera["runtime_calibration_required"] = False
            runtime_calibration["presentation_skin_loaded"] = visual_profile is not None and not args.no_video
            if wheel_body and not args.no_video:
                runtime_calibration["robot_visuals"] = dict(
                    kind=visual_profile["kind"], wheels=sorted(drive.wheels), visual_collision="NoCollision",
                    config_sha256=visual_profile["config_sha256"])
            if not args.no_video and not wheel_body and visual_profile is not None:
                pause_for_setup(sim.api.client)
                visual_record = (install_go2_box_skin(sim, visual_profile, drive)
                                 if go2_box else install_robot_visual(sim, visual_profile))
                runtime_calibration["robot_visuals"] = visual_record
                from rac_harness._runtime.unrealzoo.policy_camera import refresh_policy_camera
                runtime_calibration["post_visual_camera_binding"] = refresh_policy_camera(camera_env)
                sim.robot_cam_id = int(camera_env.cam_list[camera_env.protagonist_id])
                config["robot"]["proxy_appearance"]["visual_profile"] = {
                    key: visual_profile[key] for key in ("version", "robot_type", "config_sha256")}
                from rac_harness._runtime.unrealzoo.robot_geometry import exclude_self_from_policy_camera
                runtime_calibration["policy_camera"]["self_visibility"] = exclude_self_from_policy_camera(
                    sim.api, runtime_calibration["policy_camera"]["camera_actor"], sim.robot_name)
        controller = EvaluatedController(lambda: adapter_module.build_controller(
            config, episode, args, episode_dir / "logs" / "adapter_trace.jsonl"
        ))
        controller.start()
        if float(getattr(controller, "observation_dt_s", .1)) < .1:
            # Six native ticks per public action, three per real RGB-D sample.
            config["dynamic_navigation"]["observation_native_fps"] = 60.
        camera = CameraManager(sim, config)
        pause_for_setup(sim.api.client)
        rgb_profiles = []
        def initialize_rgb(camera_ids):
            record = {}
            try:
                if rgb_capture_profile:
                    before = setup_world_time(sim)
                    policy_ids = [cid for cid in camera_ids if cid == int(sim.robot_cam_id)]
                    if not policy_ids:
                        return
                    record.update(initialize_release_rgb(sim.api.client, episode['map_id'], policy_ids,
                        profile=rgb_capture_profile,
                        rgb_profile=config['sensors']['rgb_map_settings'].get('rgb_profile')))
                    for cid in policy_ids:
                        for _ in range(3):
                            take_rgb = transient_mvrc_rgb if rgb_capture_profile == RELEASE_RGB_PROFILE else transient_histogram_rgb
                            # Initial shader and texture loads occur while the world is paused.
                            take_rgb(sim.api.client, cid, controlled_actor=sim.robot_name, timeout=180)
                    if abs(setup_world_time(sim)-before) > 1e-5:
                        raise RuntimeError('world advanced during 1.0 RGB setup')
                else:
                    apply_rgb_profile(sim.api.client, episode["map_id"], camera_ids,
                                      record=record, warmup_frames=24, clock_now=lambda: setup_world_time(sim))
            finally:
                rgb_profiles.append(record)
                write_json(episode_dir / "logs" / "rgb_capture_profiles.json",
                           {"profiles": rgb_profiles})
        initialize_rgb([int(sim.robot_cam_id)])
        startup_wait = getattr(args, 'startup_zero_motion_timeout_s', None)
        if startup_wait is not None:
            startup_record = startup_zero_motion_warmup(sim, episode, startup_wait)
            write_json(episode_dir / 'logs' / 'startup_zero_motion.json', startup_record)
        presentation_actors = {}
        if not args.no_video:
            third_camera_fov_deg = float(
                track_config.get("third_cam", {}).get("fov", 90.0)
            )
            config["sensors"]["third_person"][
                "horizontal_fov_deg"
            ] = third_camera_fov_deg
            spawn_free_camera = getattr(sim.api, "spawn_free_camera", None)
            presentation_camera_isolation = []

            def presentation_camera() -> tuple[int, str]:
                camera_id, isolation = spawn_presentation_camera(sim, spawn_free_camera)
                presentation_camera_isolation.append(isolation)
                sim.api.register_camera(camera_id)
                return camera_id, "spawned"

            third_cam_id, presentation_camera_mode = presentation_camera()
            local_topdown_cam_id, topdown_camera_mode = presentation_camera()
            # Spawning either sensor can reorder every numeric camera index.
            presentation_actors = {
                view: isolation["actor"]["name"]
                for view, isolation in zip(("third", "local_topdown"), presentation_camera_isolation)
            }
            binding = refresh_evaluation_cameras(sim, camera, proxy_camera, presentation_actors)
            third_cam_id = binding["presentation"]["third"]["camera_id"]
            local_topdown_cam_id = binding["presentation"]["local_topdown"]["camera_id"]
            try:
                sim.api.set_cam_fov(third_cam_id, third_camera_fov_deg)
            except Exception:
                pass
            try:
                sim.api.set_cam_fov(local_topdown_cam_id, LOCAL_TOPDOWN_CAMERA_HORIZONTAL_FOV_DEG)
            except Exception:
                pass
            topdown_image_path = episode_dir / "visualization" / "unreal_topdown.png"
            topdown_metadata_path = episode_dir / "visualization" / "unreal_topdown.json"
            route_points = (
                [episode["robot"]["start"]]
                + calibrated_runner.reference_points(episode)
                + [episode["robot"]["goal"]]
            )
            robot_pose = sim.get_robot_pose()
            camera._set_camera_pose(third_cam_id, *camera._third_person_pose(robot_pose))
            camera._set_camera_pose(local_topdown_cam_id, *camera._local_topdown_pose(robot_pose))
            initialize_rgb([third_cam_id, local_topdown_cam_id])
            try:
                unreal_topdown_map = camera.capture_route_topdown_map(
                    route_points,
                    topdown_image_path,
                    horizontal_fov_deg=third_camera_fov_deg,
                )
                unreal_topdown_map["image_relative_path"] = str(
                    topdown_image_path.relative_to(episode_dir)
                )
            except Exception as exc:
                unreal_topdown_map = {
                    "status": "capture_failed",
                    "error": str(exc),
                    "presentation_only": True,
                    "sent_to_policy": False,
                }
            write_json(topdown_metadata_path, unreal_topdown_map)
            write_json(
                episode_dir / "visualization" / "presentation_cameras.json",
                {
                    "third_camera_id": third_cam_id,
                    "third_camera_mode": presentation_camera_mode,
                    "local_topdown_camera_id": local_topdown_cam_id,
                    "local_topdown_camera_mode": topdown_camera_mode,
                    "robot_camera_id": int(getattr(sim, "robot_cam_id", 1)),
                    "new_camera_collision_isolation": presentation_camera_isolation,
                },
            )
        else:
            unreal_topdown_map = {
                "status": "disabled_no_video",
                "presentation_only": True,
                "sent_to_policy": False,
            }
        # Robot/pedestrian collisions can prevent an authored station arrival.
        # Preserve that interaction as an observation, not a runtime failure;
        # standalone pedestrian validation keeps the spawner's strict default.
        spawner = DynamicAgentSpawner(sim, config, activity_station_policy="record")
        pedestrians, rejected = episode_setup.filter_pedestrians(episode)
        if pedestrians:
            report_loading("pedestrians")
        pedestrian_spawn_setup = {}
        try:
            with running_world_for_pedestrian_spawn(sim.api.client, pedestrian_spawn_setup):
                actors = spawner.spawn_from_episode(pedestrians, episode=episode)
        finally:
            write_json(episode_dir / "logs" / "pedestrian_spawn_setup.json", pedestrian_spawn_setup)
        initial_pose_restoration = {}
        try:
            restore_spawned_actor_initial_poses(spawner, actors, initial_pose_restoration)
        finally:
            write_json(episode_dir / "logs" / "initial_pose_restoration.json", initial_pose_restoration)
        camera_binding = refresh_evaluation_cameras(sim, camera, proxy_camera, presentation_actors)
        write_json(episode_dir / "logs" / "post_spawn_camera_binding.json", camera_binding)
        peer_movement = configure_peer_movement(sim, actors)
        nav_events = spawner.start_episode_navigation()
        recorder = EpisodeRecorder(
            episode_dir,
            config,
            episode_id=0,
            overwrite=True,
            episode_dir=episode_dir,
        )
        metadata = metadata_base(
            item,
            args,
            adapter_identity,
            config,
            episode_dir,
            pedestrians,
            rejected,
            actors,
            nav_events,
            max_steps,
        )
        if adapter_identity.get('native_sensors'):
            metadata.update(task_type=adapter_identity['task_type'],
                task=adapter_identity['task_type']+' persistent navigation agent',
                sensor_resolution='per_view', native_sensors=adapter_identity['native_sensors'],
                online_policy_inputs=adapter_identity['online_policy_inputs'],
                local_pointgoal_sent_to_policy=adapter_identity['task_type']=='pointgoal')
        metadata["activity_presentation"] = {
            "implementation": "FrozenActivityReplay",
            "objects": spawner._presentation_objects,
        }
        metadata["door_preopen_enabled"] = bool(
            getattr(args, "preopen_doors", True)
        )
        metadata["door_preopen"] = door_preopen
        metadata["auxiliary_pawns"] = auxiliary_pawns
        metadata["navigation_pose_calibration"] = config["robot"].get("navigation_pose_calibration")
        metadata["pedestrian_peer_movement"] = peer_movement
        metadata["pedestrian_station_validation"] = {
            "policy": spawner.activity_station_policy,
            "tolerance_cm": float(config.get("dynamic_navigation", {}).get(
                "activity_station_tolerance_cm", 60.0
            )),
            "deviation_event": "timed_activity_station_deviation",
            "deviation_changes_runtime_validity": False,
            "authored_motion_and_world_clock_unchanged": True,
        }
        metadata["rgb_capture_profiles"] = rgb_profiles
        metadata["post_spawn_camera_binding"] = camera_binding
        metadata["rvo_avoidance_events"] = list(getattr(sim, "rvo_avoidance_events", [])) + [
            actor.get("rvo_avoidance")
            for actor in actors
            if actor.get("rvo_avoidance") is not None
        ]
        metadata["evaluation_only_stuck_early_stop"] = early_stopper.metadata()
        metadata['evaluation_contact_stuck'] = dict(
            enabled='contact_stuck_body_profile' in config['episode'],
            body_profile=config['episode'].get('contact_stuck_body_profile'),
            version='human_contact_stuck_5s_v1', window_s=5.,
            minimum_contact_fraction=.8, maximum_displacement_cm=50.)
        metadata["unreal_topdown_map"] = unreal_topdown_map
        recorder.start(metadata)
        bind_environment = getattr(controller, 'bind_environment', None)
        if callable(bind_environment):
            bind_environment(sim, camera, recorder)
        for event in nav_events:
            recorder.log_event({"step": 0, **event})
        viewer = Viewer2x2(enabled=False)
        runtime_episode = dict(episode)
        runtime_episode["source_run_id"] = f"{output_dir.name}/{episode_dir.name}"
        initialization_s = time.perf_counter() - lifecycle_started
        report_loading("first_frame")
        runner_result = run_episode(
            sim,
            config,
            controller,
            camera,
            spawner,
            actors,
            calibrated_runner.runner_episode(runtime_episode),
            recorder,
            viewer,
            record_every=int(getattr(args, "record_every", DEFAULT_PRESENTATION_RECORD_EVERY)),
            unpaced_fixed_tick=bool(getattr(args, "unpaced_fixed_tick", False)),
            preview_every=999999,
            agent_state_every=1,
            early_stop_checker=early_stopper if early_stopper.enabled else None,
            # Standardized SR uses one dataset-provided radius for every
            # baseline. Adapter-native arrival gates remain in debug traces but
            # do not change benchmark termination or metric denominators.
            success_gate=None,
            task_terminal=getattr(controller, 'task_terminal', None),
        )
        status = status_from_result(runner_result)
    except Exception as exc:
        error = str(exc)
        cleanup_errors.extend(getattr(exc, "ue_clock_cleanup_errors", []))
        runner_result = "exception"
        status = "algorithm_failure" if isinstance(exc, AlgorithmFailure) else "benchmark_invalid"
        (episode_dir / "exception.txt").write_text(
            "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-12000:],
            encoding="utf-8",
        )
    finally:
        cleanup_started = time.perf_counter()
        runtime_s = time.time() - started
        if recorder is not None:
            try:
                recorder.log_event(
                    {"event": "episode_end", "result": runner_result, "status": status}
                )
                recorder.finalize(
                    runner_result,
                    {
                        "status": status,
                        "runtime_s": runtime_s,
                        "runtime_error": error,
                        "evaluation_only_stuck_early_stop": early_stopper.metadata(),
                    },
                )
            except Exception as exc:
                cleanup_errors.append({"stage": "recorder", "error": str(exc)})
        if controller is not None:
            try:
                controller.stop()
            except Exception as exc:
                cleanup_errors.append({"stage": "controller", "error": str(exc)})
        if viewer is not None:
            try:
                viewer.close()
            except Exception as exc:
                cleanup_errors.append({"stage": "viewer", "error": str(exc)})
        if spawner is not None:
            try:
                spawner.cleanup_episode_presentation()
            except Exception as exc:
                cleanup_errors.append({"stage": "activity_presentation", "error": str(exc)})
        if sim is not None:
            try:
                ue_process = getattr(getattr(sim, "base_env", None), "ue_binary", None)
                ue_process = getattr(ue_process, "env", None)
                if ue_process is not None and ue_process.poll() is not None:
                    # UnrealCV's receive thread has already observed the remote
                    # disconnect. Avoid asking it to disconnect a second time.
                    sim.base_env.launched = False
                    sim.close()
                else:
                    sim.close()
            except Exception as exc:
                cleanup_errors.append({"stage": "sim", "error": str(exc)})
        if recorder is not None:
            try:
                recorder.close()
            except Exception as exc:
                cleanup_errors.append({"stage": "recorder_close", "error": str(exc)})

    score = getattr(adapter_module, 'score_episode', None) or (metrics.compute_metrics
        if metric_version(args) == metrics.VERSION else calibrated_runner.compute_metrics)
    row = score(
        episode,
        status,
        runner_result,
        episode_dir,
        time.time() - started,
        max_steps,
        error,
        social_navmesh_root=getattr(args, "social_navmesh_root", None),
        social_occupancy_root=getattr(args, "social_occupancy_root", None),
    )
    row.pop("attempt_index", None)
    if getattr(args, 'contact_stuck_early_stop', False):
        row['evaluation_termination_version'] = 'human_contact_stuck_5s_v1'
        row['contact_duration_censored'] = status == 'stuck_timeout'
    row.update(
        {
            "method": args.method,
            "run_kind": "qualitative_visualization" if getattr(args, "visualization_only", False) else evaluation_run_kind(args),
            "reportable": not getattr(args, "visualization_only", False) and evaluation_run_kind(args) == "formal",
            "evaluation_batch_signature": getattr(args, "evaluation_batch_signature", ""),
            "episode_input_sha256": object_sha256(episode),
            "robot_type": args.robot_type,
            "episode_index": int(item["episode_index"]),
            "episode_dir": str(episode_dir),
            "adapter_trace": str(episode_dir / "logs" / "adapter_trace.jsonl"),
            "cleanup_errors": cleanup_errors,
            "provenance": "standardized_rac_nav_unrealzoo_v3",
        }
    )
    if metric_version(args) == metrics.VERSION:
        write_json(episode_dir / 'metrics_release.json', row)
    metadata_path = episode_dir / "metadata.json"
    metadata = {}
    if metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            metadata = {}
    metadata.update(
        {
            "status": status,
            "runner_result": runner_result,
            "runtime_valid": row["runtime_valid"],
            "algorithm_valid": row["algorithm_valid"],
            "result_row": row,
            "cleanup_errors": cleanup_errors,
            "dynamic_runtime": dynamic_runtime,
            "camera_readiness": camera_readiness,
            "scene_runtime_settings": getattr(args, "scene_runtime_settings", {}).get(episode["map_id"], {}),
        }
    )
    metadata.setdefault("performance", {})["lifecycle"] = {
        "initialization_s": initialization_s,
        "cleanup_and_scoring_s": time.perf_counter() - cleanup_started,
        "total_s": time.perf_counter() - lifecycle_started,
    }
    write_json(metadata_path, metadata)
    return row


def run_with_retries(
    item: dict[str, Any],
    output_dir: Path,
    args: argparse.Namespace,
    adapter_module: Any,
    adapter_identity: dict[str, Any],
) -> dict[str, Any]:
    """Retry runtime failures while retaining every failed attempt directory."""
    retry_limit = int(getattr(args, "runtime_error_retries", 0))
    attempts: list[dict[str, Any]] = []
    selected: dict[str, Any] | None = None
    for attempt_index in range(retry_limit + 1):
        selected = run_one(
            item, output_dir, args, adapter_module, adapter_identity
        )
        selected["attempt_index"] = attempt_index
        attempts.append(
            {
                "attempt_index": attempt_index,
                "status": selected["status"],
                "episode_dir": selected["episode_dir"],
                "notes": selected.get("notes", ""),
            }
        )
        if selected["status"] != "benchmark_invalid" or attempt_index == retry_limit:
            break

        failed_dir = Path(selected["episode_dir"])
        archived_dir = failed_dir.with_name(
            f"{failed_dir.name}__attempt_{attempt_index:03d}_runtime_error"
        )
        failed_dir.rename(archived_dir)
        attempts[-1]["episode_dir"] = str(archived_dir)

    assert selected is not None
    selected["attempt_count"] = len(attempts)
    selected["runtime_retry_count"] = max(0, len(attempts) - 1)
    selected["attempt_statuses"] = [attempt["status"] for attempt in attempts]
    write_json(
        Path(selected["episode_dir"]).parent / f"{Path(selected['episode_dir']).name}__attempts.json",
        {"selection_policy": "first_non_runtime_error_else_last", "attempts": attempts},
    )
    return selected


def cleanup_capture_dirs(episode_dir: Path, *, keep_captures: bool) -> list[str]:
    """Remove raw capture inputs after dashboard rendering."""
    if keep_captures:
        return []
    removed = []
    for relative in (
        "cpp_recording",
        "cpp_recording_metadata",
        "frames/raw_depth",
        "frames/synchronized",
        "racnav_debug",
        "videos",
    ):
        target = episode_dir / relative
        if target.is_dir():
            shutil.rmtree(target)
            removed.append(relative)
    frames_root = episode_dir / "frames"
    if frames_root.is_dir() and not any(frames_root.iterdir()):
        frames_root.rmdir()
    return removed


def render_dashboard(row: dict[str, Any], output_dir: Path, args: argparse.Namespace) -> None:
    """Render the shared RGB/global-motion presentation and clean captures."""
    from rac_harness.navdp_presentation import (
        render_navdp_presentation as render_standard_dashboard,
    )

    episode_dir = Path(row["episode_dir"])
    visualization_dir = episode_dir / "visualization"
    output_video = visualization_dir / "dashboard.mp4"
    output_keyframe = visualization_dir / "dashboard_keyframe.png"
    work_dir = Path(tempfile.mkdtemp(prefix="racnav-dashboard-"))
    try:
        provenance = render_standard_dashboard(
            episode_dir,
            row,
            output_video,
            output_keyframe,
            work_dir,
            keep_work=False,
            max_video_frames=args.dashboard_max_frames,
        )
        removed = cleanup_capture_dirs(episode_dir, keep_captures=args.keep_captures)
        provenance["capture_cleanup"] = {
            "enabled": not args.keep_captures,
            "removed": removed,
        }
        provenance["output_video"] = str(output_video)
        provenance["output_keyframe"] = str(output_keyframe)
        provenance_path = visualization_dir / "render_provenance.json"
        write_json(provenance_path, provenance)
        row["dashboard_video"] = str(output_video)
        row["dashboard_keyframe"] = str(output_keyframe)
        row["dashboard_provenance"] = str(provenance_path)
        metadata_path = episode_dir / "metadata.json"
        metadata = read_json(metadata_path) if metadata_path.exists() else {}
        metadata["dashboard"] = provenance
        metadata["result_row"] = row
        write_json(metadata_path, metadata)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def finalize_dashboard_artifacts(
    row: dict[str, Any],
    output_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Render/clean one finished episode without holding up Unreal execution."""
    if bool(args.no_video):
        cleanup_capture_dirs(Path(row["episode_dir"]), keep_captures=args.keep_captures)
    elif as_bool(row.get("runtime_valid")):
        try:
            render_dashboard(row, output_dir, args)
        except Exception as exc:
            row["dashboard_error"] = str(exc)
            row["notes"] = "; ".join(
                value
                for value in (
                    str(row.get("notes", "")),
                    f"dashboard_error={exc}",
                )
                if value
            )
            write_json(
                Path(row["episode_dir"]) / "dashboard_error.json",
                {
                    "error": str(exc),
                    "captures_retained_for_dashboard_retry": True,
                },
            )
            # Navigation has completed, so keep synchronized captures for an
            # offline dashboard render without rerunning the episode.
    return row


def numeric_mean(rows: list[dict[str, Any]], field: str) -> float | None:
    values = []
    for row in rows:
        value = row.get(field)
        if value in (None, ""):
            continue
        try:
            values.append(float(value))
        except (TypeError, ValueError):
            continue
    return None if not values else sum(values) / len(values)


def aggregate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result = aggregate_metrics(rows, "overall", lambda row: True)
    valid = [row for row in rows if validate_result(row)]
    dynamic = [row for row in valid if int(row.get("ped_count", 0)) > 0]
    collision = [row for row in valid if as_bool(row.get("physical_collision_valid"))]
    result.update(valid_n=len(valid), runtime_invalid_n=len(rows)-len(valid),
        runtime_retry_count=sum(int(row.get("runtime_retry_count") or 0) for row in rows),
        mean_steps=numeric_mean(valid, "steps"), safety_valid_n=len(dynamic),
        mean_PSC=numeric_mean(dynamic, "PSC"),
        HCR_count=sum(int(row["HCR"]) for row in dynamic),
        physical_collision_valid_n=len(collision),
        physical_collision_episode_rate=numeric_mean(collision, "physical_collision_episode"),
        status_distribution=dict(Counter(row["status"] for row in rows)))
    return result


def build_summary(rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    groups = {}
    for map_id in args.maps:
        for difficulty in args.difficulties:
            key = f"{map_id}/{difficulty}"
            groups[key] = aggregate_rows(
                [
                    row
                    for row in rows
                    if row.get("map") == map_id and row.get("difficulty") == difficulty
                ]
            )
    maps = {
        map_id: aggregate_rows([row for row in rows if row.get("map") == map_id])
        for map_id in args.maps
    }
    visualization_only = bool(getattr(args, "visualization_only", False))
    summary = {
        "schema_version": "rac_nav_unrealzoo_summary_v3",
        "metric_contract_version": metric_version(args),
        "method": args.method,
        "robot_type": args.robot_type,
        "run_kind": (
            "qualitative_visualization"
            if visualization_only
            else evaluation_run_kind(args)
        ),
        "metric_contract": metric_definition(args),
        "task_type": rows[0].get("task_type") if rows else None,
        "groups": groups,
        "maps": maps,
        "overall": aggregate_rows(rows),
        "claim_boundary": (
            "qualitative visualization only; not benchmark evaluation"
            if visualization_only
            else "debug smoke only; step-capped metrics are not formal results"
            if getattr(args, "max_steps", None) is not None
            else "development routes only"
            if evaluation_run_kind(args) == "development"
            else "candidate evaluation only; not formal benchmark results"
            if is_candidate_evaluation(args)
            else (
                "adapter/runtime contract canary only"
                if args.canary
                else "complete only for the selected maps and difficulties"
            )
        ),
    }
    reportable = not visualization_only and evaluation_run_kind(args) == "formal"
    for value in [summary["overall"], *summary["groups"].values(), *summary["maps"].values()]:
        value["reportable"] = bool(value.get("reportable")) and reportable
    summary["reportable"] = reportable and bool(summary["overall"]["reportable"])
    return summary


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    for row in rows:
        reject_legacy_metrics(row)
    fields = [
        field for field in calibrated_runner.RESULT_FIELDS
        if field != "attempt_index"
    ]
    if any(r.get('metric_contract_version') == metrics.VERSION for r in rows):
        fields = [f for f in fields if f != 'Ref-SPL']
        fields += [f for f in metrics.EXTRA_FIELDS if f not in fields]
    for extra in (
        "method",
        "robot_type",
        "episode_index",
        "episode_dir",
        "adapter_trace",
        "attempt_count",
        "runtime_retry_count",
        "attempt_statuses",
        "cleanup_errors",
        "dashboard_video",
        "dashboard_keyframe",
        "dashboard_provenance",
        "dashboard_error",
    ):
        if extra not in fields:
            fields.append(extra)
    temporary = path.with_name(path.name + ".writing")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            payload = dict(row)
            payload["attempt_statuses"] = json.dumps(
                payload.get("attempt_statuses", []), sort_keys=True
            )
            payload["cleanup_errors"] = json.dumps(payload.get("cleanup_errors", []), sort_keys=True)
            for field in fields:
                if isinstance(payload.get(field), (dict, list)):
                    payload[field] = json.dumps(payload[field], allow_nan=False)
            writer.writerow(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def write_report(path: Path, summary: dict[str, Any]) -> None:
    if summary['metric_contract_version'] == metrics.VERSION:
        labels = ['Latency (s)' if k == 'Latency' else k for k in metrics.REPORT_METRICS]
        lines = [f"# {summary['method']} evaluation", '',
                 '| Group | Valid | ' + ' | '.join(labels) + ' |',
                 '|---|---:|' + '---:|' * len(labels)]
        for name, group in summary['groups'].items():
            scores = metrics.report_values(group)
            values = ['N/A' if scores[k] is None else f'{float(scores[k]):.4f}' for k in metrics.REPORT_METRICS]
            lines.append(f"| {name} | {group['valid_n']}/{group['episodes']} | " + ' | '.join(values) + ' |')
        lines += ['', 'SR measures completion. Read publication_metrics for this table. Raw v1.0 SR means Strict-SafeSR.',
                  'SPL uses the calibrated expert reference. Auxiliary and multi-threshold diagnostics are in eval_summary.json.',
                  'Missing latency is N/A; measured simulation duration is separate.', f"Claim boundary: {summary['claim_boundary']}"]
        path.write_text('\n'.join(lines)+'\n', encoding='utf-8')
        return
    def percentage(value):
        if value is None:
            return "pending"
        if isinstance(value, str):
            return "–"
        return f"{100*float(value):.2f}%"
    lines = [
        f"# {summary['method']} UnrealZoo evaluation",
        "",
        "| Group | Valid | SR ↑ | RC ↑ | SPL† ↑ | NCT ↓ | HCR ↓ | DCR ↑ | TCR ↑ |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, group in summary["groups"].items():
        lines.append(
            f"| {name} | {group['valid_n']}/{group['episodes']} | "
            + " | ".join(percentage(group[key]) for key in PRIMARY_METRICS) + " |"
        )
    lines.extend(["", "SPL† uses the calibrated expert reference; NCT is percent of the public step budget, not seconds.",
                  "Null scores indicate unresolved infrastructure failures; Static HCR is N/A.",
                  f"Claim boundary: {summary['claim_boundary']}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def startup_zero_motion_warmup(sim, episode, timeout_s):
    """Prewarm a static diagnostic scene without changing the episode step budget."""
    if episode.get('difficulty') != 'static':
        raise ValueError('startup zero-motion warmup is restricted to static diagnostics')
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError('startup zero-motion timeout must be finite and positive')
    from rac_harness.simulation.envs.dynamic_clock import UEMotionClock
    started = time.perf_counter()
    physical_pose = list(sim.get_robot_pose())
    if len(physical_pose) != 6 or not all(math.isfinite(float(x)) for x in physical_pose):
        raise ValueError('startup requires a measured six-dimensional physical robot pose')
    if getattr(getattr(sim, 'base_env', None), 'swept_box_drive', None) is None:
        sim.api.set_move_bp(sim.robot_name, [0., 0.])
    with UEMotionClock(sim.api.client, sim.robot_name, step_wall_timeout_s=timeout_s) as clock:
        clock.advance(.1)
        record = dict(requested_s=.1, actual_s=clock.last_motion_dt, ticks=clock.last_world_ticks,
                      wall_timeout_s=timeout_s, wall_elapsed_s=time.perf_counter()-started)
    sim.set_robot_pose(physical_pose[:3], physical_pose[4])
    record['physical_pose_before'] = physical_pose
    record['physical_pose_after'] = list(sim.get_robot_pose())
    after = record['physical_pose_after']
    if (len(after) != 6 or not all(math.isfinite(float(x)) for x in after)
            or any(abs(float(after[i])-float(physical_pose[i])) > 2. for i in range(3))
            or abs((float(after[4])-float(physical_pose[4])+180.) % 360.-180.) > 2.):
        raise RuntimeError('startup warmup could not restore the measured physical pose')
    return record


def parse_args() -> tuple[argparse.Namespace, Any]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter-module", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--server-port", type=int, required=True)
    parser.add_argument(
        "--server-timeout-s", type=float, default=DEFAULT_SERVER_TIMEOUT_S
    )
    parser.add_argument(
        "--robot-type",
        choices=("dingo", "unitree_g1", "unitree_go2", "unitree_go2w", "dingo_o"),
        default="unitree_go2",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, default=SOURCE_ROOT)
    parser.add_argument("--social-navmesh-root", type=Path)
    parser.add_argument("--social-occupancy-root", type=Path)
    parser.add_argument("--maps", nargs="+", default=None)
    parser.add_argument(
        "--difficulties", nargs="+", choices=DIFFICULTIES, default=list(DIFFICULTIES)
    )
    parser.add_argument("--episode-index", type=int, default=None)
    parser.add_argument("--episodes-per-map", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--canary", action="store_true")
    parser.add_argument("--runtime-error-retries", type=int, default=2)
    parser.add_argument(
        "--unrealcv-batch-mode",
        choices=("legacy", "explicit_vbatch"),
        default="legacy",
        help="opt into UE-side vbatch for controls and paused-boundary readback",
    )
    parser.add_argument(
        "--motion-window-step-mode",
        choices=("next_tick_pause_v1", "single_timer_pause_v1"),
        default="next_tick_pause_v1",
        help="select per-tick callbacks or the verified single engine timer",
    )
    parser.add_argument("--trajectory-controller", choices=("official", "shared_mpc_v1", "xnavdp_feedback_v1"), default="official")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument('--contact-stuck-early-stop', action='store_true',
                        help='fail after 5 simulation seconds of sustained human contact with little motion')
    parser.add_argument(
        "--sleep-time", type=int, default=DEFAULT_EPISODE_STARTUP_SLEEP_S
    )
    parser.add_argument('--startup-zero-motion-timeout-s', type=float, default=None,
                        help='For static diagnostics only: prewarm once with 0.1 s zero input and this wall timeout')
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--keep-captures", action="store_true")
    parser.add_argument(
        "--pedestrian-control-mode",
        choices=("navmesh", "scripted"),
        default=None,
        help="optional dynamic visualization override",
    )
    parser.add_argument(
        "--visualization-only",
        action="store_true",
        help="mark output as qualitative visualization rather than formal evaluation",
    )
    parser.add_argument("--visualization-max-steps", type=int, default=None)
    parser.add_argument(
        "--preopen-doors",
        action="store_true",
        default=True,
        help="pre-open configured interactive doors before rollout (mandatory)",
    )
    parser.add_argument("--door-preopen-settle-s", type=float, default=0.15)
    parser.add_argument('--door-instance-catalog', type=Path,
                        help='Prepared build-bound door instances for explicit diagnostic maps')
    parser.add_argument('--door-mesh-policy', type=Path,
                        help='Matching mesh policy for the explicit door instance catalog')
    parser.add_argument(
        "--dashboard-max-frames", type=int, default=DEFAULT_DASHBOARD_MAX_FRAMES
    )
    parser.add_argument(
        "--record-every", type=int, default=DEFAULT_PRESENTATION_RECORD_EVERY,
        help="Record presentation multiview/depth every N policy steps",
    )
    parser.add_argument(
        "--unpaced-fixed-tick", action="store_true",
        help="remove engine frame waiting after calibrating the native tick",
    )
    parser.add_argument(
        "--resume-existing-artifact",
        action="store_true",
        help="continue the frozen task suffix in an existing output directory",
    )
    args = parser.parse_args()
    if args.contact_stuck_early_stop and args.robot_type == 'dingo':
        parser.error('--contact-stuck-early-stop requires a 1.0 body with calibrated collision geometry')
    if args.seed != 0:
        parser.error("the standardized benchmark requires seed=0")
    if not 0 <= args.runtime_error_retries <= 2:
        parser.error("runtime-error-retries must be in [0, 2]")
    args.source_root = resolve_recording_path(args.source_root).resolve()
    if args.maps is None:
        args.maps = discover_maps(args.source_root, args.difficulties[0])
    if not args.maps:
        parser.error(f"no episode maps found under {args.source_root}")
    if args.episodes_per_map is not None and args.episodes_per_map < 1:
        parser.error("episodes-per-map must be positive")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("max-steps must be positive")
    if args.visualization_max_steps is not None and args.visualization_max_steps < 1:
        parser.error("visualization-max-steps must be positive")
    if args.record_every < 1:
        parser.error("record-every must be positive")
    if args.num_shards < 1:
        parser.error("num-shards must be positive")
    if not 0 <= args.shard_index < args.num_shards:
        parser.error("shard-index must be in [0, num-shards)")
    add_algorithm_source()
    adapter_module = importlib.import_module(args.adapter_module)
    return args, adapter_module


def is_launcher_bootstrap_namespace(output_dir: Path) -> bool:
    """Accept only eval.sh's log and disposable in-tree runtime workspace."""
    if not output_dir.is_dir():
        return False
    for entry in output_dir.iterdir():
        if entry.name == "evaluation.log" and entry.is_file():
            continue
        if entry.name.startswith(".runtime_") and entry.is_dir():
            continue
        return False
    return True


def flush_pending_and_validate_runtime(row, pending_render, commit_row):
    """Commit the previous valid prefix, but never commit a runtime fault.

    Algorithm failures remain scored outcomes and are not retried. The failed
    runtime attempt's metadata remains for episode-level resume on restart.
    """
    if pending_render is not None:
        commit_row(pending_render.result())
    if not as_bool(row.get("runtime_valid")):
        raise RuntimeError(
            "episode runtime invalid; preserved attempt requires resume: "
            + str(row.get("episode_id")))
    if not validate_result(row):
        raise RuntimeError("episode runtime outcome is invalid; resume required")


def recover_completed_results(output_dir, selection, signature, *, finalize=None):
    """Recover only fully bound valid results; preserve unfinished attempts.

    This runs after manifest/checkpoint/config validation, before any UE launch.
    CSV is a committed prefix. Completed metadata can repair a missing commit;
    an incomplete or runtime-invalid uncommitted episode is archived for retry.
    """
    output_dir = Path(output_dir)
    csv_path = output_dir / "results.csv"
    csv_rows, malformed_csv = [], False
    if csv_path.exists():
        text = csv_path.read_text(encoding="utf-8")
        try:
            csv_rows = list(csv.DictReader(text.splitlines()))
        except csv.Error:
            malformed_csv = True
        if text and not text.endswith("\n"):
            malformed_csv = True
            # Never trust a record interrupted mid-write, even if csv parses it.
            csv_rows = list(csv.DictReader(text[:text.rfind("\n")+1].splitlines()))
        if any(None in row or any(v is None for v in row.values()) for row in csv_rows):
            malformed_csv = True
            csv_rows = []
    if len(csv_rows) > len(selection):
        raise RuntimeError("resume CSV has excess/duplicate tasks")

    def validate_identity(row, item):
        episode = item["episode"]
        expected = {"episode_id": episode["episode_id"], "map": episode["map_id"],
                    "difficulty": episode["difficulty"],
                    "evaluation_batch_signature": signature,
                    "episode_input_sha256": object_sha256(episode)}
        if any(str(row.get(k)) != str(v) for k, v in expected.items()):
            raise RuntimeError("resume result task/input/execution binding differs")

    def validate_complete(row, item):
        validate_identity(row, item)
        if not as_bool(row.get("runtime_valid")) or not as_bool(row.get("algorithm_valid")):
            raise RuntimeError("resume committed result is runtime/algorithm invalid")
        if not validate_result(row):
            raise RuntimeError("resume result metrics are invalid")
        steps, budget = int(row["steps"]), int(row["max_steps"])
        if budget != int(item["max_steps"]) or not 0 <= steps <= budget:
            raise RuntimeError("resume result native budget differs")
        if row["status"] == "timeout" and steps != budget:
            raise RuntimeError("resume timeout did not complete native budget")
        if row["status"] not in ALGORITHM_FAILURES | {"success"}:
            raise RuntimeError("resume result is not a completed algorithm outcome")

    for item, row in zip(selection, csv_rows):
        validate_complete(row, item)
    recovered, archive = [], []
    gap = False
    for ordinal, item in enumerate(selection):
        episode = item["episode"]
        directory = output_dir / "episodes" / safe_name(
            f"{episode['map_id']}_{episode['difficulty']}_{episode['episode_id']}")
        metadata_path = directory / "metadata.json"
        metadata = None
        if metadata_path.exists():
            try:
                metadata = read_json(metadata_path)
            except (json.JSONDecodeError, UnicodeDecodeError):
                pass
        row = (metadata or {}).get("result_row")
        if row is not None and all(k in row for k in ("episode_id", "map", "difficulty", "evaluation_batch_signature", "episode_input_sha256")):
            validate_identity(row, item)
        elif row is not None:
            row = None
        complete = bool(row and all(k in metadata for k in ("status", "runtime_valid", "algorithm_valid"))
                        and as_bool(row.get("runtime_valid"))
                        and as_bool(row.get("algorithm_valid"))
                        and not (metadata or {}).get("cleanup_errors"))
        if complete:
            validate_complete(row, item)
            if str(metadata.get("status")) != row["status"] or not as_bool(metadata.get("runtime_valid")) or not as_bool(metadata.get("algorithm_valid")):
                raise RuntimeError("resume completed metadata/result status differs")
            if Path(row.get("episode_dir", "")).resolve() != directory.resolve():
                raise RuntimeError("resume metadata episode directory differs")
            if gap:
                raise RuntimeError("resume completed metadata is not a task prefix")
            if ordinal < len(csv_rows):
                committed = csv_rows[ordinal]
                for key in ("status", "steps", "max_steps", *(metrics.PRIMARY_METRICS if row.get("metric_contract_version") == metrics.VERSION else PRIMARY_METRICS)):
                    if str(committed.get(key)) != str(row.get(key)):
                        raise RuntimeError("resume CSV/metadata result differs: " + key)
            recovered.append(dict(row))
        else:
            if ordinal < len(csv_rows):
                raise RuntimeError("resume committed CSV lacks complete valid metadata")
            gap = True
            if directory.exists():
                archive.append(directory)
    # Validate every committed/completed record before mutating recovery output.
    for directory in archive:
        attempt = 1
        while directory.with_name(directory.name + f"__resume_attempt_{attempt:03d}").exists():
            attempt += 1
        destination = directory.with_name(directory.name + f"__resume_attempt_{attempt:03d}")
        directory.rename(destination)
        append_jsonl(output_dir / "resume_events.jsonl", {
            "event": "incomplete_episode_preserved", "episode_dir": str(destination),
            "retry_episode_dir": str(directory)})
    if malformed_csv:
        attempt = 1
        while csv_path.with_name(f"results__resume_partial_{attempt:03d}.csv").exists():
            attempt += 1
        csv_path.rename(csv_path.with_name(f"results__resume_partial_{attempt:03d}.csv"))
    if finalize is not None:
        recovered = [finalize(row) if i >= len(csv_rows) and not row.get("dashboard_video") else row
                     for i, row in enumerate(recovered)]
    write_csv(csv_path, recovered)
    return recovered


def _run(args: argparse.Namespace, adapter_module: Any) -> int:
    """Run one fully resolved evaluation configuration.

    Public CLIs resolve user-facing selection semantics before entering this
    function. Keeping execution independent from ``sys.argv`` prevents nested
    parsers from silently applying different defaults.
    """
    args.source_root = resolve_recording_path(args.source_root)
    args.metric_contract_version = metric_version(args)
    if args.metric_contract_version not in (calibrated_runner.METRIC_CONTRACT_VERSION, metrics.VERSION):
        raise ValueError('unsupported evaluation metric version')
    occupancy_source = getattr(args, "social_occupancy_root", None)
    if occupancy_source is None:
        package_manifest = read_json(args.source_root / "manifest.json")
        occupancy_source = package_manifest.get("social_occupancy")
        if occupancy_source is None:
            raise ValueError("evaluation package must declare released social_occupancy")
        occupancy_source = Path(occupancy_source)
        if not occupancy_source.is_absolute():
            occupancy_source = args.source_root / occupancy_source
    args.social_occupancy_root = resolve_recording_path(occupancy_source)
    install_unrealcv_timeout(UNREALCV_REQUEST_TIMEOUT_S)
    if getattr(args, "social_navmesh_root", None) is None:
        source_manifest = args.source_root / "manifest.json"
        spatial_source = read_json(source_manifest).get("social_navmesh_root") if source_manifest.exists() else None
        args.social_navmesh_root = args.source_root / (spatial_source or 'navmesh')
    args.social_navmesh_root = resolve_recording_path(args.social_navmesh_root)
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and not args.resume_existing_artifact:
        if not is_launcher_bootstrap_namespace(output_dir):
            raise SystemExit(f"refusing to overwrite evaluation namespace: {output_dir}")
    output_dir.mkdir(
        parents=True,
        exist_ok=args.resume_existing_artifact or output_dir.exists(),
    )
    selection = load_selection(args)
    args.scene_runtime_settings, args.scene_runtime_sha256 = load_scene_runtime(args.source_root)
    args.door_instance_catalog, args.door_mesh_policy = resolve_door_paths(
        args.source_root, getattr(args, 'door_instance_catalog', None), getattr(args, 'door_mesh_policy', None))
    adapter_identity = adapter_module.adapter_identity(args)
    if adapter_identity.get("proxy_robot_type") == "unitree_go2":
        from rac_harness.go2_drive import MODEL as GO2_BOX_MODEL
        manifest_path = args.source_root / "manifest.json"
        body = read_json(manifest_path).get("go2_collision") if manifest_path.is_file() else None
        from rac_harness._runtime.unrealzoo.robot_geometry import GO2_COMPACT_CAPSULE_MODEL
        if body == GO2_BOX_MODEL:
            adapter_identity["go2_collision"] = body
            adapter_identity["unreal_physical_agent"] = "UE ground-following Go2 swept box"
        elif body == GO2_COMPACT_CAPSULE_MODEL:
            adapter_identity["go2_collision"] = body
            adapter_identity["unreal_physical_agent"] = "UE Go2 Character with a 48 cm capsule"

    adapter_identity.setdefault("adapter_sha256", sha256_file(Path(adapter_module.__file__)))
    binding = batch_binding(args, adapter_identity, REPOSITORY_ROOT)
    if getattr(args, 'contact_stuck_early_stop', False):
        binding['definition']['evaluation_termination_version'] = 'human_contact_stuck_5s_v1'
    if getattr(args, 'startup_zero_motion_timeout_s', None) is not None:
        binding['definition']['startup_zero_motion_timeout_s'] = args.startup_zero_motion_timeout_s
    if getattr(args, 'door_instance_catalog', None):
        if not getattr(args, 'door_mesh_policy', None):
            raise ValueError('an explicit door catalog requires its matching mesh policy')
        binding['definition']['door_instance_catalog_sha256'] = sha256_file(args.door_instance_catalog)
        binding['definition']['door_mesh_policy_sha256'] = sha256_file(args.door_mesh_policy)
    binding['signature'] = object_sha256(binding['definition'])
    args.evaluation_batch_signature = binding["signature"]
    server_reproducibility = adapter_module.validate_server(args)
    task_manifest = {
        "schema_version": "rac_nav_unrealzoo_selection_v3",
        "metric_contract_version": metric_version(args),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "method": args.method,
        "robot_type": args.robot_type,
        "seed": args.seed,
        "source_root": str(args.source_root),
        "source_manifest_sha256": sha256_file(args.source_root / "manifest.json"),
        "evaluation_batch_signature": binding["signature"],
        "selection_inventory": args.selection_inventory,
        "run_kind": evaluation_run_kind(args),
        "shard": {
            "index": args.shard_index,
            "count": args.num_shards,
            "strategy": "greedy_reference_length_balance",
        },
        "maps": args.maps,
        "difficulties": args.difficulties,
        "tasks": [
            {
                "map_id": item["map_id"],
                "difficulty": item["difficulty"],
                "episode_index": item["episode_index"],
                "episode_id": item["episode"]["episode_id"],
                **episode_analysis_fields(item["episode"]),
                "episode_input_sha256": object_sha256(item["episode"]),
                "episode_seed": item["episode"].get("episode_seed"),
                "expected_humans": len(episode_setup.filter_pedestrians(item["episode"])[0]),
                "reference_path_length_cm": calibrated_runner.reference_length_cm(
                    item["episode"]
                ),
                "max_steps": resolved_episode_max_steps(
                    item["episode"], adapter_module, args
                ),
            }
            for item in selection
        ],
    }
    method_manifest = {
            "schema_version": "rac_nav_unrealzoo_method_v3",
            "metric_contract_version": metric_version(args),
            "method": args.method,
            "execution_binding": binding,
            "adapter": adapter_identity,
            "server_reproducibility": server_reproducibility,
            "scene_runtime_settings": args.scene_runtime_settings,
            "runner_path": str(Path(__file__).resolve()),
            "runner_sha256": sha256_file(Path(__file__).resolve()),
            "runner_git": git_identity(Path(__file__)),
            "adapter_git": git_identity(Path(adapter_module.__file__)),
            "racnav_git": git_identity(REPOSITORY_ROOT),
            "unrealzoo_git": git_identity(unrealzoo_package_root().parent),
            "protocol": {
                "resolution": [640, 360],
                "proxy_robot_type": adapter_identity.get("proxy_robot_type"),
                "unreal_physical_agent": adapter_identity.get("unreal_physical_agent"),
                "unreal_visual_appearance": adapter_identity.get(
                    "unreal_visual_appearance"
                ),
                "render_quality": 3,
                "success_distance_contract": SUCCESS_REGION,
                "success_height_tolerance_cm": 100.0,
                "metric_contract": metric_definition(args),
                "selected_success_distances_cm": sorted({
                    benchmark_success_distance_cm(item["episode"])
                    for item in selection
                }),
                "adapter_native_success_gate_used": False,
                "max_steps": {
                    "nominal_by_map": MAP_MAX_STEPS,
                    "nominal_default": 500,
                    "contract": "shared_reference_path_adaptive_v1",
                    "path_budget_multiplier": BENCHMARK_PATH_BUDGET_MULTIPLIER,
                    "max_travel_cm_per_step": BENCHMARK_MAX_TRAVEL_CM_PER_STEP,
                    "debug_cap": getattr(args, "max_steps", None),
                },
                "agent_state_every": 1,
                "unrealcv_batch_mode": getattr(args, "unrealcv_batch_mode", "legacy"),
                "motion_window_step_mode": getattr(
                    args, "motion_window_step_mode", "next_tick_pause_v1"),
                "policy_rgbd_capture": (
                    "synchronized_on_async_planner_demand; intermediate_"
                    "frames_not_consumed_by_policy_are_not_captured"
                ),
                "rvo_avoidance": "disable_all",
                "door_preopen": "runtime_removal_for_registered_maps_else_configured_preopen",
                "door_preopen_settle_s": float(
                    getattr(args, "door_preopen_settle_s", 0.15)
                ),
                "runtime_error_retries": int(
                    getattr(args, "runtime_error_retries", 0)
                ),
                "episode_runtime_retry": False,
                "rgbd_capture_max_attempts": 3,
                "artifact_layout": "single_directory_v2",
                "launcher_runtime_workspace": "ephemeral_removed_on_process_exit",
                "evaluation_log": "evaluation.log",
                "raw_capture_retention": (
                    "retained_by_keep_captures"
                    if args.keep_captures
                    else "removed_after_dashboard_render"
                ),
                "dashboard_video": not args.no_video,
                "dashboard_render_execution": (
                    "single_background_cpu_worker_overlapped_with_next_episode"
                ),
                "dashboard_layout": DASHBOARD_LAYOUT,
                "dashboard_panels": list(DASHBOARD_PANELS),
                "semantic_visualization": "disabled",
                "primary_metrics": list(primary_metrics_for(args)),
                "sim_step_contract": "UnrealCv_base.step_without_unrelated_Track_reward_visibility",
                "physical_collision": {
                    "command": "vbp <robot_name> get_hit",
                    "sampling": "once_immediately_after_each_control_step_no_retry",
                    "response_formats": "UE5.6 Hit JSON and legacy boolean/0/1",
                    "event_release_clear_steps": calibrated_runner.PHYSICAL_COLLISION_RELEASE_STEPS,
                    "sent_to_policy": False,
                },
                "DCR_TCR": (
                    f"social_navmesh_root={args.social_navmesh_root}"
                    if args.social_navmesh_root is not None
                    else "missing_social_navmesh_data_error"
                ),
            },
        }
    if args.resume_existing_artifact:
        existing_task_manifest = read_json(output_dir / "task_selection_manifest.json")
        if existing_task_manifest.get("metric_contract_version") != metric_version(args):
            raise RuntimeError(
                "resume metric contract differs from the current evaluator; start a new output directory"
            )
        expected_keys = [
            (
                task["map_id"],
                task["difficulty"],
                task["episode_id"],
                task["max_steps"],
            )
            for task in task_manifest["tasks"]
        ]
        existing_keys = [
            (
                task["map_id"],
                task["difficulty"],
                task["episode_id"],
                task.get("max_steps"),
            )
            for task in existing_task_manifest.get("tasks", [])
        ]
        if existing_keys != expected_keys:
            raise RuntimeError("resume task selection differs from the frozen artifact manifest")
        if existing_task_manifest.get("robot_type", "dingo") != args.robot_type:
            raise RuntimeError("resume robot type differs from the frozen artifact")
        existing_method = read_json(output_dir / "method_manifest.json")
        if existing_method.get("execution_binding") != binding:
            raise RuntimeError("resume input/execution binding differs; start a fresh evaluation")
        if existing_method.get("metric_contract_version") != metric_version(args):
            raise RuntimeError(
                "resume method manifest predates the current metric contract; start a new output directory"
            )
        if existing_method.get("adapter", {}).get("checkpoint_sha256") != adapter_identity.get(
            "checkpoint_sha256"
        ):
            raise RuntimeError("resume checkpoint differs from the frozen artifact")
        if existing_method.get("adapter", {}).get("proxy_robot_type", "dingo") != args.robot_type:
            raise RuntimeError("resume adapter robot type differs from the frozen artifact")
        append_jsonl(
            output_dir / "resume_events.jsonl",
            {
                "event": "artifact_resume",
                "time": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                "pid": os.getpid(),
                "runner_sha256": sha256_file(Path(__file__).resolve()),
                "runner_git": git_identity(Path(__file__)),
                "adapter_sha256": adapter_identity.get("adapter_sha256"),
                "adapter_git": git_identity(Path(adapter_module.__file__)),
                "server_reproducibility": server_reproducibility,
            },
        )
        rows = recover_completed_results(
            output_dir, [dict(item, max_steps=task["max_steps"])
                         for item, task in zip(selection, task_manifest["tasks"])],
            binding["signature"],
            finalize=lambda row: finalize_dashboard_artifacts(row, output_dir, args))
    else:
        write_json(output_dir / "task_selection_manifest.json", task_manifest)
        write_json(output_dir / "method_manifest.json", method_manifest)
        rows = []

    def commit_row(row: dict[str, Any]) -> None:
        rows.append(row)
        write_csv(output_dir / "results.csv", rows)
        partial = build_summary(rows, args)
        partial["completed"] = len(rows)
        partial["expected"] = len(selection)
        partial["reportable"] = False
        for value in [partial["overall"], *partial["groups"].values(), *partial["maps"].values()]:
            value["reportable"] = False
            value["evaluation_status"] = "partial_execution"
        write_json(output_dir / "partial_summary.json", partial)
        print(
            f"  status={row.get('status')} SR={metrics.report_values(row)['SR'] if row.get('metric_contract_version') == metrics.VERSION else row.get('SR')} RC={row.get('RC')} "
            f"SPL={row.get('SPL')} steps={row.get('steps')}/{row.get('max_steps')}"
        )

    # Dashboard composition/ffmpeg is CPU-heavy and previously blocked the
    # lane between episodes. Keep one renderer behind the simulator so episode
    # N+1 can run while episode N is encoded. Commit remains ordered: a row is
    # written only after its dashboard finishes, preserving safe resume-prefix
    # semantics if the evaluator is interrupted.
    pending_render: Future[dict[str, Any]] | None = None
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="dashboard-render") as renderer:
        for ordinal, item in enumerate(selection[len(rows) :], start=len(rows)):
            episode = item["episode"]
            print(
                f"[{ordinal + 1}/{len(selection)}] {episode['map_id']} "
                f"{episode['difficulty']} {episode['episode_id']}"
            )
            row = run_with_retries(
                item, output_dir, args, adapter_module, adapter_identity
            )
            flush_pending_and_validate_runtime(row, pending_render, commit_row)
            pending_render = None
            if args.no_video:
                commit_row(finalize_dashboard_artifacts(row, output_dir, args))
            else:
                pending_render = renderer.submit(finalize_dashboard_artifacts, row, output_dir, args)
        if pending_render is not None:
            commit_row(pending_render.result())

    summary = build_summary(rows, args)
    summary["completed"] = len(rows)
    summary["expected"] = len(selection)
    write_json(output_dir / "eval_summary.json", summary)
    write_report(output_dir / "summary.md", summary)
    print(json.dumps(summary["overall"], sort_keys=True))
    return 0


def run(args: argparse.Namespace, adapter_module: Any) -> int:
    try:
        return _run(args, adapter_module)
    finally:
        close_policy = getattr(adapter_module, "close_policy", None)
        if close_policy is not None:
            close_policy(args)


def main() -> int:
    args, adapter_module = parse_args()
    return run(args, adapter_module)


if __name__ == "__main__":
    raise SystemExit(main())
