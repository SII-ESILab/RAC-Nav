"""Read-only bindings and frame checks for one evaluation execution."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from .metric_contract import MetricDataError
from .baseline_contracts import DEFAULT_PRESENTATION_RECORD_EVERY
from rac_navbench.storage_paths import resolve_recording_path
from rac_navbench.vln.rgb_backends import evaluation_rgb_profile


def object_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024*1024), b""):
            digest.update(part)
    return digest.hexdigest()


def batch_binding(args, adapter_identity, benchmark_root):
    source = Path(args.source_root)
    files = {str(path.relative_to(source)): file_sha256(path)
             for path in sorted((source / "episodes").glob("*.jsonl"))}
    assets = {str(path.relative_to(source)): file_sha256(path)
              for path in sorted(Path(args.social_occupancy_root).rglob("*"))
              if path.is_file() and path.is_relative_to(source)}
    if not assets:
        # External assets retain relative names but must still bind actual bytes.
        assets = {str(path.relative_to(args.social_occupancy_root)): file_sha256(path)
                  for path in sorted(Path(args.social_occupancy_root).rglob("*")) if path.is_file()}
    names = ["rac_harness/standard_eval.py", "rac_harness/baseline_eval.py",
             "rac_harness/baseline_contracts.py", "rac_harness/shared_trajectory_control.py",
             "rac_harness/trajectory_plan.py", "rac_harness/wheeled_drive.py", "rac_harness/go2_drive.py", "rac_harness/robot_visuals.py",
             "rac_harness/contact_stuck.py",
             "rac_harness/unrealzoo_baseline_runner.py", "rac_harness/episode_selection_cache.py", "rac_harness/episode_metrics.py",
             "rac_harness/metric_contract.py", "rac_harness/occupancy_compliance.py", "rac_harness/social_compliance.py",
             "rac_harness/result_integrity.py", "rac_harness/runtime_setup.py",
             "rac_harness/aggregate_metrics.py", "rac_harness/paired_statistics.py", "rac_harness/policy_sdk.py",
             "rac_harness/policy_adapter.py", "rac_harness/scene_runtime.py", "rac_harness/performance.py",
             "rac_harness/scene_doors.py", "rac_harness/scene_door_meshes.json", "rac_harness/scene_door_instances.json",
             "rac_harness/simulation/agents/dynamic_agent_spawner.py",
             "rac_harness/simulation/envs/unreal_hit.py", "rac_harness/simulation/envs/dynamic_clock.py", "rac_harness/simulation/envs/episode_loop.py", "rac_harness/simulation/envs/navigation_pose.py", "rac_harness/simulation/envs/unrealzoo_track_env.py", "rac_harness/simulation/envs/unrealcv_client.py",
             "rac_harness/simulation/sensors/camera_manager.py", "rac_harness/simulation/recording/episode_recorder.py",
             "rac_navbench/data/social_activity_protocol.py", "rac_navbench/data/social_motion.py", "rac_navbench/data/pedestrian_lifecycle.py",
             "rac_navbench/dynamic_flow_v2_3_1/pedestrian_nonblocking.py",
             "rac_navbench/dynamic_flow_v2_3_1/outdoor_scene_state.py", "rac_navbench/scripts/rgb_capture_profile.py",
             "rac_navbench/vln/rgb_backends.py", "rac_navbench/vln/map_rgb_profiles.json",
             "rac_navbench/vln/camera_rgb.py"]
    from .metrics import VERSION
    if getattr(args, "metric_contract_version", None) == VERSION:
        names += ["rac_harness/metrics.py", "rac_harness/policy_call_log.py"]
    names += ['rac_harness/'+name for name in ('agent_adapter.py','agent_actions.py',
        'agent_bridge.py','agent_mcp.py','agent_session.py','agent_odometry.py','native_sensors.py')]
    if adapter_identity.get('task_type') == 'vln':
        names += ['rac_harness/vln_arrival.py', 'rac_navbench/vln/task.py','rac_navbench/vln/protocol_arrival.json']
        files.update({str(path.relative_to(source)): file_sha256(path)
                      for path in sorted((source/'tasks').rglob('*.json'))})
    runtime_files = {name: file_sha256(Path(benchmark_root) / name) for name in names}
    for name in ("rac_harness/_runtime/unrealzoo/embodiment.py", "rac_harness/_runtime/unrealzoo/policy_camera.py", "rac_harness/_runtime/unrealzoo/robot_geometry.py"):
        runtime_files[name] = file_sha256(Path(benchmark_root) / name)
    record = {"schema": "evaluation_input_execution_binding_v1", "source_manifest_sha256": file_sha256(source / "manifest.json"),
              "episode_files": files, "occupancy_files": assets,
              "runtime_files": runtime_files,
              "adapter_sha256": adapter_identity.get("adapter_sha256"),
              "checkpoint_sha256": adapter_identity.get("checkpoint_sha256"),
              "method": args.method, "robot_type": args.robot_type,
              "unrealcv_batch_mode": args.unrealcv_batch_mode, "motion_window_step_mode": args.motion_window_step_mode,
              "max_steps": args.max_steps, "visualization_only": args.visualization_only,
              "record_every": int(getattr(args, "record_every", DEFAULT_PRESENTATION_RECORD_EVERY)),
              "no_video": bool(getattr(args, "no_video", False)),
              "unpaced_fixed_tick": bool(getattr(args, "unpaced_fixed_tick", False)),
              "seed": args.seed,
              "scene_runtime_sha256": getattr(args, "scene_runtime_sha256", None),
              "rgb_capture_profile": evaluation_rgb_profile(source),
              "scene_runtime_settings": getattr(args, "scene_runtime_settings", {})}
    record["trajectory_controller"] = getattr(args, "trajectory_controller", "official")
    for key in ('task_type', 'native_sensors'):
        if key in adapter_identity:
            record[key] = adapter_identity[key]
    if record["trajectory_controller"] == "shared_mpc_v1":
        from .shared_trajectory_control import shared_controller_identity
        record["trajectory_controller_config"] = shared_controller_identity()["trajectory_controller_config"]
    for key in ("observation_protocol", "observation_contract", "goal_contract",
                "planning_interval_steps", "planning_schedule", "observation_dt_s", "navigation_anchor_source",
                "initial_controller_state", "sensor_geometry_source"):
        if key in adapter_identity:
            record[key] = adapter_identity[key]
    record["difficulties"] = list(args.difficulties)
    if getattr(args, "selection_index", None):
        record["selection_index_sha256"] = file_sha256(args.selection_index)
    if getattr(args, "shard_costs", None):
        record["shard_costs_sha256"] = file_sha256(args.shard_costs)
    if "policy_definition" in adapter_identity:
        record["policy_definition"] = adapter_identity["policy_definition"]
    entry = getattr(sys.modules.get("__main__"), "__file__", None)
    record["entrypoint_sha256"] = file_sha256(entry) if entry and Path(entry).is_file() else None
    return {"signature": object_sha256(record), "definition": record}


def validate_frame_references(rows, episode_dir, recorded_episode_dir=None):
    root = Path(episode_dir).resolve()
    recorded_root = Path(recorded_episode_dir) if recorded_episode_dir else None
    records = []
    for row in rows:
        refs = row.get("frame_paths", {})
        if not isinstance(refs, dict):
            raise MetricDataError("frame_paths must be a mapping")
        for kind, value in refs.items():
            path = Path(value)
            if path.is_absolute() and recorded_root is not None and path.is_relative_to(recorded_root):
                path = root / path.relative_to(recorded_root)
            path = resolve_recording_path(path) if path.is_absolute() else root / path
            path = path.resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise MetricDataError(f"Invalid actual frame reference: {value}")
            if kind == "raw_depth":
                array = np.load(path, allow_pickle=False)
                if array.shape not in ((360, 640), (360, 640, 1)) or not np.issubdtype(array.dtype, np.floating) or not np.isfinite(array).all() or np.any(array < 0):
                    raise MetricDataError("Invalid raw-depth frame shape/type/value")
            records.append({"step": row.get("step"), "kind": kind,
                            "path": str(path.relative_to(root)), "sha256": file_sha256(path)})
    return {"referenced_frames_checked": len(records), "frames": records,
            "coverage": "referenced frames only; no claim of unrecorded frames"}
