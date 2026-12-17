import copy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from rac_harness.result_integrity import (
    batch_binding,
    validate_frame_references,
    object_sha256,
)
from rac_harness.social_compliance import trajectory_samples
from rac_harness.unrealzoo_baseline_runner import partition_selection, build_summary
from rac_harness.aggregate_metrics import aggregate
from rac_harness.metric_contract import MetricDataError
from tests.test_seven_metrics import samples, evaluate


@pytest.mark.parametrize("value", [False, .0, 1, None])
def test_initial_public_step_must_be_integer_zero(value):
    rows = samples([[0, 0, 0], [1, 0, 0]])
    rows[0]["public_step"] = value
    with pytest.raises(MetricDataError):
        trajectory_samples(rows)


def test_clock_and_step_disagreement_rejected():
    rows = samples([[0, 0, 0], [1, 0, 0]])
    rows[1]["simulation_clock"] = {"timestamp_s": 99}
    with pytest.raises(MetricDataError, match="native"):
        trajectory_samples(rows)
    rows[1].pop("simulation_clock")
    rows[1]["step"] = 12
    with pytest.raises(MetricDataError, match="step index"):
        trajectory_samples(rows)


@pytest.mark.parametrize("shape", [(360, 640), (360, 640, 1)])
def test_real_frame_bytes_and_finite_metric_depth(tmp_path, shape):
    frames = tmp_path / "frames"
    frames.mkdir()
    file = frames / "depth.npy"
    np.save(file, np.ones(shape, np.float32))
    rows = [{"step": 0, "frame_paths": {"raw_depth": "frames/depth.npy"}}]
    audit = validate_frame_references(rows, tmp_path)
    assert audit["referenced_frames_checked"] == 1
    assert len(audit["frames"][0]["sha256"]) == 64
    np.save(file, np.full(shape, np.nan, np.float32))
    with pytest.raises(MetricDataError):
        validate_frame_references(rows, tmp_path)


def test_multi_channel_depth_is_not_accepted(tmp_path):
    np.save(tmp_path / "depth.npy", np.ones((360, 640, 3), np.float32))
    with pytest.raises(MetricDataError):
        validate_frame_references([{"frame_paths": {"raw_depth": "depth.npy"}}], tmp_path)


def test_missing_or_external_frame_references_rejected(tmp_path):
    for value in ["frames/missing.npy", "../outside.npy"]:
        with pytest.raises(MetricDataError):
            validate_frame_references([{"frame_paths": {"raw_depth": value}}], tmp_path)


def test_relocated_frames_require_declared_original_root_and_stay_inside_copy(tmp_path):
    import shutil
    original = tmp_path / "original"
    original.mkdir()
    np.save(original / "depth.npy", np.ones((360, 640), np.float32))
    rows = [{"frame_paths": {"raw_depth": str(original / "depth.npy")}}]
    copied = tmp_path / "copied"
    shutil.copytree(original, copied)
    with pytest.raises(MetricDataError):
        validate_frame_references(rows, copied)
    audit = validate_frame_references(rows, copied, original)
    assert audit["frames"][0]["sha256"] == validate_frame_references(rows, original)["frames"][0]["sha256"]
    (copied / "depth.npy").unlink()
    (copied / "depth.npy").symlink_to(original / "depth.npy")
    with pytest.raises(MetricDataError):
        validate_frame_references(rows, copied, original)


@pytest.mark.parametrize("kind", ["smoke", "qualitative_visualization", "canary", "offline_recomputation"])
def test_nonformal_results_never_publish_formal_means(tmp_path, kind):
    row = evaluate(tmp_path, [[0, 0, 100], [1000, 0, 100]], "success")
    row.update(run_kind=kind, reportable=False)
    result = aggregate([row], "all", lambda _: True)
    assert result["reportable"] is False
    assert result["SR"] is None
    summary = build_summary([row], SimpleNamespace(maps=["Demo"], difficulties=["static"], method="debug",
                            robot_type="dingo", canary=False, max_steps=20, visualization_only=True))
    assert not summary["reportable"] and not summary["overall"]["reportable"]


def test_unbound_or_mixed_execution_cannot_be_combined(tmp_path):
    row = evaluate(tmp_path, [[0, 0, 100], [1000, 0, 100]], "success")
    other = copy.deepcopy(row)
    other["evaluation_batch_signature"] = "different_execution_or_input"
    assert not aggregate([row, other], "all", lambda _: True)["reportable"]
    row.pop("evaluation_batch_signature")
    assert not aggregate([row], "all", lambda _: True)["reportable"]


def test_execution_binding_includes_robot_camera_profile_sources(tmp_path):
    source = tmp_path / "package"
    (source / "episodes").mkdir(parents=True)
    (source / "manifest.json").write_text("{}")
    (source / "episodes" / "episode.jsonl").write_text("{}\n")
    occupancy = tmp_path / "occupancy"
    occupancy.mkdir()
    args = SimpleNamespace(
        source_root=source,
        social_occupancy_root=occupancy,
        method="NavDP",
        robot_type="unitree_go2",
        unrealcv_batch_mode="explicit_vbatch",
        motion_window_step_mode="single_timer_pause_v1",
        max_steps=None,
        visualization_only=False,
        record_every=5,
        no_video=False,
        unpaced_fixed_tick=True,
        seed=0,
        difficulties=["dynamic_moderate"],
    )

    binding = batch_binding(args, {}, Path(__file__).resolve().parents[1])
    runtime_files = binding["definition"]["runtime_files"]
    assert "rac_harness/standard_eval.py" in runtime_files
    assert "rac_harness/baseline_contracts.py" in runtime_files
    assert "rac_harness/scene_door_instances.json" in runtime_files
    assert "rac_harness/simulation/envs/unrealcv_client.py" in runtime_files
    assert "rac_harness/simulation/sensors/camera_manager.py" in runtime_files
    assert "rac_harness/simulation/envs/navigation_pose.py" in runtime_files
    assert "rac_harness/_runtime/unrealzoo/robot_geometry.py" in runtime_files
    assert "rac_harness/simulation/recording/episode_recorder.py" in runtime_files
    assert binding["definition"]["record_every"] == 5
    assert binding["definition"]["unpaced_fixed_tick"] is True
    assert "rac_harness/_runtime/unrealzoo/embodiment.py" in runtime_files
    assert "rac_harness/_runtime/unrealzoo/policy_camera.py" in runtime_files
    assert binding["definition"]["difficulties"] == ["dynamic_moderate"]
    args.trajectory_controller = "shared_mpc_v1"
    shared = batch_binding(args, {}, Path(__file__).resolve().parents[1])
    assert shared["signature"] != binding["signature"]
    assert shared["definition"]["trajectory_controller_config"]["dt_s"] == .1
    assert "rac_harness/shared_trajectory_control.py" in shared["definition"]["runtime_files"]
    args.trajectory_controller = "official"
    args.difficulties = ["static", "dynamic_moderate", "dynamic_high"]
    assert batch_binding(args, {}, Path(__file__).resolve().parents[1])["signature"] != binding["signature"]


def test_807_selection_partitions_have_no_omission_or_overlap():
    data = [{"episode": {"episode_id": f"{i}/{level}", "reference_path": {"reference_path_length_cm": i*17+1}},
             "map_id": f"map{i%32}", "difficulty": level}
            for i in range(269) for level in ["static", "dynamic_moderate", "dynamic_high"]]
    partitions = [partition_selection(data, 8, i) for i in range(8)]
    ids = [row["episode"]["episode_id"] for lane in partitions for row in lane]
    assert len(ids) == len(set(ids)) == 807
    assert set(ids) == {row["episode"]["episode_id"] for row in data}
    assert object_sha256({"a": 1, "b": 2}) == object_sha256({"b": 2, "a": 1})


def test_medium_cost_partition_uses_estimated_time_and_rejects_wrong_inventory():
    import json
    data = [{"map_id": "Demo", "difficulty": "dynamic_moderate", "episode": {
        "episode_id": str(i), "reference_path": {"reference_path_length_cm": i + 1}}} for i in range(5)]
    costs = {json.dumps([row["map_id"], row["difficulty"], row["episode"]["episode_id"]], separators=(",", ":")): cost
        for row, cost in zip(data, [50, 20, 15, 10, 5])}
    shards = [partition_selection(data, 2, i, costs=costs) for i in range(2)]
    assert [sum(costs[json.dumps([r["map_id"],r["difficulty"],r["episode"]["episode_id"]],separators=(",", ":"))] for r in s) for s in shards] == [50, 50]
    assert sorted(r["episode"]["episode_id"] for s in shards for r in s) == [str(i) for i in range(5)]
    with pytest.raises(ValueError, match="inventory"):
        partition_selection(data, 2, 0, costs={})
    costs[next(iter(costs))] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        partition_selection(data, 2, 0, costs=costs)
