import json
from pathlib import Path
import numpy as np
import pytest

from rac_harness.metric_contract import (
    goal_success, PRIMARY_METRICS, METRIC_CONTRACT_VERSION, POSE_REFERENCE,
    STATIC_NA, MetricDataError, validate_result, reject_legacy_metrics,
    EvaluatedController, AlgorithmFailure)
from rac_harness.episode_metrics import compute_metrics, route_completion_metrics
from rac_harness.social_compliance import SocialNavMesh, score_social_navmesh_trajectory
from rac_harness.aggregate_metrics import aggregate
from rac_harness.dynamic_safety_metrics import compute_dynamic_safety_metrics
from tests.test_occupancy_compliance import wide_indoor_asset

def samples(poses, times=None):
    times = times if times is not None else list(range(len(poses)))
    return [dict(robot_pose=p, sim_time_s=t, public_step=i,
                 sample_kind="executed" if i else "initial", pose_reference=POSE_REFERENCE,
                 nearby_agents=[]) for i, (p, t) in enumerate(zip(poses, times))]

def mesh(tmp_path, xyz=((50, 0, 100),), spacing=(100,), labels=(1,)):
    folder = tmp_path / "Demo"
    folder.mkdir()
    (folder / "manifest.json").write_text(json.dumps(dict(coordinate_units="UE world centimeters", social_constraints_embedded=True)))
    np.savez(folder / "surface.npz", actor_xyz_cm=xyz,
             normal=np.tile([0, 0, 1], (len(xyz), 1)), sample_spacing_cm=spacing,
             semantic_class=np.array(labels), mocc_compliant=np.array(labels)==1)
    return SocialNavMesh(folder)

def episode(goal=(1000, 0, 100), path=None):
    return dict(map_id="Demo", difficulty="static", scene_category="indoor", episode_id="a",
                robot=dict(start=[0, 0, 100], goal=list(goal)), dynamic_agents=[],
                reference_path=dict(points=path or [[0, 0, 100], list(goal)]))

def evaluate(tmp_path, poses, status, ep=None):
    folder = tmp_path / "logs"
    folder.mkdir(exist_ok=True)
    (folder / "step_data.jsonl").write_text("\n".join(json.dumps(r) for r in samples(poses)))
    result = compute_metrics(ep or episode(), status, status, tmp_path, 1., 20,
                             social_occupancy_root=wide_indoor_asset(tmp_path / "occupancy"))
    # Aggregation fixtures represent one complete bound formal execution.
    result.update(run_kind="formal", reportable=True, evaluation_batch_signature="fixture")
    return result

def test_cylindrical_boundary():
    assert PRIMARY_METRICS == ("SR", "RC", "SPL", "NCT", "HCR", "DCR", "TCR")
    assert goal_success([50, 0, 100], [0, 0, 0])
    assert not goal_success([0, 0, 100.01], [0, 0, 0])
    assert not goal_success([50.01, 0, 0], [0, 0, 0])

def test_wrong_floor_online_success_is_error(tmp_path):
    with pytest.raises(MetricDataError, match="mismatch"):
        evaluate(tmp_path, [[0, 0, 100], [1000, 0, 400]], "success")

def test_failed_ninety_percent_then_backtrack_and_wait(tmp_path):
    row = evaluate(tmp_path, [[x, 0, 100] for x in (0, 300, 600, 900, 600, 600)], "algorithm_failure")
    assert row["RC"] == .9
    assert row["SR"] == row["SPL"] == row["DCR"] == row["TCR"] == 0
    assert row["NCT"] == 1
    assert row["HCR"] == STATIC_NA
    assert validate_result(row)

def test_success_detour_xyz_and_executed_steps(tmp_path):
    row = evaluate(tmp_path, [[0, 0, 100], [0, 0, 1100], [1000, 0, 1100], [1000, 0, 100]], "success")
    assert row["actual_path_length_cm"] == 3000
    assert row["SPL"] == pytest.approx(1/3, abs=1e-4)
    assert row["RC"] == row["SR"] == 1
    assert row["DCR"] == pytest.approx(70/3000)
    assert row["TCR"] == pytest.approx(.07/3)
    assert row["NCT"] == 3/20

def test_matcher_3d_height_gate_and_retains_progress():
    path = [[0, 0, 0], [300, 0, 400], [600, 0, 400]]
    result = route_completion_metrics([[0, 0, 0], [150, 0, 200], [300, 0, 400], [600, 0, 700]], path)
    assert result["reference_length_cm"] == 800
    assert result["progress_cm"] == 500

def test_segment_clipping_wait_and_unknown_time(tmp_path):
    mesh(tmp_path)
    rows = samples([[0, 0, 100], [150, 0, 100], [150, 0, 100]], [0, 3, 5])
    result = score_social_navmesh_trajectory(rows, scene_category="mixed", map_id="Demo", success=True, social_navmesh_root=tmp_path)
    assert result["DCR"] == pytest.approx(2/3)
    assert result["TCR"] == pytest.approx(2/5)
    assert result["unknown_distance_cm"] == pytest.approx(50)
    assert result["unknown_time_s"] == pytest.approx(3)

def test_narrow_forbidden_cell_and_separate_floor(tmp_path):
    m = mesh(tmp_path, ((50, 0, 100), (50, 0, 100), (50, 0, 350)), (100, 2, 100), (1, 2, 1))
    assert m.fractions([0, 0, 100], [100, 0, 100])[0] == pytest.approx(.98)
    assert m.fractions([0, 0, 350], [100, 0, 350]) == (1, 0)
    assert m.fractions([0, 0, 225], [100, 0, 225]) == (0, 1)
    assert m.fractions([50, 0, 100], [50, 0, 100]) == (0, 0)

def test_missing_logs_and_clock_are_errors(tmp_path):
    for rows in ([], [{"robot_pose": [0, 0, 0], "timestamp": 0}], samples([[0, 0, 0], [0, 0, 0]], [0, 0])):
        with pytest.raises(MetricDataError):
            score_social_navmesh_trajectory(rows, scene_category="indoor", map_id="Demo", success=False)
    with pytest.raises(MetricDataError, match="root"):
        score_social_navmesh_trajectory(samples([[0, 0, 0]]), scene_category="outdoor", map_id="Demo", success=False)

def test_hcr_stationary_people_and_vertical_boundary():
    rows = samples([[0, 0, 0], [0, 0, 0]])
    for r in rows:
        r["nearby_agents"] = [{"type": "human", "id": "h", "pose": [75, 0, 120], "present": True}]
    assert compute_dynamic_safety_metrics(rows, expected_human_count=1)["HCR"] == 1
    rows[1]["nearby_agents"] = []
    assert not compute_dynamic_safety_metrics(rows, expected_human_count=1)["dynamic_safety_valid"]

def test_strict_equal_episode_denominator(tmp_path):
    success = evaluate(tmp_path, [[0, 0, 100], [1000, 0, 100]], "success")
    failure = evaluate(tmp_path, [[0, 0, 100], [100, 0, 100]], "algorithm_failure")
    invalid = dict(metric_contract_version=METRIC_CONTRACT_VERSION, status="benchmark_invalid", algorithm_valid=False,
                   run_kind="formal", reportable=True, evaluation_batch_signature="fixture")
    pending = aggregate([success, failure, invalid], "all", lambda r: True)
    assert pending["SR"] is None and not pending["reportable"]
    invalid.update(status="excluded", exclusion_list_id="shared-exclusions-v1")
    result = aggregate([success, failure, invalid], "all", lambda r: True)
    assert result["SR"] == result["DCR"] == result["TCR"] == .5
    assert result["algorithm_valid_episodes"] == 2
    for name in ("NCT", "DCR", "RC"):
        bad = dict(failure)
        bad.pop(name)
        with pytest.raises(MetricDataError):
            aggregate([success, bad], "all", lambda r: True)
    for bad in ({"PCR": 0}, {"ACR_rate": 0}, {"primary_metrics": ["PCR"]}):
        with pytest.raises(MetricDataError):
            reject_legacy_metrics(bad)

def test_model_start_failure_is_algorithm_failure():
    def fail():
        raise RuntimeError("model load failed")
    controller = EvaluatedController(fail)
    controller.start()
    with pytest.raises(AlgorithmFailure):
        controller.get_action(None)

def test_csv_roundtrip_and_retired_columns_rejected(tmp_path):
    import csv
    from rac_harness.unrealzoo_baseline_runner import write_csv, aggregate_rows
    row = evaluate(tmp_path, [[0, 0, 100], [1000, 0, 100]], "success")
    path = tmp_path / "results.csv"
    write_csv(path, [row])
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert aggregate_rows(rows)["SR"] == 1
    row["PCR"] = 0
    with pytest.raises(MetricDataError):
        write_csv(path, [row])

def test_failed_start_cannot_leave_callable_half_initialized_adapter():
    calls = []
    class HalfStarted:
        def start(self):
            calls.append("start")
            raise RuntimeError("native dependency missing")
        def get_action(self, obs):
            calls.append("request")
            return 0
        def stop(self):
            calls.append("stop")
    controller = EvaluatedController(HalfStarted)
    for _ in range(2):
        with pytest.raises(AlgorithmFailure, match="native dependency missing"):
            controller.get_action(None)
    controller.stop()
    assert calls == ["start", "stop"]
