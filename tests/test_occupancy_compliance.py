import json
import numpy as np
import pytest
from rac_harness.occupancy_compliance import SocialOccupancy, score_occupancy_trajectory
from rac_harness.metric_contract import MetricDataError, POSE_REFERENCE


def asset(root, category="outdoor", target=None, observed=None, height=100., layers=1):
    folder = root / "Demo"
    folder.mkdir(parents=True, exist_ok=True)
    manifest = dict(schema_version="benchmark_social_occupancy_v2", map_id="Demo",
        scene_category=category, coordinate_frame="UE world centimeters", pose_reference=POSE_REFERENCE,
        footprint={"radius_cm": 42}, scoring_rule="uncovered_as_noncompliant_v1", status="ready")
    if category == "mixed":
        manifest.update(data_file="surface.npz", height_query={"mode": "surface_xyz_positive_only", "query_radius_cm": 10})
        np.savez(folder / "surface.npz", positive_actor_xyz_cm=[[0, 0, 100]], boundary_cm=[-100, -100, 100, 100], grid_cm=5)
    else:
        target = np.asarray(target if target is not None else [[1, 0, 0, 1]], dtype=np.uint8)
        observed = np.asarray(observed if observed is not None else [[True, True, False, True]], dtype=bool)
        files = [f"floor_{i}.npz" for i in range(layers)]
        manifest.update(data_files=files, height_query={"mode": "single_xy"} if category == "outdoor" else
                        {"mode": "support_height", "actor_to_support_cm": 0, "tolerance_cm": 35})
        for name in files:
            np.savez(folder / name, score_target=target, source_observed_mask=observed,
                     boundary_cm=[0, 0, target.shape[1]*25, target.shape[0]*25], grid_cm=25,
                     support_height_cm=np.full(target.shape, height))
    (folder / "manifest.json").write_text(json.dumps(manifest))
    return SocialOccupancy(folder)


def rows(poses, times=None):
    return [{"robot_pose": p, "sim_time_s": t, "public_step": i,
             "sample_kind": "initial" if i == 0 else "executed", "pose_reference": POSE_REFERENCE}
            for i, (p, t) in enumerate(zip(poses, times if times is not None else range(len(poses))))]


def test_outdoor_crossings_observed_uncovered_outside(tmp_path):
    m = asset(tmp_path)
    fractions = m.fractions([0, 12, 999], [125, 12, -999])
    assert fractions == pytest.approx(dict(compliant=.4, observed=.2, uncovered=.2, outside=.2, height_unmatched=0, height_ambiguous=0))
    assert m.classify([0, 25, 0]) == "compliant"
    assert m.classify([100, 12, 0]) == "outside"
    assert m.classify([12, 0, 0]) == "outside"


def test_indoor_height_band_and_ambiguity(tmp_path):
    m = asset(tmp_path, "indoor")
    assert m.classify([12, 12, 135]) == "compliant"
    assert m.classify([12, 12, 135.001]) == "height_unmatched"
    m = asset(tmp_path, "indoor", layers=2)
    assert m.classify([12, 12, 100]) == "height_ambiguous"


def test_mixed_xyz_radius(tmp_path):
    m = asset(tmp_path, "mixed")
    assert m.classify([0, 0, 110]) == "compliant"
    assert m.classify([0, 0, 110.001]) == "uncovered"
    assert m.classify([101, 0, 100]) == "outside"


def test_mixed_raster_requires_support_and_uses_actual_query_cell(tmp_path):
    from rac_harness.occupancy_compliance import SURFACE_RASTER_MODE
    original = asset(tmp_path, "mixed")
    path = original.folder/"manifest.json"
    manifest = json.loads(path.read_text())
    manifest["height_query"]["mode"] = SURFACE_RASTER_MODE
    path.write_text(json.dumps(manifest))
    np.savez(original.folder/"surface.npz", support_actor_xyz_cm=[[24, 12, 100], [62, 12, 100]],
             boundary_cm=[0, 0, 100, 25], grid_cm=25, score_target=[[1, 0, 0, 1]],
             source_observed_mask=[[True, True, False, True]])
    m = SocialOccupancy(original.folder)
    assert m.classify([24, 12, 100]) == "compliant"
    assert m.classify([26, 12, 100]) == "observed"
    assert m.classify([26, 12, 300]) == "uncovered"
    assert m.classify([62, 12, 100]) == "uncovered"
    assert m.classify([90, 12, 100]) == "uncovered"
    assert m.classify([100, 12, 100]) == "outside"
    assert m.fractions([24, 12, 100], [26, 12, 100])["compliant"] == pytest.approx(.5)


@pytest.mark.parametrize("key, value", [
    ("support_actor_xyz_cm", [[0, 0, np.nan]]),
    ("score_target", [[2]]),
    ("source_observed_mask", [[2]]),
    ("source_observed_mask", [[False]]),
    ("source_observed_mask", [[True, False]]),
])
def test_mixed_raster_rejects_invalid_source_arrays(tmp_path, key, value):
    from rac_harness.occupancy_compliance import SURFACE_RASTER_MODE
    original = asset(tmp_path, "mixed")
    path = original.folder/"manifest.json"
    manifest = json.loads(path.read_text())
    manifest["height_query"]["mode"] = SURFACE_RASTER_MODE
    path.write_text(json.dumps(manifest))
    arrays = dict(support_actor_xyz_cm=[[0, 0, 100]], boundary_cm=[-25, -25, 25, 25],
                  grid_cm=50, score_target=[[1]], source_observed_mask=[[True]])
    arrays[key] = value
    np.savez(original.folder/"surface.npz", **arrays)
    with pytest.raises(MetricDataError):
        SocialOccupancy(original.folder)


def test_duplicate_support_consensus_is_opt_in_and_conflicts_remain_unknown(tmp_path):
    from rac_harness.occupancy_compliance import IDENTICAL_SUPPORT_RULE
    m = asset(tmp_path, "indoor", layers=2)
    assert m.classify([12, 12, 100]) == "height_ambiguous"
    m.overlap_rule = IDENTICAL_SUPPORT_RULE
    assert m.classify([12, 12, 100]) == "compliant"
    assert m.classify([37, 12, 100]) == "observed"
    assert m.classify([62, 12, 100]) == "uncovered"
    m.layers[1]['score_target'][0, 0] = 0
    assert m.classify([12, 12, 100]) == "height_ambiguous"
    m.layers[1]['score_target'][0, 0] = 1
    m.layers[1]['support_height_cm'][0, 0] += 1
    assert m.classify([12, 12, 100]) == "height_ambiguous"
    m.layers[1]['support_height_cm'][0, 0] -= 1
    m.layers[1]['source_observed_mask'][0, 0] = False
    assert m.classify([12, 12, 100]) == "height_ambiguous"


@pytest.mark.parametrize('labels, height_delta, expected', [
    ([(1, True), (0, False)], 0, 'compliant'),
    ([(0, False), (1, True)], .0005, 'compliant'),
    ([(0, True), (0, False)], 0, 'observed'),
    ([(0, False), (0, True)], .0005, 'observed'),
    ([(0, False), (0, False)], 0, 'uncovered'),
    ([(1, True), (0, True)], 0, 'height_ambiguous'),
    ([(1, True), (0, False)], .002, 'height_ambiguous'),
    ([(0, True), (0, False)], .002, 'height_ambiguous'),
    ([(1, True), (1, False)], 0, 'height_ambiguous'),
])
def test_observed_support_consensus_requires_equal_support_and_nonconflicting_evidence(
        tmp_path, labels, height_delta, expected):
    from rac_harness.occupancy_compliance import OBSERVED_SUPPORT_RULE
    original = asset(tmp_path, 'indoor', layers=2)
    path = original.folder/'manifest.json'
    manifest = json.loads(path.read_text())
    manifest['height_query']['overlap_rule'] = OBSERVED_SUPPORT_RULE
    path.write_text(json.dumps(manifest))
    m = SocialOccupancy(original.folder)
    for layer, (target, observed) in zip(m.layers, labels):
        layer['score_target'][0, 0] = target
        layer['source_observed_mask'][0, 0] = observed
    m.layers[1]['support_height_cm'][0, 0] += height_delta
    assert m.classify([12, 12, 100]) == expected


def test_unknown_bounds_retain_known_violations_and_full_denominators(tmp_path):
    asset(tmp_path)
    result = score_occupancy_trajectory(rows([[0, 12, 0], [125, 12, 0]], [0, 5]),
        scene_category='outdoor', map_id='Demo', success=True, social_occupancy_root=tmp_path)
    assert result['raw_DCR'] == pytest.approx(.4)
    assert result['raw_TCR'] == pytest.approx(.4)
    assert result['raw_DCR_upper_bound'] == pytest.approx(.8)
    assert result['raw_TCR_upper_bound'] == pytest.approx(.8)
    assert result['unknown_distance_cm'] == pytest.approx(50)
    assert result['unknown_time_s'] == pytest.approx(2)


def test_actual_xyz_distance_time_wait_and_success_weighting(tmp_path):
    asset(tmp_path)
    data = rows([[0, 12, 0], [100, 12, 100], [100, 12, 100]], [0, 4, 8])
    result = score_occupancy_trajectory(data, scene_category="outdoor", map_id="Demo", success=True, social_occupancy_root=tmp_path)
    assert result["DCR"] == .5
    assert result["TCR"] == .25
    assert result["valid_distance_cm"] == pytest.approx(100*np.sqrt(2))
    assert sum(result["noncompliant_distance_by_source_cm"].values()) + result["compliance_distance_cm"] == pytest.approx(result["valid_distance_cm"])
    assert sum(result["noncompliant_time_by_source_s"].values()) + result["compliance_time_s"] == result["valid_time_s"]
    failure = score_occupancy_trajectory(data, scene_category="outdoor", map_id="Demo", success=False, social_occupancy_root=tmp_path)
    assert failure["DCR"] == failure["TCR"] == 0
    assert failure["raw_DCR"] == .5


def test_missing_asset_and_zero_success_are_data_errors(tmp_path):
    with pytest.raises(MetricDataError):
        score_occupancy_trajectory(rows([[0, 12, 0], [5, 12, 0]]), scene_category="indoor", map_id="Demo", success=True, social_occupancy_root=tmp_path)
    asset(tmp_path)
    with pytest.raises(MetricDataError, match="zero distance"):
        score_occupancy_trajectory(rows([[1, 12, 0], [1, 12, 0]]), scene_category="outdoor", map_id="Demo", success=True, social_occupancy_root=tmp_path)


def test_indoor_sparse_endpoints_cannot_skip_wrong_floor(tmp_path):
    asset(tmp_path, "indoor")
    result = score_occupancy_trajectory(rows([[12, 12, 100], [12, 12, 300]]), scene_category="indoor", map_id="Demo", success=True, social_occupancy_root=tmp_path)
    assert result["DCR"] == pytest.approx(.175)
    assert result["TCR"] == pytest.approx(.175)


def wide_indoor_asset(root):
    folder = root / "Demo"
    folder.mkdir(parents=True, exist_ok=True)
    manifest = dict(schema_version="benchmark_social_occupancy_v2", map_id="Demo", scene_category="indoor",
        coordinate_frame="UE world centimeters", pose_reference=POSE_REFERENCE, footprint={"radius_cm": 42},
        scoring_rule="uncovered_as_noncompliant_v1", status="ready", data_files=["floor.npz"],
        height_query={"mode": "support_height", "actor_to_support_cm": 0, "tolerance_cm": 35})
    (folder / "manifest.json").write_text(json.dumps(manifest))
    np.savez(folder / "floor.npz", score_target=np.ones((40, 50), np.uint8), source_observed_mask=np.ones((40, 50), bool),
             boundary_cm=[-2000, -2000, 3000, 2000], grid_cm=100, support_height_cm=np.full((40, 50), 100.))
    return root
