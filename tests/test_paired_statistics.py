import pytest

from rac_harness.paired_statistics import estimate, paired_method_differences, condition_differences
from rac_harness.metric_contract import PRIMARY_METRICS, STATIC_NA


def rows():
    result = []
    for map_id, families in (("A", 1), ("B", 2)):
        for family in range(families):
            for level in ("static", "dynamic_moderate", "dynamic_high"):
                row = dict(map=map_id, difficulty=level, episode_id=f"{family}_{level}", route_id=str(family),
                    goal_height_change_cm=200 if map_id == "A" else 0, scene_category="indoor",
                    ped_count=0 if level == "static" else 1)
                row.update({metric: 1.0 for metric in PRIMARY_METRICS})
                if level == "static":
                    row["HCR"] = STATIC_NA
                result.append(row)
    return result


def test_cluster_bootstrap_keeps_map_weights_and_deterministic_intervals():
    records = [("A", 0), ("B", 1), ("B", 1)]
    result = estimate(records, bootstrap_samples=200, seed=9)
    assert result["mean"] == pytest.approx(2 / 3)
    assert result["map_macro_mean"] == .5
    assert result["pairs"] == 3 and result["maps"] == 2
    assert result == estimate(records, bootstrap_samples=200, seed=9)
    assert result["ci95"] == [0, 1]
    assert estimate([("A", 1)])["ci95"] is None


def test_paired_method_failures_stay_in_denominator_and_hcr_excludes_static():
    left = rows()
    right = [dict(row) for row in left]
    for row in right:
        row["SR"] = 0
        row["status"] = "algorithm_failure"
    result = paired_method_differences(left, list(reversed(right)), bootstrap_samples=100)
    overall = result["groups"][0]["metrics"]
    assert overall["SR"]["mean"] == -1 and overall["SR"]["pairs"] == 9
    assert overall["HCR"]["pairs"] == 6
    high = next(g for g in result["groups"] if g["group"] == "goal_height_change:over_1m")
    assert high["tasks"] == 3
    with pytest.raises(ValueError, match="identical"):
        paired_method_differences(left, right[:-1])


def test_condition_pairing_is_by_map_and_route_and_retains_incomplete_families():
    values = rows()
    for row in values:
        row["SR"] = {"static": 1, "dynamic_moderate": .5, "dynamic_high": 0}[row["difficulty"]]
    result = condition_differences(values, bootstrap_samples=100)
    assert result["complete_families"] == 3
    assert result["contrasts"][0]["metrics"]["SR"]["mean"] == -.5
    assert result["contrasts"][1]["metrics"]["SR"]["mean"] == -1
    assert result["contrasts"][0]["metrics"]["HCR"]["pairs"] == 0
    assert result["contrasts"][2]["metrics"]["HCR"]["pairs"] == 3
    assert result['contrasts'][1]['success_transitions'] == dict(success_to_success=0,
        success_to_failure=3, failure_to_success=0, failure_to_failure=0)
    assert condition_differences(values[:-1])["status"] == "incomplete_condition_families"
    assert condition_differences([{**row, "route_id": ""} for row in values])["status"] == "unavailable_missing_route_id"
    with pytest.raises(ValueError, match="duplicate"):
        condition_differences(values + [values[0]])


def test_medium_has_paired_methods_but_no_condition_contrasts():
    medium = [row for row in rows() if row["difficulty"] == "dynamic_moderate"]
    assert condition_differences(medium) == {
        "status": "not_applicable_single_condition", "conditions": ["dynamic_moderate"], "contrasts": []}
    result = paired_method_differences(medium, [dict(row) for row in medium], bootstrap_samples=20)
    assert result["groups"][0]["tasks"] == 3
    assert set(result["groups"][0]["metrics"]) == set(PRIMARY_METRICS)


def test_compliance_bounds_keep_failures_and_do_not_skip_missing_successes():
    from rac_harness.paired_statistics import compliance_bounds
    data = [dict(SR=1, DCR=.4, TCR=.5, raw_DCR_upper_bound=.8, raw_TCR_upper_bound=.7),
            dict(SR=0, DCR=0, TCR=0)]
    result = compliance_bounds(data)
    assert result['DCR'] == dict(tasks=2, missing=0, lower=.2, upper=.4)
    assert result['TCR']['lower'] == .25
    data.append(dict(SR=1, DCR=.9, TCR=.9))
    result = compliance_bounds(data)
    assert result['DCR']['missing'] == 1 and result['DCR']['upper'] is None


def test_goal_xy_risk_checks_route_interior_and_does_not_certify_unseen_geometry():
    from rac_harness.paired_statistics import episode_analysis_fields
    episode = dict(robot=dict(start=[-100, 0, 100], goal=[0, 0, 400]))
    assert episode_analysis_fields(episode)['wrong_height_reference_near_goal'] is None
    episode['reference_path'] = dict(points=[[-100, 0, 100], [100, 0, 100], [0, 0, 400]])
    assert episode_analysis_fields(episode)['wrong_height_reference_near_goal'] is True
    episode['reference_path'] = dict(points=[[-100, 0, 400], [0, 0, 400]])
    assert episode_analysis_fields(episode)['wrong_height_reference_near_goal'] is False


@pytest.mark.parametrize('points, expected', [
    ([[-100, 0, -250], [0, 0, 0]], True),
    ([[0, 0, 0], [0, 0, 250]], True),
    ([[-100, 0, -150], [0, 0, 0]], False),
    ([[-100, 51, -250], [100, 51, 250]], False),
    ([[51, 0, 0], [51, 0, 250]], False),
])
def test_goal_xy_risk_checks_entire_circle_intersection(points, expected):
    from rac_harness.paired_statistics import episode_analysis_fields
    episode = dict(robot=dict(start=points[0], goal=[0, 0, 0]),
                   reference_path=dict(points=points))
    assert episode_analysis_fields(episode)['wrong_height_reference_near_goal'] is expected
