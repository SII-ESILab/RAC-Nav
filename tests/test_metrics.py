import csv
import json
import time
from types import SimpleNamespace

import pytest

from rac_harness import metrics as release
from rac_harness.metric_contract import MetricDataError, validate_result
from rac_harness.policy_call_log import PolicyCallLog
from tests.test_seven_metrics import episode, samples
from tests.test_occupancy_compliance import wide_indoor_asset


def evaluate(tmp_path, *, contact=False, end=1000):
    ep = episode()
    rows = samples([[0, 0, 100], [end, 0, 100]])
    if contact:
        ep['dynamic_agents'] = [dict(id='h', type='human', role='pedestrian')]
        for r in rows:
            r['nearby_agents'] = [dict(id='h', type='human', pose=[0, 0, 100], present=True)]
    logs = tmp_path/'logs'
    logs.mkdir()
    (logs/'step_data.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
    row = release.compute_metrics(ep, 'success' if end == 1000 else 'algorithm_failure', '', tmp_path, 1., 20,
                            social_occupancy_root=wide_indoor_asset(tmp_path/'occupancy'))
    row.update(run_kind='formal', reportable=True, evaluation_batch_signature='fixture')
    return row


def test_contact_arrival_is_completed_but_not_paper_success(tmp_path):
    row = evaluate(tmp_path, contact=True)
    assert row['task_completed'] and row['human_contact_any']
    assert row['RC'] == row['SPL'] == 1 and row['SR'] == 0
    with pytest.raises(MetricDataError):
        validate_result(dict(row, SPL=0))
    assert row['DCR'] == row['raw_DCR'] == row['TCR'] == 1
    assert row['NCT'] == .05
    assert row['contact_duration_s'] == row['contact_longest_duration_s'] == 1
    assert row['Latency'] is None and row['latency_status'] == 'not_reported'
    assert validate_result(row)
    assert (tmp_path/'metrics_release.json').is_file()
    assert 'Ref-SPL' not in row


def test_publication_wait_weights_control_ticks(tmp_path):
    row = evaluate(tmp_path)
    short = dict(row, publication_metrics=dict(
        row['publication_metrics'], Wait=1., control_ticks=2,
        wait_breakdown={'Plan':1., 'Yield':0., 'Look':0., 'Recov.':0.}))
    long = dict(row, publication_metrics=dict(
        row['publication_metrics'], Wait=.25, control_ticks=8,
        wait_breakdown={'Plan':0., 'Yield':.25, 'Look':0., 'Recov.':0.}))
    result = release.aggregate([short, long])['publication_metrics']
    assert result['Wait'] == .4
    assert result['wait_breakdown'] == {'Plan':.2, 'Yield':.2, 'Look':0., 'Recov.':0.}


@pytest.mark.parametrize('end', [1, 500, 850])
def test_failed_routes_keep_distance_compliance_at_any_progress(tmp_path, end):
    row = evaluate(tmp_path, end=end)
    assert not row['task_completed'] and row['SR'] == row['SPL'] == 0
    assert row['RC'] < 1 and row['DCR'] == row['raw_DCR'] == 1
    assert validate_result(row)
    with pytest.raises(MetricDataError, match='must equal raw_DCR'):
        validate_result(dict(row, DCR=0))
    with pytest.raises(MetricDataError):
        validate_result(dict(row, metric_contract_version='socialnav_release_five_metrics_v1'))


def test_zero_distance_stays_in_task_counts_with_undefined_dcr(tmp_path):
    from rac_harness.aggregate_metrics import aggregate_rows
    from rac_harness.paired_statistics import method_statistics
    stationary = tmp_path/'stationary'; stationary.mkdir()
    moving = tmp_path/'moving'; moving.mkdir()
    zero, failed = evaluate(stationary, end=0), evaluate(moving, end=500)
    zero['episode_id'] = 'stationary'
    assert zero['DCR'] is zero['raw_DCR'] is None
    assert zero['DCR_status'] == 'not_applicable_zero_distance'
    for forged in (dict(zero, DCR=1), dict(zero, actual_path_length_cm=100)):
        with pytest.raises(MetricDataError):
            validate_result(forged)
    out = aggregate_rows([zero, failed])[0]
    assert out['algorithm_valid_episodes'] == 2 and out['SR'] == 0
    assert out['DCR'] == 1 and out['DCR_valid_episodes'] == 1
    stats = method_statistics([zero, failed], bootstrap_samples=5)[0]
    assert stats['compliance_bounds']['DCR'] == dict(tasks=1, missing=0, lower=1, upper=1)


def test_failed_route_keeps_uncovered_distance_in_denominator(tmp_path):
    row = evaluate(tmp_path, end=4000)
    assert not row['task_completed'] and row['RC'] == 0
    assert row['DCR'] == row['raw_DCR'] == pytest.approx(.75)


def test_wrong_success_and_missing_contact_are_rejected(tmp_path):
    row = evaluate(tmp_path)
    with pytest.raises(MetricDataError):
        release.validate_result(dict(row, human_contact_any=True))
    with pytest.raises(MetricDataError):
        release.validate_result(dict(row, contact_valid=False))
    row.update(Latency=2.5, latency_status='valid')
    assert release.validate_result(row)


def test_arrival_spl_with_detour_and_contact_from_csv():
    row = dict(task_completed='True', human_contact_any='True',
               reference_path_length_cm='9472.600', actual_path_length_cm='9534.923')
    assert release.arrival_spl(row) == 0.9935
    assert release.arrival_spl(dict(row, task_completed='False')) == 0
    assert release.arrival_spl(dict(row, actual_path_length_cm='0')) == 1


def test_prefix_thresholds_do_not_count_later_contacts():
    rows = []
    for k, x in enumerate([0, 800, 850, 900, 960, 1000, 1000, 1000]):
        rows.append(dict(robot_pose=[x, 0, 0], sim_time_s=k*.1, public_step=k, nearby_agents=[
            dict(id='a', type='human', pose=[x if k in (1, 2, 7) else x+1000, 0, 0]),
            dict(id='b', type='human', pose=[x if k == 4 else x+2000, 0, 0])]))
    d = release.pointgoal_diagnostics(rows, [1000, 0, 0], 2)
    assert [(d[k]['first_reach_step'], d[k]['contact_events']) for k in ('2m', '1m', '0.5m')] == [(1,1),(3,1),(4,2)]
    assert all(x['arrival'] and not x['sr_zero_contact'] and x['sr_contact_le_3'] for x in d.values())
    rows[1]['robot_pose'][2] = 200
    assert release.pointgoal_diagnostics(rows, [1000, 0, 0], 2)['2m']['first_reach_step'] == 2
    rows[1]['nearby_agents'].pop()
    with pytest.raises(MetricDataError):
        release.pointgoal_diagnostics(rows, [1000, 0, 0], 2)


def test_call_log_retains_output_failure_and_optional_usage(tmp_path):
    log = PolicyCallLog(tmp_path/'policy_calls.jsonl')
    with log.call(1, role='s1') as call:
        call['raw_output'] = {'selected': [[0,0], [1,0]]}
    with pytest.raises(TimeoutError), log.call(2, role='s2', supports_token_usage=True):
        raise TimeoutError('model timeout')
    rows = [json.loads(s) for s in log.path.read_text().splitlines()]
    assert len(rows) == 2 and rows[1]['status'] == 'timeout'
    assert rows[1]['output_ready_ns'] is None
    assert (tmp_path/rows[0]['raw_output_path']).is_file()
    stats = release.latency_statistics(rows)
    assert stats['latency_decisions'] == 1 and stats['latency_attempts'] == 2
    assert stats['policy_timeout_rate'] == .5
    assert stats['policy_components']['s1']['usage_status'] == 'not_applicable'
    assert stats['policy_components']['s2']['usage_status'] == 'not_reported'


def test_csv_and_equal_episode_latency_and_diagnostic_export(tmp_path):
    from rac_harness.unrealzoo_baseline_runner import write_csv, write_report, build_summary
    from rac_harness.aggregate_metrics import aggregate_rows
    from rac_harness.paired_statistics import method_statistics
    a = tmp_path/'a'; a.mkdir()
    b = tmp_path/'b'; b.mkdir()
    first, second = evaluate(a), evaluate(b, end=850)
    first.update(Latency=4., latency_status='valid', latency_decisions=1)
    second.update(Latency=2., latency_status='valid', latency_decisions=50)
    second['episode_id'] = 'b'
    write_csv(tmp_path/'results.csv', [first, second])
    with (tmp_path/'results.csv').open() as f:
        rows = list(csv.DictReader(f))
    out = aggregate_rows(rows)[0]
    assert (out['SR'], out['Latency']) == (.5, 3.)
    assert out['DCR'] == 1 and out['DCR_valid_episodes'] == 2
    assert out['pointgoal_diagnostics']['2m']['arrival'] == 1
    assert out['pointgoal_diagnostics']['0.5m']['arrival'] == .5
    stats = method_statistics(rows, bootstrap_samples=5)
    assert tuple(stats[0]['metrics']) == release.PRIMARY_METRICS
    assert stats[0]['compliance_bounds']['DCR']['upper'] == 1
    args = SimpleNamespace(metric_contract_version=release.VERSION, maps=['Demo'], difficulties=['static'],
                           method='Fixture', robot_type='go2', canary=False)
    summary = build_summary([first, second], args)
    write_report(tmp_path/'summary.md', summary)
    text = (tmp_path/'summary.md').read_text()
    assert 'Latency (s)' in text and '| NCT' not in text
    with pytest.raises(MetricDataError):
        release.aggregate_rows([first, dict(second, metric_contract_version='other')])


def test_public_policy_logger_validates_output_before_marking_ready(tmp_path):
    from rac_harness.policy_adapter import PolicyController
    from rac_harness.policy_sdk import VelocityAction, ActionSpec
    obj = PolicyController.__new__(PolicyController)
    obj.policy = SimpleNamespace(act=lambda obs: VelocityAction(.1, 0.))
    obj.tracker = None
    obj.action_spec = ActionSpec(.1, 1., 1.)
    obj.call_log = PolicyCallLog(tmp_path/'policy_calls.jsonl')
    obs = SimpleNamespace(public_step=1, sim_time_s=.1)
    obj._policy_act(obs, time.perf_counter_ns())
    obj.policy.act = lambda obs: VelocityAction(float('nan'), 0.)
    with pytest.raises(ValueError):
        obj._policy_act(obs, time.perf_counter_ns())
    calls = [json.loads(s) for s in obj.call_log.path.read_text().splitlines()]
    assert [r['status'] for r in calls] == ['ok', 'invalid_output']
