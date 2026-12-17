"""Five primary metrics and offline PointGoal diagnostics for benchmark 1.0."""
from __future__ import annotations

import json
import math
from pathlib import Path
import statistics

from .metric_contract import MetricDataError, STATIC_NA, INFRASTRUCTURE_FAILURES, ALGORITHM_FAILURES
from .dynamic_safety_metrics import compute_dynamic_safety_metrics

VERSION = 'socialnav_release_metrics_1_0'
# Frozen episode bytes and task hashes are independent of this scoring revision.
EPISODE_VERSION = 'socialnav_release_metrics_legacy'
# Preserve the frozen v1.0 raw schema. Reports use the paper's arrival-based SR.
REPORT_METRICS = ('SR', 'SafeSR', 'Strict-SafeSR', 'RAC-SR@80', 'RC', 'SPL', 'DCR', 'Ped.', 'Latency')


def report_values(row):
    nested = row.get('publication_metrics') or {}
    if isinstance(nested, str):
        nested = json.loads(nested)
    scores = {k: nested.get(k) for k in REPORT_METRICS}
    for field in ('RC', 'SPL', 'DCR', 'Latency'):
        if field not in nested:
            scores[field] = row.get(field)
    if 'SR' not in nested:
        scores['SR'] = row.get('task_completed', row.get('task_completed_mean'))
        scores['Strict-SafeSR'] = row.get('SR')
    if row.get('benchmark_invalid_episodes'):
        return dict.fromkeys(REPORT_METRICS)
    return scores


PRIMARY_METRICS = ('SR', 'RC', 'SPL', 'DCR', 'Latency')
DIAGNOSTIC_RADII_M = (0.5, 1.0, 2.0)
EXTRA_FIELDS = ('task_type', 'task_completed', 'task_completed_valid', 'human_contact_any',
                'contact_valid', 'Latency', 'latency_status', 'latency_decisions', 'latency_attempts',
                'latency_p50_s', 'latency_p95_s', 'policy_timeout_rate', 'policy_components',
                'pointgoal_diagnostics', 'contact_duration_s', 'contact_longest_duration_s',
                'contact_intervals', 'simulation_duration_s', 'vln_completion', 'publication_metrics')


def package_version(root):
    path = Path(root) / 'manifest.json' if root is not None else None
    return json.loads(path.read_text()).get('metric_contract_version') if path and path.is_file() else None


def contract():
    return dict(metric_contract_version=VERSION, primary_metrics=list(PRIMARY_METRICS),
        task_completion=dict(pointgoal=dict(horizontal_m=0.5, height_m=1.0, stop_required=False),
                             vln=dict(protocol='vln_stop_anchor_v1', stop_required=True,
                                      radius_m=dict(indoor=2., outdoor=3., mixed=2., boundary=2.),
                                      floor_side_labels_required=False, final_yaw_required=False)),
        metrics=dict(SR='S = task_completed AND NOT human_contact_any',
                     RC='1 if task_completed else maximum valid reference progress',
                     SPL='task_completed * reference_length / max(reference_length, actual_length)',
                     DCR='raw_DCR for every valid trajectory; no success, contact or RC weighting; null for zero distance',
                     Latency='equal-episode mean of observation-ready to executable-output seconds'),
        reference_length='calibrated expert XYZ route; not proven globally shortest',
        compliance_source='package-local Social Occupancy R42; complete actual XYZ denominator',
        auxiliary_metrics=['task_completed', 'HCR', 'NCT', 'TCR', 'raw_DCR', 'raw_TCR',
                           'contact_event_count', 'contact_duration_s', 'contact_longest_duration_s',
                           'latency_p50_s', 'latency_p95_s', 'policy_timeout_rate', 'policy_components'],
        contact=dict(source='geometry_proxy_from_step_data', robot_radius_cm=45, human_radius_cm=30,
                     z_threshold_cm=120, release_margin_cm=10, release_steps=3),
        pointgoal_diagnostics=dict(distance_thresholds_m=list(DIAGNOSTIC_RADII_M),
            contact_event_budgets_inclusive=[0, 3], include_pure_arrival=True,
            evaluation='prefix through first public sample satisfying XY and height',
            changes_runtime_termination=False),
        logging=dict(policy_calls='logs/policy_calls.jsonl', raw_outputs='logs/policy_outputs/',
            token_usage='only applicable components; unavailable and not applicable are distinct',
            component_roles='decision, policy, s1, s2; child calls are not extra end-to-end decisions'),
        aggregation='equal episode mean, separate task type and crowd level; algorithm failures retained',
        missing_values='null with validity/reason, never fabricated zero')


def _number(value, field, *, unit_interval=True):
    if field in ('SR', 'HCR', 'task_completed', 'human_contact_any') and isinstance(value, str) and value.lower() in ('true', 'false'):
        value = value.lower() == 'true'
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise MetricDataError(f'missing numeric {field}') from None
    if not math.isfinite(v) or v < 0 or (unit_interval and v > 1):
        raise MetricDataError(f'invalid {field}: {value!r}')
    return v


def _bool(value, field):
    if value in (True, 1, 'true', 'True', '1'):
        return True
    if value in (False, 0, 'false', 'False', '0'):
        return False
    raise MetricDataError(f'missing boolean {field}')


def arrival_spl(row):
    ref = _number(row.get('reference_path_length_cm'), 'reference_path_length_cm', unit_interval=False)
    actual = _number(row.get('actual_path_length_cm'), 'actual_path_length_cm', unit_interval=False)
    if not _bool(row.get('task_completed'), 'task_completed') or ref == 0:
        return 0.0
    return round(ref / max(ref, actual), 4)


def validate_result(row):
    if row.get('metric_contract_version') != VERSION:
        raise MetricDataError('1.0 metric version mismatch')
    if row.get('status') in INFRASTRUCTURE_FAILURES:
        if row['status'] == 'excluded' and not row.get('exclusion_list_id'):
            raise MetricDataError('excluded task needs a shared exclusion list')
        return False
    if row.get('status') not in ALGORITHM_FAILURES | {'success'}:
        raise MetricDataError('unclassified 1.0 termination status')
    if not all(_bool(row.get(k), k) for k in ('runtime_valid', 'algorithm_valid', 'task_completed_valid', 'contact_valid')):
        raise MetricDataError('incomplete task/contact evaluation')
    a, h = _bool(row.get('task_completed'), 'task_completed'), _bool(row.get('human_contact_any'), 'human_contact_any')
    s = float(a and not h)
    values = {k: _number(row.get(k), k) for k in ('SR', 'RC', 'SPL')}
    if (values['SR'] != s or values['RC'] < int(a)
            or not math.isclose(values['SPL'], arrival_spl(row), abs_tol=1e-9)):
        raise MetricDataError('1.0 completion/contact/metric inconsistency')
    if row.get('raw_DCR') in (None, ''):
        if (row.get('DCR') not in (None, '')
                or row.get('DCR_status') != 'not_applicable_zero_distance'
                or _number(row.get('actual_path_length_cm'), 'actual_path_length_cm', unit_interval=False) != 0):
            raise MetricDataError('undefined DCR requires a zero-distance trajectory')
    elif (row.get('DCR_status') != 'computed'
          or not math.isclose(_number(row.get('DCR'), 'DCR'), _number(row['raw_DCR'], 'raw_DCR'), abs_tol=1e-9)):
        raise MetricDataError('DCR must equal raw_DCR independently of success, contact and RC')
    if a != (row.get('status') == 'success'):
        raise MetricDataError('termination and pure task completion disagree')
    if row.get('Latency') in (None, ''):
        if row.get('latency_status') not in ('not_reported', 'no_executable_output', 'not_applicable'):
            raise MetricDataError('missing latency needs an explicit status')
    else:
        _number(row['Latency'], 'Latency', unit_interval=False)
        if row.get('latency_status') != 'valid':
            raise MetricDataError('numeric latency must be valid')
    return True


def _decoded(value):
    return json.loads(value) if isinstance(value, str) else value


def pointgoal_diagnostics(rows, goal, expected_humans):
    result = {}
    for radius in DIAGNOSTIC_RADII_M:
        hit = next((i for i, r in enumerate(rows)
                    if math.hypot(r['robot_pose'][0]-goal[0], r['robot_pose'][1]-goal[1]) <= radius*100
                    and abs(r['robot_pose'][2]-goal[2]) <= 100), None)
        value = dict(radius_m=radius, arrival=hit is not None, valid=True,
                     first_reach_step=None, first_reach_sim_time_s=None, contact_events=None,
                     sr_zero_contact=False, sr_contact_le_3=False)
        if hit is not None:
            safety = compute_dynamic_safety_metrics(rows[:hit+1], expected_human_count=expected_humans)
            if not safety['dynamic_safety_valid']:
                raise MetricDataError(safety['dynamic_safety_notes'])
            n = safety['HCR_event_count']
            pose = rows[hit]['robot_pose']
            value.update(first_reach_step=rows[hit].get('public_step', hit),
                         first_reach_sim_time_s=rows[hit]['sim_time_s'], contact_events=n,
                         horizontal_distance_m=math.hypot(pose[0]-goal[0], pose[1]-goal[1])/100,
                         height_difference_m=abs(pose[2]-goal[2])/100,
                         sr_zero_contact=n == 0, sr_contact_le_3=n <= 3)
        result[f'{radius:g}m'] = value
    return result


def contact_intervals(rows):
    """Sample-and-hold contact duration; debounce counts remain separate."""
    active, intervals = {}, []
    union_duration = longest = current = 0.0
    for k, row in enumerate(rows):
        t = float(row['sim_time_s'])
        dt = float(rows[k+1]['sim_time_s'])-t if k+1 < len(rows) else 0.0
        if dt < 0:
            raise MetricDataError('simulation clock moved backwards')
        pose = row['robot_pose']
        contacts = set()
        for human in row.get('nearby_agents', []):
            if human.get('type') != 'human' or (human.get('present') is False and human.get('activity_command_acknowledged') is True):
                continue
            p = human['pose']
            if math.hypot(pose[0]-p[0], pose[1]-p[1]) <= 75 and abs(pose[2]-p[2]) <= 120:
                contacts.add(str(human.get('id') or human.get('name') or human.get('actor_id')))
        for ident in active.keys() - contacts:
            start = active.pop(ident)
            intervals.append(dict(human_id=ident, start_s=start, end_s=t, duration_s=t-start, right_censored=False))
        for ident in contacts:
            active.setdefault(ident, t)
        if contacts:
            union_duration += dt
            current += dt
            longest = max(longest, current)
        else:
            current = 0.0
    end = float(rows[-1]['sim_time_s'])
    for ident, start in active.items():
        intervals.append(dict(human_id=ident, start_s=start, end_s=end, duration_s=end-start, right_censored=True))
    return dict(contact_duration_s=union_duration, contact_longest_duration_s=longest,
                contact_intervals=intervals, simulation_duration_s=end-float(rows[0]['sim_time_s']))


def latency_statistics(calls):
    decisions = [r for r in calls if r.get('is_decision') is True]
    good = [r for r in decisions if r.get('status') == 'ok']
    times = []
    for r in good:
        start, end = int(r['observation_ready_ns']), int(r['output_ready_ns'])
        if end < start:
            raise MetricDataError('invalid decision timing')
        times.append((end-start)/1e9)
    ordered = sorted(times)
    components = {}
    for role in sorted({r['role'] for r in calls}):
        selected = [r for r in calls if r['role'] == role]
        components[role] = dict(calls=len(selected), timeouts=sum(r['status'] == 'timeout' for r in selected),
                               client_total_s=sum(float(r['attempt_wall_s']) for r in selected))
        usage = [r['usage'] for r in selected if r.get('usage') is not None]
        components[role]['usage_status'] = ('reported' if len(usage) == len(selected)
            else 'partial' if usage else 'not_reported' if any(r.get('supports_token_usage') for r in selected) else 'not_applicable')
        if usage:
            components[role]['usage'] = {key: sum(int(u[key]) for u in usage) if all(key in u for u in usage) else None
                                        for key in ('input_tokens', 'output_tokens', 'cached_input_tokens')}
    return dict(Latency=statistics.mean(times) if times else None,
        latency_status='valid' if times else 'no_executable_output' if calls else 'not_reported',
        latency_decisions=len(times), latency_attempts=len(decisions),
        latency_p50_s=statistics.median(times) if times else None,
        latency_p95_s=ordered[max(0, math.ceil(.95*len(ordered))-1)] if times else None,
        policy_timeout_rate=sum(r['status'] == 'timeout' for r in decisions)/len(decisions) if decisions else None,
        policy_components=components)


def compute_metrics(episode, status, result, episode_dir, runtime_s, max_steps, error=None,
                    *, vln_task=None, latency_applicable=True, **kwargs):
    # Reuse the measured trajectory, geometry and compliance queries unchanged.
    from . import episode_metrics as core
    verdict = None
    scoring_episode = episode
    if vln_task is not None and status not in INFRASTRUCTURE_FAILURES:
        from . import vln_arrival
        events = core.load_step_data(Path(episode_dir)/'logs/events.jsonl')
        stops = [e for e in events if e.get('event') == 'policy_stop']
        rows = core.load_step_data(Path(episode_dir)/'logs/step_data.jsonl')
        if len(stops) > 1 or (stops and (stops[0]['public_step'] != rows[-1]['public_step']
                or not math.isclose(stops[0]['sim_time_s'], rows[-1]['sim_time_s'], abs_tol=1e-4))):
            raise MetricDataError('trajectory continued after STOP or STOP is duplicated')
        def completion(pose):
            return vln_arrival.evaluate(vln_task, pose, stopped=bool(stops))['success']
        kwargs['task_completion'] = completion
        verdict = vln_arrival.evaluate(vln_task, rows[-1]['robot_pose'], stopped=bool(stops))
        scoring_episode = vln_arrival.scoring_episode(vln_task, episode)
    row = core.compute_metrics(scoring_episode, status, result, episode_dir, runtime_s, max_steps, error, **kwargs)
    row['metric_contract_version'] = VERSION
    row['task_type'] = 'vln' if vln_task else 'pointgoal'
    if status in INFRASTRUCTURE_FAILURES:
        return row
    a = bool(row['SR'])
    h = bool(row['HCR']) if row['ped_count'] else False
    rows = core.load_step_data(Path(episode_dir)/'logs/step_data.jsonl')
    if not row['ped_count'] and any(h.get('type') == 'human' for r in rows for h in r.get('nearby_agents', [])):
        raise MetricDataError('Static run contains unexpected agents')
    row.update(task_type='vln' if vln_task else 'pointgoal', task_completed=a, task_completed_valid=True,
               human_contact_any=h, contact_valid=True, SR=a and not h)
    row['DCR'] = row['raw_DCR']
    row['DCR_status'] = 'computed' if row['DCR'] is not None else 'not_applicable_zero_distance'
    row['SPL'] = arrival_spl(row)
    row.pop('Ref-SPL', None)
    row['pointgoal_diagnostics'] = None if vln_task else pointgoal_diagnostics(rows, episode['robot']['goal'], row['ped_count'])
    if verdict is not None:
        row.update(vln_completion=verdict, success_criterion=verdict['completion_protocol'],
            success_region=verdict['completion_protocol'], success_distance_cm=verdict['radius_m']*100,
            success_height_tolerance_cm=None, final_dist_cm=verdict['final_stop_anchor_distance_m']*100)
        row['TCR'] = row['raw_TCR'] if a else 0.
    row.update(contact_intervals(rows))
    from .publication_metrics import publication_metrics
    control_path = Path(episode_dir)/'logs/control_cycle.jsonl'
    control_ticks = core.load_step_data(control_path) if control_path.is_file() else []
    row['publication_metrics'] = publication_metrics(row, rows, control_ticks)
    calls = core.load_step_data(Path(episode_dir)/'logs/policy_calls.jsonl') if latency_applicable else []
    row.update(latency_statistics(calls))
    if not latency_applicable:
        row['latency_status'] = 'not_applicable'
    validate_result(row)
    (Path(episode_dir)/'metrics_release.json').write_text(json.dumps(row, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    return row


def aggregate(rows, group='overall', filter_fn=lambda row: True):
    subset = [r for r in rows if filter_fn(r)]
    valid = [r for r in subset if validate_result(r)]
    if len({r.get('task_type', 'pointgoal') for r in valid}) > 1:
        raise MetricDataError('PointGoal and VLN must be aggregated separately')
    unresolved = any(r.get('status') == 'benchmark_invalid' for r in subset)
    signatures = {r.get('evaluation_batch_signature') for r in subset}
    reportable = bool(subset) and not unresolved and len(signatures) == 1 and not (signatures & {None, ''}) and all(
        r.get('run_kind') == 'formal' and _bool(r.get('reportable'), 'reportable') for r in subset)
    out = dict(group=group, episodes=len(subset), algorithm_valid_episodes=len(valid),
               dynamic_safety_valid_episodes=sum(int(r.get('ped_count', 0)) > 0 for r in valid),
               benchmark_invalid_episodes=len(subset)-len(valid), reportable=reportable,
               evaluation_status='complete' if reportable else 'nonformal_or_incomplete')
    for field in PRIMARY_METRICS:
        selected = [r for r in valid if r.get(field) not in (None, '')]
        out[field] = statistics.mean(_number(r[field], field, unit_interval=field != 'Latency') for r in selected) if selected and not unresolved else None
        out[field+'_valid_episodes'] = len(selected)
    for field in ('task_completed', 'HCR', 'NCT', 'TCR', 'raw_DCR', 'raw_TCR', 'contact_duration_s', 'contact_longest_duration_s'):
        selected = [r for r in valid if r.get(field) not in (None, '', STATIC_NA)]
        out[field+'_mean'] = statistics.mean(_number(r[field], field, unit_interval=False) for r in selected) if selected and not unresolved else None
        out[field+'_valid_episodes'] = len(selected)
    for field in ('raw_DCR', 'raw_TCR'):
        selected = [r for r in valid if _number(r['SR'], 'SR') == 1 and r.get(field) not in (None, '')]
        out[field+'_success_mean'] = statistics.mean(_number(r[field], field) for r in selected) if selected and not unresolved else None
        out[field+'_success_episodes'] = len(selected)
    out['HCR'] = out['HCR_mean'] if out['dynamic_safety_valid_episodes'] else STATIC_NA
    out['NCT'] = out['NCT_mean']
    out['TCR'] = out['TCR_mean']
    out['pointgoal_diagnostics'] = {}
    for radius in DIAGNOSTIC_RADII_M:
        key = f'{radius:g}m'
        selected = [_decoded(r['pointgoal_diagnostics'])[key] for r in valid if r.get('pointgoal_diagnostics') not in (None, '')]
        out['pointgoal_diagnostics'][key] = dict(episodes=len(selected), **{
            field: statistics.mean(float(d[field]) for d in selected) if selected and not unresolved else None
            for field in ('arrival', 'sr_zero_contact', 'sr_contact_le_3')})
    publication_rows = [_decoded(r['publication_metrics']) for r in valid if r.get('publication_metrics')]
    if publication_rows and len(publication_rows) == len(valid) and not unresolved:
        out['publication_metrics'] = {}
        for metric in ('SR', 'SafeSR', 'Strict-SafeSR', 'SPL', 'RC', 'DCR', 'RAC-SR@80', 'Ped.'):
            values = [float(r[metric]) for r in publication_rows if r[metric] is not None]
            complete = metric not in ('SafeSR', 'RAC-SR@80') or len(values) == len(publication_rows)
            out['publication_metrics'][metric] = statistics.mean(values) if values and complete else None
        waiting = [r for r in publication_rows if r.get('control_ticks', 0)]
        ticks = sum(r['control_ticks'] for r in waiting)
        out['publication_metrics']['Wait'] = (
            sum(r['Wait']*r['control_ticks'] for r in waiting)/ticks if ticks else None)
        out['publication_metrics']['wait_breakdown'] = {
            label:sum(r['wait_breakdown'][label]*r['control_ticks'] for r in waiting)/ticks
            for label in ('Plan','Yield','Look','Recov.')} if ticks else None
    return out


def aggregate_rows(rows):
    versions = {r.get('metric_contract_version') for r in rows}
    if versions - {VERSION}:
        raise MetricDataError('cannot mix scoring versions')
    groups = [aggregate(rows)]
    for field in ('difficulty', 'scene_category'):
        for value in sorted({r[field] for r in rows if r.get(field)}):
            groups.append(aggregate(rows, str(value), lambda r: r.get(field) == value))
    return groups
