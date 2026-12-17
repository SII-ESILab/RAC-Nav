"""Paired estimates with map-cluster bootstrap and explicit denominators.

All conditions and route families on a resampled map stay together. Confidence
intervals describe variation across maps; task means remain episode-weighted.
"""
from collections import Counter, defaultdict
import itertools

import numpy as np

from .metric_contract import PRIMARY_METRICS, metric_number


def episode_analysis_fields(episode):
    robot = episode["robot"]
    points = np.asarray(episode.get('reference_path', {}).get('points', []), dtype=float)
    wrong_height = None
    if len(points) >= 2:
        goal = np.asarray(robot['goal'][:3], dtype=float)
        start, delta = points[:-1, :3], np.diff(points[:, :3], axis=0)
        xy_length2 = np.sum(delta[:, :2]**2, axis=1)
        fraction = np.divide(np.sum((goal[:2]-start[:, :2])*delta[:, :2], axis=1),
            xy_length2, out=np.zeros_like(xy_length2), where=xy_length2 > 0)
        near = start+fraction[:, None]*delta
        distance2 = np.sum((near[:, :2]-goal[:2])**2, axis=1)
        span = np.sqrt(np.divide(np.maximum(0, 50**2-distance2), xy_length2,
            out=np.ones_like(xy_length2), where=xy_length2 > 0))
        lo, hi = np.maximum(0, fraction-span), np.minimum(1, fraction+span)
        # Height is linear, so its largest error inside the XY circle is at an interval endpoint.
        z_error = np.maximum(np.abs(start[:, 2]+lo*delta[:, 2]-goal[2]),
                             np.abs(start[:, 2]+hi*delta[:, 2]-goal[2]))
        wrong_height = bool(np.any((distance2 <= 50**2) & (lo <= hi) & (z_error > 100)))
    return {"route_id": episode.get("route_id") or robot.get("reference_route_id"),
            "goal_height_change_cm": abs(float(robot["goal"][2]) - float(robot["start"][2])),
            "wrong_height_reference_near_goal": wrong_height}


def estimate(records, *, bootstrap_samples=2000, seed=0):
    if bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be positive")
    by_map = defaultdict(list)
    for map_id, value in records:
        by_map[map_id].append(float(value))
    maps = sorted(by_map)
    if not maps:
        return {"pairs": 0, "maps": 0, "mean": None, "map_macro_mean": None, "ci95": None}
    totals = np.array([sum(by_map[m]) for m in maps])
    counts = np.array([len(by_map[m]) for m in maps])
    ci = None
    if len(maps) > 1:
        draws = np.random.default_rng(seed).integers(len(maps), size=(bootstrap_samples, len(maps)))
        boot = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
        ci = np.percentile(boot, [2.5, 97.5]).tolist()
    return {"pairs": int(counts.sum()), "maps": len(maps), "mean": float(totals.sum() / counts.sum()),
            "map_macro_mean": float(np.mean(totals / counts)), "ci95": ci}


def _key(row):
    return row["map"], row["difficulty"], row["episode_id"]


def _applicable(row, metric):
    if metric == "Latency":
        return row.get(metric) not in (None, "")
    from .metrics import VERSION
    if metric == "DCR" and row.get('metric_contract_version') == VERSION:
        return row.get(metric) not in (None, "")
    return metric != "HCR" or int(row["ped_count"]) > 0


def primary_metrics(rows):
    from .metrics import VERSION, PRIMARY_METRICS as RELEASE_PRIMARY
    versions = {row.get("metric_contract_version") for row in rows}
    if VERSION in versions:
        if len(versions) != 1:
            raise ValueError("cannot mix scoring versions")
        return RELEASE_PRIMARY
    return PRIMARY_METRICS


def _groups(rows):
    groups = [("overall", rows)]
    for field in ("difficulty", "scene_category"):
        for value in sorted({row[field] for row in rows if row.get(field)}):
            groups.append((f"{field}:{value}", [row for row in rows if row.get(field) == value]))
    if all(row.get("goal_height_change_cm") not in (None, "") for row in rows):
        groups.extend((label, [row for row in rows if (float(row["goal_height_change_cm"]) > 100.0) == changed])
                      for label, changed in (("goal_height_change:over_1m", True), ("goal_height_change:at_most_1m", False)))
    return groups


def paired_method_differences(left, right, *, bootstrap_samples=2000, seed=0):
    lookup = {_key(row): row for row in right}
    if len(lookup) != len(right) or {_key(row) for row in left} != set(lookup) or len(left) != len(right):
        raise ValueError("paired methods require identical unique tasks")
    groups = []
    for label, rows in _groups(left):
        metrics = {}
        for metric in primary_metrics(rows):
            records = [(row["map"], metric_number(lookup[_key(row)], metric) - metric_number(row, metric))
                       for row in rows if _applicable(row, metric) and _applicable(lookup[_key(row)], metric)]
            metrics[metric] = estimate(records, bootstrap_samples=bootstrap_samples, seed=seed)
        groups.append({"group": label, "tasks": len(rows), "metrics": metrics})
    return {"difference": "right_minus_left", "bootstrap_unit": "map_with_all_route_families_and_conditions",
            "bootstrap_samples": bootstrap_samples, "seed": seed, "groups": groups}


def method_statistics(rows, *, bootstrap_samples=2000, seed=0):
    return [{"group": label, "tasks": len(subset),
             "compliance_bounds": compliance_bounds(subset),
             "metrics": {metric: estimate([(row["map"], metric_number(row, metric))
                          for row in subset if _applicable(row, metric)],
                          bootstrap_samples=bootstrap_samples, seed=seed)
                         for metric in primary_metrics(subset)}}
            for label, subset in _groups(rows)]


def compliance_bounds(rows):
    """Scoring-uncertainty bounds, distinct from statistical confidence intervals."""
    from .metrics import VERSION
    result = {}
    for metric in ('DCR', 'TCR'):
        selected = [row for row in rows if _applicable(row, metric)]
        upper = []
        missing = 0
        for row in selected:
            is_release = row.get('metric_contract_version') == VERSION
            weight = 'task_completed' if is_release else 'SR'
            if is_release and metric == 'DCR':
                weight = None
            if weight is not None and metric_number(row, weight) == 0:
                upper.append(0.)
            elif row.get(f'raw_{metric}_upper_bound') in (None, ''):
                missing += 1
            else:
                upper.append(metric_number(row, f'raw_{metric}_upper_bound'))
                if upper[-1] < metric_number(row, metric):
                    raise ValueError('Compliance upper bound is below the reported lower bound')
        result[metric] = dict(tasks=len(selected), missing=missing,
            lower=float(np.mean([metric_number(row, metric) for row in selected])) if selected else None,
            upper=float(np.mean(upper)) if upper and not missing else None)
    return result


def condition_differences(rows, *, bootstrap_samples=2000, seed=0):
    conditions = sorted({row["difficulty"] for row in rows})
    if len(conditions) == 1:
        return {"status": "not_applicable_single_condition", "conditions": conditions, "contrasts": []}
    if any(not row.get("route_id") for row in rows):
        return {"status": "unavailable_missing_route_id", "families": 0, "contrasts": []}
    families = defaultdict(dict)
    for row in rows:
        key = row["map"], row["route_id"]
        if row["difficulty"] in families[key]:
            raise ValueError("duplicate condition within a route family")
        families[key][row["difficulty"]] = row
    levels = ("static", "dynamic_moderate", "dynamic_high")
    complete = {key: values for key, values in families.items() if set(levels).issubset(values)}
    contrasts = []
    for low, high in itertools.combinations(levels, 2):
        metrics = {}
        for metric in primary_metrics(rows):
            records = [(map_id, metric_number(values[high], metric) - metric_number(values[low], metric))
                       for (map_id, _), values in complete.items()
                       if _applicable(values[low], metric) and _applicable(values[high], metric)]
            metrics[metric] = estimate(records, bootstrap_samples=bootstrap_samples, seed=seed)
        transitions = Counter(('success' if metric_number(values[low], 'SR') else 'failure') + '_to_' +
                              ('success' if metric_number(values[high], 'SR') else 'failure')
                              for values in complete.values())
        contrasts.append({"difference": f"{high}_minus_{low}", "families": len(complete), "metrics": metrics,
                          "success_transitions": {f'{a}_to_{b}': transitions[f'{a}_to_{b}']
                              for a in ('success', 'failure') for b in ('success', 'failure')}})
    return {"status": "complete" if len(complete) == len(families) else "incomplete_condition_families",
            "families": len(families), "complete_families": len(complete), "contrasts": contrasts}
