"""Strict, equal-episode aggregation. Missing primary metrics are errors."""
from __future__ import annotations
from .metric_contract import validate_result, metric_number, STATIC_NA, PRIMARY_METRICS

def aggregate_metric_status(rows, field):
    return sum(metric_number(row, field) for row in rows)/len(rows) if rows else None

def aggregate(rows, group, filter_fn):
    from .metrics import aggregate as aggregate_release, VERSION
    if any(r.get('metric_contract_version') == VERSION for r in rows):
        if any(r.get('metric_contract_version') != VERSION for r in rows):
            raise ValueError('cannot mix metric versions')
        return aggregate_release(rows, group, filter_fn)
    subset = [row for row in rows if filter_fn(row)]
    valid = [row for row in subset if validate_result(row)]
    dynamic = [row for row in valid if int(row.get("ped_count", 0)) > 0]
    means = {key: aggregate_metric_status(dynamic if key == "HCR" else valid, key)
             for key in PRIMARY_METRICS}
    if not dynamic:
        means["HCR"] = STATIC_NA
    unresolved = sum(row.get("status") == "benchmark_invalid" for row in subset)
    nonformal = any(str(row.get("reportable", "")).lower() not in {"true", "1"}
                    or row.get("run_kind") != "formal" for row in subset)
    signatures = {row.get("evaluation_batch_signature") for row in subset}
    mixed = len(signatures) > 1 or (bool(subset) and (None in signatures or "" in signatures))
    # Retain the unresolved task inventory; do not publish method-specific means
    # over a silently smaller set. Retry or explicit shared exclusions resolve it.
    if unresolved or nonformal or mixed:
        means = {key: None for key in PRIMARY_METRICS}
    successes = [row for row in valid if metric_number(row, "SR") == 1]
    spatial_successes = [row for row in successes if str(row.get("scene_category", "")).lower() in {"outdoor", "mixed"}]
    raw = {}
    for label, selected in (("success", successes), ("outdoor_mixed_success", spatial_successes)):
        for key in ("raw_DCR", "raw_TCR"):
            # Older synthetic results may omit auxiliary values; never apply
            # this optional diagnostic rule to primary metric denominators.
            raw[f"{key}_{label}_mean"] = (aggregate_metric_status(selected, key)
                if selected and all(row.get(key) not in (None, "") for row in selected) and not unresolved else None)
    return {"group": group, "episodes": len(subset), "algorithm_valid_episodes": len(valid),
            "benchmark_invalid_episodes": len(subset)-len(valid),
            "reportable": bool(subset) and not (unresolved or nonformal or mixed),
            "evaluation_status": "nonformal_or_unbound_execution" if nonformal or mixed else "pending_infrastructure_resolution" if unresolved else "complete",
            "dynamic_safety_valid_episodes": len(dynamic), **means, **raw,
            "SR_rate": means["SR"], "HCR_rate": means["HCR"],
            "mean_RC": means["RC"], "mean_SPL": means["SPL"], "mean_NCT": means["NCT"],
            "PSC_mean": aggregate_metric_status(dynamic, "PSC"),
            "NCT_numeric_episodes": len(valid)}

def aggregate_rows(rows):
    result = [aggregate(rows, "overall", lambda row: True)]
    for field in ("difficulty", "scene_category"):
        for value in sorted({row[field] for row in rows if row.get(field)}):
            result.append(aggregate(rows, str(value), lambda row: row.get(field) == value))
    return result
