"""Frozen seven-metric protocol shared by runtime and offline evaluation."""
from __future__ import annotations
import math
from typing import Any

METRIC_CONTRACT_VERSION = "social_occupancy_seven_metrics_v2_uncovered_noncompliant"
PRIMARY_METRICS = ("SR", "RC", "SPL", "NCT", "HCR", "DCR", "TCR")
SUCCESS_REGION = "cylindrical_2_5d_v1"
POSE_REFERENCE = "ue_navigation_actor_cm"
STATIC_NA = "not_applicable_no_dynamic_agents"
STATIC_REPORTABLE_METRICS = PRIMARY_METRICS
STATIC_NOT_APPLICABLE_METRICS = ("HCR",)
STATIC_DEFERRED_METRICS = ()
ALGORITHM_FAILURES = frozenset({"algorithm_failure", "failed", "timeout", "stuck_timeout", "quit", "manual_reset"})
INFRASTRUCTURE_FAILURES = frozenset({"benchmark_invalid", "excluded"})
ALGORITHM_VALID_DENOMINATOR = "All tested episodes including algorithm failures; infrastructure faults require retry or a shared exclusion list. Missing metric data raises an error."

class MetricDataError(ValueError):
    """Incomplete/incompatible evidence, never a fabricated metric value."""

class AlgorithmFailure(RuntimeError):
    """Model, planner, adapter or action failure during a valid test."""

class InfrastructureFailure(RuntimeError):
    """The runtime could not produce a valid episode result."""

class EvaluatedController:
    """Initialize after the initial metric sample; classify adapter failures."""
    def __init__(self, factory):
        self.factory, self.controller = factory, None
        self._initialization_error = None

    def start(self):
        pass

    def stop(self):
        if self.controller is not None:
            self.controller.stop()

    def __getattr__(self, name):
        if self._initialization_error is not None:
            if isinstance(self._initialization_error, (InfrastructureFailure, AlgorithmFailure)):
                raise self._initialization_error
            raise AlgorithmFailure(f"adapter initialization: {self._initialization_error}")
        try:
            if self.controller is None:
                self.controller = self.factory()
                self.controller.start()
        except Exception as exc:
            self._initialization_error = exc
            if isinstance(exc, (InfrastructureFailure, AlgorithmFailure)):
                raise
            raise AlgorithmFailure(f"adapter initialization/{name}: {exc}") from exc
        try:
            value = getattr(self.controller, name)
        except (AttributeError, InfrastructureFailure, AlgorithmFailure):
            raise
        except Exception as exc:
            raise AlgorithmFailure(f"adapter {name}: {exc}") from exc
        if not callable(value):
            return value
        def call(*args, **kwargs):
            try:
                return value(*args, **kwargs)
            except (InfrastructureFailure, AlgorithmFailure):
                raise
            except Exception as exc:
                raise AlgorithmFailure(f"adapter {name}: {exc}") from exc
        return call

def reject_legacy_metrics(value: Any) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if key in {"PCR", "ACR"} or str(key).startswith(("PCR_", "ACR_")):
                raise MetricDataError(f"Retired metric field {key}; regenerate under {METRIC_CONTRACT_VERSION}")
            reject_legacy_metrics(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            reject_legacy_metrics(item)
    elif isinstance(value, str) and value in {"PCR", "ACR"}:
        raise MetricDataError(f"Retired primary metric {value}")

def validate_episode_contract(episode):
    reject_legacy_metrics(episode)
    for source in (episode, episode.get("robot", {})):
        for key, expected in (("success_distance_cm", 50.0), ("success_height_tolerance_cm", 100.0)):
            if key in source and float(source[key]) != expected:
                raise MetricDataError(f"{key} must be fixed at {expected}")
        if source.get("success_region", SUCCESS_REGION) != SUCCESS_REGION:
            raise MetricDataError("Incompatible success region; old XY early termination requires rerun")
        if source.get("pose_reference", POSE_REFERENCE) != POSE_REFERENCE:
            raise MetricDataError("Navigation actor, camera and ground coordinates cannot be mixed")

def goal_success(pose, goal):
    if len(pose) < 3 or len(goal) < 3 or not all(math.isfinite(float(x)) for x in (*pose[:3], *goal[:3])):
        raise MetricDataError("Success needs finite XYZ navigation positions")
    return (math.hypot(float(pose[0])-float(goal[0]), float(pose[1])-float(goal[1])) <= 50.0
            and abs(float(pose[2])-float(goal[2])) <= 100.0)

def metric_number(row, name):
    value = row.get(name)
    if name in {"SR", "HCR", "task_completed", "human_contact_any"} and isinstance(value, str) and value.lower() in {"true", "false"}:
        value = value.lower() == "true"
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise MetricDataError(f"{row.get('episode_id', '?')}: missing numeric {name}") from None
    if not math.isfinite(number) or number < 0 or (name != 'Latency' and number > 1):
        raise MetricDataError(f"Invalid {name}: {value!r}")
    return number

def validate_result(row):
    from .metrics import VERSION, validate_result as validate_release
    if row.get('metric_contract_version') == VERSION:
        return validate_release(row)
    reject_legacy_metrics(row)
    if row.get("metric_contract_version") != METRIC_CONTRACT_VERSION:
        raise MetricDataError("Result contract version mismatch; explicit log recomputation or rerun required")
    if row.get("status") in INFRASTRUCTURE_FAILURES:
        if row.get("status") == "excluded" and not row.get("exclusion_list_id"):
            raise MetricDataError("Excluded episodes require a shared exclusion list identifier")
        return False
    if row.get("status") not in ALGORITHM_FAILURES | {"success"}:
        raise MetricDataError(f"Unclassified result status: {row.get('status')}")
    if str(row.get("algorithm_valid")).lower() not in {"true", "1"}:
        raise MetricDataError("Algorithm failures cannot be removed from the denominator")
    values = {k: metric_number(row, k) for k in PRIMARY_METRICS if k != "HCR"}
    sr = values["SR"]
    if sr not in (0, 1) or bool(sr) != (row["status"] == "success"):
        raise MetricDataError("SR/status mismatch")
    if any(values[k] > sr + 1e-6 for k in ("SPL", "DCR", "TCR")) or values["RC"] < sr or values["NCT"] < 1-sr:
        raise MetricDataError("Seven-metric invariants violated")
    if int(row.get("ped_count", 0)):
        if metric_number(row, "HCR") not in (0, 1):
            raise MetricDataError("Per-episode HCR must be binary")
    elif row.get("HCR") != STATIC_NA:
        raise MetricDataError("Static HCR must be N/A")
    return True

METRIC_CONTRACT = {
    "SR": {"per_episode_formula": "I(dxy<=50cm and abs(dz)<=100cm)", "success_region": SUCCESS_REGION},
    "RC": {"per_episode_formula": "1 if SR else max accepted 3D reference progress / reference length", "xy_tolerance_cm": 100, "z_tolerance_cm": 100, "matcher": "continuous_corridor_3d_v1", "min_forward_window_cm": 50, "displacement_multiplier": 3, "backtrack_window_cm": 200},
    "SPL": {"per_episode_formula": "SR * Lref / max(Lref,Lrobot)", "length": "XYZ arc length; frozen calibrated expert reference, not a global shortest path"},
    "NCT": {"per_episode_formula": "min(executed_public_steps,budget)/budget if SR else 1"},
    "HCR": {"per_episode_formula": "I(any synchronized human contact)", "robot_radius_cm": 45, "human_radius_cm": 30, "z_threshold_cm": 120, "static_status": STATIC_NA},
    "DCR": {"per_episode_formula": "raw_DCR if SR else 0", "spatial_source": "released Social Occupancy R42", "distance": "complete actual XYZ arc length"},
    "TCR": {"per_episode_formula": "raw_TCR if SR else 0", "time": "actual simulation seconds including waiting", "spatial_source": "released Social Occupancy R42"},
}
for _name, _definition in METRIC_CONTRACT.items():
    _definition.update(range=[0.0, 1.0], higher_is_better=_name not in {"NCT", "HCR"}, denominator=ALGORITHM_VALID_DENOMINATOR, aggregate_formula="equal episode mean; HCR on dynamic subset")

def static_metric_contract():
    return {"metric_contract_version": METRIC_CONTRACT_VERSION,
            "primary_metrics": list(PRIMARY_METRICS),
            "reportable_after_runtime_eval": list(PRIMARY_METRICS),
            "not_applicable_no_dynamic_agents": ["HCR"],
            "runtime_required_metrics": ["DCR", "TCR"], "deferred_metrics": [],
            "success_region": SUCCESS_REGION, "success_distance_cm": 50.0,
            "success_height_tolerance_cm": 100.0, "pose_reference": POSE_REFERENCE,
            "public_sampling": "initial plus every executed environment step; synchronized paused UE readback",
            "social_occupancy_model": "R42 preprocessed once; outdoor XY; indoor support-height +/-35cm; mixed positive XYZ radius 10cm",
            "social_occupancy_uncovered": "noncompliant for scoring; observed/uncovered/outside/height_unmatched/height_ambiguous recorded separately",
            "aggregation_denominator": ALGORITHM_VALID_DENOMINATOR,
            "metrics": {k: dict(v) for k, v in METRIC_CONTRACT.items()}}
