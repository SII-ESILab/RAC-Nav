#!/usr/bin/env python3
"""Dynamic-safety metric helpers for RAC-Nav evaluation logs.

HCR uses an explicit XY radius model and a vertical gate on every public sample.
"""

from __future__ import annotations

import math
from typing import Any


PSC_THRESHOLD_CM = 100.0
PSVR_THRESHOLD_CM = PSC_THRESHOLD_CM
ROBOT_RADIUS_CM = 45.0
HUMAN_RADIUS_CM = 30.0
Z_THRESHOLD_CM = 120.0
RELEASE_MARGIN_CM = 10.0
RELEASE_STEPS = 3


def _float_or_none(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _pose_xyz(pose: Any) -> tuple[float, float, float] | None:
    if not isinstance(pose, (list, tuple)) or len(pose) < 3:
        return None
    x = _float_or_none(pose[0])
    y = _float_or_none(pose[1])
    z = _float_or_none(pose[2])
    if x is None or y is None or z is None or not all(math.isfinite(v) for v in (x, y, z)):
        return None
    return x, y, z


def _human_states(row: dict[str, Any]) -> list[dict[str, Any]]:
    states = row.get("nearby_agents")
    if not isinstance(states, list):
        return []
    return [
        state
        for state in states
        if isinstance(state, dict) and state.get("type") == "human"
    ]


def _invalid_metrics(
    *,
    expected_human_count: int,
    observed_human_count: int,
    source: str,
) -> dict[str, Any]:
    return {
        "dynamic_safety_valid": False,
        "dynamic_safety_notes": source,
        "dynamic_safety_expected_humans": int(expected_human_count),
        "dynamic_safety_observed_humans": int(observed_human_count),
        "PSC": "",
        "PSC_threshold_cm": PSC_THRESHOLD_CM,
        "PSC_violation_steps": "",
        "PSC_total_steps": "",
        "PSVR@1m": "",
        "PSVR@1m_steps": "",
        "PSVR@1m_threshold_cm": PSVR_THRESHOLD_CM,
        "HCR": "",
        "HCR_event_count": "",
        "HCR_step_count": "",
        "min_human_distance_cm": "",
        "min_human_clearance_cm": "",
        "HCR_metric_source": source,
        "HCR_robot_radius_cm": ROBOT_RADIUS_CM,
        "HCR_human_radius_cm": HUMAN_RADIUS_CM,
        "HCR_z_threshold_cm": Z_THRESHOLD_CM,
        "HCR_release_margin_cm": RELEASE_MARGIN_CM,
        "HCR_release_steps": RELEASE_STEPS,
    }


def compute_dynamic_safety_metrics(
    step_rows: list[dict[str, Any]],
    *,
    expected_human_count: int = 0,
    psvr_threshold_cm: float = PSVR_THRESHOLD_CM,
    robot_radius_cm: float = ROBOT_RADIUS_CM,
    human_radius_cm: float = HUMAN_RADIUS_CM,
    z_threshold_cm: float = Z_THRESHOLD_CM,
    release_margin_cm: float = RELEASE_MARGIN_CM,
    release_steps: int = RELEASE_STEPS,
) -> dict[str, Any]:
    """Compute HCR and auxiliary personal-space fields from episode step rows.

    Units are Unreal centimeters. HCR counts per-human contact events using a
    conservative disc model in XY plus a Z gate. A contact episode is released
    only after ``release_steps`` consecutive separated observations, preventing
    a single sustained contact from becoming many events.
    """

    expected_human_count = int(expected_human_count or 0)
    if not step_rows:
        return _invalid_metrics(
            expected_human_count=expected_human_count,
            observed_human_count=0,
            source="missing_step_data",
        )

    radius_sum = float(robot_radius_cm) + float(human_radius_cm)
    release_steps = max(1, int(release_steps))
    human_track_state: dict[str, dict[str, Any]] = {}
    psvr_steps = 0
    hcr_steps = 0
    hcr_events = 0
    min_human_distance: float | None = None
    min_clearance: float | None = None
    complete_human_pose_steps = 0
    valid_robot_pose_steps = 0
    observed_human_ids_total: set[str] = set()

    for row in step_rows:
        robot = _pose_xyz(row.get("robot_pose"))
        if robot is None:
            continue
        valid_robot_pose_steps += 1

        step_psvr = False
        step_hcr = False
        observed_ids: set[str] = set()
        collision_observed_ids: set[str] = set()

        for idx, state in enumerate(_human_states(row)):
            actor_id = str(state.get("id") or state.get("name") or state.get("actor_id") or f"human_{idx}")
            human = _pose_xyz(state.get("pose"))
            inactive_confirmed = (
                state.get("present") is False
                and state.get("activity_command_acknowledged") is True
            )
            if human is None and not inactive_confirmed:
                # Active and legacy actors still require a real pose on every
                # cadence row. An authored absent state alone does not prove
                # the UE actor was successfully hidden and non-colliding.
                continue
            observed_ids.add(actor_id)
            observed_human_ids_total.add(actor_id)
            # Timed-activity actors stay in every cadence row before entry and
            # after exit. Their readback is lifecycle evidence, not a possible
            # human/robot contact counterpart while authored as absent.
            if inactive_confirmed:
                continue
            collision_observed_ids.add(actor_id)
            dx = robot[0] - human[0]
            dy = robot[1] - human[1]
            dz = abs(robot[2] - human[2])
            d_xy = math.hypot(dx, dy)
            if dz > float(z_threshold_cm):
                continue

            min_human_distance = d_xy if min_human_distance is None else min(min_human_distance, d_xy)
            clearance = d_xy - radius_sum
            min_clearance = clearance if min_clearance is None else min(min_clearance, clearance)

            if d_xy < float(psvr_threshold_cm):
                step_psvr = True

            contact = clearance <= 0.0
            track_state = human_track_state.setdefault(actor_id, {"active": False, "release_count": 0})
            if contact:
                step_hcr = True
                if not track_state["active"]:
                    hcr_events += 1
                    track_state["active"] = True
                track_state["release_count"] = 0
            elif track_state["active"]:
                if clearance > float(release_margin_cm):
                    track_state["release_count"] += 1
                    if track_state["release_count"] >= release_steps:
                        track_state["active"] = False
                        track_state["release_count"] = 0
                else:
                    track_state["release_count"] = 0

        for actor_id, track_state in human_track_state.items():
            if actor_id in collision_observed_ids or not track_state["active"]:
                continue
            track_state["release_count"] += 1
            if track_state["release_count"] >= release_steps:
                track_state["active"] = False
                track_state["release_count"] = 0

        if expected_human_count > 0 and len(observed_ids) >= expected_human_count:
            complete_human_pose_steps += 1
        if step_psvr:
            psvr_steps += 1
        if step_hcr:
            hcr_steps += 1

    if valid_robot_pose_steps != len(step_rows):
        return _invalid_metrics(expected_human_count=expected_human_count,
                                observed_human_count=len(observed_human_ids_total),
                                source="incomplete_robot_pose_cadence")
    observed_human_count = len(observed_human_ids_total)
    if expected_human_count > 0 and complete_human_pose_steps == 0:
        return _invalid_metrics(
            expected_human_count=expected_human_count,
            observed_human_count=0,
            source="missing_human_pose_data",
        )
    if expected_human_count > 0 and observed_human_count < expected_human_count:
        return _invalid_metrics(
            expected_human_count=expected_human_count,
            observed_human_count=observed_human_count,
            source=f"partial_human_pose_data_observed_{observed_human_count}_of_{expected_human_count}",
        )
    if expected_human_count > 0 and complete_human_pose_steps != valid_robot_pose_steps:
        return _invalid_metrics(
            expected_human_count=expected_human_count,
            observed_human_count=observed_human_count,
            source=(
                "incomplete_human_pose_cadence_"
                f"{complete_human_pose_steps}_of_{valid_robot_pose_steps}_robot_steps"
            ),
        )

    source = "geometry_proxy_from_step_data"
    psc_total_steps = complete_human_pose_steps if expected_human_count > 0 else valid_robot_pose_steps
    psc = 1.0 if psc_total_steps <= 0 else 1.0 - (float(psvr_steps) / float(psc_total_steps))
    psc = max(0.0, min(1.0, psc))
    pcr = int(hcr_events > 0)
    return {
        "dynamic_safety_valid": True,
        "dynamic_safety_notes": source,
        "dynamic_safety_expected_humans": int(expected_human_count),
        "dynamic_safety_observed_humans": int(observed_human_count),
        "PSC": round(float(psc), 4),
        "PSC_threshold_cm": round(float(psvr_threshold_cm), 3),
        "PSC_violation_steps": int(psvr_steps),
        "PSC_total_steps": int(psc_total_steps),
        "PSVR@1m": int(psvr_steps > 0),
        "PSVR@1m_steps": int(psvr_steps),
        "PSVR@1m_threshold_cm": round(float(psvr_threshold_cm), 3),
        "HCR": pcr,
        "HCR_event_count": int(hcr_events),
        "HCR_step_count": int(hcr_steps),
        "min_human_distance_cm": "" if min_human_distance is None else round(float(min_human_distance), 3),
        "min_human_clearance_cm": "" if min_clearance is None else round(float(min_clearance), 3),
        "HCR_metric_source": source,
        "HCR_robot_radius_cm": round(float(robot_radius_cm), 3),
        "HCR_human_radius_cm": round(float(human_radius_cm), 3),
        "HCR_z_threshold_cm": round(float(z_threshold_cm), 3),
        "HCR_release_margin_cm": round(float(release_margin_cm), 3),
        "HCR_release_steps": int(release_steps),
    }
