"""Baseline-03 social-activity episode and synchronized replay contract.

The contract keeps a pedestrian's authored schedule separate from the robot.
It is shared by offline generation, native playback and the benchmark runner.
Legacy dynamic-flow episodes keep their existing schemas and semantics.
"""

from __future__ import annotations

from copy import deepcopy
import math
from typing import Any

import numpy as np
from rac_navbench.data.social_motion import motion_positions
from rac_navbench.data.pedestrian_lifecycle import (
    is_resident, outside_journey_state, validate_lifecycle,
)


ACTIVITY_EPISODE_SCHEMA = "racnav_social_activity_episode_v1"
DYNAMIC_SUPERVISION_SCHEMA = "racnav_dynamic_supervision_frame_v1"
ACTIVITY_CATEGORIES = frozenset({"passage", "individual", "group"})
MAIN_ACTIVITY_IDS = frozenset({"passage", "book_pause", "cup_pause", "meeting_conversation"})
PHASE_KINDS = frozenset({"passage", "waiting_for_partner", "book_pause", "cup_pause", "conversation"})


def _finite(value: Any, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _route_points(actor: dict[str, Any]) -> np.ndarray:
    route = actor.get("route") or {}
    points = route.get("points", actor.get("route_points"))
    value = np.asarray(points, dtype=np.float64)
    if value.ndim != 2 or value.shape[0] < 2 or value.shape[1] < 3:
        raise ValueError(f"actor {actor.get('id')} needs at least two XYZ route points")
    if not np.isfinite(value[:, :3]).all():
        raise ValueError(f"actor {actor.get('id')} route contains non-finite coordinates")
    return value[:, :3]


def _activity(actor: dict[str, Any]) -> dict[str, Any]:
    value = actor.get("activity") or {"category": "passage", "id": "passage", "phases": []}
    if value.get("protocol_version") == 2:
        return value
    if value.get("category") not in ACTIVITY_CATEGORIES:
        raise ValueError(f"actor {actor.get('id')} has invalid activity category")
    if value.get("id") not in MAIN_ACTIVITY_IDS:
        raise ValueError(f"actor {actor.get('id')} uses an activity outside baseline-03")
    phases = value.get("phases") or []
    if len({round(_finite(phase["route_distance_cm"], "route_distance_cm"), 6) for phase in phases}) > 1:
        raise ValueError(f"actor {actor.get('id')} has more than one intermediate activity location")
    previous_end = None
    for phase in phases:
        if phase.get("kind") not in PHASE_KINDS:
            raise ValueError(f"actor {actor.get('id')} has invalid activity phase")
        start = _finite(phase.get("start_time_s"), "phase.start_time_s")
        end = _finite(phase.get("end_time_s"), "phase.end_time_s")
        if end <= start or (previous_end is not None and start < previous_end - 1e-6):
            raise ValueError(f"actor {actor.get('id')} activity phases overlap or have non-positive duration")
        previous_end = end
    return value


def validate_activity_actor(actor: dict[str, Any]) -> None:
    validate_lifecycle(actor)
    if actor.get("activity", {}).get("protocol_version") == 2:
        from rac_navbench.data.social_activity_itinerary import validate_actor
        validate_actor(actor)
        return
    actor_id = actor.get("id")
    if not isinstance(actor_id, str) or not actor_id:
        raise ValueError("activity actor needs a stable id")
    if actor.get("type") != "human":
        raise ValueError(f"activity actor {actor_id} must have type=human")
    points = _route_points(actor)
    speed = _finite(actor.get("speed_cm_s"), "speed_cm_s")
    start = _finite(actor.get("start_time_s", actor.get("start_delay_s", 0.0)), "start_time_s")
    end = _finite(actor.get("end_time_s", actor.get("planned_exit_time_s")), "end_time_s")
    if speed <= 0 or end <= start:
        raise ValueError(f"actor {actor_id} has invalid speed or active interval")
    if not np.allclose(np.asarray(actor.get("spawn"), dtype=float)[:3], points[0], atol=1e-6):
        raise ValueError(f"actor {actor_id} spawn must equal its first route point")
    route = actor.get("route") or {}
    if route.get("motion_mode") != "timed_activity_replay" or route.get("loop") is not False:
        raise ValueError(f"actor {actor_id} must use non-looping timed_activity_replay")
    activity = _activity(actor)
    category = activity["category"]
    phases = activity.get("phases") or []
    if category == "passage" and phases:
        raise ValueError(f"passage actor {actor_id} cannot have activity phases")
    if category != "passage" and not phases:
        raise ValueError(f"activity actor {actor_id} needs a non-empty phase timeline")
    route_length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
    if actor.get("motion"):
        motion = actor["motion"]
        times = np.asarray(motion["time_s"], dtype=float)
        positions = np.asarray(motion["points_cm"], dtype=float)
        yaw = np.asarray(motion["yaw_deg"], dtype=float)
        if (times.ndim != 1 or len(times) < 2 or positions.shape != (len(times), 3)
                or yaw.shape != times.shape or not np.isfinite(times).all()
                or not np.isfinite(positions).all() or not np.isfinite(yaw).all()
                or not (np.diff(times) > 0).all()):
            raise ValueError(f"actor {actor_id} has invalid explicit motion")
        if not (math.isclose(times[0], start, abs_tol=1e-6)
                and math.isclose(times[-1], end, abs_tol=1e-6)
                and np.allclose(positions[0], points[0]) and np.allclose(positions[-1], points[-1])):
            raise ValueError(f"actor {actor_id} motion endpoints disagree with authored lifetime")
        distances = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        for phase in phases:
            station = float(phase["route_distance_cm"])
            if not 0 <= station <= route_length+1e-6:
                raise ValueError(f"actor {actor_id} phase outside route")
            xyz = np.array([np.interp(station, distances, points[:, d]) for d in range(3)])
            window = times[(times >= phase["start_time_s"]) & (times <= phase["end_time_s"])]
            checks = np.r_[window, phase["start_time_s"], phase["end_time_s"]]
            if not np.allclose(motion_positions(motion, checks), xyz, atol=1e-5):
                raise ValueError(f"actor {actor_id} moves during activity phase")
        return
    pause_time = 0.0
    for phase in phases:
        route_distance = float(phase["route_distance_cm"])
        if route_distance < 0.0 or route_distance > route_length + 1e-6:
            raise ValueError(f"actor {actor_id} phase route distance is outside its route")
        expected_start = start + route_distance / speed + pause_time
        if not math.isclose(float(phase["start_time_s"]), expected_start, abs_tol=1e-3):
            raise ValueError(f"actor {actor_id} phase time disagrees with route arrival and prior pauses")
        pause_time += float(phase["end_time_s"]) - float(phase["start_time_s"])
    expected_end = start + route_length / speed + pause_time
    if not math.isclose(end, expected_end, abs_tol=1e-3):
        raise ValueError(f"actor {actor_id} end_time_s disagrees with route, speed and pauses")


def validate_activity_episode(episode: dict[str, Any]) -> None:
    if episode.get("schema_version") == "racnav_social_activity_episode_v2":
        from rac_navbench.data.social_activity_itinerary import validate_episode
        validate_episode(episode)
        return
    if episode.get("schema_version") != ACTIVITY_EPISODE_SCHEMA:
        raise ValueError("not a baseline-03 social-activity episode")
    level = episode.get("benchmark_level")
    if level not in {"dynamic_moderate", "dynamic_high"}:
        raise ValueError("activity episode level must be dynamic_moderate or dynamic_high")
    actors = episode.get("dynamic_agents")
    if not isinstance(actors, list):
        raise ValueError("dynamic_agents must be a list")
    seen = set()
    groups: dict[str, list[dict[str, Any]]] = {}
    for actor in actors:
        validate_activity_actor(actor)
        if actor["id"] in seen:
            raise ValueError(f"duplicate activity actor id: {actor['id']}")
        seen.add(actor["id"])
        activity = _activity(actor)
        if activity["category"] == "group":
            group_id = activity.get("group_id")
            if not isinstance(group_id, str) or not group_id:
                raise ValueError(f"group actor {actor['id']} needs group_id")
            groups.setdefault(group_id, []).append(actor)
    for group_id, members in groups.items():
        if len(members) != 2 or any(_activity(member)["id"] != "meeting_conversation" for member in members):
            raise ValueError(f"group {group_id} must be one complete two-person meeting conversation")
        conversation_windows = [
            [(float(p["start_time_s"]), float(p["end_time_s"])) for p in _activity(member)["phases"] if p["kind"] == "conversation"]
            for member in members
        ]
        if any(len(window) != 1 for window in conversation_windows) or conversation_windows[0] != conversation_windows[1]:
            raise ValueError(f"group {group_id} participants must share one conversation window")
        waits = [p for member in members for p in _activity(member)["phases"] if p["kind"] == "waiting_for_partner"]
        if len(waits) != 1 or not math.isclose(float(waits[0]["end_time_s"]), conversation_windows[0][0][0], abs_tol=1e-6):
            raise ValueError(f"group {group_id} must preserve one early-arrival wait")


def activity_state_at(actor: dict[str, Any], timestamp_s: float) -> dict[str, Any]:
    """Return authored presence and phase without consulting robot state."""
    now = _finite(timestamp_s, "timestamp_s")
    resident_state = outside_journey_state(actor, now)
    if resident_state is not None:
        return resident_state
    start = float(actor.get("start_time_s", actor.get("start_delay_s", 0.0)))
    end = float(actor.get("end_time_s", actor.get("planned_exit_time_s")))
    if now < start:
        return {"present": False, "phase": "not_entered", "phase_index": None}
    if now > end:
        return {"present": False, "phase": "exited", "phase_index": None}
    phases = _activity(actor).get("phases") or []
    for index, phase in enumerate(phases):
        if float(phase["start_time_s"]) <= now < float(phase["end_time_s"]):
            return {"present": True, "phase": phase["kind"], "phase_index": index,
                    "animation": phase.get("animation"), "props": deepcopy(phase.get("props", [])),
                    "activity_yaw_deg": phase.get("activity_yaw_deg"),
                    "phase_start_time_s": float(phase["start_time_s"]),
                    "phase_end_time_s": float(phase["end_time_s"]),
                    "phase_elapsed_s": now - float(phase["start_time_s"]),
                    "phase_remaining_s": float(phase["end_time_s"]) - now}
    return {"present": True, "phase": "passage", "phase_index": None,
            "animation": None, "props": [], "activity_yaw_deg": None}


def planned_position_at(actor: dict[str, Any], timestamp_s: float, *, prepared=None) -> list[float]:
    """Interpolate the timed route while retaining every authored pause."""
    if ((actor.get("activity_world") or {}).get("presence_policy")
            == "authored_journey_lifecycle" and not is_resident(actor)):
        start = float(actor.get("start_time_s", actor.get("start_delay_s", 0.0)))
        end = float(actor.get("end_time_s", actor.get("planned_exit_time_s")))
        if timestamp_s < start:
            return list(actor["motion"]["points_cm"][0])
        if timestamp_s > end:
            return list(actor["motion"]["points_cm"][-1])
    if actor.get("motion"):
        if prepared is not None:
            prepared.require_source(actor['motion'])
            return prepared.position_at(timestamp_s)
        return motion_positions(actor["motion"], [timestamp_s])[0].tolist()
    points = _route_points(actor)
    distances = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    start = float(actor.get("start_time_s", actor.get("start_delay_s", 0.0)))
    elapsed = max(0.0, float(timestamp_s) - start)
    travel = elapsed * float(actor["speed_cm_s"])
    for phase in _activity(actor).get("phases") or []:
        pause_start = float(phase["start_time_s"])
        pause_end = float(phase["end_time_s"])
        travel -= min(max(float(timestamp_s) - pause_start, 0.0), pause_end - pause_start) * float(actor["speed_cm_s"])
    travel = min(max(0.0, travel), float(distances[-1]))
    return [float(np.interp(travel, distances, points[:, dim])) for dim in range(3)]


def planned_progress_at(actor: dict[str, Any], timestamp_s: float) -> float:
    """Travelled path arc, retaining explicit pauses and speed transitions."""
    if actor.get("motion"):
        motion = actor["motion"]
        if motion.get('bounds_policy') == 'error':
            from rac_navbench.data.activity_world import require_motion_interval
            require_motion_interval(motion, [timestamp_s])
        points = np.asarray(motion["points_cm"], dtype=float)
        distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        return float(np.interp(timestamp_s, motion["time_s"], distance))
    elapsed = max(0.0, timestamp_s-float(actor.get("start_time_s", actor.get("start_delay_s", 0.0))))
    for phase in _activity(actor).get("phases", []):
        elapsed -= min(max(timestamp_s-float(phase["start_time_s"]), 0.0),
                       float(phase["end_time_s"])-float(phase["start_time_s"]))
    return min(max(0.0, elapsed*float(actor["speed_cm_s"])),
               float(np.linalg.norm(np.diff(_route_points(actor), axis=0), axis=1).sum()))


def planned_speed_at(actor: dict[str, Any], timestamp_s: float) -> float:
    if actor.get("motion"):
        motion = actor["motion"]
        if motion.get('bounds_policy') == 'error':
            from rac_navbench.data.activity_world import require_motion_interval
            require_motion_interval(motion, [timestamp_s])
        times = np.asarray(motion["time_s"], dtype=float)
        if timestamp_s < times[0] or timestamp_s >= times[-1]:
            return 0.0
        i = min(len(times)-2, max(0, int(np.searchsorted(times, timestamp_s, side="right"))-1))
        return float(np.linalg.norm(np.asarray(motion["points_cm"][i+1])-motion["points_cm"][i])/(times[i+1]-times[i]))
    return 0.0 if activity_state_at(actor, timestamp_s)["phase"] != "passage" else float(actor["speed_cm_s"])


def nested_pair_errors(moderate: dict[str, Any], high: dict[str, Any]) -> list[str]:
    """Check strict shared replay identity; no count multiplier is imposed."""
    errors: list[str] = []
    try:
        validate_activity_episode(moderate)
        validate_activity_episode(high)
    except (KeyError, TypeError, ValueError) as error:
        return [str(error)]
    for key in ("map_id", "base_episode_id", "split", "robot", "reference_path", "reference_motion", "execution_reference", "max_steps"):
        if moderate.get(key) != high.get(key):
            errors.append(f"task_mismatch:{key}")
    moderate_actors = {actor["id"]: actor for actor in moderate["dynamic_agents"]}
    high_actors = {actor["id"]: actor for actor in high["dynamic_agents"]}
    if moderate.get("schema_version") == "racnav_social_activity_episode_v2":
        if moderate.get("observation_windows") != high.get("observation_windows"):
            errors.append("observation_windows_changed")
        high_units = {u["id"]: u for u in high.get("activity_units", [])}
        for unit in moderate.get("activity_units", []):
            if high_units.get(unit["id"]) != unit:
                errors.append(f"shared_activity_unit_changed:{unit['id']}")
    if not moderate_actors:
        errors.append("moderate_core_empty")
    missing = sorted(set(moderate_actors) - set(high_actors))
    if missing:
        errors.append("missing_shared_actors:" + ",".join(missing))
    for actor_id in sorted(set(moderate_actors) & set(high_actors)):
        if moderate_actors[actor_id] != high_actors[actor_id]:
            errors.append(f"shared_replay_changed:{actor_id}")
    if not (set(high_actors) - set(moderate_actors)):
        errors.append("high_has_no_complete_activity_increment")
    return errors


def supervision_frame(
    *, timestamp_s: float, step: int, split: str, base_episode_id: str,
    episode_id: str, benchmark_level: str, source_run_id: str,
    actors: list[dict[str, Any]], actual_states: list[dict[str, Any]],
) -> dict[str, Any]:
    """Join actual readback with authored phases at one simulation time."""
    actual_by_id = {str(state.get("id")): state for state in actual_states}
    rows = []
    for actor in actors:
        authored = activity_state_at(actor, timestamp_s)
        actual = actual_by_id.get(actor["id"], {})
        pose = actual.get("pose")
        observed_present = actual.get("present")
        observed_present = None if observed_present is None else bool(observed_present)
        rows.append({
            "id": actor["id"], "group_id": _activity(actor).get("group_id"),
            "activity_category": _activity(actor)["category"], "activity_id": _activity(actor)["id"],
            "present": observed_present, "observed_present": observed_present,
            "authored_present": authored["present"], "authored_phase": authored["phase"],
            "authored_phase_index": authored.get("phase_index"),
            "authored_phase_start_time_s": authored.get("phase_start_time_s"),
            "authored_phase_end_time_s": authored.get("phase_end_time_s"),
            "authored_phase_elapsed_s": authored.get("phase_elapsed_s"),
            "authored_phase_remaining_s": authored.get("phase_remaining_s"),
            "animation_command": authored.get("animation"),
            "props_commanded_visible": [prop.get("asset") for prop in authored.get("props", [])],
            "planned_xyz_cm": planned_position_at(actor, timestamp_s),
            "actual_pose_cm_deg": None if pose is None else [float(value) for value in pose],
            "nav_mode": actual.get("nav_mode"),
            "observed_phase": actual.get("activity_phase"),
            "activity_command_acknowledged": actual.get("activity_command_acknowledged"),
            "lifecycle_policy": actual.get("lifecycle_policy"),
            "actual_arrival_error_cm": actual.get("actual_arrival_error_cm"),
            "cleanup_allowed": actual.get("cleanup_allowed"),
        })
    return {
        "schema_version": DYNAMIC_SUPERVISION_SCHEMA,
        "timestamp_s": float(timestamp_s), "step": int(step), "split": str(split),
        "base_episode_id": str(base_episode_id), "episode_id": str(episode_id),
        "benchmark_level": str(benchmark_level), "source_run_id": str(source_run_id),
        "actors": rows,
    }
