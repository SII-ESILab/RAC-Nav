"""Complete activity units and canonical, robot-independent pedestrian motion.

Version 2 is opt-in. Legacy activity episodes retain their original validator.
Units are metadata for generation/supervision, never extra policy observations.
"""
from __future__ import annotations

from collections import Counter
import math
import numpy as np
from rac_navbench.data.pedestrian_lifecycle import (
    HUMAN_HUMAN_MIN_SURFACE_CLEARANCE_CM,
    is_resident,
    resident_pair_clearance,
    validate_lifecycle,
    vertical_capsule_pair_clearance,
)

from rac_navbench.data.social_motion import motion_positions
from rac_navbench.data.social_activity_protocol import activity_state_at

SCHEMA = "racnav_social_activity_episode_v2"
MOVING = frozenset({"approach", "departure", "passage", "shared_walk"})
STATIONARY = frozenset({"waiting_for_partner", "conversation", "individual_pause", "resident_wait"})


def minimum_separation(a, b):
    """Exact separation for legacy lifetimes or persistent resident trajectories."""
    if is_resident(a) or is_resident(b):
        if not (is_resident(a) and is_resident(b)):
            raise ValueError("mixed lifecycle policies in one episode")
        if a.get('activity_world') or b.get('activity_world'):
            # New worlds have explicit finite coverage, including shared native
            # prehistory. Their caller must separately certify window coverage.
            lo = max(a['start_time_s'], b['start_time_s'])
            hi = min(a['end_time_s'], b['end_time_s'])
            if hi < lo:
                raise ValueError('activity worlds have no common coverage')
            return resident_pair_clearance(a, b, lo, hi)[0]
        # After both final waypoints the clamped residents remain stationary,
        # so this also bounds separation for arbitrarily long later waits.
        return resident_pair_clearance(a,b,0.,max(0.,a['end_time_s'],b['end_time_s']))[0]
    lo = max(a["start_time_s"], b["start_time_s"])
    hi = min(a["end_time_s"], b["end_time_s"])
    if hi < lo:
        return math.inf
    times = np.unique(np.r_[lo, hi, a["motion"]["time_s"], b["motion"]["time_s"]])
    times = times[(times >= lo) & (times <= hi)]
    relative = motion_positions(a["motion"], times) - motion_positions(b["motion"], times)
    if len(times) == 1:
        return float(np.linalg.norm(relative[0]))
    delta = np.diff(relative, axis=0)
    fraction = np.clip(-np.sum(relative[:-1]*delta, axis=1)
                       / np.maximum(np.sum(delta*delta, axis=1), 1e-20), 0, 1)
    return float(np.linalg.norm(relative[:-1] + fraction[:, None]*delta, axis=1).min())


def composition(actors):
    counts = Counter(a["activity"]["category"] for a in actors)
    return {"basis": "complete_person_journeys", "counts": dict(counts),
            "fractions": {k: counts[k]/max(1, len(actors)) for k in ("group", "individual", "passage")},
            "targets": {"group": .5, "individual": .25, "passage": .25}}


def exceeds_journey_speed(points, times, speed_cm_s):
    return np.max(np.linalg.norm(np.diff(points, axis=0), axis=1) / np.diff(times)) > speed_cm_s + 1e-5


def validate_actor(actor):
    validate_lifecycle(actor)
    if not isinstance(actor.get("id"), str) or not actor["id"] or actor.get("type") != "human":
        raise ValueError("itinerary actor needs a stable human id")
    motion = actor["motion"]
    t, p, yaw = (np.asarray(motion[k], dtype=float) for k in ("time_s", "points_cm", "yaw_deg"))
    if (t.ndim != 1 or len(t) < 2 or p.shape != (len(t), 3) or yaw.shape != t.shape
            or not all(np.isfinite(v).all() for v in (t, p, yaw)) or not (np.diff(t) > 0).all()):
        raise ValueError("invalid canonical motion")
    route = np.asarray(actor["route_points"], dtype=float)
    if (route.shape != p.shape or not np.array_equal(route, p)
            or actor["route"]["points"] != actor["route_points"]
            or actor["route"].get("motion_mode") != "timed_activity_replay"
            or actor["route"].get("loop") is not False):
        raise ValueError("v2 route must retain the canonical motion geometry")
    if (not np.allclose(p[0], actor["spawn"]) or not np.allclose(p[-1], actor["goal"])
            or abs(t[0]-actor["start_time_s"]) > 1e-6 or abs(t[-1]-actor["end_time_s"]) > 1e-6):
        raise ValueError("motion endpoints disagree with journey")
    speed = float(actor["speed_cm_s"])
    if not math.isfinite(speed) or speed <= 0 or exceeds_journey_speed(p, t, speed):
        raise ValueError("journey exceeds declared speed")
    activity = actor["activity"]
    if activity["category"] not in {"group", "individual", "passage"}:
        raise ValueError("invalid activity category")
    phases = activity["phases"]
    previous = t[0]
    for phase in phases:
        start, end = phase["start_time_s"], phase["end_time_s"]
        if (phase["kind"] not in MOVING | STATIONARY or end <= start
                or abs(start-previous) > 1e-6 or start < t[0]-1e-6 or end > t[-1]+1e-6):
            raise ValueError("phases must partition the complete lifetime")
        samples = np.r_[start, t[(t > start) & (t < end)], end]
        positions = motion_positions(motion, samples)
        if phase["kind"] in STATIONARY and not np.allclose(positions, positions[0], atol=1e-5):
            raise ValueError("stationary phase contains movement")
        if phase["kind"] in MOVING and np.linalg.norm(np.diff(positions, axis=0), axis=1).sum() < 1:
            raise ValueError("moving phase has no movement")
        previous = end
    if not phases or abs(previous-t[-1]) > 1e-6:
        raise ValueError("incomplete phase timeline")


def validate_episode(episode):
    if episode.get("schema_version") != SCHEMA or episode.get("benchmark_level") not in {"dynamic_moderate", "dynamic_high"}:
        raise ValueError("invalid itinerary episode")
    actors = episode["dynamic_agents"]
    by_id = {a["id"]: a for a in actors}
    if len(by_id) != len(actors):
        raise ValueError("duplicate actor id")
    for a in actors:
        validate_actor(a)
    claimed = []
    units = episode["activity_units"]
    if len({u["id"] for u in units}) != len(units):
        raise ValueError("duplicate unit id")
    for unit in units:
        ids = unit["members"]
        claimed.extend(ids)
        if not ids or any(i not in by_id for i in ids):
            raise ValueError("unit has missing members")
        members = [by_id[i] for i in ids]
        if any(a["activity"]["unit_id"] != unit["id"] or a["activity"]["category"] != unit["category"] for a in members):
            raise ValueError("unit identity mismatch")
        expected_stages = [{"actor_id": a["id"], "phases": a["activity"]["phases"]} for a in members]
        expected_goals = [{"actor_id": a["id"], "source_cm": a["spawn"], "goal_cm": a["goal"]} for a in members]
        if unit["stages"] != expected_stages or unit["source_goal"] != expected_goals:
            raise ValueError("unit stages or endpoints disagree with canonical actors")
        if unit["category"] == "group":
            walking = any(p["kind"] == "shared_walk" for a in members for p in a["activity"]["phases"])
            walking_limit = 4
            if episode.get('training_human_human_contract') == 'training_overlap_record_v1':
                walking_limit = int(episode.get('training_group_size_limit', 3))
                if not 2 <= walking_limit <= 5:
                    raise ValueError('invalid training walking group limit')
            if not 2 <= len(ids) <= (walking_limit if walking else 4):
                raise ValueError("invalid group size")
            joint = [[(p["kind"], p["start_time_s"], p["end_time_s"]) for p in a["activity"]["phases"]
                      if p["kind"] in {"conversation", "shared_walk"}] for a in members]
            if unit.get('mechanism') == 'service_queue' and 'roles' in unit:
                roles = unit.get('roles', {})
                server = roles.get('server')
                order = roles.get('queue_order', [])
                if (server not in ids or not isinstance(order, list)
                        or len(order) != len(ids)-1 or len(set(order)) != len(order)
                        or set(order) != set(ids)-{server}):
                    raise ValueError('service queue roles must cover all members exactly once')
                service = {a['id']: stages for a, stages in zip(members, joint)}
                if any(len(service[i]) != 1 or service[i][0][0] != 'conversation' for i in order):
                    raise ValueError('each queue visitor needs one service interval')
                ordered = [service[i][0] for i in order]
                if (service[server] != ordered
                        or any(a[2] > b[1] for a, b in zip(ordered, ordered[1:]))):
                    raise ValueError('server intervals must match queue order without overlap')
                joint_groups = [(stage, [by_id[server], by_id[i]]) for i, stage in zip(order, ordered)]
            else:
                if not joint[0] or any(v != joint[0] for v in joint[1:]):
                    raise ValueError("group joint stages must be synchronized")
                joint_groups = [(stage, members) for stage in joint[0]]
            if any(a.get("group_id") != unit["id"] for a in members):
                raise ValueError("group relation missing")
            for (kind, start, end), participants in joint_groups:
                times = np.unique(np.concatenate([[start, end], *[a["motion"]["time_s"] for a in participants]]))
                times = times[(times >= start) & (times <= end)]
                positions = [motion_positions(a["motion"], times) for a in participants]
                bound = 650 if kind == "shared_walk" else 350
                if any(np.linalg.norm(a-b, axis=1).max() > bound for i, a in enumerate(positions) for b in positions[:i]):
                    raise ValueError("group loses spatial cohesion during joint phase")
        elif len(ids) != 1:
            raise ValueError("independent activity must have one member")
    if sorted(claimed) != sorted(by_id):
        raise ValueError("every journey must belong to exactly one complete unit")
    windows = episode["observation_windows"]
    expected_windows = {'ordinary'} if episode.get('world_window') else {'ordinary', 'diagnostic'}
    if set(windows) != expected_windows or windows["ordinary"]["robot_departure_s"] != 0:
        raise ValueError("missing independent ordinary or diagnostic window")
    if episode.get('world_window'):
        from rac_navbench.data.activity_world import (
            require_actor_motion_interval, require_motion_interval, state_at,
        )
        authored_lifecycles = (
            episode['world_window'].get('population') == 'authored_journey_lifecycles'
        )
        interval = episode['world_window']['required_episode_interval_s']
        for actor in actors:
            if authored_lifecycles:
                require_actor_motion_interval(actor, interval)
                state = activity_state_at(actor, 0.)
                if state['present']:
                    state_at(actor, 0.)
            else:
                require_motion_interval(actor['motion'], interval)
                state_at(actor, 0.)
    for window in windows.values():
        if not math.isfinite(window["robot_departure_s"]):
            raise ValueError("invalid departure time")
    contact_policy = episode.get('pedestrian_contact_policy')
    if contact_policy not in (None, 'native_contact_review_v1'):
        raise ValueError('unknown pedestrian contact policy')
    if episode.get('training_human_human_contract') == 'training_overlap_record_v1' or contact_policy == 'native_contact_review_v1':
        return
    for i, a in enumerate(actors):
        for b in actors[:i]:
            lo = max(float(a['start_time_s']), float(b['start_time_s']))
            hi = min(float(a['end_time_s']), float(b['end_time_s']))
            if hi < lo:
                continue
            clearance, when = vertical_capsule_pair_clearance(a, b, lo, hi)
            if clearance < HUMAN_HUMAN_MIN_SURFACE_CLEARANCE_CM - 1e-5:
                raise ValueError(
                    f"human separation failed: {a['id']}, {b['id']} capsule "
                    f"surface clearance {clearance:.3f}cm at {when:.3f}s"
                )
