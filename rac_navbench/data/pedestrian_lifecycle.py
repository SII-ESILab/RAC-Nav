"""Opt-in persistent pedestrians, independent of camera and robot visibility.

The authored journey interval describes motion, not existence. Actors are
created during reset and remain visible and colliding until episode cleanup.
No map portal has been annotated by this contract, so it permits no despawn.
"""
from __future__ import annotations

import math
import hashlib
import json
import numpy as np

RESIDENT = "persistent_resident_v1"
HUMAN_CAPSULE_RADIUS_CM = 42.0
HUMAN_CAPSULE_HALF_HEIGHT_CM = 96.0
HUMAN_CAPSULE_TOTAL_HEIGHT_CM = 2.0 * HUMAN_CAPSULE_HALF_HEIGHT_CM
HUMAN_HUMAN_MIN_SURFACE_CLEARANCE_CM = 0.0


def episode_speed_cm_s(spec):
    """Authored speed, with the existing legacy-route fallback."""
    if spec.get('speed_cm_s') is not None:
        return float(spec['speed_cm_s'])
    motion = spec.get('motion') or {}
    times = np.asarray(motion.get('time_s', []), dtype=float)
    points = np.asarray(motion.get('points_cm', []), dtype=float)
    if len(times) < 2 or points.shape != (len(times), 3):
        raise ValueError(f"{spec.get('id', '<actor>')}: motion cannot derive speed")
    dt = np.diff(times)
    distance = np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1)
    valid = (dt > 0) & np.isfinite(dt) & np.isfinite(distance)
    return max(float(np.max(distance[valid] / dt[valid])) if valid.any() else 0., 1.)


def pedestrian_motion_command(spec, state, pose, now, dt, progress_cm=None, *, prepared=None):
    """Shared UE/offline walking intent; collision response is backend-specific."""
    from rac_navbench.data.social_activity_itinerary import MOVING
    from rac_navbench.data.social_activity_protocol import planned_position_at
    if not math.isfinite(now + dt) or dt <= 0:
        raise ValueError('Finite time and positive command interval required')
    moving = (state['phase'] in MOVING if spec.get('activity', {}).get('protocol_version') == 2
              else state['phase'] == 'passage')
    moving = moving or (is_resident(spec) and state['phase'] == 'departure_pending')
    result = dict(speed_cm_s=0., yaw_deg=None, target_cm=None, progress_cm=progress_cm)
    if not state['present'] or not moving or pose is None:
        return result
    target = planned_position_at(spec, now + dt, prepared=prepared)
    if is_resident(spec):
        target, result['progress_cm'] = resident_motion_target(
            spec, now, dt, pose, progress_cm, prepared=prepared)
    delta = np.asarray(target[:2]) - np.asarray(pose[:2])
    distance = float(np.linalg.norm(delta))
    result['target_cm'] = np.asarray(target).tolist()
    if distance > 1e-6:
        result['yaw_deg'] = math.degrees(math.atan2(delta[1], delta[0]))
        result['speed_cm_s'] = min(episode_speed_cm_s(spec) * (1. if is_resident(spec) else 1.4), distance / dt)
    return result


def frozen_schedule_sha256(actors):
    """Stable digest of authored pedestrian motion, phases, and group timing."""
    frozen = []
    for actor in sorted(actors, key=lambda value: str(value.get("id", ""))):
        frozen.append({
            "id": actor.get("id"),
            "group_id": actor.get("group_id"),
            "start_time_s": actor.get("start_time_s"),
            "end_time_s": actor.get("end_time_s"),
            "motion": actor.get("motion"),
            "activity": actor.get("activity"),
        })
    payload = json.dumps(frozen, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def is_resident(actor):
    return (actor.get("lifecycle") or {}).get("policy") == RESIDENT


def validate_lifecycle(actor):
    lifecycle = actor.get("lifecycle")
    if not lifecycle:
        return
    if lifecycle.get("policy") != RESIDENT:
        raise ValueError("unknown pedestrian lifecycle policy")
    if actor.get("despawn_allowed") is not False:
        raise ValueError("resident pedestrians cannot permit despawn")
    if actor.get("exit_policy") != "episode_cleanup_only":
        raise ValueError("resident pedestrians can only be removed at episode cleanup")


def outside_journey_state(actor, timestamp_s):
    """Override legacy timed absence; return None inside the authored journey."""
    if not is_resident(actor):
        return None
    validate_lifecycle(actor)
    if actor.get('activity_world'):
        from rac_navbench.data.activity_world import state_at
        state = state_at(actor, timestamp_s)
        phase = actor['activity']['phases'][state['phase_index']]
        return dict(present=True, phase=state['phase'], phase_index=state['phase_index'],
                    animation=phase.get('animation'), props=phase.get('props', []),
                    activity_yaw_deg=phase.get('activity_yaw_deg'),
                    phase_start_time_s=phase['start_time_s'], phase_end_time_s=phase['end_time_s'],
                    phase_elapsed_s=state['phase_elapsed_s'], phase_remaining_s=state['phase_remaining_s'],
                    reason=state['reason'], site_id=state['site_id'])
    now = float(timestamp_s)
    if not math.isfinite(now):
        raise ValueError("nonfinite lifecycle time")
    start, end = float(actor["start_time_s"]), float(actor["end_time_s"])
    if start <= now <= end:
        return None
    return {"present": True, "phase": "resident_wait" if now < start else "departure_pending",
            "phase_index": None, "animation": None, "props": [],
            "lifecycle_policy": RESIDENT, "cleanup_allowed": False}


def resident_runtime_state(actor, authored, pose, *, arrival_tolerance_cm=10.):
    """Keep late pedestrians moving, including late arrival at terminal waits.

    Arrival uses actual XYZ. Missing pose is an execution error, never evidence
    of absence. No orientation/FOV or robot position participates in this rule.
    """
    if not is_resident(actor):
        return authored
    if not authored.get("present"):
        raise ValueError("resident pedestrian was marked absent")
    if pose is None or len(pose) < 3 or not np.isfinite(pose[:3]).all():
        raise RuntimeError("resident pedestrian requires actual pose readback")
    if authored.get("phase") not in {"departure_pending", "resident_wait"}:
        return authored
    motion = actor["motion"]
    if authored.get("phase") == "resident_wait" and authored.get("phase_index") is None:
        target = motion["points_cm"][0]
    elif authored.get("phase_index") is not None:
        phase = actor["activity"]["phases"][authored["phase_index"]]
        target = [float(np.interp(phase["start_time_s"], motion["time_s"],
                                 np.asarray(motion["points_cm"])[:, d])) for d in range(3)]
    else:
        target = motion["points_cm"][-1]
    distance = float(np.linalg.norm(np.asarray(pose[:3])-target))
    return {**authored, "phase": "resident_wait" if distance <= arrival_tolerance_cm else "departure_pending",
            "actual_arrival_error_cm": distance, "cleanup_allowed": False}


def residency_motion(actor, start_s, end_s):
    """Clamped canonical trajectory over a full evaluation window, without expiry."""
    motion = actor["motion"]
    if motion.get('bounds_policy') == 'error':
        from rac_navbench.data.activity_world import require_motion_interval
        require_motion_interval(motion, [start_s, end_s])
    t = np.asarray(motion["time_s"], dtype=float)
    times = np.unique(np.r_[start_s, t[(t > start_s) & (t < end_s)], end_s])
    points = np.asarray(motion["points_cm"], dtype=float)
    return times, np.stack([np.interp(times, t, points[:, d]) for d in range(3)], axis=1)


def resident_motion_target(actor, now, dt, pose, progress_cm=None, *, prepared=None):
    """Follow ordered polyline segments when a pedestrian falls behind the clock.

    Never aim straight at an expired journey's endpoint across a corner. The
    clock limits desired progress; actual local projection limits reachable
    progress. Dense samples may share a control step only if the local chord
    stays within 2 cm of the ordered horizontal polyline. Larger corners and
    reversals remain target boundaries; folded routes cannot jump ahead.
    """
    motion = actor['motion']
    if prepared is None:
        points = np.asarray(motion['points_cm'], dtype=float)
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        arc = np.r_[0., np.cumsum(lengths)]
        times = motion['time_s']
    else:
        prepared.require_source(motion)
        points, lengths, arc, times = prepared.points, prepared.lengths, prepared.arc, prepared.times
    desired = float(np.interp(now+dt, times, arc))
    if progress_cm is None:
        progress_cm = float(np.interp(now, times, arc))
    speed = float(actor['speed_cm_s'])
    lower = max(0., progress_cm-10.)
    upper = min(float(arc[-1]), progress_cm+max(20., speed*dt*2))
    ids = np.flatnonzero((arc[:-1] <= upper) & (arc[1:] >= lower) & (lengths > 1e-8))
    actual = np.asarray(pose[:3], dtype=float)
    confirmed = progress_cm
    if len(ids):
        delta = points[ids+1]-points[ids]
        u = np.sum((actual-points[ids])*delta, axis=1)/(lengths[ids]**2)
        u = np.clip(u, np.maximum(0., (lower-arc[ids])/lengths[ids]),
                    np.minimum(1., (upper-arc[ids])/lengths[ids]))
        errors = np.linalg.norm(points[ids]+u[:, None]*delta-actual, axis=1)
        best = int(errors.argmin())
        confirmed = max(progress_cm, float(arc[ids[best]]+u[best]*lengths[ids[best]]))
    next_index = min(len(arc)-1, int(np.searchsorted(arc, confirmed+1e-6, side='right')))
    target_arc = min(desired, float(arc[next_index]), confirmed+speed*dt)
    target_arc = max(confirmed, target_arc)
    lookahead_arc = max(confirmed, min(desired, confirmed+speed*dt))
    if lookahead_arc > target_arc:
        # Include every intervening vertex, not just the destination. Ordered
        # projections prevent skipping an out-and-back excursion whose endpoints
        # happen to be close. Vertex distances bound the whole linear path.
        start = np.array([np.interp(confirmed, arc, points[:, d]) for d in range(2)])
        end = np.array([np.interp(lookahead_arc, arc, points[:, d]) for d in range(2)])
        chord = end-start
        norm2 = float(chord @ chord)
        vertices = points[(arc > confirmed) & (arc < lookahead_arc), :2]
        if norm2 > 1e-8:
            fractions = (vertices-start) @ chord / norm2
            deviations = np.linalg.norm(vertices-start-np.clip(fractions, 0., 1.)[:, None]*chord, axis=1)
            ordered = np.all(np.diff(np.r_[0., fractions, 1.]) >= -1e-8)
            if ordered and np.all(deviations <= 2.):
                target_arc = lookahead_arc
    target = np.array([np.interp(target_arc, arc, points[:, d]) for d in range(3)])
    return target, confirmed


def resident_pair_clearance(a, b, start_s, end_s):
    """Exact minimum distance of piecewise-linear trajectories including waits."""
    at, ap = residency_motion(a, start_s, end_s)
    bt, bp = residency_motion(b, start_s, end_s)
    times = np.union1d(at, bt)
    relative = np.stack([np.interp(times, at, ap[:, d])-np.interp(times, bt, bp[:, d])
                         for d in range(3)], axis=1)
    if len(times) == 1:
        return float(np.linalg.norm(relative[0])), float(times[0])
    delta = np.diff(relative, axis=0)
    u = np.clip(-np.sum(relative[:-1]*delta, axis=1)/np.maximum(np.sum(delta*delta, axis=1), 1e-20), 0, 1)
    distances = np.linalg.norm(relative[:-1]+u[:, None]*delta, axis=1)
    i = int(distances.argmin())
    return float(distances[i]), float(times[i]+u[i]*(times[i+1]-times[i]))


def vertical_capsule_pair_clearance(
        a, b, start_s, end_s, *, radius_cm=HUMAN_CAPSULE_RADIUS_CM,
        total_height_cm=HUMAN_CAPSULE_TOTAL_HEIGHT_CM):
    """Exact signed clearance between two upright capsules over linear motion.

    The returned distance is between capsule surfaces, not actor centers.  A
    value of zero is contact.  Unlike an XY-only threshold this handles actors
    on overlapping floors using the finite vertical axis segment of an Unreal
    capsule (half height minus radius).
    """
    radius = float(radius_cm)
    total_height = float(total_height_cm)
    if not (radius > 0.0 and total_height >= 2.0 * radius):
        raise ValueError("invalid upright capsule dimensions")
    at, ap = residency_motion(a, start_s, end_s)
    bt, bp = residency_motion(b, start_s, end_s)
    times = np.union1d(at, bt)
    relative = np.stack([
        np.interp(times, at, ap[:, dim]) - np.interp(times, bt, bp[:, dim])
        for dim in range(3)
    ], axis=1)
    axis_overlap_height = total_height - 2.0 * radius
    if len(times) == 1:
        vertical_gap = max(0., abs(float(relative[0, 2])) - axis_overlap_height)
        return float(np.hypot(np.linalg.norm(relative[0, :2]), vertical_gap) - 2. * radius), float(times[0])
    # Each linear interval has at most three quadratic pieces, split where
    # the vertical capsule axes start or stop overlapping. Evaluate the same
    # endpoints and clamped minima in arrays; no temporal sampling is used.
    left = relative[:-1]
    delta = np.diff(relative, axis=0)
    dz = delta[:, 2]
    moving_z = abs(dz) > 1e-12
    crossings = np.ones((len(left), 2))
    for column, boundary in enumerate((-axis_overlap_height, axis_overlap_height)):
        fraction = np.divide(boundary - left[:, 2], dz,
                             out=np.ones(len(left)), where=moving_z)
        crossings[:, column] = np.where(moving_z & (fraction > 0.) & (fraction < 1.), fraction, 1.)
    cuts = np.sort(np.column_stack((np.zeros(len(left)), crossings, np.ones(len(left)))), axis=1)
    lo, hi = cuts[:, :-1], cuts[:, 1:]
    middle_z = left[:, 2, None] + .5 * (lo + hi) * dz[:, None]
    sign = np.where(middle_z > axis_overlap_height, 1.,
                    np.where(middle_z < -axis_overlap_height, -1., 0.))
    offset = np.broadcast_to(left[:, None, :], (len(left), 3, 3)).copy()
    slope = np.broadcast_to(delta[:, None, :], offset.shape).copy()
    offset[:, :, 2] = np.where(sign != 0., sign * left[:, 2, None] - axis_overlap_height, 0.)
    slope[:, :, 2] = sign * dz[:, None]
    denominator = np.sum(slope * slope, axis=2)
    optimum = np.divide(-np.sum(offset * slope, axis=2), denominator,
                        out=lo.copy(), where=denominator > 1e-20)
    optimum = np.minimum(np.maximum(optimum, lo), hi)
    fractions = np.stack((lo, optimum, hi), axis=2)
    rel = left[:, None, None, :] + fractions[:, :, :, None] * delta[:, None, None, :]
    vertical_gap = np.maximum(0., abs(rel[:, :, :, 2]) - axis_overlap_height)
    distances = np.hypot(np.linalg.norm(rel[:, :, :, :2], axis=3), vertical_gap) - 2. * radius
    distances = np.where((hi > lo)[:, :, None], distances, np.inf)
    initial_distance = float(np.hypot(np.linalg.norm(relative[0, :2]),
                                     max(0., abs(float(relative[0, 2])) - axis_overlap_height)) - 2. * radius)
    index = np.unravel_index(int(np.argmin(distances)), distances.shape)
    best_distance = float(distances[index])
    if initial_distance <= best_distance:
        return initial_distance, float(times[0])
    interval, _, _ = index
    best_time = float(times[interval] + fractions[index] * (times[interval + 1] - times[interval]))
    return best_distance, best_time
