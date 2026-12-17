"""Deterministic target motion, independent of robot state and rendering."""
from __future__ import annotations

import numpy as np


class PreparedMotion:
    """Runtime-only arrays for an immutable authored motion.

    Keep this object outside episode dictionaries. Rebuild it when replacing a
    motion; no cache is shared between episodes and no UE observations are
    cached. Interpolation still uses NumPy's original per-coordinate operation.
    """

    def __init__(self, motion):
        self.motion = motion
        self.times = np.array(motion['time_s'], dtype=float, copy=True)
        self.points = np.array(motion['points_cm'], dtype=float, copy=True)
        if self.times.ndim != 1 or self.points.shape != (len(self.times), 3):
            raise ValueError('prepared motion requires matched times and XYZ points')
        self.coordinates = tuple(self.points[:, d].copy() for d in range(3))
        self.lengths = np.linalg.norm(np.diff(self.points, axis=0), axis=1)
        self.arc = np.r_[0., np.cumsum(self.lengths)]
        self.yaw = (np.unwrap(np.radians(np.asarray(motion['yaw_deg'], dtype=float)))
                    if 'yaw_deg' in motion else None)
        for values in (self.times, self.points, self.lengths, self.arc,
                       *self.coordinates, self.yaw):
            if values is not None:
                values.setflags(write=False)

    def require_source(self, motion):
        if self.motion is not motion:
            raise ValueError('prepared motion belongs to a different authored motion')

    def position_at(self, timestamp_s):
        if self.motion.get('bounds_policy') == 'error':
            from rac_navbench.data.activity_world import require_motion_interval
            require_motion_interval(self.motion, [timestamp_s])
        return [float(np.interp(timestamp_s, self.times, values))
                for values in self.coordinates]


def cumulative_distance(points):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]


def motion_positions(motion, times):
    # Legacy motion retains endpoint clamping. New activity worlds opt into
    # explicit finite coverage and must not silently fabricate terminal waits.
    if motion.get('bounds_policy') == 'error':
        from rac_navbench.data.activity_world import require_motion_interval
        require_motion_interval(motion, times)
    points = np.asarray(motion["points_cm"], dtype=float)
    return np.column_stack([
        np.interp(np.atleast_1d(times), motion["time_s"], points[:, dim])
        for dim in range(3)
    ])


def travel_profile(points, speed_cm_s, stop_distance_cm=None, acceleration_cm_s2=100.0):
    """Bound acceleration and lateral acceleration on a dense geometric path."""
    points = np.asarray(points, dtype=float)
    distance = cumulative_distance(points)
    required = np.unique(np.r_[distance, [] if stop_distance_cm is None else [stop_distance_cm]])
    required = required[np.r_[True, np.diff(required)>1e-6]]
    regular = np.arange(0.0, distance[-1], 10.0)
    insertion = np.searchsorted(required, regular)
    gap = np.minimum(abs(regular-required[np.minimum(insertion, len(required)-1)]),
                     abs(regular-required[np.maximum(0, insertion-1)]))
    samples = np.unique(np.r_[required, regular[gap >= 1.0],
                              [distance[-1]/2.0] if len(required)==2 else []])
    points = np.column_stack([np.interp(samples, distance, points[:, d]) for d in range(3)])
    delta = np.diff(points[:, :2], axis=0)
    heading = np.unwrap(np.arctan2(delta[:, 1], delta[:, 0]))
    yaw = np.r_[heading[0], (heading[:-1] + heading[1:]) / 2.0, heading[-1]]
    speed = np.full(len(samples), float(speed_cm_s))
    if len(points) > 2:
        ds = np.maximum((np.diff(samples)[:-1] + np.diff(samples)[1:]) / 2.0, 1e-6)
        curvature = np.abs(np.diff(heading)) / ds
        speed[1:-1] = np.minimum(speed[1:-1], np.sqrt(70.0 / np.maximum(curvature, 1e-9)))
    speed[0] = speed[-1] = 0.0
    yaw_change = np.abs(np.diff(yaw))
    turn_limit = np.radians(90.0)*np.diff(samples)/np.maximum(yaw_change, 1e-9)
    speed[:-1] = np.minimum(speed[:-1], turn_limit)
    speed[1:] = np.minimum(speed[1:], turn_limit)
    if stop_distance_cm is not None:
        speed[np.argmin(np.abs(samples - stop_distance_cm))] = 0.0
    for i in range(1, len(speed)):
        speed[i] = min(speed[i], np.sqrt(speed[i-1] ** 2 + 2 * acceleration_cm_s2 * (samples[i]-samples[i-1])))
    for i in range(len(speed)-2, -1, -1):
        speed[i] = min(speed[i], np.sqrt(speed[i+1] ** 2 + 2 * acceleration_cm_s2 * (samples[i+1]-samples[i])))
    dt = 2.0 * np.diff(samples) / np.maximum(speed[:-1] + speed[1:], 1e-6)
    return {"distance_cm": samples.tolist(), "time_s": np.r_[0.0, np.cumsum(dt)].tolist(),
            "points_cm": points.tolist(), "yaw_deg": np.degrees(yaw).tolist(),
            "speed_cm_s": speed.tolist()}


def compile_actor_motion(actor, profile):
    phases = actor["activity"].get("phases", [])
    start = float(actor["start_time_s"])
    distances = np.asarray(profile["distance_cm"])
    times = start + np.asarray(profile["time_s"])
    for phase in phases:
        times[distances > float(phase["route_distance_cm"]) + 1e-6] += float(phase["end_time_s"]) - float(phase["start_time_s"])
    rows = {float(t): (point, float(yaw)) for t, point, yaw in zip(times, profile["points_cm"], profile["yaw_deg"])}
    for phase in phases:
        index = int(np.argmin(np.abs(distances - phase["route_distance_cm"])))
        point = profile["points_cm"][index]
        begin, end = float(phase["start_time_s"]), float(phase["end_time_s"])
        route_yaw = float(profile["yaw_deg"][index])
        target = phase.get("activity_yaw_deg")
        target = route_yaw if target is None else route_yaw + ((float(target)-route_yaw+180) % 360 - 180)
        # Adjacent activity phases retain the same facing; only the final phase
        # turns back towards departure before walking resumes.
        prior = next((p for p in phases if abs(float(p["end_time_s"])-begin)<1e-6), None)
        following = next((p for p in phases if abs(float(p["start_time_s"])-end)<1e-6), None)
        turns = int(prior is None) + int(following is None)
        required_turn_time = abs(target-route_yaw)/90.0
        if turns and required_turn_time*turns > end-begin+1e-6:
            raise ValueError("activity phase is too short for bounded facing transitions")
        transition = min((end-begin)/max(turns, 1), max(required_turn_time, 0.1))
        rows[begin] = (point, target if prior else route_yaw)
        if prior is None:
            rows[begin+transition] = (point, target)
        if following is None:
            rows[end-transition] = (point, target)
        rows[end] = (point, target if following else route_yaw)
    # Equivalent phase/path arrival calculations can differ by 1e-12 seconds.
    # Coalesce equivalent arrivals, but retain the selected original clock.
    # Rounding every clock can shorten millisecond travel segments enough to
    # exceed their declared speed despite an unchanged, valid motion profile.
    coalesced = {round(t, 9): (t, value) for t, value in rows.items()}
    rows = {t: value for t, value in coalesced.values()}
    ordered = sorted(rows)
    return {"time_s": ordered, "points_cm": [rows[t][0] for t in ordered],
            "yaw_deg": [rows[t][1] for t in ordered],
            "source": "surface_constrained_acceleration_profile",
            "interpolation": "linear_position_unwrapped_yaw"}
