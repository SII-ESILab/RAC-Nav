"""Keep a selected pixel goal fixed in world coordinates between S2 calls."""
from dataclasses import dataclass
import math

import numpy as np

from .pointgoal import body_to_world, camera_to_robot, local_goal, world_to_body


def pixel_ground_world(pixel_xy, frame, *, min_range_m=.35, max_range_m=10., source_frame_id=None,
                       embodiment=None):
    """Validate measured local ground without a semantic map or expert route."""
    if source_frame_id is not None and source_frame_id != frame.get("frame_id"):
        raise ValueError("prediction and RGB-D frame_id differ")
    depth = np.asarray(frame['depth_m']).squeeze()
    pixel = np.asarray(pixel_xy, float)
    if depth.ndim != 2 or pixel.shape != (2,) or not np.isfinite(pixel).all():
        raise ValueError('requires aligned depth and one finite original-image pixel')
    height, width = depth.shape
    transform = camera_to_robot(frame['camera_pose_cm_deg'], frame['pose_cm_deg'])
    intrinsic = np.asarray(frame['camera_intrinsics'], float)
    slope_limit, height_limit = 35., -.1
    if embodiment is not None:
        half, gap, step, slope_limit = (float(embodiment[k]) for k in
                                       ('half_height_cm', 'floor_gap_cm', 'step_height_cm', 'floor_angle_deg'))
        if (not np.isfinite([half, gap, step, slope_limit]).all() or half <= 0 or
                gap < 0 or step < 0 or not 0 < slope_limit < 90):
            raise ValueError('requires measured finite robot ground limits')
        # The task point is ground, while measured poses locate the capsule center.
        height_limit = (step-half-gap)/100.

    def project(offset):
        uv = pixel + offset
        # Half-up nearest-pixel sampling, shared with native coordinate decoding.
        u, v = np.floor(uv + .5).astype(int)
        if not (0 <= u < width and 0 <= v < height):
            raise ValueError('point or ground neighborhood is outside the image')
        z = float(depth[v, u])
        if not math.isfinite(z) or not 0 < z < 40:
            raise ValueError('point or ground neighborhood has invalid metric depth')
        return transform[:3, :3] @ (np.linalg.solve(intrinsic, [*uv, 1.]) * z) + transform[:3, 3]

    point = project([0, 0])
    distance = float(np.linalg.norm(point[:2]))
    if not min_range_m <= distance <= max_range_m:
        raise ValueError('selected point is outside the local goal range')
    ground = False
    # A fixed six-pixel span can cover multiple metres of a perfectly flat
    # floor near the horizon. Prefer the wider support, then shrink its image
    # footprint while retaining the same metric extent and slope checks.
    for radius in (3, 2, 1):
        try:
            a, b, c, d = (project(offset) for offset in
                          ([-radius, 0], [radius, 0], [0, -radius], [0, radius]))
        except ValueError:
            continue
        normal = np.cross(b-a, d-c)
        cosine = abs(normal[2]) / max(float(np.linalg.norm(normal)), 1e-10)
        if cosine >= math.cos(math.radians(slope_limit)) and max(np.linalg.norm(b-a), np.linalg.norm(d-c)) < 1.:
            ground = True
            break
    if not ground or point[2] >= height_limit:
        raise ValueError('selected point fails the local measured-ground check')
    xy = body_to_world([point[:2]], frame['pose_cm_deg'])[0]
    return np.r_[xy, frame['pose_cm_deg'][2] + point[2]*100.]


def adapt_pixel_ground(pixel_xy, frame, *, max_pixel_shift=16,
                       max_metric_shift_m=.15, max_bearing_shift_deg=5.):
    """Optionally repair a near-boundary pixel using measured geometry only.

    Preserve an already valid point. Otherwise select the closest image pixel
    whose ground check passes, while bounding both its 3D displacement and
    bearing change relative to the original measured point. This does not
    establish semantic compliance, obstacle clearance, or path reachability.
    """
    pixel = np.asarray(pixel_xy, float)
    try:
        point = pixel_ground_world(pixel, frame)
        return point, dict(corrected=False, raw_pixel_xy=pixel.tolist(),
                           selected_pixel_xy=pixel.tolist(), metric_shift_m=0., bearing_shift_deg=0.)
    except ValueError as original_error:
        failure = str(original_error)
    depth = np.asarray(frame['depth_m']).squeeze()
    if (pixel.shape != (2,) or not np.isfinite(pixel).all() or depth.ndim != 2
            or not 0 <= pixel[0] < depth.shape[1] or not 0 <= pixel[1] < depth.shape[0]):
        raise ValueError(failure)
    u, v = np.floor(pixel + .5).astype(int)
    if u >= depth.shape[1] or v >= depth.shape[0]:
        raise ValueError(failure)
    z = float(depth[v, u])
    if not math.isfinite(z) or not 0 < z < 40:
        raise ValueError('cannot bound correction without original measured depth')
    transform = camera_to_robot(frame['camera_pose_cm_deg'], frame['pose_cm_deg'])
    local = transform[:3, :3] @ (np.linalg.solve(frame['camera_intrinsics'], [*pixel, 1.]) * z) + transform[:3, 3]
    original_world = np.r_[body_to_world([local[:2]], frame['pose_cm_deg'])[0],
                           frame['pose_cm_deg'][2] + local[2]*100.]
    original_angle = math.atan2(local[1], local[0])
    offsets = sorted((dx*dx+dy*dy, dx, dy)
                     for dx in range(-max_pixel_shift, max_pixel_shift+1)
                     for dy in range(-max_pixel_shift, max_pixel_shift+1)
                     if 0 < dx*dx+dy*dy <= max_pixel_shift*max_pixel_shift)
    for _, dx, dy in offsets:
        candidate = pixel + [dx, dy]
        try:
            point = pixel_ground_world(candidate, frame)
        except ValueError:
            continue
        displacement = float(np.linalg.norm(point-original_world))/100.
        relative = local_goal(frame['pose_cm_deg'], point)
        angle = math.atan2(relative[1], relative[0])
        bearing_shift = abs((math.degrees(angle-original_angle)+180) % 360-180)
        if displacement <= max_metric_shift_m and bearing_shift <= max_bearing_shift_deg:
            return point, dict(corrected=True, raw_pixel_xy=pixel.tolist(),
                               selected_pixel_xy=candidate.tolist(), metric_shift_m=displacement,
                               bearing_shift_deg=bearing_shift, original_rejection=failure)
    raise ValueError('no nearby measured ground point preserves the selected target within correction limits: '+failure)


@dataclass(frozen=True)
class WorldSubgoal:
    """A selection is immutable; updating the robot pose does not reselect it."""

    world_cm: tuple[float, float, float]
    selected_sim_s: float
    source: str

    def __post_init__(self):
        xyz = np.asarray(self.world_cm, float)
        if xyz.shape != (3,) or not np.isfinite(xyz).all() or not math.isfinite(self.selected_sim_s):
            raise ValueError('subgoal requires finite world XYZ and selection time')
        object.__setattr__(self, 'world_cm', tuple(float(v) for v in xyz))

    def relative(self, pose_cm_deg):
        return local_goal(pose_cm_deg, self.world_cm)

    def refresh_reason(self, pose_cm_deg, sim_time_s, *, radius_m=.6, max_age_s=6.):
        if np.linalg.norm(self.relative(pose_cm_deg)) <= radius_m:
            return 'local_goal_reached'
        if sim_time_s - self.selected_sim_s >= max_age_s:
            return 'local_goal_expired'
        return None


def pointgoal_reached(pose_cm_deg, goal_world_cm, *, radius_m=.5, height_m=1.):
    """Benchmark geometric termination, independent of VLM STOP/subgoal refresh."""
    return bool(np.linalg.norm(local_goal(pose_cm_deg, goal_world_cm)) <= radius_m
                and abs(float(pose_cm_deg[2])-float(goal_world_cm[2])) <= height_m*100.)


def goal_observation_turn(pose_cm_deg, goal_world_cm, *, turning=False):
    """External PointGoal observation turn; returns active, angular radians/s.

    Uses pose and the given destination only. The robot turns before asking a
    forward-camera model for a pixel outside its field of view. Hysteresis
    prevents repeated small turns; this is not a learned System 2 action.
    """
    forward, left = local_goal(pose_cm_deg, goal_world_cm)
    angle = math.atan2(left, forward)
    start_deg = 45. if math.hypot(forward, left) <= 2. else 70.
    active = abs(math.degrees(angle)) > (20. if turning else start_deg)
    return active, float(np.clip(2.*angle, -math.radians(20), math.radians(20))) if active else 0.


class TerminalPathMemory:
    """Optionally retain a recent NavDP path across its short-path filter.

    Reuse is limited to 0.6 seconds and 0.15 metres of translation, within
    0.8 metres of the final goal and only when the selected local goal is
    within 0.2 metres of it. No straight-line path is synthesized. Collision
    handling remains the responsibility of the execution environment. Call
    ``limit_command`` on every control tick, including between replans.
    """

    def __init__(self):
        self.world_path = None
        self.sim_s = None
        self.reuse_pose = None
        self.local_world = None

    def update(self, points, pose, sim_s, final_world, local_world):
        points = np.asarray(points, float)
        if points.ndim != 2 or points.shape[1] != 2 or not len(points) or not np.isfinite(points).all():
            raise ValueError('requires a finite nonempty NavDP XY path')
        if np.linalg.norm(points, axis=1).max() >= .02:
            self.world_path = body_to_world(points, pose)
            self.sim_s = float(sim_s)
            self.local_world = np.asarray(local_world, float).copy()
            self.reuse_pose = None
            return points, False
        if self.world_path is None:
            return points, False
        age = float(sim_s)-self.sim_s
        distance = np.linalg.norm(local_goal(pose, final_world))
        same_local = np.linalg.norm(np.asarray(local_world)-self.local_world) < 1e-6
        final_local = np.linalg.norm(np.asarray(local_world)[:2]-np.asarray(final_world)[:2])/100.
        if not (0 <= age <= .6+1e-6 and .5 < distance <= .8 and same_local and final_local <= .2):
            return points, False
        if self.reuse_pose is None:
            self.reuse_pose = np.asarray(pose, float).copy()
        if np.linalg.norm(np.asarray(pose)[:2]-self.reuse_pose[:2])/100. >= .15:
            return points, False
        return world_to_body(self.world_path, pose), True

    def limit_command(self, command, pose, sim_s, duration_s):
        """Bound execution between replans, without creating a new direction."""
        if not math.isfinite(duration_s) or duration_s <= 0:
            raise ValueError('control duration must be finite and positive')
        if self.reuse_pose is None:
            return command
        moved = np.linalg.norm(np.asarray(pose)[:2]-self.reuse_pose[:2])/100.
        seconds = max(0., min(duration_s, self.sim_s+.6-float(sim_s)))
        metres = max(0., .15-moved)
        if seconds == 0 or metres == 0:
            return (0., 0.)
        linear, angular = command
        factor = min(seconds/duration_s, metres/(abs(linear)*duration_s)) if linear else seconds/duration_s
        return float(linear*factor), float(angular*factor)


def strategy_done(localization_pose_cm_deg, goal_world_cm, *, localization_source,
                  radius_m=.5, height_m=1.):
    """Policy termination uses declared localization; scoring remains separate."""
    if localization_source not in ('ue_ideal_odometry', 'external_localization'):
        raise ValueError('policy DONE requires a declared localization source')
    return dict(done=pointgoal_reached(localization_pose_cm_deg, goal_world_cm,
                                     radius_m=radius_m, height_m=height_m),
                localization_source=localization_source)


def score_goal(ground_truth_pose_cm_deg, goal_world_cm, *, radius_m=.5, height_m=1.):
    """Evaluation-only geometric success; never a model or policy input."""
    return dict(success=pointgoal_reached(ground_truth_pose_cm_deg, goal_world_cm,
                                        radius_m=radius_m, height_m=height_m))
