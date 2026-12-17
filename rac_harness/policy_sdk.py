"""Public RGB-D/2D PointGoal policy interface, independent of UE and scoring.

Policies implement reset(observation_spec, action_spec, *, seed) and act(obs).
The environment owns sensing, coordinates, timing, and action conversion.
"""
from dataclasses import dataclass
import math
from typing import Protocol

import numpy as np

from .baseline_contracts import unreal_render_intrinsic, yaw_rate_to_unreal_turn_input, UNREAL_CHARACTER_TURN_RATE_DEG_S
from .trajectory_plan import TrajectoryPlan

CONTROL_DT_S = 0.1


@dataclass(frozen=True)
class ObservationSpec:
    rgb_shape: tuple = (360, 640, 3)
    depth_shape: tuple = (360, 640)
    rgb_order: str = "RGB"
    depth_unit: str = "meters"
    depth_semantics: str = "distance_to_image_plane"
    invalid_depth: float = 0.0
    goal_frame: str = "robot_forward_left"
    goal_dimensions: int = 2
    control_dt_s: float = CONTROL_DT_S
    observation_dt_s: float = CONTROL_DT_S
    horizontal_fov_deg: float = 90.0
    camera_offset_cm: tuple = (0.0, 0.0, 0.0)
    camera_rotation_deg: tuple = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class ActionSpec:
    control_dt_s: float
    max_linear_mps: float
    max_angular_rps: float
    angular_positive: str = "left"


@dataclass(frozen=True)
class PolicyObservation:
    rgb: np.ndarray
    depth_m: np.ndarray
    depth_valid: np.ndarray
    goal_forward_left_m: np.ndarray
    intrinsic: np.ndarray
    public_step: int
    sim_time_s: float
    measured_ego_vw: np.ndarray | None = None


@dataclass(frozen=True)
class VelocityAction:
    linear_mps: float
    angular_rps: float


@dataclass(frozen=True)
class TrajectoryAction:
    plan: TrajectoryPlan

    def __post_init__(self):
        if not isinstance(self.plan, TrajectoryPlan):
            raise ValueError('TrajectoryAction requires an explicit TrajectoryPlan')


class Policy(Protocol):
    def reset(self, observation_spec: ObservationSpec, action_spec: ActionSpec, *, seed: int): ...
    def act(self, observation: PolicyObservation) -> VelocityAction | TrajectoryAction: ...


def _readonly(value, dtype=None):
    result = np.array(value, dtype=dtype, copy=True, order="C")
    result.setflags(write=False)
    return result


def measured_velocity(previous_pose_cm, pose_cm, duration_s):
    """Measured forward speed and left-positive yaw rate; no commanded speed."""
    previous, current = np.asarray(previous_pose_cm, float), np.asarray(pose_cm, float)
    if (previous.size < 5 or current.size < 5 or not np.isfinite(previous[:5]).all()
            or not np.isfinite(current[:5]).all() or not math.isfinite(duration_s) or duration_s <= 0):
        raise ValueError("invalid measured odometry samples")
    yaw = math.radians(current[4])
    dx, dy = (current[:2]-previous[:2])/100.
    angular = math.radians(previous[4]-current[4])
    return np.array([(dx*math.cos(yaw)+dy*math.sin(yaw))/duration_s,
                     math.atan2(math.sin(angular), math.cos(angular))/duration_s], np.float32)


def make_observation(rgb_bgr, depth_cm, robot_pose_cm, goal_world_cm, *, public_step, spec,
                     sim_time_s=None, measured_ego_vw=None):
    """Build only allowed inputs; never pass an episode, actors or score state."""
    if (spec.rgb_shape != (360, 640, 3) or spec.depth_shape != (360, 640)
            or spec.rgb_order != "RGB" or spec.depth_unit != "meters"
            or spec.depth_semantics != "distance_to_image_plane" or spec.invalid_depth != 0.0
            or spec.goal_frame != "robot_forward_left" or spec.goal_dimensions != 2
            or spec.control_dt_s != CONTROL_DT_S or spec.observation_dt_s not in (.05, .1)):
        raise ValueError("unsupported public RGB-D/2D goal observation specification")
    rgb = np.asarray(rgb_bgr)
    depth = np.asarray(depth_cm, dtype=np.float32).squeeze()
    if rgb.shape != spec.rgb_shape or rgb.dtype != np.uint8:
        raise ValueError("policy RGB must be BGR uint8[360,640,3] at the sensor boundary")
    if depth.shape != spec.depth_shape:
        raise ValueError("policy depth must be optical-axis centimeters[360,640]")
    valid = np.isfinite(depth) & (depth > 0)
    if not valid.any():
        raise ValueError("policy depth contains no valid sample")
    pose, goal = np.asarray(robot_pose_cm, dtype=float), np.asarray(goal_world_cm, dtype=float)
    if pose.ndim != 1 or pose.size < 5 or goal.shape != (3,) or not np.isfinite(pose[:5]).all() or not np.isfinite(goal).all():
        raise ValueError("invalid robot pose or point goal")
    if isinstance(public_step, bool) or not isinstance(public_step, int) or public_step < 0:
        raise ValueError("public_step must be a nonnegative integer")
    timestamp = public_step*CONTROL_DT_S if sim_time_s is None else float(sim_time_s)
    if (not math.isfinite(timestamp) or timestamp < max(0., (public_step-1)*CONTROL_DT_S)-1e-5
            or timestamp > public_step*CONTROL_DT_S+1e-5):
        raise ValueError("observation time lies outside the public action window")
    ego = None if measured_ego_vw is None else np.asarray(measured_ego_vw, np.float32)
    if ego is not None and (ego.shape != (2,) or not np.isfinite(ego).all()):
        raise ValueError("measured ego velocity must be finite [forward m/s,left rad/s]")
    dx, dy = (goal[:2] - pose[:2]) / 100.0
    yaw = math.radians(pose[4])
    local = [dx * math.cos(yaw) + dy * math.sin(yaw),
             dx * math.sin(yaw) - dy * math.cos(yaw)]
    return PolicyObservation(
        rgb=_readonly(rgb[..., ::-1]),
        depth_m=_readonly(np.where(valid, depth / 100.0, 0.0), np.float32),
        depth_valid=_readonly(valid), goal_forward_left_m=_readonly(local, np.float32),
        intrinsic=_readonly(unreal_render_intrinsic(spec.horizontal_fov_deg)),
        public_step=public_step, sim_time_s=timestamp,
        measured_ego_vw=None if ego is None else _readonly(ego),
    )


def to_unreal_action(action, spec):
    """Apply the measured Character bridge: cm/s forward and raw turn input."""
    if (spec.control_dt_s != CONTROL_DT_S or spec.angular_positive != "left"
            or not math.isfinite(spec.max_linear_mps) or spec.max_linear_mps <= 0
            or not math.isfinite(spec.max_angular_rps) or spec.max_angular_rps <= 0):
        raise ValueError("invalid public velocity action specification")
    if not isinstance(action, VelocityAction):
        raise ValueError("policy.act must return VelocityAction")
    v, w = float(action.linear_mps), float(action.angular_rps)
    if not math.isfinite(v) or not math.isfinite(w):
        raise ValueError("policy action must be finite")
    v = float(np.clip(v, -spec.max_linear_mps, spec.max_linear_mps))
    w = float(np.clip(w, -spec.max_angular_rps, spec.max_angular_rps))
    raw_limit = math.degrees(math.degrees(spec.max_angular_rps)) / UNREAL_CHARACTER_TURN_RATE_DEG_S
    return ((yaw_rate_to_unreal_turn_input(w, max_turn_input=raw_limit), v * 100.0), 0, 0)


LEGACY_OBSERVATION_PROTOCOL = 'rgbd_pointgoal_2d_odometry_v2'
V4_OBSERVATION_PROTOCOL = 'bpsa_v4_xyz_v1'


@dataclass(frozen=True)
class V4ObservationSpec(ObservationSpec):
    goal_frame: str = 'robot_gravity_aligned_forward_left_up'
    goal_dimensions: int = 3
    observation_protocol: str = V4_OBSERVATION_PROTOCOL
    camera_frame: str = 'optical_right_down_forward'
    odometry_direction: str = 'previous_from_current'
    navigation_anchor_source: str = 'actual_physical_robot_pose'


@dataclass(frozen=True)
class V4PolicyObservation(PolicyObservation):
    goal_forward_left_up_m: np.ndarray = None
    camera_to_navigation_anchor: np.ndarray = None
    previous_from_current: np.ndarray = None
    measured_velocity_forward_left_up_mps: np.ndarray = None
    previous_time_s: float = None
    sensor_geometry_source: str = None


def gravity_anchor_to_world(pose_cm):
    """FLU gravity-aligned navigation anchor to UE world; actor [XYZ,roll,yaw,pitch]."""
    pose = np.asarray(pose_cm, float)
    if pose.shape != (6,) or not np.isfinite(pose).all():
        raise ValueError('v4 requires a finite six-component actual robot pose')
    if max(abs(pose[3]), abs(pose[5])) > 1e-3:
        raise ValueError("v4 rigid calibrated camera requires upright robot pose")
    yaw = math.radians(pose[4])
    t = np.eye(4)
    t[:3, :3] = [[math.cos(yaw), math.sin(yaw), 0],
                 [math.sin(yaw), -math.cos(yaw), 0], [0, 0, 1]]
    t[:3, 3] = pose[:3]/100.
    return t


def calibrated_camera_to_anchor(camera_pose_cm, robot_pose_cm):
    """UE camera [XYZ,pitch,yaw,roll] optical RDF to gravity-aligned robot FLU."""
    camera = np.asarray(camera_pose_cm, float)
    if camera.shape != (6,) or not np.isfinite(camera).all():
        raise ValueError('v4 requires finite measured camera pose [XYZ,pitch,yaw,roll]')
    pitch, yaw, roll = np.deg2rad(camera[3:])
    cp, sp, cy, sy, cr, sr = np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw), np.cos(roll), np.sin(roll)
    forward = np.array([cp*cy, cp*sy, sp])
    right0, up0 = np.array([-sy, cy, 0.]), np.array([-sp*cy, -sp*sy, cp])
    world = np.eye(4)
    world[:3, :3] = np.column_stack((cr*right0+sr*up0, sr*right0-cr*up0, forward))
    world[:3, 3] = camera[:3]/100.
    return np.linalg.inv(gravity_anchor_to_world(robot_pose_cm)) @ world


def make_v4_observation(rgb_bgr, depth_cm, robot_pose_cm, goal_world_cm, *, public_step,
                        spec, sim_time_s, previous_pose_cm, previous_time_s,
                        intrinsic, camera_to_navigation_anchor, sensor_geometry_source):
    """Build causal XYZ input only with explicitly supplied sensor calibration and odometry."""
    if not isinstance(spec, V4ObservationSpec) or spec.observation_protocol != V4_OBSERVATION_PROTOCOL:
        raise ValueError('v4 observations require explicit bpsa_v4_xyz_v1 specification')
    if (spec.goal_dimensions != 3 or spec.goal_frame != 'robot_gravity_aligned_forward_left_up'
            or spec.camera_frame != 'optical_right_down_forward'
            or spec.odometry_direction != 'previous_from_current'
            or spec.navigation_anchor_source != 'actual_physical_robot_pose'):
        raise ValueError('invalid v4 goal specification')
    timestamp, previous_time = float(sim_time_s), float(previous_time_s)
    if not math.isfinite(previous_time) or previous_time < 0 or timestamp <= previous_time:
        raise ValueError('v4 requires strictly newer actual sensor timestamp and previous odometry')
    anchor, previous = gravity_anchor_to_world(robot_pose_cm), gravity_anchor_to_world(previous_pose_cm)
    k, extrinsic = np.asarray(intrinsic, float), np.asarray(camera_to_navigation_anchor, float)
    if (k.shape != (3, 3) or not np.isfinite(k).all() or k[0,0] <= 0 or k[1,1] <= 0
            or not np.allclose(k[2], [0,0,1])):
        raise ValueError('v4 requires valid calibrated intrinsic')
    if (extrinsic.shape != (4,4) or not np.isfinite(extrinsic).all()
            or not np.allclose(extrinsic[3], [0,0,0,1])
            or not np.allclose(extrinsic[:3,:3].T @ extrinsic[:3,:3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(extrinsic[:3,:3]), 1., atol=1e-5)):
        raise ValueError('v4 requires rigid calibrated optical-to-anchor extrinsic')
    if not isinstance(sensor_geometry_source, str) or not sensor_geometry_source.strip():
        raise ValueError('v4 requires explicit sensor geometry source')
    # Reuse the unchanged legacy image, action-window and XY validations.
    legacy_spec = ObservationSpec(**{name: getattr(spec, name) for name in ObservationSpec.__dataclass_fields__
                                    if name not in ('goal_frame','goal_dimensions')})
    ego = measured_velocity(previous_pose_cm, robot_pose_cm, timestamp-previous_time)
    legacy = make_observation(rgb_bgr, depth_cm, robot_pose_cm, goal_world_cm,
        public_step=public_step, spec=legacy_spec, sim_time_s=timestamp, measured_ego_vw=ego)
    local = np.linalg.inv(anchor) @ np.r_[np.asarray(goal_world_cm, float)/100., 1.]
    velocity = anchor[:3,:3].T @ ((anchor[:3,3]-previous[:3,3])/(timestamp-previous_time))
    return V4PolicyObservation(**{name: getattr(legacy,name) for name in PolicyObservation.__dataclass_fields__
                                if name != 'intrinsic'}, intrinsic=_readonly(k, np.float32),
        goal_forward_left_up_m=_readonly(local[:3], np.float32),
        camera_to_navigation_anchor=_readonly(extrinsic, np.float32),
        previous_from_current=_readonly(np.linalg.inv(previous) @ anchor, np.float32),
        measured_velocity_forward_left_up_mps=_readonly(velocity, np.float32),
        previous_time_s=previous_time, sensor_geometry_source=sensor_geometry_source)
