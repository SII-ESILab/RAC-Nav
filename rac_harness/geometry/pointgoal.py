"""PointGoal instructions and spatial tracking for isolated InternNav trials."""
from __future__ import annotations

import io
import math
import numpy as np


class PredictionError(RuntimeError):
    def __init__(self, status_code, body):
        self.status_code, self.body = status_code, body
        super().__init__(f'inference HTTP {status_code}: {body}')


def goal_prompt(goal, style='P1', rule=''):
    forward, left = np.asarray(goal, float)
    if not np.isfinite([forward, left]).all():
        raise ValueError('nonfinite goal')
    # Match the displayed precision before selecting direction words. A tiny
    # negative projection must not turn a straight goal into "0 meters right".
    forward, left = (float(f'{value:.2f}') for value in (forward, left))
    forward = forward if forward else 0.
    left = left if left else 0.
    if style == 'P1':
        text = (f"Navigate to the goal at (x, y) = ({forward:.2f}, {left:.2f}) meters "
                "relative to the robot's latest pose in the most recent image. "
                "Positive x is forward and positive y is left.")
    elif style == 'P2':
        directions = []
        if forward:
            directions.append(f"{abs(forward):.2f} meters {'forward' if forward > 0 else 'behind'}")
        if left:
            directions.append(f"{abs(left):.2f} meters to the {'left' if left > 0 else 'right'}")
        location = ' and '.join(directions) + ' of the robot' if directions else "at the robot's current position"
        text = (f"Navigate to the goal located {location}, "
                "relative to its latest pose in the most recent image.")
    else:
        raise ValueError('unknown prompt style')
    return text + (' ' + rule.strip() if rule.strip() else '')


def local_goal(pose, goal_cm):
    x, y = (np.asarray(goal_cm, float)[:2] - np.asarray(pose, float)[:2]) / 100.
    yaw = math.radians(pose[4])
    return np.array([x*math.cos(yaw)+y*math.sin(yaw), x*math.sin(yaw)-y*math.cos(yaw)])


def body_to_world(points, pose):
    points = np.asarray(points, float).reshape(-1, 2)
    yaw = math.radians(pose[4])
    rotation = np.array([[math.cos(yaw), math.sin(yaw)], [math.sin(yaw), -math.cos(yaw)]])
    return points @ rotation.T * 100 + np.asarray(pose)[:2]


def world_to_body(points, pose):
    yaw = math.radians(pose[4])
    rotation = np.array([[math.cos(yaw), math.sin(yaw)], [math.sin(yaw), -math.cos(yaw)]])
    return (np.asarray(points) - np.asarray(pose)[:2]) @ rotation / 100.


def camera_to_robot(camera_pose, robot_pose):
    """Actual UE camera -> optical RDF to robot FLU, meters, without mount guesses."""
    pitch, yaw, roll = np.radians(np.asarray(camera_pose)[3:6])
    if abs(roll) > 1e-3:
        raise ValueError('camera roll needs a full calibration')
    forward = np.array([math.cos(pitch)*math.cos(yaw), math.cos(pitch)*math.sin(yaw), math.sin(pitch)])
    right = np.array([-math.sin(yaw), math.cos(yaw), 0.])
    up = np.cross(forward, right)
    cy, sy = math.cos(math.radians(robot_pose[4])), math.sin(math.radians(robot_pose[4]))
    # UE is left handed; both the body and optical frames below are right handed.
    world_to_flu = np.array([[cy, sy, 0.], [sy, -cy, 0.], [0., 0., 1.]])
    transform = np.eye(4)
    transform[:3, :3] = world_to_flu @ np.column_stack((right, -up, forward))
    transform[:3, 3] = world_to_flu @ (np.asarray(camera_pose)[:3]-np.asarray(robot_pose)[:3])/100.
    return transform


def spatial_path(response):
    if 'trajectory_xy_m' in response:
        points = np.asarray(response['trajectory_xy_m'], float)
    elif 'navdp_trajectory' in response:
        raw = np.asarray(response['navdp_trajectory'], float)
        if raw.shape != (1, 24, 3):
            raise ValueError('unexpected standalone NavDP trajectory')
        points = raw[0, :, :2]
    else:
        return None
    if points.ndim != 2 or points.shape[1] != 2 or not len(points) or not np.isfinite(points).all():
        raise ValueError('invalid spatial trajectory')
    return points


def track_path(points, vmax=.5, wmax=math.radians(20), lookahead=.5):
    """One shared spatial follower; no map, destination or social labels enter it."""
    points = np.asarray(points, float).reshape(-1, 2)
    if not len(points) or not np.isfinite(points).all():
        raise ValueError('empty or invalid path')
    nearest = int(np.argmin(np.linalg.norm(points, axis=1)))
    remaining = points[nearest:]
    radii = np.linalg.norm(remaining, axis=1)
    if radii.max() < .02:
        return (0., 0.), [0., 0.]
    indices = np.flatnonzero(radii >= lookahead)
    target = remaining[indices[0] if len(indices) else int(np.argmax(radii))]
    angle = math.atan2(target[1], target[0])
    w = float(np.clip(2*angle, -wmax, wmax))
    v = min(vmax, float(np.linalg.norm(target))) * max(0., math.cos(angle))
    return (v, w), target.tolist()


class Client:
    def __init__(self, url, variant):
        import requests
        self.session = requests.Session()
        # Simulator pauses can outlive the server's idle keep-alive timeout.
        # Fresh connections avoid reusing a closing socket; stateful POSTs are
        # never automatically replayed, which could duplicate model history.
        self.session.headers['Connection'] = 'close'
        self.url, self.variant = url.rstrip('/'), variant
        info = self.session.get(self.url+'/health', timeout=15).json()
        if not info.get('loaded') or info.get('variant') != variant:
            raise RuntimeError('model server identity mismatch')

    def reset(self, seed=0):
        reply = self.session.post(self.url+'/reset', params={'seed': seed}, timeout=30)
        reply.raise_for_status()

    def predict(self, frame, instruction, look_down=False, replan=True, system1_frame=None):
        arrays = {'rgb': frame['rgb']}
        if self.variant != 'dualvln':
            arrays['depth_m'] = frame['depth_m']
        if self.variant == 'decoupled_navdp':
            arrays['intrinsic'] = frame['camera_intrinsics']
            arrays['camera_to_robot'] = camera_to_robot(frame['camera_pose_cm_deg'], frame['pose_cm_deg'])
        if system1_frame is not None:
            arrays['system1_rgb'] = system1_frame['rgb']
            if self.variant == 'navdp_star':
                arrays['system1_depth_m'] = system1_frame['depth_m']
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **arrays)
        reply = self.session.post(self.url+'/step', files={'observation': ('observation.npz', buffer.getvalue())},
                                  data={'instruction': instruction, 'look_down': str(look_down).lower(), 'replan': str(replan).lower()},
                                  timeout=180)
        if not reply.ok:
            raise PredictionError(reply.status_code, reply.text)
        return reply.json()

    def close(self):
        self.session.close()

    def observe(self, frame):
        buffer = io.BytesIO()
        np.savez_compressed(buffer, rgb=frame['rgb'])
        reply = self.session.post(self.url+'/observe',
                                  files={'observation': ('observation.npz', buffer.getvalue())}, timeout=30)
        reply.raise_for_status()
