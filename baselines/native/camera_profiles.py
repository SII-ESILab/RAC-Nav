"""Method cameras, independent of the benchmark's collision and scoring cameras.

Coordinates: position in robot forward/left/up metres; yaw left and pitch up
in degrees. ``floor`` heights are measured from the physical capsule bottom.
Image matrices use optical right/down/forward coordinates and pixel units.
"""
from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import re

import numpy as np

PROFILE_DIRECTORY = Path(os.environ.get('SOCIALNAV_CAMERA_PROFILE_ROOT',Path(__file__).resolve().parent.parent/'camera_profiles'))
VERSION = 'method_camera_v1'


def intrinsic(width, height, hfov_deg):
    f = width / (2 * math.tan(math.radians(hfov_deg) / 2))
    return [[f, 0., width / 2], [0., f, height / 2], [0., 0., 1.]]


def validate_profile(profile):
    if profile.get('schema') != VERSION:
        raise ValueError('unknown camera profile schema')
    if not profile.get('sources') or not profile.get('profile_id'):
        raise ValueError('camera profile requires official source and profile identity')
    if profile.get('observation_dt_s') not in (.05, .1):
        raise ValueError('unsupported benchmark observation interval')
    views = profile.get('views', [])
    if not 1 <= len(views) <= 12 or len({v['name'] for v in views}) != len(views):
        raise ValueError('declare 1..12 unique views')
    if 'front' not in {v['name'] for v in views}:
        raise ValueError('a front view is required')
    for view in views:
        if not re.fullmatch('[a-z][a-z0-9_]*', view['name']):
            raise ValueError('invalid camera view name')
        pose = view['pose']
        if pose['reference'] not in ('floor', 'robot_base'):
            raise ValueError('camera pose reference must be explicit')
        values = np.asarray([*pose['position_m'], pose['yaw_left_deg'], pose['pitch_up_deg'], pose.get('roll_clockwise_deg', 0.)])
        if values.shape != (6,) or not np.isfinite(values).all():
            raise ValueError('invalid camera mounting pose')
        if abs(pose['yaw_left_deg'])>180 or abs(pose['pitch_up_deg'])>90 or abs(pose.get('roll_clockwise_deg',0.))>180:
            raise ValueError('invalid mounting angle range')
        if not any(view.get(k) for k in ('rgb', 'depth')):
            raise ValueError('a view must expose RGB or depth')
        for channel in ('rgb', 'depth'):
            sensor = view.get(channel)
            if sensor is None:
                continue
            if sensor.get('projection') not in ('pinhole', 'opencv_fisheye'):
                raise ValueError('unsupported projection')
            if any(type(sensor[k]) is not int or not 32 <= sensor[k] <= 4096 for k in ('width', 'height')):
                raise ValueError('invalid sensor resolution')
            k = np.asarray(sensor['K'], float)
            if (k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0
                    or not np.allclose(k[2], [0, 0, 1]) or k[0, 1] != 0 or k[1, 0] != 0):
                raise ValueError('invalid optical intrinsic matrix')
            if sensor['projection'] == 'opencv_fisheye':
                d = np.asarray(sensor['D'], float)
                if d.shape != (4,) or not np.isfinite(d).all():
                    raise ValueError('fisheye requires four Kannala-Brandt coefficients')
            if channel == 'depth' and not 0 <= sensor['min_m'] < sensor['max_m']:
                raise ValueError('invalid depth range')
            if channel=='depth' and sensor.get('range_policy','clip') not in ('clip','zero'):
                raise ValueError('invalid depth range policy')
    return profile


def load_profile(method):
    if not re.fullmatch('[a-z0-9-]+', method):
        raise ValueError('invalid method')
    profile = json.loads((PROFILE_DIRECTORY / (method + '.json')).read_text())
    if profile['method_key'] != method:
        raise ValueError('camera profile belongs to another method')
    return validate_profile(profile)


def observation_spec(profile):
    profile = validate_profile(profile)
    front = next(v for v in profile['views'] if v['name'] == 'front')
    rgb, depth = front.get('rgb'), front.get('depth')
    sensor = rgb or depth
    result = dict(rgb_shape=[rgb['height'], rgb['width'], 3] if rgb else None,
        depth_shape=[depth['height'], depth['width']] if depth else None,
        rgb_order='RGB', depth_unit='meters', depth_semantics='distance_to_image_plane',
        intrinsic=copy.deepcopy(sensor['K']), depth_intrinsic=copy.deepcopy(depth['K']) if depth else None,
        horizontal_fov_deg=math.degrees(2 * math.atan(sensor['width'] / (2 * sensor['K'][0][0]))) if sensor['projection'] == 'pinhole' else None,
        control_dt_s=.1, observation_dt_s=profile['observation_dt_s'],
        camera_profile_id=profile['profile_id'], camera_profile=copy.deepcopy(profile))
    return result


def camera_rotation(yaw_left_deg, pitch_up_deg, roll_clockwise_deg=0.):
    """Optical RDF axes, expressed in the right-handed robot FLU frame."""
    y, p, r = np.deg2rad([yaw_left_deg, pitch_up_deg, roll_clockwise_deg])
    forward = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), math.sin(p)])
    right = np.array([math.sin(y), -math.cos(y), 0.])
    down = np.cross(forward, right)
    return np.stack([right * math.cos(r) + down * math.sin(r),
                     down * math.cos(r) - right * math.sin(r), forward], axis=1)


def world_geometry(view, robot_pose_cm, capsule_half_height_cm):
    pose = view['pose']
    robot = np.asarray(robot_pose_cm, float)
    if robot.shape != (6,) or not np.isfinite(robot).all() or not np.isfinite(capsule_half_height_cm):
        raise ValueError('camera requires actual physical robot pose and capsule calibration')
    y = math.radians(robot[4])
    flu_to_ue = np.array([[math.cos(y), math.sin(y), 0], [math.sin(y), -math.cos(y), 0], [0, 0, 1.]])
    anchor = robot[:3].copy()
    if pose['reference'] == 'floor':
        anchor[2] -= capsule_half_height_cm
    location = anchor + flu_to_ue @ (np.asarray(pose['position_m']) * 100.)
    rotation = [pose['pitch_up_deg'], robot[4] - pose['yaw_left_deg'], pose.get('roll_clockwise_deg', 0.)]
    return location, np.asarray(rotation)


def pixel_rays(sensor):
    """Unit RDF rays for every pixel; inverse of pinhole or KB4 projection."""
    k = np.asarray(sensor['K'], float)
    yy, xx = np.indices((sensor['height'], sensor['width']), dtype=float)
    x, y = (xx - k[0, 2]) / k[0, 0], (yy - k[1, 2]) / k[1, 1]
    if sensor['projection'] == 'pinhole':
        rays = np.stack([x, y, np.ones_like(x)], axis=-1)
    else:
        radius = np.hypot(x, y)
        theta = radius.copy()
        d = sensor['D']
        for _ in range(20):
            t2 = theta * theta
            error = theta * (1 + d[0]*t2 + d[1]*t2**2 + d[2]*t2**3 + d[3]*t2**4) - radius
            derivative = 1 + 3*d[0]*t2 + 5*d[1]*t2**2 + 7*d[2]*t2**3 + 9*d[3]*t2**4
            theta -= error / derivative
        if not np.isfinite(theta).all() or np.any(theta < 0) or np.any(theta >= math.pi):
            raise ValueError('KB4 projection is not invertible within the declared field of view')
        scale = np.divide(np.sin(theta), radius, out=np.ones_like(theta), where=radius > 1e-12)
        rays = np.stack([x * scale, y * scale, np.cos(theta)], axis=-1)
    return rays / np.linalg.norm(rays, axis=-1, keepdims=True)


def planner_camera_transform(profile):
    """Robotics camera FLU -> body FLU, as in ViPlanner's ROS frontend."""
    view=next(v for v in profile['views'] if v['name']=='front')
    pose=view['pose']
    rotation=(camera_rotation(pose['yaw_left_deg'],pose['pitch_up_deg'],pose.get('roll_clockwise_deg',0.))
        @camera_rotation(0.,0.).T)
    offset=np.asarray(profile['backend_parameters']['camera_offset_base_m'],float)
    return rotation,offset


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method',nargs='?',help='Print one resolved method camera profile')
    parser.add_argument('--validate-all',action='store_true')
    args=parser.parse_args()
    if args.method:
        print(json.dumps(load_profile(args.method),ensure_ascii=False,indent=2))
    else:
        profiles=[validate_profile(json.loads(path.read_text())) for path in sorted(PROFILE_DIRECTORY.glob('*.json'))]
        print(json.dumps(dict(validated_profiles=len(profiles),methods=[p['method_key'] for p in profiles]),ensure_ascii=False))
