"""Declared, measured policy views; presentation cameras never become policy input."""
from io import BytesIO
import math
import re

import numpy as np

from rac_navbench.vln import rgb_backends


def validate_sensors(value):
    if not isinstance(value, dict) or set(value) != {'views', 'observation_dt_s'} or value['observation_dt_s'] not in (.05, .1):
        raise ValueError('sensors require views and a .05 or .1 second observation interval')
    views = value['views']
    if not isinstance(views, list) or not 1 <= len(views) <= 12:
        raise ValueError('declare 1..12 real views')
    names = set()
    for view in views:
        if not isinstance(view, dict) or set(view) != {'name', 'width', 'height', 'hfov_deg', 'yaw_deg', 'pitch_deg', 'depth'}:
            raise ValueError('unknown or missing view fields')
        name = view['name']
        if not isinstance(name, str) or not re.fullmatch('[a-z][a-z0-9_]*', name) or name in names:
            raise ValueError('view names must be unique identifiers')
        names.add(name)
        if any(type(view[k]) is not int or not 32 <= view[k] <= 4096 for k in ('width', 'height')):
            raise ValueError('invalid native image dimensions')
        if (any(type(view[k]) not in (int, float) or not math.isfinite(view[k])
                for k in ('hfov_deg', 'yaw_deg', 'pitch_deg')) or
                not 10 <= view['hfov_deg'] <= 150 or abs(view['pitch_deg']) > 90 or
                abs(view['yaw_deg']) > 180 or type(view['depth']) is not bool):
            raise ValueError('invalid view angles or modality')
    return value


def intrinsic(view):
    f = view['width'] / (2 * math.tan(math.radians(view['hfov_deg']) / 2))
    return [[f, 0., (view['width']-1)/2], [0., f, (view['height']-1)/2], [0., 0., 1.]]


class NativeSensorRig:
    """Sample declared directions at one paused world time, restoring the calibrated camera."""
    def __init__(self, sim, config, sensors, *, fixed_front=False):
        self.sim, self.config, self.sensors = sim, config, validate_sensors(sensors)
        self.fixed_front = fixed_front
        if fixed_front:
            views = self.sensors['views']
            if len(views) != 1 or views[0]['yaw_deg'] or views[0]['pitch_deg'] or views[0]['depth']:
                raise ValueError('fixed camera capture needs one unrotated RGB view')

    def capture(self):
        from .runtime_setup import setup_world_time, setup_world_time_command
        client, camera = self.sim.api.client, int(self.sim.robot_cam_id)
        geometry = [f'vget /camera/{camera}/{field}' for field in ('rotation', 'size', 'fov')]
        batch = getattr(self.sim.api, 'request_explicit_vbatch', None)
        if self.fixed_front and callable(batch):
            clock, paused, rotation, size, fov = batch(
                [setup_world_time_command(self.sim), 'vget /action/game/is_paused', *geometry],
                context='human teleoperation camera state')
            before = setup_world_time(self.sim, response=clock)
            if isinstance(paused, bytes):
                paused = paused.decode()
        else:
            before = setup_world_time(self.sim)
            paused = client.request('vget /action/game/is_paused')
            if str(paused).strip().lower() != 'true':
                raise RuntimeError('native views require a paused world')
            rotation, size, fov = [client.request(command) for command in geometry]
        if str(paused).strip().lower() != 'true':
            raise RuntimeError('native views require a paused world')
        rotation, size, fov = [float(x) for x in rotation.split()], [int(x) for x in size.split()], float(fov)
        if len(rotation) != 3 or not np.isfinite(rotation).all() or len(size) != 2 or not math.isfinite(fov):
            raise RuntimeError('native camera geometry is unreadable')
        profile = self.config['sensors']['rgb_capture_profile']
        take = (rgb_backends.transient_mvrc_rgb if profile == rgb_backends.RELEASE_RGB_PROFILE
                else rgb_backends.transient_histogram_rgb if profile == rgb_backends.RELEASE_HISTOGRAM_PROFILE else None)
        if take is None:
            raise ValueError('native rig requires the packaged 1.0 map RGB backend')

        view = self.sensors['views'][0]
        if (self.fixed_front and size == [view['width'], view['height']] and
                math.isclose(fov, view['hfov_deg'], abs_tol=.01)):
            # Reapplying the current size recreates the capture target on this UE build.
            rgb, record = take(client, camera, controlled_actor=self.sim.robot_name,
                               size=(view['width'], view['height']))
            if abs(setup_world_time(self.sim)-before) > 1e-5:
                raise RuntimeError('world time changed during native view capture')
            return {view['name']: dict(rgb=rgb, depth_m=None, intrinsic=intrinsic(view),
                geometry=dict(view), capture=record, camera_pose_cm_deg=None)}

        def set_geometry(dimensions, angle, orientation):
            commands = [f'vset /camera/{camera}/size {dimensions[0]} {dimensions[1]}',
                        f'vset /camera/{camera}/fov {angle:.9f}',
                        f'vset /camera/{camera}/rotation '+ ' '.join(f'{v:.9f}' for v in orientation)]
            for command in commands:
                if str(client.request(command)).strip().lower() != 'ok':
                    raise RuntimeError('native camera command rejected: '+command)
        result = {}
        try:
            for view in self.sensors['views']:
                orientation = [rotation[0]+view['pitch_deg'], rotation[1]+view['yaw_deg'], rotation[2]]
                set_geometry((view['width'], view['height']), view['hfov_deg'], orientation)
                measured = [float(x) for x in client.request(f'vget /camera/{camera}/rotation').split()]
                actual_fov = float(client.request(f'vget /camera/{camera}/fov'))
                if (len(measured) != 3 or not np.isfinite(measured).all() or
                        np.max(np.abs((np.array(measured)-orientation+180)%360-180)) > .1 or
                        not math.isclose(actual_fov, view['hfov_deg'], abs_tol=.01)):
                    raise RuntimeError('native camera readback differs')
                rgb, record = take(client, camera, controlled_actor=self.sim.robot_name,
                                   size=(view['width'], view['height']))
                depth = None
                if view['depth']:
                    raw = client.request(f'vget /camera/{camera}/depth npy', timeout=45)
                    depth = np.load(BytesIO(raw), allow_pickle=False).squeeze().astype(np.float32) / 100.
                    if depth.shape != rgb.shape[:2] or not np.isfinite(depth).all() or np.any(depth < 0):
                        raise RuntimeError('native depth is not aligned finite optical-axis metres')
                camera_pose = None
                if view['depth']:
                    location = [float(x) for x in client.request(f'vget /camera/{camera}/location').split()]
                    if len(location) != 3 or not np.isfinite(location).all():
                        raise RuntimeError('native camera location is unreadable')
                    camera_pose = location+measured
                result[view['name']] = dict(rgb=rgb, depth_m=depth, intrinsic=intrinsic(view),
                    geometry=dict(view), capture=record, camera_pose_cm_deg=camera_pose)
        finally:
            set_geometry(size, fov, rotation)
            restored = [float(x) for x in client.request(f'vget /camera/{camera}/rotation').split()]
            restored_size = [int(x) for x in client.request(f'vget /camera/{camera}/size').split()]
            if (len(restored) != 3 or not np.allclose(restored, rotation, atol=.01) or restored_size != size or
                    not math.isclose(float(client.request(f'vget /camera/{camera}/fov')), fov, abs_tol=.01)):
                raise RuntimeError('calibrated camera geometry was not restored')
        if abs(setup_world_time(self.sim)-before) > 1e-5:
            raise RuntimeError('world time changed during native view capture')
        return result
