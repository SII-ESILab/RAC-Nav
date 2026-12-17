"""Render method-specific cameras at paused UE time, then restore the benchmark camera.

Arbitrary intrinsics and KB4 fisheye are ray reprojections of real UE renders.
No synthetic scene pixels, actor-state policy inputs, or changes to collision,
scoring, scene RGB post-processing or world time are introduced.
"""
from __future__ import annotations

from io import BytesIO
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import time

import cv2
import numpy as np

from .camera_profiles import camera_rotation, pixel_rays, validate_profile, world_geometry
from .camera_visibility import DepthSelfVisibility
from .common import write_json
from .recording import native_frame_due


@dataclass(frozen=True)
class CaptureState:
    world_time: float
    geometry: tuple


def supports_batched_capture_state(profile, direct_depth):
    return bool(direct_depth and profile['views'] and
                all(view.get('depth') and not view.get('rgb') for view in profile['views']))


def ue_rotation(optical_in_body, robot_yaw):
    forward = optical_in_body[:, 2]
    yaw = math.degrees(math.atan2(forward[1], forward[0]))
    pitch = math.degrees(math.atan2(forward[2], np.hypot(forward[0], forward[1])))
    expected = camera_rotation(yaw, pitch)
    roll = math.degrees(math.atan2(np.dot(optical_in_body[:, 0], expected[:, 1]),
                                  np.dot(optical_in_body[:, 0], expected[:, 0])))
    return np.array([pitch, robot_yaw - yaw, roll])


class Projection:
    def __init__(self, sensor):
        self.sensor = sensor
        rays = pixel_rays(sensor)
        self.parts = []
        if sensor['projection'] == 'pinhole':
            # A symmetric UE frustum encloses the requested, possibly off-centre
            # and non-square-pixel frustum. Sample the exact declared output rays.
            x, y = rays[..., 0] / rays[..., 2], rays[..., 1] / rays[..., 2]
            f=max(sensor['K'][0][0],sensor['K'][1][1])
            width=2*math.ceil(f*float(np.max(abs(x))))+4
            height=2*math.ceil(f*float(np.max(abs(y))))+4
            hfov = math.degrees(2 * math.atan(width / (2 * f)))
            if hfov > 170:
                raise ValueError('pinhole field of view exceeds the supported UE frustum')
            self.parts.append(dict(size=(width,height), hfov=hfov, rotation=np.eye(3), mask=None,
                map_x=(f*x+(width-1)/2).astype(np.float32), map_y=(f*y+(height-1)/2).astype(np.float32),
                depth_factor=np.ones(x.shape, np.float32)))
        else:
            # Cube faces avoid severe undersampling at the edge of wide fisheye
            # views. Each requested pixel is assigned to its nearest optical axis.
            n = max(256, int(2 ** math.ceil(math.log2(2 * max(sensor['K'][0][0], sensor['K'][1][1])))))
            cube = [np.eye(3)]
            for yaw, pitch in ((90, 0), (-90, 0), (180, 0), (0, 90), (0, -90)):
                cube.append(camera_rotation(0, 0).T @ camera_rotation(yaw, pitch))
            dots = np.stack([rays @ c[:, 2] for c in cube])
            assigned = dots.argmax(axis=0)
            f = (n - 2.) / 2
            for i, rotation in enumerate(cube):
                mask = assigned == i
                if not mask.any():
                    continue
                local = rays @ rotation
                z = local[..., 2]
                x = np.divide(local[..., 0], z, out=np.zeros_like(z), where=z > 0)
                y = np.divide(local[..., 1], z, out=np.zeros_like(z), where=z > 0)
                self.parts.append(dict(size=(n,n), hfov=math.degrees(2*math.atan(n/(2*f))), rotation=rotation,
                    mask=mask, map_x=(f*x+(n-1)/2).astype(np.float32),
                    map_y=(f*y+(n-1)/2).astype(np.float32),
                    depth_factor=np.divide(rays[..., 2], z, out=np.zeros_like(z), where=z > 0).astype(np.float32)))

    def compose(self, frames, depth=False):
        shape = (self.sensor['height'], self.sensor['width']) + (() if depth else (3,))
        output = np.zeros(shape, np.float32 if depth else np.uint8)
        for part, frame in zip(self.parts, frames):
            sampled = cv2.remap(frame, part['map_x'], part['map_y'],
                cv2.INTER_NEAREST if depth else cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            if depth:
                sampled = sampled * part['depth_factor']
            if part['mask'] is None:
                output[:] = sampled
            else:
                output[part['mask']] = sampled[part['mask']]
        return output


def rotation_error_deg(actual,expected):
    a=camera_rotation(-actual[1],actual[0],actual[2])
    b=camera_rotation(-expected[1],expected[0],expected[2])
    return math.degrees(math.acos(float(np.clip((np.trace(a.T@b)-1)/2,-1.,1.))))


def projection_key(view_name,part):
    return (view_name,*part['size'],part['hfov'],*part['rotation'].reshape(-1).tolist())


def reserve_camera_actors(sim,profile,pool):
    """Allocate only missing fixed-size targets, preserving the paused world."""
    from rac_harness.runtime_setup import spawn_presentation_camera,setup_world_time
    before=setup_world_time(sim)
    chosen={}
    for view in profile['views']:
        for channel in ('rgb','depth'):
            sensor=view.get(channel)
            if sensor is None:continue
            for part in Projection(sensor).parts:
                key=projection_key(view['name'],part)
                if key not in pool:
                    _,record=spawn_presentation_camera(sim,getattr(sim.api,'spawn_free_camera',None))
                    pool[key]=record['actor']['name']
                chosen[key]=pool[key]
    if abs(setup_world_time(sim)-before)>1e-5:
        raise RuntimeError('world time advanced while creating method cameras')
    return chosen


def camera_actor_indices(client):
    names=str(client.request('vget /cameras')).split()
    return {json.loads(client.request(f'vget /camera/{i}/id')).get('actor_name'):i for i in range(len(names))}


def install_private_cameras(runner,profile):
    """Create owned cameras before the runner's final registry rebinding.

    The benchmark camera is never resized. A private target is allocated once
    per distinct view/projection, avoiding UE asynchronous readback-size races.
    """
    original=runner.refresh_evaluation_cameras
    def refresh(sim,camera,proxy_camera,presentation_actors):
        if not hasattr(sim,'_method_camera_actors'):
            sim._method_camera_actors=reserve_camera_actors(sim,profile,{})
        result=original(sim,camera,proxy_camera,presentation_actors)
        result['method_camera_actors']=list(sim._method_camera_actors.values())
        return result
    runner.refresh_evaluation_cameras=refresh


class MethodCameraRig:
    def __init__(self, sim, config, profile, log_directory, *, record_every=10, exclude_ego_depth=False,
                 actor_pool=None, indices=None, warm_rgb=True):
        self.sim, self.profile = sim, validate_profile(profile)
        self.client, self.camera = sim.api.client, int(sim.robot_cam_id)
        self.base_camera=self.camera
        self.config = config
        self.half_height = float(config['robot']['navigation_pose_calibration']['physical_capsule_half_height_cm'])
        self.projections = {(v['name'], channel): Projection(v[channel])
            for v in profile['views'] for channel in ('rgb', 'depth') if v.get(channel)}
        self.directory = Path(log_directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.record_every = record_every
        self.recording_mode = os.environ.get('SOCIALNAV_RECORDING_MODE','debug')
        self.batch_geometry=os.environ.get('SOCIALNAV_BATCH_CAMERA_GEOMETRY','0')=='1'
        self.skip_depth_viewport_restore=os.environ.get('SOCIALNAV_SKIP_DEPTH_VIEWPORT_RESTORE','0')=='1'
        self.batch_rgb_visibility=os.environ.get('SOCIALNAV_BATCH_NATIVE_RGB_VISIBILITY','0')=='1'
        self._rgb_visibility_scope=False
        depth_mode = os.environ.get('SOCIALNAV_DEPTH_CAPTURE_MODE', 'direct')
        if depth_mode not in ('direct', 'legacy_rgb'):
            raise ValueError('SOCIALNAV_DEPTH_CAPTURE_MODE must be direct or legacy_rgb')
        self.direct_depth = depth_mode == 'direct'
        # RGB temporal history can depend on UE frame boundaries even while
        # paused. Batch state queries for depth-only captures; RGB keeps its
        # schedule except for the separately qualified FlowPilot wait option.
        self.batch_capture_state=(os.environ.get('SOCIALNAV_BATCH_CAMERA_STATE','1')=='1'
            and supports_batched_capture_state(profile,self.direct_depth))
        self.exclude_ego_depth=False
        self.depth_visibility=None
        self.count = 0
        from rac_navbench.vln import rgb_backends
        capture_profile = config['sensors']['rgb_capture_profile']
        self.mvrc = capture_profile == rgb_backends.RELEASE_RGB_PROFILE
        self.capture_rgb = (rgb_backends.transient_mvrc_rgb if capture_profile == rgb_backends.RELEASE_RGB_PROFILE
            else rgb_backends.transient_histogram_rgb if capture_profile == rgb_backends.RELEASE_HISTOGRAM_PROFILE else None)
        if self.capture_rgb is None:
            raise ValueError('method cameras require the packaged map RGB backend')
        from rac_harness.simulation.envs.dynamic_clock import make_explicit_vbatch_request
        self.batch = make_explicit_vbatch_request(sim.api)
        self.base_size = tuple(map(int, self.geometry()[2]))
        self.readback = self.directory / 'native_camera.json'
        write_json(self.readback, dict(status='awaiting_real_capture', profile=profile))
        self.actor_pool=actor_pool if actor_pool is not None else getattr(sim,'_method_camera_actors',None)
        if not self.actor_pool:raise RuntimeError('method cameras were not created before benchmark camera rebinding')
        self.rebind(indices)
        self.depth_actors={self.actor_pool[projection_key(name,part)]
            for (name,channel),projection in self.projections.items() if channel=='depth'
            for part in projection.parts}
        robot_pose=sim.get_robot_pose()
        configured=set();configured_sizes={}
        for view in profile['views']:
            location,_=world_geometry(view,robot_pose,self.half_height)
            mounting=camera_rotation(view['pose']['yaw_left_deg'],view['pose']['pitch_up_deg'],view['pose'].get('roll_clockwise_deg',0.))
            for channel in ('rgb','depth'):
                if not view.get(channel):continue
                for part in self.projections[(view['name'],channel)].parts:
                    self.camera=self.pool[projection_key(view['name'],part)]
                    if self.camera in configured:continue
                    self.set_geometry(location,ue_rotation(mounting@part['rotation'],robot_pose[4]),part['size'],part['hfov'])
                    configured.add(self.camera)
                    configured_sizes[self.camera]=part['size']
        from rac_navbench.vln.rgb_backends import initialize_release_rgb
        settings=config['sensors']['rgb_map_settings']
        setup=initialize_release_rgb(self.client,settings['map_id'],sorted(configured),
            profile=capture_profile,rgb_profile=settings.get('rgb_profile'))
        self.set_depth_visibility(exclude_ego_depth)
        # Other exposure/fog profiles showed larger LiMo waypoint differences in paired renders.
        limo_synchronous = (profile['method_key'] == 'limo'
                            and setup.get('rgb_profile') == {'version': 'map_rgb_sensor_v2', 'exposure_bias': -1}
                            and setup.get('camera_readback', {}).get('mode') == 'synchronous')
        if limo_synchronous or (profile['method_key']=='flowpilot-dst' and
                os.environ.get('SOCIALNAV_FLOWPILOT_NATIVE_RGB_NO_WAIT','0')=='1'):
            from .camera_readback import configure_histogram_no_wait
            setup['native_rgb_wait'] = configure_histogram_no_wait(self)
        if (profile['method_key']=='flowpilot-dst' and
                os.environ.get('SOCIALNAV_FLOWPILOT_RGB_TRANSPORT','png')=='bmp'):
            if not self.mvrc and os.environ.get('SOCIALNAV_FLOWPILOT_NATIVE_RGB_NO_WAIT','0')!='1':
                raise ValueError('FlowPilot Histogram BMP requires flowpilot_native_rgb_no_wait=true; qualify synchronous capture first')
            from .rgb_transport import configure_flowpilot_bmp
            setup['rgb_transport'] = configure_flowpilot_bmp(self)
        if warm_rgb:
            for index in sorted(configured):
                size=configured_sizes[index]
                for _ in range(3):self.capture_private_rgb(index,size)
        self.camera=self.base_camera
        self.bind_mvrc_extent(self.base_camera,self.base_size)
        write_json(self.directory/'native_camera_setup.json',dict(profile_id=profile['profile_id'],
            implementation='private_camera_targets_v2',owned_camera_actors=list(self.actor_pool.values()),rgb_setup=setup,
            depth_ego_excluded=sorted(self.depth_visibility.excluded_actors) if self.depth_visibility else []))

    def set_depth_visibility(self, excluded):
        if not self.depth_actors:
            return
        if self.depth_visibility is None:
            if not excluded:
                return
            self.depth_visibility=DepthSelfVisibility(self.client,self.sim.robot_name,sorted(self.depth_actors))
        self.depth_visibility.set(excluded)
        self.exclude_ego_depth=excluded

    def rebind(self, indices=None):
        actors=camera_actor_indices(self.client) if indices is None else indices
        self.base_camera=self.camera=int(self.sim.robot_cam_id)
        self.pool={key:actors[actor] for key,actor in self.actor_pool.items()}
        for key,index in self.pool.items():self.sim.api.register_camera(index,obj_name=self.actor_pool[key])

    def request_many(self, commands):
        values=self.batch(commands, context='method_camera',timeout=60)
        return [v.decode() if isinstance(v,bytes) else v for v in values]

    def extent_commands(self,camera,size):
        # MVRC uses a shared viewport. Rebind its extent without changing
        # any FusionSensor's fixed dimensions or its pending readback size.
        return [f'vset /camera/{camera}/size {int(size[0])} {int(size[1])}'] if self.mvrc else []

    def bind_mvrc_extent(self,camera,size):
        if commands := self.extent_commands(camera,size):
            self.request_many(commands)

    def capture_private_rgb(self,camera,size):
        from .ue_observation import observation_transport
        self.bind_mvrc_extent(camera,size)
        try:
            with observation_transport(image_io=True):
                rgb,record=self.capture_rgb(self.client,camera,
                    controlled_actor=None if self._rgb_visibility_scope else self.sim.robot_name,size=tuple(size))
            if self._rgb_visibility_scope:
                record.update(self_exclusion=True,self_exclusion_source='batched_native_observation_scope')
            elif not self.mvrc:
                # The frozen histogram wrapper validates and hides the actor
                # around both RGB reads; its inner SceneCapture record covers
                # only the second read and does not see the outer context.
                record['self_exclusion']=True
                record['self_exclusion_source']='histogram_outer_capture_context'
            return rgb,record
        except Exception as exc:
            # A diagnostic RPC on a failed connection can replace the original
            # cause or add another timeout. Persist only state already known.
            diagnostics=dict(camera=camera,requested_size=list(size),
                             error_type=type(exc).__name__,error=str(exc))
            try:write_json(self.directory/'native_camera_capture_error.json',diagnostics)
            except OSError:pass  # Capture's original failure remains authoritative.
            raise

    def geometry(self):
        replies=self.request_many([f'vget /camera/{self.camera}/{field}' for field in ('location','rotation','size','fov')])
        return [list(map(float, str(v).split())) for v in replies]

    def capture_state(self, *, before):
        """Read all existing guards in order, using one transaction for depth.

        No cached pose/time and no skipped checks: only the RPC boundary changes.
        Binary image capture remains outside vbatch.
        """
        from rac_harness.runtime_setup import setup_world_time
        if not self.batch_capture_state:
            if before:
                world_time=setup_world_time(self.sim)
                if str(self.client.request('vget /action/game/is_paused')).strip().lower()!='true':
                    raise RuntimeError('method cameras require a paused world')
            geometry=self.geometry()
            if not before:world_time=setup_world_time(self.sim)
        else:
            clock='vreflect class:GameplayStatics CALL_JSON GetTimeSeconds '+json.dumps(
                dict(WorldContextObject=self.sim.robot_name),separators=(',',':'))
            geometry_queries=[f'vget /camera/{self.base_camera}/{field}' for field in ('location','rotation','size','fov')]
            commands=([clock,'vget /action/game/is_paused',*geometry_queries] if before
                      else [*geometry_queries,clock])
            replies=self.request_many(commands)
            if len(replies)!=len(commands):
                raise RuntimeError('camera state reply count mismatch; check the UE explicit_vbatch transport')
            try:
                world_time=float(json.loads(replies[0 if before else -1])['ReturnValue'])
                geometry=[list(map(float,str(value).split())) for value in (replies[2:] if before else replies[:4])]
            except (ValueError,TypeError,KeyError) as error:
                raise RuntimeError('invalid native camera state; check UE world-time and geometry replies') from error
            if before and str(replies[1]).strip().lower()!='true':
                raise RuntimeError('method cameras require a paused world')
        if (not math.isfinite(world_time) or tuple(map(len,geometry))!=(3,3,2,1)
                or not all(math.isfinite(value) for values in geometry for value in values)):
            raise RuntimeError('invalid native camera state; world time and camera geometry must be finite')
        return CaptureState(world_time,tuple(tuple(values) for values in geometry))

    def capture_private_depth(self, size):
        raw = self.client.request(f'vget /camera/{self.camera}/depth npy', timeout=45)
        depth = np.load(BytesIO(raw), allow_pickle=False).squeeze().astype(np.float32) / 100.
        if depth.shape != tuple(reversed(size)):
            raise RuntimeError('UE native depth shape differs from camera readback')
        return depth

    def set_geometry(self, location, rotation, size, hfov, *, lens=True):
        camera = self.camera
        commands=[f'vset /camera/{camera}/location '+' '.join(f'{x:.8f}' for x in location),
            f'vset /camera/{camera}/rotation '+' '.join(f'{x:.8f}' for x in rotation)]
        if lens:commands.extend([f'vset /camera/{camera}/size {int(size[0])} {int(size[1])}',f'vset /camera/{camera}/fov {hfov:.8f}'])
        if self.batch_geometry:
            queries=[f'vget /camera/{camera}/{field}' for field in ('location','rotation','size','fov')]
            replies=self.request_many(commands+queries)
            measured=[list(map(float,str(value).split())) for value in replies[-4:]]
        else:
            self.request_many(commands)
            measured = self.geometry()
        if (np.max(abs(np.asarray(measured[0])-location)) > .2
                or rotation_error_deg(measured[1],rotation) > .1
                or list(map(int, measured[2])) != list(map(int, size)) or abs(measured[3][0]-hfov) > .01):
            failure=dict(camera=camera,requested=dict(location=list(location),rotation=list(rotation),size=list(size),hfov=hfov),measured=measured)
            write_json(self.directory/'native_camera_geometry_error.json',failure)
            raise RuntimeError('UE did not apply the requested method camera geometry: '+json.dumps(failure))
        return measured

    def capture(self, robot_pose_cm, *, public_step, sim_time_s, view_name=None):
        from .ue_observation import observation_transport
        with observation_transport():
            rgb_needed=any(view.get('rgb') for view in self.profile['views']) or not self.direct_depth
            if self.batch_rgb_visibility and rgb_needed:
                from rac_navbench.vln.rgb_backends import _self_excluded
                with _self_excluded(self.client,self.sim.robot_name):
                    self._rgb_visibility_scope=True
                    try:return self._capture(robot_pose_cm,public_step=public_step,sim_time_s=sim_time_s,view_name=view_name)
                    finally:self._rgb_visibility_scope=False
            return self._capture(robot_pose_cm,public_step=public_step,sim_time_s=sim_time_s,view_name=view_name)

    def _capture(self, robot_pose_cm, *, public_step, sim_time_s, view_name=None):
        self.camera=self.base_camera
        start_state=self.capture_state(before=True)
        before,saved=start_state.world_time,start_state.geometry
        arrays, readbacks, frames, depth_validity = {}, {}, {}, {}
        started = time.perf_counter()
        viewport_changed=False
        try:
            for view in self.profile['views']:
                name = view['name']
                if view_name is not None and name!=view_name:
                    continue
                location, _ = world_geometry(view, robot_pose_cm, self.half_height)
                mounting = camera_rotation(view['pose']['yaw_left_deg'], view['pose']['pitch_up_deg'], view['pose'].get('roll_clockwise_deg', 0.))
                # Reuse real RGB-D renders when both channels share geometry.
                rendered = {}
                for channel in ('rgb', 'depth'):
                    sensor = view.get(channel)
                    if sensor is None:
                        continue
                    projection = self.projections[(name, channel)]
                    source_frames = []
                    readbacks[name + '/' + channel] = []
                    for part in projection.parts:
                        self.camera=self.pool[projection_key(name,part)]
                        rotation = ue_rotation(mounting @ part['rotation'], robot_pose_cm[4])
                        size = list(part['size'])
                        key = tuple(location) + tuple(rotation) + tuple(size) + (part['hfov'],)
                        if key not in rendered:
                            measured = self.set_geometry(location, rotation, size, part['hfov'],lens=False)
                            rendered[key] = dict(measured=measured,
                                capture=dict(backend='unrealcv_depth_npy'))
                            if channel == 'rgb' or not self.direct_depth:
                                viewport_changed=True
                                rgb, record = self.capture_private_rgb(self.camera,size)
                                rendered[key].update(rgb=rgb, capture=record)
                            if not self.direct_depth and view.get('depth'):
                                rendered[key]['depth'] = self.capture_private_depth(size)
                        result = rendered[key]
                        if channel == 'depth' and 'depth' not in result:
                            result['depth'] = self.capture_private_depth(size)
                        source_frames.append(result[channel])
                        actor=self.actor_pool[projection_key(name,part)]
                        excluded=(result['capture'].get('self_exclusion') is True
                            if channel=='rgb' else bool(self.depth_visibility and actor in self.depth_visibility.excluded_actors))
                        readbacks[name + '/' + channel].append(dict(camera_id=self.camera,ue_geometry=result['measured'],
                            world_location_cm=location.tolist(), world_rotation_pitch_yaw_roll_deg=rotation.tolist(),
                            ego_excluded=excluded,camera_actor=actor,capture=result['capture']))
                    image = projection.compose(source_frames, depth=channel == 'depth')
                    if channel == 'depth':
                        valid = np.isfinite(image) & (image > 0)
                        if not valid.any():
                            raise RuntimeError('native depth contains no valid samples before range filtering')
                        inside = valid & (image>=sensor['min_m']) & (image<=sensor['max_m'])
                        depth_validity[name] = dict(positive_before_range=int(valid.sum()),
                                                   within_declared_range=int(inside.sum()))
                        if sensor.get('range_policy')=='zero':
                            valid = inside
                        image = np.where(valid, np.clip(image, sensor['min_m'], sensor['max_m']), 0.).astype(np.float32)
                    suffix = '' if name == 'front' else '_' + name
                    arrays[('rgb' if channel == 'rgb' else 'depth_m') + suffix] = image
                    arrays[('intrinsic' if channel == 'rgb' else 'depth_intrinsic') + suffix] = np.asarray(sensor['K'], np.float32)
                    frames[name + '/' + channel] = image
            if 'intrinsic' not in arrays and (view_name is None or 'depth_intrinsic' in arrays):
                arrays['intrinsic'] = arrays['depth_intrinsic']
        finally:
            self.camera=self.base_camera
            if viewport_changed or not self.skip_depth_viewport_restore:
                self.bind_mvrc_extent(self.base_camera,self.base_size)
            end_state=self.capture_state(before=False)
            preserved=end_state.geometry
            if (not np.allclose(preserved[0],saved[0],atol=.1)
                    or rotation_error_deg(preserved[1],saved[1])>.1
                    or preserved[2]!=saved[2] or abs(preserved[3][0]-saved[3][0])>.01):
                raise RuntimeError('benchmark camera changed during private method capture')
        after=end_state.world_time
        if abs(after-before) > 1e-5:
            raise RuntimeError('world time advanced during native camera capture')
        self.count += 1
        record = dict(status='geometry_verified', profile_id=self.profile['profile_id'], public_step=public_step,
            sim_time_s=sim_time_s, world_time_before_s=before, world_time_after_s=after,
            robot_pose_cm=list(robot_pose_cm), capsule_half_height_cm=self.half_height,
            capture_wall_s=time.perf_counter()-started, shapes={k:list(v.shape) for k,v in frames.items()},
            depth_capture_mode='direct' if self.direct_depth else 'legacy_rgb',
            capture_state_transport='explicit_vbatch' if self.batch_capture_state else 'sequential',
            depth_validity=depth_validity,
            readbacks=readbacks, benchmark_camera_restored=True,benchmark_camera_modified=False,
            capture_implementation='private_camera_targets_v2')
        with (self.directory/'native_camera_readback.jsonl').open('a') as stream:
            stream.write(json.dumps(record, allow_nan=False)+'\n')
        if native_frame_due(self.recording_mode,self.count,public_step,self.record_every):
            from PIL import Image
            folder = self.directory/'native_camera_frames'/f'{public_step:06d}'
            folder.mkdir(parents=True, exist_ok=True)
            for name, image in frames.items():
                path = folder / (name.replace('/', '_') + ('.png' if image.ndim == 3 else '.npy'))
                if image.ndim == 3:
                    Image.fromarray(image).save(path)
                else:
                    np.save(path, image)
            record['frames_directory'] = str(folder)
        write_json(self.readback, dict(profile=self.profile, **record))
        return arrays
