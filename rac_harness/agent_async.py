"""Asynchronous System 2 over a continuously running FLUX System 1.

The world never waits for the language model. FLUX keeps executing the last
command while the agent thinks, and every agent call takes effect at the
simulation time it would reach under one simulated second per wall-clock
second of agent-side latency. The latency is measured by the local client
from receiving one result to sending the next call, so SSH transport and
simulator speed do not count against the agent.
"""
from collections import deque
import json
import math
import queue
import time

import numpy as np

from .agent_actions import DT_S
from .agent_adapter import AgentController
from .agent_bridge import text_result
from .baseline_contracts import goal_world_to_forward_left
from .metric_contract import AlgorithmFailure, goal_success
from .shared_trajectory_control import SharedTrajectoryController
from rac_harness.simulation.envs.navigation_pose import navigation_reference_pose

WAIT_EVENTS = ('arrived', 'stuck', 'contact', 'terrain_contact', 'idle')
DEFAULT_WAIT = ('arrived', 'stuck', 'contact', 'idle')
STUCK_WINDOW = 20          # public steps
STUCK_DISTANCE_M = .15
ARRIVAL_M = .5
MAX_WAIT_S = 30.
JOIN_TIMEOUT_S = 900.


def waypoint_world(pose, forward_m, left_m):
    yaw = math.radians(float(pose[4]))
    return [float(pose[0])+100*(forward_m*math.cos(yaw)+left_m*math.sin(yaw)),
            float(pose[1])+100*(forward_m*math.sin(yaw)-left_m*math.cos(yaw)), float(pose[2])]


def climbable_profile(pixel, frame, *, step_m, slope_deg, samples=48, run_m=.25):
    """Accept a raised target only if the image ray to it climbs in walkable steps."""
    from rac_harness.geometry.pointgoal import camera_to_robot
    depth = np.asarray(frame['depth_m'], float).squeeze()
    height, width = depth.shape
    transform = camera_to_robot(frame['camera_pose_cm_deg'], frame['pose_cm_deg'])
    inverse = np.linalg.inv(np.asarray(frame['camera_intrinsics'], float))
    start = np.array([(width-1)/2., height-1.])
    points = []
    for t in np.linspace(0., 1., samples):
        u, v = start+(np.asarray(pixel, float)-start)*t
        z = depth[int(round(v)), int(round(u))]
        if not math.isfinite(z) or not 0 < z < 40:
            return False
        points.append(transform[:3, :3] @ (inverse @ [u, v, 1.]*z) + transform[:3, 3])
    points = np.asarray(points)
    run = np.linalg.norm(points[:, :2], axis=1)
    order = np.argsort(run)
    run, rise = run[order], points[order, 2]
    for i in range(len(run)):
        near = (run >= run[i]) & (run-run[i] < run_m)
        if rise[near].max()-rise[i] > step_m:
            return False
    span = run[-1]-run[0]
    return bool(span > 0 and (rise[-1]-rise[0])/span <= math.tan(math.radians(slope_deg)))


class AsyncFluxAgentController(AgentController):
    def __init__(self, config, episode, args, trace_path):
        super().__init__(config, episode, args, trace_path)
        from .agent_flux import FluxClient
        self.client = FluxClient(args)
        self.target_cm = self.target_kind = None
        self.route = deque()        # queued waypoints from follow_path, then the task goal
        self.queued_waypoints = deque()
        self.after_route = 'goal'
        self.map = None
        self.preview = None
        self.tool_set = self.settings['execution']
        self.mode = 'hold'          # hold | flux | turn | forward
        self.motion = deque()
        self.motion_request = None
        self.motion_start_step = 0
        self.prime_needed = False
        self.target_step = 0
        self.requests = []          # received, not yet effective
        self.waiters = []
        self.events = []
        self.reported = 0
        self.deliveries = {}        # rounded sim time -> server monotonic time
        self.last_delivery = None   # (sim_s, monotonic_s)
        self.transport_s = .5
        self.joined = False
        self.last_stuck = -STUCK_WINDOW
        self.hit_history = deque(maxlen=4)
        self.parent_decision = None
        local_episode = dict(episode_seed=int(episode.get('episode_seed', 0)), robot=dict(goal=[0., 0., 0.]))

        def request(plan):
            with self.calls.call(plan['step'], role='s1', observation_ready_ns=plan['observation_ready_ns'],
                    sim_time_s=plan['observation_sim_time_s'], is_decision=False,
                    parent_call_id=self.parent_decision) as call:
                response = self.client.pointgoal_step(plan['goal_forward_left_m'], plan['rgb_rgb'], plan['depth_m'])
                call['raw_output'] = response
                return response

        self.local = SharedTrajectoryController(config, local_episode, args, self.directory/'flux_trace.jsonl',
            method='flux', client=self.client, immediate_replan=True,
            reset_policy=lambda k: self.client.reset(k, episode_seed=local_episode['episode_seed']),
            request_policy=request, extra_plan_state=lambda pose:
                dict(goal_forward_left_m=goal_world_to_forward_left(pose, self.target_cm)))
        self.local.call_log = None

    # ----- simulator hooks -------------------------------------------------
    @property
    def wants_rgb_context(self):
        return self.mode == 'flux' and not self.prime_needed and self.local.wants_rgb_context

    def start(self):
        self.local.start()

    def bind_environment(self, sim, camera, recorder):
        super().bind_environment(sim, camera, recorder)
        from .native_sensors import NativeSensorRig
        views = [dict(name=n, width=640, height=360, hfov_deg=90, yaw_deg=y, pitch_deg=0, depth=True)
                 for n, y in (('front', 0), ('right', 90), ('back', 180), ('left', -90))]
        self.pano = NativeSensorRig(sim, self.config, dict(views=views, observation_dt_s=.1))

    def set_initial_pose(self, pose):
        from .agent_map import HeightMap
        self.half_height_m = float(self.config['robot']['proxy_camera']['runtime_calibration']
                                   ['proxy_geometry']['collision_geometry']['half_height_cm'])/100.
        self.map = HeightMap(pose)
        self.map.add_pose(pose, self.half_height_m)
        # FLUX drives toward the task goal from the first step; the agent supervises.
        self.pose = list(pose)
        self.target_cm, self.target_kind = list(self.episode['robot']['goal']), 'goal'
        self.target_step = 0
        self._set_mode('flux')
        super().set_initial_pose(pose)

    def _map_views(self, views):
        for view in views.values():
            if view.get('depth_m') is not None and view.get('camera_pose_cm_deg') is not None:
                self.map.integrate(view['depth_m'], view['intrinsic'], view['camera_pose_cm_deg'], self.pose, self.half_height_m)

    def _receive(self):
        """Wait for the agent's first call; afterwards the world runs freely."""
        started = time.monotonic()
        self._deliver_time()
        while not self.joined and not self.over:
            try:
                self._ingest(self.bridge.requests.get(timeout=.1))
            except queue.Empty:
                if time.monotonic()-started > JOIN_TIMEOUT_S:
                    raise AlgorithmFailure('agent never issued a navigation call')
                continue
            self._execute_due()
        if self.mode == 'flux' and self.prime_needed and not self.over:
            self._prime()

    def update_context(self, depth, pose, _humans, step, rgb_bgr=None):
        if self.over:
            return
        self.steps, self.pose = int(step)+1, list(pose)
        self.odometry.append(pose, self.timestamp, self.steps)
        self.observation = None
        if ((self.task_type == 'pointgoal' and goal_success(navigation_reference_pose(pose, self.config), self.episode['robot']['goal']))
                or self.steps >= self.config['episode']['max_steps']):
            self.over = True
            self._close_all()
            return
        self._history_tick(rgb_bgr)
        self.map.add_pose(pose, self.half_height_m)
        if self.steps % 10 == 0:
            self._map_views(self.rig.capture())
        self._detect_events()
        if self.mode in ('turn', 'forward', 'backward'):
            self.primitives.executed_tick()
            blocked = self.mode in ('forward', 'backward') and self._event_now('contact')
            if blocked or not self.primitives.remaining_ticks:
                if self.motion and not blocked:
                    self.primitives.start(self.motion.popleft())
                else:
                    self.motion.clear()
                    self._finish_motion('blocked' if blocked else 'done')
        self._service()
        if self.mode == 'flux':
            if self.prime_needed or depth is None or rgb_bgr is None:
                self._prime()
            else:
                self.local.set_observation_time(self.timestamp)
                self.local.update_context(depth, pose, [], self.steps, rgb_bgr=rgb_bgr)
        self._pace()

    def wait_for_pending_plan(self, _step, pose):
        if not self.over and self.mode == 'flux':
            self.local.wait_for_pending_plan(self.steps, pose)

    def get_action(self, observation):
        if self.mode in ('turn', 'forward'):
            return self.primitives.command()
        if self.mode == 'backward':
            (turn, speed), a, b = self.primitives.command()
            return ((turn, -speed), a, b)
        if self.mode == 'flux':
            return self.local.get_action(observation)
        return ((0., 0.), 0, 0)

    def get_action_source(self):
        return 'agent_async_'+self.mode

    def get_debug_info(self):
        return dict(status='agent_async', mode=self.mode, target=self.target_kind)

    def stop(self):
        try:
            self.over = True
            self._close_all()
            if self.bridge is not None:
                # Calls arriving after the end get episode_over; the passive link may exit now.
                self.bridge.closed.set()
                while not self.bridge.requests.empty():
                    work = self.bridge.requests.get_nowait()
                    if not work.done.is_set():
                        self._reply(work, dict(episode_over=True))
                link = self.directory/'agent_session/local_link'
                if link.is_dir():
                    (link/'finished').touch()
            super().stop()
        finally:
            self.local.stop()

    # ----- timing ----------------------------------------------------------
    def _deliver_time(self):
        now = time.monotonic()
        self.last_delivery = (self.timestamp, now)
        self.deliveries[round(self.timestamp, 2)] = now
        if len(self.deliveries) > 256:
            self.deliveries.pop(next(iter(self.deliveries)))

    def _ingest(self, work):
        if work.cancelled.is_set():
            return
        arrival = time.monotonic()
        timing = getattr(work, 'timing', None) or {}
        think, base = timing.get('think_s'), timing.get('base_sim_s')
        valid = (type(think) in (int, float) and type(base) in (int, float) and math.isfinite(think)
                 and math.isfinite(base) and 0 <= think < 3600 and 0 <= base <= self.timestamp+1e-6)
        if valid:
            effective = base+think
            delivered = self.deliveries.get(round(base, 2))
            if delivered is not None:
                self.transport_s = max(0., min(self.transport_s, arrival-delivered-think))
        else:
            sim, wall = self.last_delivery
            think = max(0., arrival-wall-self.transport_s)
            effective = sim+think
        if not self.joined:
            self.joined = True
            effective = 0.
        self.requests.append(dict(work=work, effective=effective, think=think, timed=valid))
        self.requests.sort(key=lambda r: r['effective'])

    def _drain(self):
        while True:
            try:
                self._ingest(self.bridge.requests.get_nowait())
            except queue.Empty:
                return

    def _pace(self):
        """Never advance past the earliest time an in-flight agent call could take effect."""
        while not self.over:
            self._drain()
            if any(r['effective'] <= self.timestamp+DT_S/2 for r in self.requests):
                self._execute_due()
                self._check_waiters()
                continue
            sim, wall = self.last_delivery
            if sim+max(0., time.monotonic()-wall-self.transport_s) >= self.timestamp+DT_S-1e-9:
                return
            try:
                self._ingest(self.bridge.requests.get(timeout=.02))
            except queue.Empty:
                pass

    def _service(self):
        self._drain()
        self._execute_due()
        self._check_waiters()

    def _execute_due(self):
        while self.requests and self.requests[0]['effective'] <= self.timestamp+DT_S/2 and not self.over:
            item = self.requests.pop(0)
            if item['work'].cancelled.is_set():
                continue
            self._log('agent_call', dict(name=item['work'].name, arguments=item['work'].arguments,
                public_step=self.steps, sim_time_s=self.timestamp, effective_sim_s=item['effective'],
                think_s=item['think'], timed=item['timed'], late_s=max(0., self.timestamp-item['effective'])))
            self._execute(item['work'])

    # ----- tools -----------------------------------------------------------
    def _reply(self, work, value=None, content=()):
        status = self._status()
        if value:
            status = dict(value, **status)
        work.finish({'content': [{'type': 'text', 'text': json.dumps(status, allow_nan=False)}, *content]})
        self._deliver_time()

    def _error(self, work, message):
        work.finish({'content': [{'type': 'text', 'text': message},
                                 {'type': 'text', 'text': json.dumps(self._status(), allow_nan=False)}], 'isError': True})
        self._deliver_time()

    def _execute(self, work):
        name, args = work.name, dict(work.arguments)
        try:
            if name == 'observe':
                result = self._requested_observation(args)
                content = result['content']
                return self._reply(work, json_loads(content[0]['text']), content[1:])
            if name == 'status':
                if args:
                    raise ValueError('status takes no arguments')
                return self._reply(work)
            if name == 'odometry':
                result = self._read_odometry(args)
                return self._reply(work, json_loads(result['content'][0]['text']), result['content'][1:])
            if name == 'wait':
                return self._wait(work, args)
            if name == 'look_around':
                return self._look_around(work, args)
            if name in ('get_map', 'preview_path'):
                return self._map_tool(work, name, args)
            with self.calls.call(self.last_observation_id, role='s2', observation_ready_ns=self.ready_ns,
                    sim_time_s=self.timestamp, supports_token_usage=False) as call:
                call['raw_output'] = dict(tool=name, arguments=work.arguments)
                self.parent_decision = call['call_id']
                if name in ('navigate', 'goto', 'point', 'follow_path'):
                    return self._reply(work, self._set_target(name, args))
                if name in ('turn', 'forward', 'backward'):
                    return self._start_motion(work, name, args)
                if name == 'hold':
                    if args:
                        raise ValueError('hold takes no arguments')
                    self.queued_waypoints.clear()
                    self._cancel_motion()
                    self.target_cm = self.target_kind = None
                    self._set_mode('hold')
                    return self._reply(work, dict(accepted='hold'))
                if name == 'stop':
                    if args:
                        raise ValueError('stop takes no arguments')
                    self.queued_waypoints.clear()
                    self.over = self.stopped = True
                    self.recorder.log_event(dict(event='policy_stop', public_step=self.steps,
                        sim_time_s=self.timestamp, source='agent_explicit_stop'))
                    self._reply(work, dict(accepted='stop', episode_over=True))
                    return self._close_all()
                raise ValueError('unknown navigation tool')
        except ValueError as error:
            self._error(work, str(error))

    def _set_target(self, name, args):
        enqueue = (name in ('goto', 'point') and args.pop('queue', False) is True
                   and self.target_kind == 'waypoint')
        if not enqueue:
            self.route.clear()
        then = args.pop('then', 'auto') if name in ('goto', 'point') else 'goal'
        if then not in ('auto', 'hold', 'goal'):
            raise ValueError("then must be 'auto', 'hold' or 'goal'")
        if name == 'navigate':
            if args:
                raise ValueError('navigate takes no arguments')
            target, kind = list(self.episode['robot']['goal']), 'goal'
        elif name == 'follow_path':
            if args:
                raise ValueError('follow_path takes no arguments')
            if self.tool_set != 'flux_async_map' or not self.preview or math.dist(self.preview['from'], self.pose[:2]) > 100:
                raise ValueError('follow_path needs a preview_path made within 1 m of the current position')
            for xy in self.preview['waypoints']:
                self.route.append([xy[0]*100., xy[1]*100., self.pose[2]])
            target, kind = self.route.popleft(), 'waypoint'
        elif name == 'goto':
            if set(args) != {'forward', 'left'} or any(type(args[k]) not in (int, float) or not math.isfinite(args[k]) for k in args):
                raise ValueError('goto requires numeric forward and left metres')
            if not .3 <= math.hypot(args['forward'], args['left']) <= 15:
                raise ValueError('goto distance must be 0.3 to 15 m')
            target, kind = waypoint_world(self.pose, args['forward'], args['left']), 'waypoint'
        else:
            target, kind = self._point(args).tolist(), 'waypoint'
        if enqueue:
            self.queued_waypoints.append((target, then))
            return dict(accepted=name, queued=len(self.queued_waypoints))
        self.queued_waypoints.clear()
        self._cancel_motion()
        self.after_route = 'goal' if name == 'follow_path' else then
        self.target_cm, self.target_kind = target, kind
        self.target_step = self.steps
        self._set_mode('flux')
        self._log('target', dict(public_step=self.steps, kind=kind, tool=name, goal_cm=target, queued=len(self.route)))
        return dict(accepted=name)

    def _point(self, args):
        from rac_harness.geometry.subgoal import pixel_ground_world
        if set(args) != {'observation_id', 'view_id', 'u', 'v'}:
            raise ValueError('point requires observation_id, view_id, u and v')
        if args['observation_id'] != self.last_observation_id or self.observed_pose is None:
            raise ValueError('point must refer to your latest observation')
        view = self.observed_views.get(args['view_id']) if isinstance(args['view_id'], str) else None
        if view is None or any(type(args[k]) is not int for k in ('u', 'v')):
            raise ValueError('point requires an existing view and integer pixels')
        geometry = self.config['robot']['proxy_camera']['runtime_calibration']['proxy_geometry']['collision_geometry']
        settings = geometry['movement_settings']
        frame = dict(frame_id=self.last_observation_id, depth_m=view['depth_m'],
            camera_pose_cm_deg=view['camera_pose_cm_deg'], pose_cm_deg=self.observed_pose,
            camera_intrinsics=view['intrinsic'])
        body = dict(half_height_cm=float(geometry['half_height_cm']), floor_gap_cm=0.,
                    step_height_cm=float(settings['MaxStepHeight']), floor_angle_deg=float(settings['WalkableFloorAngle']))
        pixel = [args['u'], args['v']]
        try:
            return pixel_ground_world(pixel, frame, source_frame_id=args['observation_id'], embodiment=body)
        except ValueError as error:
            if 'measured-ground' not in str(error):
                raise
        # Flat but higher than one step: accept stairs and ramps that climb in walkable steps.
        point = pixel_ground_world(pixel, frame, source_frame_id=args['observation_id'],
                                   embodiment=dict(body, step_height_cm=1e4))
        if not climbable_profile(pixel, frame, step_m=body['step_height_cm']/100., slope_deg=body['floor_angle_deg']):
            raise ValueError('selected point fails the local measured-ground check')
        return point

    def _start_motion(self, work, name, args):
        key = 'degrees' if name == 'turn' else 'meters'
        if name == 'backward':
            value = args.get(key)
            if set(args) != {key} or type(value) not in (int, float) or not .25 <= value <= 1. or \
                    not math.isclose(round(value/.25)*.25, value, abs_tol=1e-6):
                raise ValueError('backward takes 0.25 to 1.0 m in 0.25 m units')
        value = args.get(key)
        if set(args) != {key} or type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f'{name} requires {key}')
        unit = 15. if name == 'turn' else .25
        count = round(abs(value)/unit)
        if not math.isclose(count*unit, abs(value), abs_tol=1e-6) or count == 0 or \
                (name == 'turn' and abs(value) > 180) or (name in ('forward', 'backward') and (value < 0 or value > 2)):
            raise ValueError('turn takes nonzero multiples of 15 up to 180 degrees (positive left); '
                             'forward takes 0.25 to 2.0 m in 0.25 m units')
        self.queued_waypoints.clear()
        self._cancel_motion()
        action = 1 if name in ('forward', 'backward') else (2 if value > 0 else 3)
        self.motion = deque([action]*count)
        self.primitives.start(self.motion.popleft())
        self.motion_request, self.motion_start_step = work, self.steps
        self.mode = name
        if self.target_cm is not None:
            self.local.invalidate_plan_for_new_goal()

    def _finish_motion(self, outcome):
        work, self.motion_request = self.motion_request, None
        if self.target_cm is not None:
            self._set_mode('flux')
        else:
            self._set_mode('hold')
        if work is not None and not work.done.is_set():
            self._reply(work, dict(motion=outcome, motion_s=round((self.steps-self.motion_start_step)*DT_S, 1)))

    def _cancel_motion(self):
        if self.motion_request is not None:
            work, self.motion_request = self.motion_request, None
            self.motion.clear()
            self.primitives.remaining_ticks = 0
            if not work.done.is_set():
                self._reply(work, dict(motion='replaced'))

    def _image_item(self, picture_or_rgb, path):
        from io import BytesIO
        import base64
        from PIL import Image
        image = picture_or_rgb if isinstance(picture_or_rgb, Image.Image) else Image.fromarray(picture_or_rgb)
        path.parent.mkdir(exist_ok=True)
        image.save(path)
        return dict(type='image', mimeType='image/png', data=base64.b64encode(path.read_bytes()).decode())

    def _look_around(self, work, args):
        if args:
            raise ValueError('look_around takes no arguments')
        views = self.pano.capture()
        self._map_views(views)
        stamp = f'{self.steps:06d}'
        content = []
        for name in ('front', 'right', 'back', 'left'):
            content += [dict(type='text', text=f'{name} view (640x360)'),
                        self._image_item(views[name]['rgb'], self.directory/'agent_observations'/f'look_{stamp}_{name}.png')]
        self._log('look_around', dict(public_step=self.steps, sim_time_s=self.timestamp))
        self._reply(work, dict(walkable_m=self.map.clearance(self.pose)), content)

    def _map_tool(self, work, name, args):
        if self.tool_set != 'flux_async_map':
            raise ValueError('map tools are not available in this configuration')
        goal = self.episode['robot']['goal']
        stamp = f'{self.steps:06d}'
        if name == 'get_map':
            if args:
                raise ValueError('get_map takes no arguments')
            picture, scale = self.map.render(self.pose, goal)
            item = self._image_item(picture, self.directory/'agent_observations'/f'map_{stamp}.png')
            self._log('map_query', dict(public_step=self.steps))
            return self._reply(work, dict(map=scale, walkable_m=self.map.clearance(self.pose)), [item])
        if set(args) - {'forward', 'left'} or (('forward' in args) != ('left' in args)) or \
                any(type(v) not in (int, float) or not math.isfinite(v) for v in args.values()):
            raise ValueError('preview_path takes forward and left metres together, or nothing for the task goal')
        if args:
            result = self.map.plan(self.pose, waypoint_world(self.pose, args['forward'], args['left']))
        else:
            result = self.map.plan(self.pose, goal)
            if not result['reachable']:
                result = dict(self.map.plan(self.pose, toward_cm=goal), note='goal not yet on known ground; route goes as close as known ground allows')
        path = result.pop('path_world_m', None)
        for option in result.pop('frontiers_world_m', []):
            result.setdefault('unexplored_edges', []).append(dict(
                forward_left_m=[round(float(v), 1) for v in goal_world_to_forward_left(self.pose, [x*100 for x in option['xy_m']])],
                route_m=option['route_m'], then_to_goal_m=option['then_to_target_m']))
        if path:
            points, travelled = [], 0.
            for a, b in zip(path, path[1:]):
                travelled += math.dist(a, b)
                if travelled >= 2.:
                    points.append(b)
                    travelled = 0.
            if not points or points[-1] != path[-1]:
                points.append(path[-1])
            self.preview = dict(**{'from': list(self.pose[:2]), 'waypoints': points})
            result['waypoints_forward_left_m'] = [[round(float(v), 1) for v in goal_world_to_forward_left(self.pose, [x*100, y*100])]
                                                  for x, y in points[:12]]
        picture, scale = self.map.render(self.pose, goal, path_world_m=path)
        item = self._image_item(picture, self.directory/'agent_observations'/f'preview_{stamp}.png')
        self._log('path_preview', dict(public_step=self.steps, arguments=args, reachable=result.get('reachable'),
                                       length_m=result.get('length_m')))
        self._reply(work, dict(result, map=scale), [item])

    def _wait(self, work, args):
        until = args.get('until', list(DEFAULT_WAIT))
        max_s = args.get('max_s')
        if (set(args)-{'max_s', 'until'} or type(max_s) not in (int, float) or not math.isfinite(max_s)
                or not DT_S <= max_s <= MAX_WAIT_S or not isinstance(until, list)
                or not until or any(e not in WAIT_EVENTS for e in until)):
            raise ValueError(f'wait requires max_s 0.1..{MAX_WAIT_S:g} and until from {list(WAIT_EVENTS)}')
        waiter = dict(work=work, until=set(until), deadline=self.timestamp+max_s, since=len(self.events),
                      started=self.timestamp)
        self.waiters.append(waiter)
        self._check_waiters()

    def _check_waiters(self):
        for waiter in list(self.waiters):
            hit = [e for e in self.events[waiter['since']:] if e['event'] in waiter['until']]
            if 'idle' in waiter['until'] and self.mode == 'hold':
                hit.append(dict(event='idle'))
            if hit or self.timestamp >= waiter['deadline']-1e-6:
                self.waiters.remove(waiter)
                self._reply(waiter['work'], dict(woke=hit[0]['event'] if hit else 'timeout',
                                                 waited_s=round(self.timestamp-waiter['started'], 1)))

    # ----- state -----------------------------------------------------------
    def _set_mode(self, mode):
        if mode == 'flux' and (self.mode != 'flux' or self.target_step == self.steps):
            self.prime_needed = True
        self.mode = mode

    def _prime(self):
        """Install a plan for the current target from a fresh RGB-D frame."""
        self.local.invalidate_plan_for_new_goal()
        view = self.rig.capture()['front']
        self.local.set_observation_time(self.timestamp)
        self.local.update_context(np.asarray(view['depth_m'])*100., self.pose, [], self.steps,
                                  rgb_bgr=np.asarray(view['rgb'])[:, :, ::-1].copy())
        self.local.wait_for_pending_plan(self.steps, self.pose)
        self.prime_needed = False

    def _emit(self, event, **detail):
        self.events.append(dict(event=event, sim_time_s=round(self.timestamp, 1), **detail))
        record = dict(self.events[-1])
        self._log('async_event', dict(public_step=self.steps, kind=record.pop('event'), **record))

    def _event_now(self, name):
        return bool(self.events) and self.events[-1]['event'] == name and self.events[-1]['sim_time_s'] == round(self.timestamp, 1)

    def _detect_events(self):
        rows = self.odometry.rows
        self.hit_history.append(bool(self.contact))
        if self.contact and not any(list(self.hit_history)[:-1]):
            lift = rows[-1]['forward_left_up_m'][2]-rows[max(0, len(rows)-6)]['forward_left_up_m'][2] if len(rows[-1]['forward_left_up_m']) > 2 else 0.
            self._emit('terrain_contact' if lift > .02 else 'contact')
        if self.mode != 'flux' or self.target_cm is None:
            return
        if self.target_kind == 'waypoint' and np.linalg.norm(goal_world_to_forward_left(self.pose, self.target_cm)) <= ARRIVAL_M:
            if self.route:
                self.target_cm = self.route.popleft()
                self.target_step = self.steps
            elif self.queued_waypoints:
                self.target_cm, self.after_route = self.queued_waypoints.popleft()
                self.target_step = self.steps
                self._set_mode('flux')
                self._emit('arrived', next='queued')
            elif self.after_route == 'goal' or (self.after_route == 'auto' and self._goal_ahead_of_travel()):
                self._emit('arrived', next='goal')
                self.target_cm, self.target_kind = list(self.episode['robot']['goal']), 'goal'
                self.target_step = self.steps
            else:
                self._emit('arrived', next='hold')
                self.target_cm = self.target_kind = None
                self._set_mode('hold')
            return
        if self.steps-max(self.target_step, self.last_stuck) >= STUCK_WINDOW and len(rows) > STUCK_WINDOW:
            recent = np.array([r['forward_left_up_m'][:2] for r in rows[-STUCK_WINDOW-1:]])
            if np.max(np.linalg.norm(recent-recent[-1], axis=1)) < STUCK_DISTANCE_M:
                self.last_stuck = self.steps
                self._emit('stuck')

    def _goal_ahead_of_travel(self):
        """True when carrying on to the goal would not turn the robot back on the leg just driven."""
        start = self.odometry.rows[min(self.target_step, len(self.odometry.rows)-1)]['forward_left_up_m'][:2]
        now = self.odometry.rows[-1]['forward_left_up_m'][:2]
        f0, l0 = np.subtract(now, start)          # in the start frame (forward, left)
        if math.hypot(f0, l0) < .5:
            return False
        a, b = math.radians(self.odometry.origin[4]), math.radians(self.pose[4])
        wx, wy = f0*math.cos(a)+l0*math.sin(a), f0*math.sin(a)-l0*math.cos(a)
        travel = [wx*math.cos(b)+wy*math.sin(b), wx*math.sin(b)-wy*math.cos(b)]   # current robot frame
        return float(np.dot(travel, goal_world_to_forward_left(self.pose, self.episode['robot']['goal']))) > 0

    def _status(self):
        goal = goal_world_to_forward_left(self.pose, self.episode['robot']['goal'])
        rows = self.odometry.rows
        then = rows[max(0, len(rows)-11)]['forward_left_up_m']
        now = rows[-1]['forward_left_up_m']
        status = dict(sim_time_s=round(self.timestamp, 2),
            remaining_s=round(max(0, self.config['episode']['max_steps']-self.steps)*DT_S, 1),
            goal_forward_left_m=[round(float(x), 2) for x in goal], goal_distance_m=round(float(np.linalg.norm(goal)), 2),
            mode=self.mode, target=self.target_kind, moved_last_1s_m=round(math.dist(then[:2], now[:2]), 2),
            episode_over=self.over)
        if self.target_kind == 'waypoint':
            local = goal_world_to_forward_left(self.pose, self.target_cm)
            status['waypoint_forward_left_m'] = [round(float(x), 2) for x in local]
            if self.route:
                status['route_waypoints_left'] = len(self.route)
        if self.queued_waypoints:
            status['queued_waypoints'] = len(self.queued_waypoints)
        status['events'] = self.events[self.reported:]
        self.reported = len(self.events)
        return status

    def _close_all(self):
        for item in self.requests:
            if not item['work'].done.is_set():
                self._reply(item['work'], dict(episode_over=True))
        self.requests = []
        for waiter in self.waiters:
            self._reply(waiter['work'], dict(woke='episode_over'))
        self.waiters = []
        if self.motion_request is not None and not self.motion_request.done.is_set():
            self._reply(self.motion_request, dict(motion='episode_over'))
        self.motion_request = None


def json_loads(text):
    try:
        value = json.loads(text)
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}
