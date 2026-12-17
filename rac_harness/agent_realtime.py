"""Paired tools and one front RGB-D camera under serial, asynchronous or guarded execution.

All arms share the observations, queries, primitives and FLUX of the paused paired comparison, the
initial state in the first message and the finite authorized route: `point` sets one to three ordered
waypoints, FLUX passes through intermediate ones and stops only at the last, and control returns
before the route runs out so the next segment can be appended. Only the clock, the blocking of
delegations and the guard differ. In guarded arms every tick updates the people tracker with the real
time step, and every motion, including scripted forward steps, passes the guard.
"""
import base64
from collections import deque
from io import BytesIO
import json
import math
import os
import queue
import time

import numpy as np
from PIL import Image

from .agent_actions import DT_S, validate_actions
from .agent_adapter import AgentController
from .agent_async import ARRIVAL_M, AsyncFluxAgentController, waypoint_world
from .agent_guard import TrajectoryShield
from .agent_map import HeightMap
from .agent_paired import PairedDirect, local_target
from .agent_realtime_interface import MODES, step_timing
from .flux_shield import TRACE_ENV, ShieldedClient, load_person_detector, scale_speed, speed_of
from .baseline_contracts import goal_world_to_forward_left
from .metric_contract import AlgorithmFailure, InfrastructureFailure, goal_success
from rac_harness.simulation.envs.navigation_pose import navigation_reference_pose

APPROACH_WINDOW_S = 10.     # driving time without getting 0.5 m nearer the target before control returns
APPROACH_M = .5
CRUISE_REVIEW_S = 4.       # navigate without review_after_s reports back this often
PASS_THROUGH_M = 1.3       # an intermediate waypoint hands over to the next this far out, without slowing
PASS_LATERAL_M = 1.5       # a waypoint is passed when its line across the segment is crossed within this band
MAX_PENDING = 2            # authorized route: the current segment and at most this many more
REFILL_MARGIN_S = 1.       # low water: the slow end of this episode's decision times plus this margin
REFILL_QUANTILE = 90
REFILL_AFTER_S = 1.        # route_low comes at least this long after the last handover, never with the same view
ROUTE_SPEED_M_S = 1.       # the shared reference speed, to turn the route into time
STEP_FORWARD_M = .25
ROUTE_LOW_HINT = ('FLUX is still driving. Call point with mode "append" and one or two waypoints beyond the last one '
                  'listed, in your current body frame; continue does not extend the route, which then stops at its end.')
LIGHT_CHECK_STEPS = 50       # City sun read-back interval, as in the real-time human arm

STOP_CHECK = ('STOP was not executed yet. Compare the current view with the end of the instruction. '
              'If the described endpoint is still ahead, keep moving toward it. Send STOP again only if you have arrived.')


class RealtimeController(AsyncFluxAgentController):
    spatial_query = PairedDirect.spatial_query
    _sample_front = PairedDirect._sample_front

    def _history_tick(self, rgb_bgr=None):
        self.terrain.add_pose(self.pose, self.half_height)
        if self.steps % 5 == 0:
            view = self._sample_front()
            AgentController._history_tick(self, view['rgb'][:, :, ::-1])

    def __init__(self, config, episode, args, trace_path):
        super().__init__(config, episode, args, trace_path)
        self.holds, self.realtime, self.use_guard = MODES[self.settings['execution']]
        self.paired = self.local_agent = True
        self.review_step = math.inf
        self.delegation = None       # the delegation call waiting for control
        self.handed_over = 0         # step at which control last returned
        self.blocked_since = None    # sim time the guard last stopped the robot
        self.authority_epoch = 0     # raised by every guard stop; commands issued under an older epoch are refused
        self.epochs = [(0., 0)]      # (sim time, epoch) so a command's epoch follows from what it was based on
        self.best_m = math.inf       # nearest approach to the active target, and the driving step it was set
        self.best_drive = self.drive_steps = 0
        self.guard_step = None       # step at which the guard last handed control back
        self.image_step = -1
        self.chunk_start_pose = 0
        self.delegation_start = 0
        self.stop_checked = False
        self.pose_at = deque([(0., None)], maxlen=4096)
        self.goal_start_step = 0
        self.segment_from = None    # world (x, y) m where the current segment starts
        self.pending = deque()      # authorized waypoints after the current one (world cm)
        self.refill_sent = False    # route_low already returned for this route
        self.refill_s = self.settings.get('refill_s')     # fixed low-water mark, else from measured decision times
        self.thinks = []           # simulated decision times of this episode
        self.hold_reason = 'start'
        self.call_base_s = 0.
        self.lighting = None
        self.perceived_at = None    # sim time of the last guard perception
        self.cycle = None
        self.flux_ms = None
        self.agent_start = None
        self.cycle_log = None
        self.motion_kind = None

    # ----- setup: one front camera, no goal in the map, nothing moves before a command
    def bind_environment(self, sim, camera, recorder):
        AgentController.bind_environment(self, sim, camera, recorder)

    def _city_light(self):
        """Freeze the packaged City day/night clock at noon, as in data collection, and read the sun back."""
        from rac_navbench.scripts.collection_rendering import _city_light_rotation, _city_timeline_value, fix_city_noon, CITY_NOON_TIMELINE_MINUTE

        class Rig:
            request = staticmethod(self.rig.sim.api.client.request)
        if self.lighting is None:
            self.lighting = fix_city_noon(Rig, self.episode.get('map_id')) or {}
            self._log('city_lighting', dict(public_step=self.steps, **self.lighting))
            return
        minute, rate = _city_timeline_value(Rig, 'position'), _city_timeline_value(Rig, 'PlayRate')
        rotation = _city_light_rotation(Rig).tolist()
        if self.steps == 1:
            # The sky applies the frozen Timeline on the first world tick; later ticks must match it.
            self.lighting['first_tick_rotation_deg'] = rotation
        drift = max(abs((a-b+180) % 360-180) for a, b in zip(rotation, self.lighting['first_tick_rotation_deg']))
        if abs(minute-CITY_NOON_TIMELINE_MINUTE) > .01 or abs(rate) > 1e-6 or drift > .05:
            raise InfrastructureFailure(f'City daylight changed: minute {minute}, rate {rate}, sun drift {drift:.3f} deg')

    def set_initial_pose(self, pose):
        from rac_navbench.algorithm_source import add_algorithm_source
        add_algorithm_source()
        shape = self.config['robot']['proxy_camera']['runtime_calibration']['proxy_geometry']['collision_geometry']
        self.half_height = shape['half_height_cm']/100.
        self.terrain = HeightMap(pose, radius_m=shape['radius_cm']/100.)
        self.pose = list(pose)
        self.pose_at = deque([(0., list(pose))], maxlen=4096)
        self.terrain.add_pose(pose, self.half_height)
        self._mount(self._sample_front())
        self.shield = TrajectoryShield(self.half_height) if self.use_guard else None
        if self.shield is not None:
            detector = load_person_detector()
            tracker = getattr(self.local, 'tracker', None)
            self.client = ShieldedClient(self.client, self.shield, self._shield_context,
                                         lambda record: self._log('shield', dict(public_step=self.steps, **record)),
                                         detector=detector, step_of=lambda: self.steps,
                                         on_alpha=(lambda alpha: scale_speed(tracker, alpha)) if tracker is not None else None,
                                         trace_dir=self.directory/'guard_visual' if os.environ.get(TRACE_ENV) else None)
            self._log('guard_config', dict(**getattr(detector, 'identity', dict(person_detector=None))))
        if self.episode.get('map_id') == 'ModularVictorianCity':
            self._city_light()
        self.mode = 'hold'
        self._time_flux()
        self.cycle_log = (self.directory/'control_cycle.jsonl').open('a')
        self._initial_state()
        self.agent_start = time.monotonic()
        AgentController.set_initial_pose(self, pose)

    def _initial_state(self):
        """The first message's state: front view, its observation ID and time, pose, target and budget."""
        self._observe()
        front = self.directory/'agent_observations'/f'{self.last_observation_id}_front.png'
        state = dict(observation_id=self.last_observation_id, sim_time_s=round(self.timestamp, 2), public_step=self.steps,
                     front_rgb=str(front.resolve()), remaining_public_steps=self._remaining(),
                     pose=dict(forward_left_up_m=[0., 0., 0.], heading_right_deg=0.))
        if self.task_type == 'pointgoal':
            state['pointgoal_forward_left_m'] = [round(float(v), 3) for v in goal_world_to_forward_left(self.pose, self.episode['robot']['goal'])]
        else:
            state['instruction'] = self.task['instruction'] if self.task else ''
        path = self.directory/'initial_state.json'
        path.write_text(json.dumps(state)+'\n')
        os.environ['SOCIALNAV_AGENT_INITIAL_STATE'] = str(path.resolve())
        self.image_step = self.steps
        self._log('initial_state', state)

    def _time_flux(self):
        """Pure FLUX inference time, apart from perception and the guard."""
        inner = self.client.client if isinstance(self.client, ShieldedClient) else self.client
        step = inner.pointgoal_step

        def timed(*args, **kwargs):
            started = time.perf_counter()
            try:
                return step(*args, **kwargs)
            finally:
                self.flux_ms = (self.steps, round((time.perf_counter()-started)*1e3, 2))
        inner.pointgoal_step = timed

    def _mount(self, view):
        from rac_harness.geometry.pointgoal import camera_to_robot
        self.camera_mount = camera_to_robot(view['camera_pose_cm_deg'], self.pose)
        self.camera_intrinsic = view['intrinsic']

    def _shield_context(self):
        poses = [pose for _, pose in list(self.pose_at)[-3:]]
        return self.camera_mount, self.camera_intrinsic, speed_of(poses), self.pose

    # ----- clock -----------------------------------------------------------
    def _ingest(self, work):
        if self.realtime:
            # The first decision is timed from the agent's start: its thinking already runs on the clock.
            first, arrival = not self.joined, time.monotonic()
            self.joined = True
            super()._ingest(work)
            item = next((r for r in self.requests if r['work'] is work), None)
            if first and item is not None and not item['timed'] and self.agent_start is not None:
                item['think'] = item['effective'] = max(0., arrival-self.agent_start)
                self.requests.sort(key=lambda r: r['effective'])
            return
        if work.cancelled.is_set():
            return
        self.joined = True
        self.requests.append(dict(work=work, effective=self.timestamp, think=0., timed=False))

    def _receive(self):
        started = time.monotonic()
        self._deliver_time()
        while not self.joined and not self.over:
            try:
                self._ingest(self.bridge.requests.get(timeout=.1))
            except queue.Empty:
                self._check_agent(started)
                continue
            self._execute_due()
        self._advance()

    def _advance(self):
        """Let the agent act, then make sure a commanded FLUX target has a plan."""
        started = time.perf_counter()
        try:
            self._advance_loop()
        finally:
            if self.cycle is not None:       # waiting for the agent or the wall clock is not control latency
                self.cycle['paced'] = self.cycle.get('paced', 0.)+time.perf_counter()-started

    def _advance_loop(self):
        while not self.over:
            self._pace()
            if self.over or self.mode not in ('flux', 'guard_hold') or not self.prime_needed:
                return
            self._prime()
            if self.mode == 'flux' or self._outstanding():
                return

    def _check_agent(self, started):
        process = getattr(self.process, 'process', None)
        if process is not None and process.poll() is not None:
            raise AlgorithmFailure('agent exited without STOP or automatic PointGoal arrival')
        if time.monotonic()-started > self.settings['timeout_s']:
            raise TimeoutError('agent decision timed out')

    def _outstanding(self):
        return self.motion_request is not None or self.delegation is not None

    def _pace(self):
        if self.realtime:
            # In the serial arm the agent is only thinking when nothing is outstanding;
            # the shared pacing rule covers both cases.
            started = time.monotonic()
            while not self.over:
                self._drain()
                if any(r['effective'] <= self.timestamp+DT_S/2 for r in self.requests):
                    self._execute_due()
                    continue
                if self._outstanding():
                    return
                sim, wall = self.last_delivery
                if sim+max(0., time.monotonic()-wall-self.transport_s) >= self.timestamp+DT_S-1e-9:
                    return
                try:
                    self._ingest(self.bridge.requests.get(timeout=.02))
                except queue.Empty:
                    self._check_agent(started)
            return
        started = time.monotonic()
        while not self.over:
            self._drain()
            if self.requests:
                self._execute_due()
                continue
            if self._outstanding():
                return
            try:
                self._ingest(self.bridge.requests.get(timeout=.1))
            except queue.Empty:
                self._check_agent(started)

    # ----- simulator tick --------------------------------------------------
    def update_context(self, depth, pose, _humans, step, rgb_bgr=None):
        if self.over:
            return
        self.steps, self.pose = int(step)+1, list(pose)
        self.pose_at.append((self.timestamp, list(pose)))
        self.odometry.append(pose, self.timestamp, self.steps)
        self.observation = None
        if ((self.task_type == 'pointgoal' and goal_success(navigation_reference_pose(pose, self.config), self.episode['robot']['goal']))
                or self.steps >= self.config['episode']['max_steps']):
            if (self.mode == 'step' and self.task_type == 'vln' and self.primitives.remaining_ticks == 1 and
                    list(self.motion) == [0] and self.stop_checked):
                self.primitives.executed_tick()
                self._stop_episode()
                return
            self.over = True
            self._close_all()
            return
        if self.lighting and (self.steps == 1 or self.steps % LIGHT_CHECK_STEPS == 0):
            self._city_light()
        self.cycle = dict(step=self.steps, sim_time_s=round(self.timestamp, 2), received=time.perf_counter())
        if self.shield is not None and depth is not None and rgb_bgr is not None:
            self._perceive(np.asarray(rgb_bgr)[:, :, ::-1], np.asarray(depth, float)/100.)
        started = time.perf_counter()
        self._history_tick(rgb_bgr)
        # history thumbnails for the agent take an extra capture here; a robot reads them from the same stream
        self.cycle['paced'] = self.cycle.get('paced', 0.)+time.perf_counter()-started
        if self.mode == 'step':
            self._step_tick()
        elif self.mode in ('flux', 'guard_hold'):
            self._flux_events()
        if self.over:
            return
        self._drain()
        self._execute_due()
        if self.over:
            return
        if self.mode in ('flux', 'guard_hold') and not self.prime_needed:
            if depth is None or rgb_bgr is None:
                self.prime_needed = True
            else:
                self.local.set_observation_time(self.timestamp)
                self.local.update_context(depth, pose, [], self.steps, rgb_bgr=rgb_bgr)
        self._ready()
        self._advance()

    def _ready(self):
        """The command for this observation is decided: perception, FLUX and the guard are done."""
        if self.cycle is not None:
            self.cycle['ready'] = time.perf_counter()-self.cycle.get('paced', 0.)

    @property
    def wants_rgb_context(self):
        # Guarded arms track people every tick in every mode.
        return self.use_guard or (self.mode in ('flux', 'guard_hold') and not self.prime_needed and self.local.wants_rgb_context)

    def _perceive(self, rgb, depth_m):
        """Detect, place and track people from this frame, once per simulated time, with the real time step."""
        if self.perceived_at is not None and abs(self.timestamp-self.perceived_at) < 1e-6:
            return
        dt = None if self.perceived_at is None else self.timestamp-self.perceived_at
        self.perceived_at = self.timestamp
        timing = self.client.perceive(rgb, depth_m, dt=dt)
        if self.cycle is not None:
            self.cycle.update(timing)

    def wait_for_pending_plan(self, _step, pose):
        if self.over or self.mode not in ('flux', 'guard_hold'):
            return
        if self.local.wait_for_pending_plan(self.steps, pose, report_empty=True) is False:
            self._end_target('no_trajectory')
        else:
            self._apply_shield()
        self._ready()
        self._advance()

    def get_action(self, observation):
        started = time.perf_counter()
        if self.cycle is not None:
            self.cycle['action_started'] = started
        if self.mode == 'step':
            action = self.primitives.command()
        else:
            action = self.local.get_action(observation) if self.mode == 'flux' else ((0., 0.), 0, 0)
        self._cycle_done(action)
        return action

    def _cycle_done(self, action):
        """One control cycle: RGB-D receipt to command, the FLUX, detection and guard times inside it,
        the mode, why the robot holds and the nearest person."""
        cycle, self.cycle = self.cycle, None
        if cycle is None or self.cycle_log is None:
            return
        record = self.client.last_record if self.shield is not None else None
        # RGB-D receipt to command: up to the decision, without waiting for the agent or the wall clock, plus the
        # controller step that turns it into a command; the simulator's own tick in between is not counted.
        received, ready = cycle.pop('received'), cycle.pop('ready', None)
        started = cycle.pop('action_started', time.perf_counter())
        cycle.pop('paced', None)
        decided = (ready if ready is not None else started)-received
        cycle.update(obs_age_ms=round((decided+time.perf_counter()-started)*1e3, 2), mode=self.mode,
                     command=[round(float(v), 3) for v in action[0]])
        if self.flux_ms is not None and self.flux_ms[0] == self.steps:
            cycle['flux_ms'] = self.flux_ms[1]
        if record is not None and record.get('public_step') == self.steps:
            cycle.update(guard_ms=record.get('guard_ms'), guard_state=record.get('state'))
        if self.mode == 'step':
            cycle['primitive'] = self.motion_kind
        elif self.mode != 'flux':
            cycle['hold_reason'] = 'guard' if self.mode == 'guard_hold' else self.hold_reason
            cycle['agent_pending'] = self.delegation is None and self.motion_request is None
        if self.shield is not None:
            cycle['risk'] = self.shield.risk()
        if self.target_kind == 'waypoint':
            cycle['route_s'] = round(self._route_s(), 2)
        self.cycle_log.write(json.dumps(cycle)+'\n')

    def _prime(self):
        view = self.rig.capture()['front']
        self.local.set_observation_time(self.timestamp)
        self.local.update_context(np.asarray(view['depth_m'])*100., self.pose, [], self.steps,
                                  rgb_bgr=np.asarray(view['rgb'])[:, :, ::-1].copy())
        self.prime_needed = False
        if self.local.wait_for_pending_plan(self.steps, self.pose, report_empty=True) is False:
            self._end_target('no_trajectory')
        else:
            self._apply_shield()

    def _apply_shield(self):
        if self.shield is None or self.target_cm is None:
            return
        if self.shield.blocked and self.mode == 'flux':
            self.mode, self.blocked_since = 'guard_hold', self.timestamp
            self.authority_epoch += 1
            self.epochs.append((self.timestamp, self.authority_epoch))
            # A new command still blocked at the step of the last stop waits stopped as simulated time passes;
            # handing it straight back would loop with no time elapsing.
            if self.guard_step != self.steps:
                self.guard_step = self.steps
                self._return('proximity_guard', **self.shield.details)
        elif not self.shield.blocked and self.mode == 'guard_hold':
            self.mode, self.blocked_since = 'flux', None
            self.goal_start_step = self.steps
            self.best_m, self.best_drive = math.inf, self.drive_steps
            self._emit('guard_cleared')

    # ----- events ----------------------------------------------------------
    def _flux_events(self):
        rows = self.odometry.rows
        self.hit_history.append(bool(self.contact))
        if self.mode == 'flux':
            remaining = float(np.linalg.norm(goal_world_to_forward_left(self.pose, self.target_cm)))
            # An intermediate waypoint hands over to the next one while FLUX still has metres to run.
            while self.pending and (remaining <= PASS_THROUGH_M or self._passed()):
                self._next_segment()
                remaining = float(np.linalg.norm(goal_world_to_forward_left(self.pose, self.target_cm)))
            if remaining <= ARRIVAL_M or self._passed():
                return self._end_target('arrived')
            # Low water: the next decision overlaps the rest of the authorized route.
            if (self.target_kind == 'waypoint' and not self.refill_sent and self.delegation is not None
                    and self.steps-self.chunk_start_pose >= round(REFILL_AFTER_S/DT_S)
                    and self._route_s() <= self._refill_s()):
                self.refill_sent = True
                return self._return('route_low', **self._route(), need_next_segment=True, next_step=ROUTE_LOW_HINT)
            # As in the paused paired arm, contact hands a running delegation back at once.
            if self.contact and (self.delegation is not None or not any(list(self.hit_history)[:-1])):
                self._return('contact')
            if self.mode == 'flux' and self._stalled():
                return
            if self.mode == 'flux' and self.steps-max(self.goal_start_step, self.last_stuck) >= 10:
                recent = np.array([r['forward_left_up_m'][:2] for r in rows[-11:]])
                headings = [r['heading_right_deg'] for r in rows[-11:]]
                turned = max(abs((h-headings[0]+180) % 360-180) for h in headings)
                if np.max(np.linalg.norm(recent-recent[0], axis=1)) < .05 and turned < 5:
                    self.last_stuck = self.steps
                    self._return('no_progress')
        if self.steps >= self.review_step:
            self._return('period')

    def _return(self, event, **detail):
        """Report an event and hand a waiting delegation back. Only the serial arms hold here."""
        self._emit(event, **detail)
        self.review_step = math.inf
        if self.delegation is None:
            return
        work, self.delegation = self.delegation, None
        if self.holds and self.mode == 'flux':
            self.mode, self.hold_reason = 'hold', 'no_plan'
        self.handed_over = self.steps
        self._motion_reply_to(work, dict(review_reason=event, **detail))

    def _end_target(self, event):
        self.mode, self.blocked_since = 'hold', None
        self.target_cm = self.target_kind = None
        self.pending.clear()
        self.hold_reason = 'no_plan' if event == 'arrived' else 'failure'
        self._return(event)

    def _stalled(self):
        """Driving (not held by the guard) for APPROACH_WINDOW_S without getting APPROACH_M nearer the target."""
        if self.use_guard and getattr(self.shield, 'state', None) == 'DWA':
            return False   # detouring around a person is not being stuck
        self.drive_steps += 1
        distance = float(np.linalg.norm(goal_world_to_forward_left(self.pose, self.target_cm)))
        if distance < self.best_m-APPROACH_M:
            self.best_m, self.best_drive = distance, self.drive_steps
        elif self.drive_steps-self.best_drive >= round(APPROACH_WINDOW_S/DT_S):
            self.best_m, self.best_drive = distance, self.drive_steps
            self._return('no_progress', stalled_s=APPROACH_WINDOW_S)
            return True
        return False

    def _passed(self):
        """The robot has crossed the line through the waypoint across its segment, near the waypoint.

        Judged from position along the segment as authorized, never from the heading: turning on the
        spot does not pass anything."""
        if self.target_kind != 'waypoint' or self.segment_from is None:
            return False
        start, end = np.asarray(self.segment_from, float), np.asarray(self.target_cm[:2], float)/100.
        length = float(np.linalg.norm(end-start))
        if length < .3:
            return False
        along = (end-start)/length
        offset = np.asarray(self.pose[:2], float)/100.-start
        progress, lateral = float(offset @ along), abs(float(offset[0]*along[1]-offset[1]*along[0]))
        return progress >= length and lateral <= PASS_LATERAL_M

    def _next_segment(self):
        self.segment_from = list(np.asarray(self.target_cm[:2], float)/100.)
        self.target_cm = self.pending.popleft()
        self.goal_start_step = self.steps
        self.best_m, self.best_drive = math.inf, self.drive_steps
        if self.shield is not None:
            self.shield.release()
        self._emit('waypoint_passed', pending=len(self.pending))
        self._log('waypoint_passed', dict(public_step=self.steps, goal_cm=self.target_cm, pending=len(self.pending)))

    def _refill_s(self):
        """Remaining route time that asks for the next segment. Only an arm that drives while the agent
        thinks needs one: a paused or serial arm loses nothing by deciding at the end of the route, and
        with no thinking time the asynchronous arm reduces to them."""
        if not self.realtime or self.holds:
            return 0.
        if self.refill_s is not None:
            return float(self.refill_s)
        slow = float(np.percentile(self.thinks, REFILL_QUANTILE)) if self.thinks else 0.
        return slow+REFILL_MARGIN_S if slow > DT_S/2 else 0.

    def _route_s(self):
        """Time left on the authorized route at the reference speed."""
        here = np.asarray(self.pose[:2], float)/100.
        points = [np.asarray(t[:2], float)/100. for t in [self.target_cm, *self.pending]]
        return float(sum(np.linalg.norm(b-a) for a, b in zip([here]+points[:-1], points)))/ROUTE_SPEED_M_S

    def _route(self):
        local = lambda t: [round(float(x), 2) for x in goal_world_to_forward_left(self.pose, t)]
        return dict(current_forward_left_m=local(self.target_cm), pending_forward_left_m=[local(t) for t in self.pending],
                    remaining_s=round(self._route_s(), 1))

    # ----- primitives ------------------------------------------------------
    def _step_tick(self):
        self.primitives.executed_tick()
        if not self.primitives.remaining_ticks:
            self.executed += 1
        if self.contact:
            self.motion.clear()
            return self._finish_step()
        if self.primitives.remaining_ticks:
            return
        if not self.motion:
            return self._finish_step()
        self._begin(self.motion.popleft())

    def _begin(self, action):
        if action == 1 and self.shield is not None:
            ok, reason = self._forward_clear()
            if not ok:
                self.motion.clear()
                self._log('step_refused', dict(public_step=self.steps, blocked_by=reason, risk=self.shield.risk()))
                return self._finish_step(dict(refused=f'forward blocked by a {reason} within the short horizon; nothing moved',
                                              **(self.shield.details or {})))
        if action:
            self.motion_kind = {1: 'forward', 2: 'turn', 3: 'turn', 4: 'wait'}.get(action)
            self.primitives.start(action)
        elif self.task_type == 'vln' and not self.stop_checked:
            self.stop_checked = True
            self._log('stop_check', dict(public_step=self.steps, sim_time_s=self.timestamp))
            self._finish_step(dict(stop_check=STOP_CHECK))
        else:
            self.executed += 1
            self._stop_episode()

    def _forward_clear(self):
        """A scripted forward step against people and the robot body over the guard's short horizon."""
        poses = [pose for _, pose in list(self.pose_at)[-3:]]
        path = np.c_[np.linspace(.025, STEP_FORWARD_M, 10), np.zeros(10)]
        return self.shield.check_primitive(path, self.primitives.v, speed_of(poses))

    def _stop_episode(self):
        self.over = self.stopped = True
        self._log('STOP', dict(public_step=self.steps, sim_time_s=self.timestamp))
        self.recorder.log_event(dict(event='policy_stop', public_step=self.steps, sim_time_s=self.timestamp,
                                     source='agent_explicit_action_0'))
        self._finish_step()
        self._close_all()

    def _finish_step(self, extra=None):
        work, self.motion_request = self.motion_request, None
        self.mode, self.motion_kind = 'hold', None
        self.hold_reason = 'failure' if self.contact or (extra or {}).get('refused') else 'no_plan'
        if work is not None and not work.done.is_set():
            self._motion_reply_to(work, dict(executed=self.executed, contact=self.contact, **(extra or {})), force=bool(extra))

    def _motion_reply_to(self, work, result, *, force=False):
        """One reply per decision: state the tools already expose plus the current front view."""
        now = self.odometry.rows[-1]
        start = self.odometry.rows[min(self.chunk_start_pose, len(self.odometry.rows)-1)]
        result = dict(result, public_steps_executed=self.steps-self.chunk_start_pose,
                      displacement_xy_m=round(math.dist(start['forward_left_up_m'][:2], now['forward_left_up_m'][:2]), 3),
                      pose=dict(forward_left_up_m=[round(v, 3) for v in now['forward_left_up_m']],
                                heading_right_deg=round(now['heading_right_deg'], 1)))
        if self.task_type == 'pointgoal':
            result['pointgoal_forward_left_m'] = [round(float(v), 3) for v in
                                                  goal_world_to_forward_left(self.pose, self.episode['robot']['goal'])]
        content = []
        if not self.over and (force or self.steps != self.image_step):     # no image when no time has passed
            self._observe()
            buffer = BytesIO()
            Image.fromarray(self.observed_views['front']['rgb']).save(buffer, format='JPEG', quality=85)
            content = [dict(type='image', mimeType='image/jpeg', data=base64.b64encode(buffer.getvalue()).decode())]
            self.image_step = self.steps
            result['observation_id'] = self.last_observation_id
        self._reply(work, result, content)

    # ----- tools -----------------------------------------------------------
    def _execute(self, work):
        name, args = work.name, dict(work.arguments)
        try:
            if name == 'observe':
                result = self._requested_observation(args)
                return self._reply(work, json.loads(result['content'][0]['text']), result['content'][1:])
            if name in ('get_pose', 'get_trajectory', 'get_map', 'preview_path'):
                result = self.spatial_query(name, args)
                return self._reply(work, json.loads(result['content'][0]['text']), result['content'][1:])
            if name == 'getpointgoal':
                if args or self.task_type != 'pointgoal':
                    raise ValueError('PointGoal query is unavailable')
                goal = goal_world_to_forward_left(self.pose, self.episode['robot']['goal']).tolist()
                return self._reply(work, dict(forward_left_m=goal))
            braking = name == 'step' and isinstance(args.get('actions'), list) and set(args['actions']) <= {0, 4}
            if self._stale() and not braking:
                self._log('stale_command', dict(public_step=self.steps, name=name, based_on_s=self.call_base_s,
                                                epoch=self._epoch_at(self.call_base_s), authority_epoch=self.authority_epoch))
                self.chunk_start_pose = self.steps
                return self._motion_reply_to(work, dict(refused='sent before the guard stopped the robot; decide again from this view',
                                                        review_reason='proximity_guard', **(self.shield.details or {})), force=True)
            with self.calls.call(self.last_observation_id, role='s2', observation_ready_ns=self.ready_ns,
                    sim_time_s=self.timestamp, supports_token_usage=self.settings.get('supports_token_usage', True)) as call:
                call['raw_output'] = dict(tool=name, arguments=work.arguments)
                if name == 'step':
                    return self._start_step(work, args)
                if name in ('navigate', 'point', 'continue'):
                    self.parent_decision = call['call_id']
                    return self._delegate(work, name, args)
                raise ValueError('unknown navigation tool')
        except ValueError as error:
            self._log('invalid_tool_call', dict(name=name, arguments=work.arguments, error=str(error)))
            self._error(work, str(error))

    def _start_step(self, work, args):
        if set(args) != {'actions'}:
            raise ValueError('step requires only actions')
        actions = validate_actions(args['actions'])
        ticks = [self.primitives.tick_count(a) for a in actions]
        if sum(ticks) > 10:
            raise ValueError(f'batch {actions} takes {sum(ticks)*DT_S:.1f} s ('+' + '.join(f'{t*DT_S:.1f}' for t in ticks)
                             +') but at most 1.0 s is allowed; nothing was executed. '+step_timing(self.primitives))
        if self.target_cm is not None:
            self.local.invalidate_plan_for_new_goal()
            self.target_cm = self.target_kind = None
            self.pending.clear()
        self.review_step = math.inf
        self.blocked_since = None
        self.mode, self.motion_request, self.executed, self.chunk_start_pose = 'step', work, 0, self.steps
        self.motion = deque(actions)
        self._log('action_chunk', dict(public_step=self.steps, actions=actions))
        self._begin(self.motion.popleft())

    def _epoch_at(self, sim_s):
        # Replies state simulated time to 0.01 s: a stop in the tick a reply reports is part of what it shows.
        return max(epoch for t, epoch in self.epochs if t <= sim_s+DT_S/2)

    def _stale(self):
        """A motion command based on a view older than the last guard stop never moves the robot."""
        return self.use_guard and self._epoch_at(self.call_base_s) < self.authority_epoch

    def _anchor_pose(self):
        """Pose when the agent received the result this call responds to."""
        base = self.call_base_s
        return next((pose for t, pose in reversed(self.pose_at) if t <= base+1e-6), self.pose_at[0][1])

    def _execute_due(self):
        while self.requests and self.requests[0]['effective'] <= self.timestamp+DT_S/2 and not self.over:
            item = self.requests.pop(0)
            if item['work'].cancelled.is_set():
                continue
            self.call_base_s = max(0., item['effective']-item['think']) if self.realtime else self.timestamp
            if self.realtime:
                self.thinks.append(float(item['think']))
            self._log('agent_call', dict(name=item['work'].name, arguments=item['work'].arguments,
                timing=item['work'].timing, public_step=self.steps, sim_time_s=self.timestamp, effective_sim_s=item['effective'],
                think_s=item['think'], timed=item['timed'], late_s=max(0., self.timestamp-item['effective'])))
            self._execute(item['work'])

    def _waypoints(self, args):
        """World waypoints (cm) of a point call and its mode, anchored at the pose of the result it answers."""
        mode = args.pop('mode', 'replace')
        if mode not in ('replace', 'append'):
            raise ValueError("mode must be 'replace' or 'append'")
        if 'waypoints' in args:
            points = args.pop('waypoints')
            if args:
                raise ValueError('point takes either waypoints or one pixel of the current front RGB')
            if (not isinstance(points, list) or not 1 <= len(points) <= 1+MAX_PENDING or
                    any(not isinstance(q, list) or len(q) != 2 or any(type(x) not in (int, float) or not math.isfinite(x) for x in q)
                        for q in points)):
                raise ValueError(f'waypoints must be 1 to {1+MAX_PENDING} pairs [forward, left] of finite metres')
            anchor = self._anchor_pose()
            return [waypoint_world(anchor, f, l) for f, l in points], mode, anchor
        if 'forward' in args or 'left' in args:
            anchor = self._anchor_pose()
            return [local_target(anchor, args)], mode, anchor
        return [AsyncFluxAgentController._point(self, args).tolist()], mode, self.observed_pose

    def _delegate(self, work, name, args):
        review = args.pop('review_after_s', None)
        if review is not None and (type(review) not in (int, float) or not math.isfinite(review) or review < .1 or
                                   not math.isclose(review*10, round(review*10), abs_tol=1e-6)):
            raise ValueError('review_after_s must be positive in increments of 0.1 s')
        fresh = True        # a new plan from a fresh frame, rather than the running one
        if name == 'continue':
            if args or self.target_cm is None:
                raise ValueError('continue requires an active target')
            fresh = False
        elif name == 'navigate':
            if args or self.task_type != 'pointgoal':
                raise ValueError('invalid FLUX delegation')
            self._set_route([list(self.episode['robot']['goal'])], 'goal', self._anchor_pose())
        else:
            targets, mode, anchor = self._waypoints(args)
            if mode == 'append' and self.target_kind == 'waypoint':
                if len(self.pending)+len(targets) > MAX_PENDING:
                    raise ValueError(f'the route holds the current segment and at most {MAX_PENDING} more; '
                                     f'{len(self.pending)} are pending, so nothing was appended')
                self.pending.extend(targets)
                self.refill_sent = False
                fresh = False
            else:
                self._set_route(targets, 'waypoint', anchor)
        if review is None and self.target_kind == 'goal':
            review = CRUISE_REVIEW_S
        self.review_step = math.inf if review is None else self.steps+round(review*10)
        # Keeping a plan runs on; after a hold with elapsed time FLUX plans again from a fresh frame.
        if fresh:
            self.prime_needed, self.mode, self.blocked_since = True, 'flux', None
        elif self.mode == 'hold':
            self.prime_needed, self.mode = self.steps != self.handed_over, 'flux'
        self.chunk_start_pose = self.steps
        self._log('local_goal_continued' if not fresh else 'local_goal_replaced',
                  dict(public_step=self.steps, goal_cm=self.target_cm, kind=self.target_kind, tool=name,
                       pending=[list(t) for t in self.pending], source=work.arguments))
        self.delegation = work
        while self.pending and self._passed():
            self._next_segment()
        if self._passed() or (self.target_kind == 'waypoint' and not self.pending and
                np.linalg.norm(goal_world_to_forward_left(self.pose, self.target_cm)) <= ARRIVAL_M):
            self._end_target('arrived')

    def _set_route(self, targets, kind, anchor):
        self.local.invalidate_plan_for_new_goal()
        self.target_cm, self.target_kind = list(targets[0]), kind
        self.pending = deque(list(t) for t in targets[1:])
        self.segment_from = list(np.asarray(anchor[:2], float)/100.)
        self.refill_sent = False
        self.goal_start_step = self.steps
        self.best_m, self.best_drive = math.inf, self.drive_steps
        if self.shield is not None:
            self.shield.release()

    # ----- replies ---------------------------------------------------------
    def _remaining(self):
        return max(0, self.config['episode']['max_steps']-self.steps)

    def _status(self):
        status = dict(sim_time_s=round(self.timestamp, 2), remaining_public_steps=self._remaining(),
                      mode='stopped_by_guard' if self.mode == 'guard_hold' else self.mode, episode_over=self.over)
        if self.target_kind == 'waypoint':
            status['local_target_forward_left_m'] = [round(float(x), 2) for x in goal_world_to_forward_left(self.pose, self.target_cm)]
            status['route'] = self._route()
        status['events'] = self.events[self.reported:]
        self.reported = len(self.events)
        return status

    def _close_all(self):
        if self.delegation is not None:
            work, self.delegation = self.delegation, None
            self._motion_reply_to(work, dict(review_reason='terminal'))
        if self.cycle_log is not None:
            self.cycle_log.close()
            self.cycle_log = None
        super()._close_all()
