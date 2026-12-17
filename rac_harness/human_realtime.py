"""Real-time human teleoperation: the world keeps running while the operator thinks.

The evaluator still advances the native UE clock in calibrated 0.1 s windows,
but this controller never blocks for a decision.  Each public step uses the
operator's latest held keys (or zero motion), publishes the new first-person
frame and then waits for the matching wall-clock deadline.
"""
import base64
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import math
import os
from pathlib import Path
import secrets
import tempfile
import threading
import time

import numpy as np
from PIL import Image

from .agent_adapter import AgentController
from .baseline_contracts import goal_world_to_forward_left, yaw_rate_to_unreal_turn_input
from .metric_contract import InfrastructureFailure, goal_success
from rac_harness.simulation.envs.navigation_pose import navigation_reference_pose

REALTIME_EXECUTION = 'realtime_continuous'
TICK_S = .1
DEADMAN_S = .5
INPUT_LOSS_S = 8.
JPEG_QUALITY = int(os.getenv('SOCIALNAV_TELEOP_JPEG_QUALITY', '80'))
# Held-key control stays inside the benchmark continuous-control limits
# (1.0 m/s, 1.0 rad/s) and ramps in simulation time so taps give fine motion.
GEAR_SPEEDS_MPS = (0., .5, 1.)
TURN_LEVELS = (-1, 0, 1)
ACCEL_MPS2, BRAKE_MPS2 = 1.5, 3.
TURN_ACCEL_RPS2, TURN_BRAKE_RPS2 = 4., 8.
LIGHT_CHECK_STEPS = 50
TRAIL_SPACING_M = .25


class RealtimeHub:
    """Loopback endpoint in the episode process; the queue service proxies it."""

    def __init__(self, allow_arc=True):
        self.token = secrets.token_urlsafe(24)
        self.allow_arc = allow_arc
        self.changed = threading.Condition()
        self.message, self.message_id = None, 0
        self.input = dict(seq=0, gear=0, turn=0, received=0.)
        self.started = threading.Event()
        self.stop_requested = False
        self.closed = False
        hub = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'
            disable_nagle_algorithm = True

            def log_message(self, *_args):
                pass

            def reply(self, value, status=200):
                data = json.dumps(value).encode()
                self.send_response(status)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def authorized(self):
                if not secrets.compare_digest(self.headers.get('Authorization', ''), 'Bearer '+hub.token):
                    self.reply(dict(error='unauthorized'), 401)
                    return False
                return True

            def do_GET(self):
                if not self.authorized():
                    return
                if self.path != '/stream':
                    return self.reply(dict(error='not found'), 404)
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Connection', 'close')
                self.end_headers()
                self.close_connection = True
                seen = 0
                try:
                    while True:
                        with hub.changed:
                            hub.changed.wait_for(lambda: hub.message_id != seen or hub.closed, timeout=2.)
                            message, ident, closed = hub.message, hub.message_id, hub.closed
                        if ident != seen and message is not None:
                            seen = ident
                            self.wfile.write(message)
                        elif closed:
                            return
                        else:
                            self.wfile.write(b': keepalive\n\n')
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

            def do_POST(self):
                if not self.authorized():
                    return
                length = int(self.headers.get('Content-Length', '0'))
                try:
                    payload = json.loads(self.rfile.read(length)) if 0 < length <= 1024 else None
                except ValueError:
                    payload = None
                if not isinstance(payload, dict):
                    return self.reply(dict(error='JSON object required'), 400)
                try:
                    self.reply(hub.handle(self.path, payload))
                except ValueError as error:
                    self.reply(dict(error=str(error)), 400)

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.server.daemon_threads = True
        self.url = f'http://127.0.0.1:{self.server.server_address[1]}'
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def handle(self, path, payload):
        if path == '/input':
            seq, gear, turn = payload.get('seq'), payload.get('gear'), payload.get('turn')
            if (type(seq) is not int or seq <= 0 or type(gear) is not int or gear not in range(len(GEAR_SPEEDS_MPS)) or
                    type(turn) is not int or turn not in TURN_LEVELS):
                raise ValueError('input requires seq, gear in {0,1,2} and turn in {-1,0,1}')
            if not self.allow_arc and gear and turn:
                gear = 0
            with self.changed:
                if seq > self.input['seq']:
                    self.input = dict(seq=seq, gear=gear, turn=turn, received=time.monotonic())
                elif seq == self.input['seq'] and (gear, turn) != (self.input['gear'], self.input['turn']):
                    raise ValueError('input sequence already has different controls')
                return dict(ok=True, input_seq=self.input['seq'])
        if path == '/start':
            self.started.set()
            return dict(ok=True)
        if path == '/stop':
            with self.changed:
                self.stop_requested = True
            return dict(ok=True)
        raise ValueError('unknown endpoint')

    def command(self):
        with self.changed:
            value = dict(self.input)
        if time.monotonic()-value['received'] > DEADMAN_S:
            value.update(gear=0, turn=0, stale=value['seq'] > 0)
        return value

    def publish(self, state):
        data = ('data: '+json.dumps(state, separators=(',', ':'), allow_nan=False)+'\n\n').encode()
        with self.changed:
            self.message = data
            self.message_id += 1
            self.changed.notify_all()

    def close(self):
        with self.changed:
            self.closed = True
            self.changed.notify_all()
        self.server.shutdown()
        self.server.server_close()


class FastFrontCapture:
    """Calibrated front RGB at every public step without per-frame visibility toggles.

    The controlled robot stays hidden from rendering for the whole episode
    (collision and scoring are untouched); the operator only sees first-person
    frames.  Pixels come from the same packaged 1.0 map RGB backend.  ``grab``
    holds the paused world only for UE's synchronous capture; ``finish``
    (PNG completion and decoding) may run while the world advances.
    """

    def __init__(self, sim, config, view):
        from rac_navbench.vln import rgb_backends
        self.backends = rgb_backends
        self.client, self.camera = sim.api.client, int(sim.robot_cam_id)
        self.size = (view['width'], view['height'])
        profile = config['sensors']['rgb_capture_profile']
        if profile == rgb_backends.RELEASE_RGB_PROFILE:
            self.backend = 'mvrc'
        elif profile == rgb_backends.RELEASE_HISTOGRAM_PROFILE:
            self.backend = 'scene'
        else:
            raise ValueError('real-time teleoperation requires the packaged 1.0 map RGB backend')
        size = [int(x) for x in str(self.client.request(f'vget /camera/{self.camera}/size')).split()]
        fov = float(self.client.request(f'vget /camera/{self.camera}/fov'))
        if size != list(self.size) or not math.isclose(fov, view['hfov_deg'], abs_tol=.01):
            raise RuntimeError('real-time teleoperation camera differs from the calibrated front view')
        self.stack = ExitStack()
        self.directory = Path(self.stack.enter_context(tempfile.TemporaryDirectory(prefix='rac_rt_')))
        self.excluded = self.stack.enter_context(rgb_backends._self_excluded(self.client, sim.robot_name))
        self.count = 0
        if self.backend == 'scene':
            self.client.request(f'vget /camera/{self.camera}/lit png', timeout=45)

    def grab(self):
        """Capture the current paused frame; return a pending source for ``finish``."""
        self.count += 1
        if self.backend == 'scene':
            reply = self.client.request(f'vget /camera/{self.camera}/lit png', timeout=45)
            if not isinstance(reply, bytes):
                raise RuntimeError(f'SceneCapture did not return image bytes: {reply!r}')
            return reply
        output = self.directory/f'{self.count:06d}.png'
        reply = self.client.request(f'vget /camera/{self.camera}/mvrc/lit {output}', timeout=45)
        if not isinstance(reply, str) or reply.strip() != str(output):
            raise RuntimeError(f'MVRC did not produce the requested server file: {reply!r}')
        return output

    def finish(self, pending, timeout=5.):
        """Decode one grabbed frame; MVRC writes its PNG asynchronously after acknowledging."""
        deadline = time.monotonic()+timeout
        while True:
            try:
                raw = pending if isinstance(pending, bytes) else pending.read_bytes()
                with Image.open(BytesIO(raw)) as image:
                    if image.format != 'PNG' or image.size != self.size:
                        raise RuntimeError('RGB backend returned unexpected PNG dimensions or format')
                    rgb = np.asarray(image.convert('RGB'))
                break
            except (OSError, ValueError) as error:
                if isinstance(pending, bytes) or time.monotonic() >= deadline:
                    raise RuntimeError('RGB image was not readable after capture') from error
                time.sleep(.005)
        if not isinstance(pending, bytes):
            pending.unlink(missing_ok=True)
        return rgb

    def __call__(self):
        return self.finish(self.grab())

    def close(self):
        try:
            self.stack.close()
        except Exception:
            pass


class FramePipeline(threading.Thread):
    """Decode, encode, persist and publish frames off the control thread, newest first."""

    def __init__(self, capture, hub, directory):
        super().__init__(daemon=True)
        self.capture, self.hub, self.directory = capture, hub, directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.changed = threading.Condition()
        self.pending = None
        self.final = None
        self.closed = False
        self.dropped = 0
        self.error = None
        self.last_step = -1
        self.start()

    def submit(self, state, source):
        with self.changed:
            if self.pending is not None:
                self.dropped += 1
            self.pending = (state, source)
            self.changed.notify()

    def finish(self, state):
        """Publish a terminal state; later frames are never shown over it."""
        with self.changed:
            self.final = state
            self.changed.notify()

    def run(self):
        while True:
            with self.changed:
                self.changed.wait_for(lambda: self.pending is not None or self.final is not None or self.closed)
                item, final, self.pending = self.pending, self.final, None
                if final is not None:
                    self.final = None
                if item is None and final is None and self.closed:
                    return
            if item is not None and final is None:
                state, source = item
                try:
                    rgb = self.capture.finish(source)
                    buffer = BytesIO()
                    Image.fromarray(rgb).save(buffer, format='JPEG', quality=JPEG_QUALITY)
                    data = buffer.getvalue()
                    name = f'frame_{state["public_step"]:06d}.jpg'
                    (self.directory/name).write_bytes(data)
                    state.update(frame=name, jpeg=base64.b64encode(data).decode(),
                                 shown_host_monotonic_s=round(time.monotonic(), 4))
                    if state['public_step'] > self.last_step:
                        self.last_step = state['public_step']
                        self.hub.publish(state)
                except Exception as error:
                    self.error = error
            if final is not None:
                self.hub.publish(final)
                with self.changed:
                    self.closed = True
                    return

    def close(self):
        with self.changed:
            self.closed = True
            self.changed.notify()
        self.join(timeout=10)


def runtime_diagnostic(sim, capture, output):
    """Engine frame-rate checks for engineering attempts only; the attempt is never scored."""
    client = sim.api.client

    def call(function, **kwargs):
        return json.loads(client.request('vreflect class:KismetSystemLibrary CALL_JSON '+function+' '+
                                         json.dumps(kwargs, separators=(',', ':'))))['ReturnValue']

    def fps(seconds=2.5):
        first, started = call('GetFrameCount'), time.perf_counter()
        time.sleep(seconds)
        return (call('GetFrameCount')-first)/(time.perf_counter()-started)

    report = dict(batched_ticks=call('GetConsoleVariableIntValue', VariableName='tick.AllowBatchedTicks'),
                  paused_fps=fps())
    timings = []
    for _ in range(5):
        started = time.perf_counter()
        source = capture.grab()
        grabbed = time.perf_counter()
        capture.finish(source)
        timings.append((round(grabbed-started, 4), round(time.perf_counter()-started, 4)))
    report['grab_and_finish_s'] = timings
    # Running the world destroys this throwaway attempt's pause-boundary stepping.
    client.request('vset /action/game/resume')
    report['running_fps'] = fps()
    for name, command in (('annotation_cache', 'vset /annotation/cache/enable 1'),):
        report['reply_'+name] = str(client.request(command))[:120]
        time.sleep(.5)
        report['running_fps_after_'+name] = fps()
    client.request('vset /action/game/pause')
    output.write_text(json.dumps(report, indent=1)+'\n')
    raise RuntimeError('diagnostic attempt finished')


class HumanRealtimeController(AgentController):
    """Continuous held-key control under the benchmark actuator limits."""

    # Tick batching changes only how engine tick functions are packed into tasks.
    ENGINE_SETTINGS = (('tick.AllowBatchedTicks', 1),)

    def __init__(self, config, episode, args, trace_path):
        super().__init__(config, episode, args, trace_path)
        self.allow_arc = os.getenv('SOCIALNAV_TELEOP_ALLOW_ARC', '1') == '1'
        self.hub = self.capture = self.pipeline = None
        self.trace_stream = None
        self.command_state = dict(seq=0, gear=0, turn=0)
        self.deadline = None
        self.wall_origin = None
        self.v = self.w = 0.
        self.lighting = None
        self.lights = {}
        self.start_pose = None
        self.trail = []

    def _request(self, command):
        return self.rig.sim.api.client.request(command)

    def _light_rotations(self):
        result = {}
        for name in self.lights:
            values = [float(x) for x in str(self._request(f'vget /object/{name}/rotation')).split()]
            if len(values) != 3 or not all(math.isfinite(x) for x in values):
                raise RuntimeError(f'directional light rotation is unreadable: {name}')
            result[name] = values
        return result

    def _fix_lighting(self):
        """Pin the packaged City day/night clock and record every directional light."""
        from rac_navbench.scripts.collection_rendering import fix_city_noon

        class Rig:
            request = staticmethod(self._request)
        self.lighting = fix_city_noon(Rig, self.episode.get('map_id'))
        objects = str(self._request('vget /objects')).split()
        self.lights = {name: None for name in objects if 'directionallight' in name.lower()}
        self.lights = self._light_rotations()
        return dict(city_noon=self.lighting, directional_lights=self.lights)

    def _check_lighting(self):
        rotations = self._light_rotations()
        if self.lighting:
            from rac_navbench.scripts.collection_rendering import _city_timeline_value, CITY_NOON_TIMELINE_MINUTE

            class Rig:
                request = staticmethod(self._request)
            if (abs(_city_timeline_value(Rig, 'position') - CITY_NOON_TIMELINE_MINUTE) > .01 or
                    abs(_city_timeline_value(Rig, 'PlayRate')) > 1e-6):
                raise InfrastructureFailure('City daylight clock did not stay frozen at noon')
            if self.steps == 1:
                # The sky applies the frozen Timeline on the first resumed world tick.
                self.lights = rotations
                self._trace('city_first_tick_lighting', directional_lights=rotations)
        for name, rotation in rotations.items():
            drift = max(abs((a-b+180) % 360-180) for a, b in zip(rotation, self.lights[name]))
            if drift > .05:
                raise InfrastructureFailure(f'world lighting changed during the episode: {name} rotated {drift:.2f} deg')

    def _odometry(self):
        forward, left = goal_world_to_forward_left(self.start_pose, self.pose).tolist()
        heading = -((float(self.pose[4])-float(self.start_pose[4])+180) % 360-180)
        point = (round(forward, 2), round(left, 2))
        if not self.trail or math.dist(point, self.trail[-1]) >= TRAIL_SPACING_M:
            self.trail.append(point)
        return dict(x=point[0], y=point[1], heading_deg=round(heading, 1))

    def _trace(self, event, **value):
        self.trace_stream.write(json.dumps(dict(event=event, **value), allow_nan=False)+'\n')

    def _goal_view(self):
        if self.task_type != 'pointgoal':
            return None
        forward, left = goal_world_to_forward_left(self.pose, self.episode['robot']['goal']).tolist()
        reference = navigation_reference_pose(self.pose, self.config)
        return dict(forward_m=round(forward, 2), left_m=round(left, 2),
                    direction_deg=round(math.degrees(math.atan2(-left, forward)), 1),
                    distance_m=round(math.hypot(forward, left), 2),
                    height_delta_m=round((self.episode['robot']['goal'][2]-reference[2])/100., 2))

    def _state(self, status, **extra):
        return dict(status=status, public_step=self.steps, sim_time_s=round(self.timestamp, 3),
                    remaining_steps=max(0, self.config['episode']['max_steps']-self.steps),
                    contact=bool(self.contact), pointgoal=self._goal_view(), odometry=self._odometry(),
                    trail=list(self.trail), speed_mps=round(self.v, 2), turn_rps=round(self.w, 2),
                    input_seq=self.hub.command()['seq'], **extra)

    def _grab(self):
        started = time.perf_counter()
        try:
            source = self.capture.grab()
        except Exception as error:
            raise InfrastructureFailure(f'real-time teleoperation RGB capture failed: {error}') from error
        return source, time.perf_counter()-started

    def _engine_settings(self):
        client = self.rig.sim.api.client
        applied = {}
        for name, value in self.ENGINE_SETTINGS:
            client.request(f'vrun {name} {value}')
            reply = json.loads(client.request('vreflect class:KismetSystemLibrary CALL_JSON GetConsoleVariableIntValue '
                                              + json.dumps(dict(VariableName=name), separators=(',', ':'))))
            if reply.get('ReturnValue') != value:
                raise RuntimeError(f'engine setting {name} did not apply: {reply}')
            applied[name] = value
        return applied

    def set_initial_pose(self, pose):
        self.pose = list(pose)
        self.start_pose = list(pose)
        self.odometry.append(pose, self.timestamp, 0)
        self.trace_stream = self.trace_path.open('a', buffering=1)
        if self.task_type == 'pointgoal' and goal_success(navigation_reference_pose(pose, self.config),
                                                          self.episode['robot']['goal']):
            self.over = True
            return
        from .human_teleop import write_json
        instruction = self.task['instruction'] if self.task else ''
        try:
            settings = self._engine_settings()
            lighting = self._fix_lighting()
            self.capture = FastFrontCapture(self.rig.sim, self.config, self.settings['sensors']['views'][0])
            self.hub = RealtimeHub(self.allow_arc)
            self.pipeline = FramePipeline(self.capture, self.hub, self.directory/'agent_observations')
            source, capture_s = self._grab()
            self._trace('realtime_ready', capture_s=capture_s, backend=self.capture.backend,
                        robot_hidden_for_episode=self.capture.excluded, allow_arc=self.allow_arc,
                        max_forward_mps=self.primitives.v, max_turn_rad_s=self.primitives.w,
                        engine_settings=settings, lighting=lighting, jpeg_quality=JPEG_QUALITY,
                        gear_speeds_mps=GEAR_SPEEDS_MPS, max_turn_rps=self._max_turn())
            self.pipeline.submit(self._state('waiting_start'), source)
            write_json(Path(os.environ['SOCIALNAV_TELEOP_BRIDGE']),
                       dict(endpoint=self.hub.url, token=self.hub.token, instruction=instruction,
                            max_steps=self.config['episode']['max_steps'], realtime=True,
                            allow_arc=self.allow_arc))
        except Exception as error:
            raise InfrastructureFailure(f'real-time teleoperation setup failed: {error}') from error
        while not self.hub.started.wait(timeout=1.):
            pass
        self.input_wait_started = time.monotonic()
        self.wall_origin = time.perf_counter()
        self.deadline = self.wall_origin+TICK_S
        self._trace('realtime_started', host_monotonic_s=time.monotonic())

    def _max_turn(self):
        from .baseline_contracts import BENCHMARK_MAX_ANGULAR_SPEED_RPS
        return BENCHMARK_MAX_ANGULAR_SPEED_RPS

    @staticmethod
    def _ramp(value, target, rise, fall):
        rate = rise if abs(target) > abs(value) and target*value >= 0 else fall
        step = rate*TICK_S
        return target if abs(target-value) <= step else value+math.copysign(step, target-value)

    def get_action(self, _obs):
        command = self.hub.command()
        if time.monotonic() - max(command['received'], self.input_wait_started) > INPUT_LOSS_S:
            raise InfrastructureFailure('teleoperation input connection lost')
        self.command_state = command
        target_v = min(GEAR_SPEEDS_MPS[command['gear']], self.primitives.v)
        self.v = self._ramp(self.v, target_v, ACCEL_MPS2, BRAKE_MPS2)
        self.w = self._ramp(self.w, self._max_turn()*command['turn'], TURN_ACCEL_RPS2, TURN_BRAKE_RPS2)
        return ((yaw_rate_to_unreal_turn_input(self.w, max_turn_input=self.primitives.turn_limit), self.v*100.), 0, 0)

    def get_action_source(self):
        return 'human_realtime_held_keys'

    def get_debug_info(self):
        return dict(status='human_realtime', task_type=self.task_type, speed_mps=self.v, turn_rps=self.w,
                    **{k: self.command_state.get(k) for k in ('seq', 'gear', 'turn')})

    def _end(self, record, reason):
        self.over = True
        self._trace('realtime_tick', **record, end=reason)
        self.pipeline.finish(self._state('ended', end_reason=reason))

    def update_context(self, _depth, pose, _humans, step, rgb_bgr=None):
        tick_end = time.perf_counter()
        self.steps, self.pose = int(step)+1, list(pose)
        self.odometry.append(pose, self.timestamp, self.steps)
        nav_pose = navigation_reference_pose(self.pose, self.config)
        record = dict(public_step=self.steps, sim_time_s=round(self.timestamp, 3),
                      input_seq=self.command_state.get('seq'), gear=self.command_state.get('gear'),
                      turn=self.command_state.get('turn'), speed_mps=round(self.v, 3), turn_rps=round(self.w, 3),
                      stale_input=bool(self.command_state.get('stale')),
                      contact=bool(self.contact), wall_s=round(tick_end-self.wall_origin, 4))
        if self.task_type == 'pointgoal' and goal_success(nav_pose, self.episode['robot']['goal']):
            return self._end(record, 'pointgoal_arrival')
        if self.steps >= self.config['episode']['max_steps']:
            return self._end(record, 'budget_exhausted')
        if self.task_type == 'vln' and self.hub.stop_requested:
            self.stopped = True
            self._log('STOP', dict(public_step=self.steps, sim_time_s=self.timestamp))
            self.recorder.log_event(dict(event='policy_stop', public_step=self.steps, sim_time_s=self.timestamp,
                                         source='human_realtime_stop'))
            return self._end(record, 'stop')
        if self.steps == 1 and os.getenv('SOCIALNAV_RT_DIAG') == '1':
            runtime_diagnostic(self.rig.sim, self.capture, self.directory/'realtime_diagnostic.json')
            self.deadline = time.perf_counter()
        if (self.steps == 1 and self.lighting) or self.steps % LIGHT_CHECK_STEPS == 0:
            self._check_lighting()
        source, capture_s = self._grab()
        self.pipeline.submit(self._state('running'), source)
        now = time.perf_counter()
        lag = now-self.deadline
        if lag < 0:
            time.sleep(-lag)
        self._trace('realtime_tick', **record, capture_s=round(capture_s, 4), behind_s=round(max(0., lag), 4),
                    dropped_frames=self.pipeline.dropped)
        self.deadline = max(self.deadline, now)+TICK_S
        if self.pipeline.error is not None:
            raise InfrastructureFailure(f'real-time teleoperation frame failed: {self.pipeline.error}')

    def stop(self):
        self.over = True
        try:
            if self.hub:
                if self.lights:
                    try:
                        self._check_lighting()
                        self._trace('lighting_final_check', ok=True)
                    except Exception as error:
                        self._trace('lighting_final_check', ok=False, error=str(error))
                if self.wall_origin is not None:
                    self._trace('realtime_finished', wall_elapsed_s=time.perf_counter()-self.wall_origin,
                                sim_elapsed_s=self.steps*TICK_S, dropped_frames=self.pipeline.dropped)
                self.pipeline.finish(self._state('ended', end_reason=('stop' if self.stopped else 'episode_ended')))
                self.pipeline.join(timeout=5)
                time.sleep(.3)
                self.hub.close()
        finally:
            if self.pipeline:
                self.pipeline.close()
            if self.capture:
                self.capture.close()
            if self.trace_stream:
                self.trace_stream.close()
