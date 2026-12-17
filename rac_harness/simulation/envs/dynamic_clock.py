"""Keep policy, sensor processing and logging outside UE motion windows.

Action windows use an engine-side next-tick pause callback. Socket latency can
delay a response, but cannot extend that world tick. Actual UE time is checked;
this does not assert anything about the physics solver's internal substeps.
"""
from contextlib import contextmanager
from functools import wraps
import inspect
import json
import math
import queue
import time


def control_step_seconds(config):
    """Dynamic control timing is independent of presentation/capture FPS."""
    navigation = config.get('dynamic_navigation', {})
    if navigation.get('clock_policy') == 'ue_motion_windows_v1':
        duration = float(navigation.get('control_dt_s', .1))
    else:
        duration = 1. / max(1., float(config.get('sensors', {}).get('fps', 8)))
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('control_dt_s must be finite and positive')
    return duration


def make_explicit_vbatch_request(api):
    """Return the project Gym batch method or a raw UnrealCV pipelined adapter.

    Explicit vbatch relies on the server receiving its marker and all child
    commands in one TCP burst. Older project Gym checkouts do not expose the
    Character_API wrapper, but their UnrealCV client may still expose the raw
    send/receive queues needed to preserve that transaction boundary.
    """
    method = getattr(api, "request_explicit_vbatch", None)
    if callable(method):
        return method
    client = getattr(api, "client", None)
    required = ("send", "send_message_id", "recv_num_q", "recv_data_q")
    if client is None or not all(hasattr(client, name) for name in required):
        raise RuntimeError(
            "explicit_vbatch needs the project Gym batch method or the "
            "UnrealCV client's raw pipelining protocol"
        )

    def request(commands, *, context="UnrealCV batch", timeout=20):
        client = getattr(api, "client", None)
        if client is None or not all(hasattr(client, name) for name in required):
            raise RuntimeError("explicit_vbatch replacement client has no raw pipelining protocol")
        if not isinstance(commands, list) or not commands:
            raise ValueError("explicit vbatch requires a non-empty command list")
        marker_command = f"vbatch{len(commands)}"
        for command in (marker_command, *commands):
            message = command if isinstance(command, bytes) else str(command).encode("utf-8")
            payload = b"%d:%s" % (client.send_message_id, message)
            if not client.send(payload):
                raise RuntimeError(f"{context}: failed to send pipelined vbatch")
            client.send_message_id += 1
        client.recv_num_q.put(-(len(commands) + 1))
        responses = []
        for _ in range(len(commands) + 1):
            try:
                response = client.recv_data_q.get(timeout=timeout)
            except queue.Empty as error:
                raise RuntimeError(f"{context}: pipelined vbatch timed out") from error
            if isinstance(response, Exception):
                raise RuntimeError(
                    f"{context}: pipelined vbatch failed: {response}"
                ) from response
            responses.append(response)
        marker, replies = responses[0], responses[1:]
        marker_text = marker.decode(errors="replace") if isinstance(marker, bytes) else str(marker)
        if marker_text.strip().lower() != "ok":
            raise RuntimeError(f"{context}: {marker_command} was not acknowledged: {marker!r}")
        if len(replies) != len(commands):
            raise RuntimeError(
                f"{context}: expected {len(commands)} responses, got {len(replies)}"
            )
        for command, reply in zip(commands, replies):
            reply_text = reply.decode(errors="replace") if isinstance(reply, bytes) else str(reply)
            if reply is None or reply_text.strip().lower().startswith("error"):
                raise RuntimeError(f"{context}: command failed for {command!r}: {reply!r}")
        for name, value in (
            ("explicit_vbatch_count", int(getattr(api, "explicit_vbatch_count", 0)) + 1),
            ("explicit_vbatch_command_count",
             int(getattr(api, "explicit_vbatch_command_count", 0)) + len(commands)),
            ("last_explicit_vbatch", {"context": str(context), "commands": len(commands)}),
        ):
            try:
                setattr(api, name, value)
            except (AttributeError, TypeError):
                pass
        return list(replies)

    return request


class UEMotionClock:
    def __init__(self, client, actor, *, batch_request=None, step_wall_timeout_s=5.):
        if not math.isfinite(step_wall_timeout_s) or step_wall_timeout_s <= 0:
            raise ValueError('Native step wall timeout must be finite and positive')
        self.step_wall_timeout_s = float(step_wall_timeout_s)
        self.client, self.actor = client, actor
        self.batch_request = batch_request
        self.origin = None
        self.previous = None
        self.last_motion_dt = None
        self.last_observation_dt = None
        self.last_requested_dt = None
        self.last_world_ticks = None
        self._player_controller = None
        self._world_clock_context = None
        self._pending_timer = None
        self._step_failed = False
        self._last_terminal_time = None
        self._cached_sample_time = None
        self._consolidated_actor_poses = None
        self._consolidated_hit_response = None
        self._transport_api = None
        self._transport_origin_batches = 0
        self._transport_step_start_batches = 0
        self._verified_transport_reconnects = 0
        self._intermediate_motion_samples = None
        self.observation_native_fps = None
        self.observation_native_fps_configuration = None

    def _sync_transport_client(self):
        api = getattr(self, '_transport_api', None)
        if api is None or getattr(api, 'client', self.client) is self.client:
            return
        replacement = api.client
        # Image retries can replace the Gym client while a clock is alive.
        # Accept a fresh connection only at the same verified paused boundary;
        # never continue a moved world or cache a controller from another map.
        if (self._step_failed or self._pending_timer is not None
                or getattr(self, '_deferred_timer_before', None) is not None
                or self._last_terminal_time is None):
            self._step_failed = True
            raise RuntimeError('UnrealCV client changed outside an idle verified pause boundary')
        def read(command):
            reply = replacement.request(command, timeout=20)
            return reply.decode(errors='replace').strip() if isinstance(reply, bytes) else str(reply).strip()
        try:
            if read('vget /action/game/is_paused').lower() != 'true':
                raise RuntimeError('replacement UnrealCV client world is not paused')
            controller = json.loads(read(
                'vreflect class:GameplayStatics CALL_JSON GetPlayerController '
                + json.dumps({'WorldContextObject': self.actor, 'PlayerIndex': 0},
                             separators=(',', ':'))))['ReturnValue']
            if (not isinstance(controller, dict) or not controller.get('path')
                    or (self._player_controller is not None
                        and controller['path'] != self._player_controller)):
                raise RuntimeError('replacement UnrealCV client player controller changed')
            now = self.parse_time_response(read(self.now_command()))
            if abs(now - self._last_terminal_time) > 1e-5:
                raise RuntimeError(
                    'replacement UnrealCV client world time differs from verified pause boundary: '
                    f'expected={self._last_terminal_time}, actual={now}')
            if read('vget /action/game/is_paused').lower() != 'true':
                raise RuntimeError('replacement UnrealCV client world resumed during verification')
        except BaseException:
            self._step_failed = True
            raise
        self.client = replacement
        self._player_controller = controller['path']
        self._verified_transport_reconnects += 1

    def request(self, command):
        self._sync_transport_client()
        reply = self.client.request(command, timeout=20)
        if reply is None or str(reply).lower().startswith('error'):
            raise RuntimeError(f'{command}: {reply}')
        return str(reply).strip()

    def paused(self):
        reply = self.request('vget /action/game/is_paused').lower()
        if reply not in ('true', 'false'):
            raise RuntimeError(f'invalid UE pause state: {reply}')
        return reply == 'true'

    def set_paused(self, value):
        command = 'pause' if value else 'resume'
        if self.request(f'vset /action/game/{command}').lower() != 'ok':
            raise RuntimeError(f'UE {command} was not acknowledged')
        deadline = time.monotonic() + 2
        while self.paused() != value:
            if time.monotonic() >= deadline:
                raise TimeoutError(f'UE did not {command}')
            time.sleep(.01)

    def now(self):
        value = float(json.loads(self.request(self.now_command()))['ReturnValue'])
        if not math.isfinite(value):
            raise RuntimeError('non-finite UE clock')
        return value

    def now_command(self):
        if self._world_clock_context is not None:
            return ('vreflect class:GameplayStatics CALL_JSON GetTimeSeconds '
                    + json.dumps({'WorldContextObject': self._world_clock_context},
                                 separators=(',', ':')))
        return f'vreflect {self.actor} CALL_JSON GetGameTimeSinceCreation {{}}'

    def configure_observation_native_fps(self, fps):
        """Request a sensing-compatible tick while paused, before calibration."""
        fps = float(fps)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError('observation_native_fps must be finite and positive')
        if self.last_motion_dt is not None or getattr(self, 'tick_dt', None) is not None:
            raise RuntimeError('observation native FPS must be set before tick calibration')
        if not self.paused():
            raise RuntimeError('observation native FPS requires a paused world')
        before = self.now()
        command = f'vrun t.OverrideFPS {fps:.9g}'
        if self.request(command).lower() != 'ok':
            raise RuntimeError('observation native FPS configuration was not acknowledged')
        after = self.now()
        if not self.paused() or abs(after - before) > 1e-5:
            raise RuntimeError('UE clock advanced while configuring observation native FPS')
        self.observation_native_fps = fps
        self.observation_native_fps_configuration = {
            'requested_native_fps': fps, 'command': command,
            'world_time_before_s': before, 'world_time_after_s': after,
            'native_tick_verified': False,
        }

    @staticmethod
    def parse_time_response(reply):
        text = reply.decode(errors='replace') if isinstance(reply, bytes) else str(reply)
        value = float(json.loads(text.strip())['ReturnValue'])
        if not math.isfinite(value):
            raise RuntimeError('non-finite UE clock')
        return value

    def __enter__(self):
        self.initially_paused = self.paused()
        try:
            self.set_paused(True)
            self.origin = self.previous = self.now()
            self._last_terminal_time = self.origin
            self._cached_sample_time = self.origin
            return self
        except BaseException as error:
            self._cleanup_after_error(error, pause_value=self.initially_paused)
            raise

    def _cleanup_after_error(self, error, *, pause_value=True):
        """Retain the first failure even when shutdown RPCs fail as well."""
        self._step_failed = True
        cleanup_errors = getattr(error, 'ue_clock_cleanup_errors', [])
        if getattr(self.client, '_native_transport_failed', False):
            return
        try:
            self.set_paused(pause_value)
        except Exception as cleanup_error:
            cleanup_errors.append({'operation': 'set_paused',
                                   'error_type': type(cleanup_error).__name__,
                                   'error': str(cleanup_error)})
        if self._pending_timer is not None:
            try:
                self._call('K2_ClearAndInvalidateTimerHandle', {
                    'WorldContextObject': self.actor, 'Handle': self._pending_timer})
                self._pending_timer = None
            except Exception as cleanup_error:
                cleanup_errors.append({'operation': 'clear_timer',
                                       'error_type': type(cleanup_error).__name__,
                                       'error': str(cleanup_error)})
        error.ue_clock_cleanup_errors = cleanup_errors
        if cleanup_errors and hasattr(error, 'add_note'):
            error.add_note('UE clock cleanup failures: ' + json.dumps(cleanup_errors))

    def __exit__(self, exc_type, error, traceback):
        if getattr(self.client, '_native_transport_failed', False):
            # The owning runtime must discard this connection and UE instance.
            # Do not obscure its first failure with another RPC during cleanup.
            self._step_failed = True
            return
        if error is not None:
            self._cleanup_after_error(
                error, pause_value=True if self._step_failed else self.initially_paused)
            return
        # An unacknowledged timer may still exist. Never resume a failed step;
        # the owning runtime will clean up its UE instance.
        self.set_paused(True if self._step_failed else self.initially_paused)

    @contextmanager
    def motion(self):
        self._cached_sample_time = None
        self._consolidated_actor_poses = None
        self._consolidated_hit_response = None
        before = self.now()
        self.set_paused(False)
        try:
            yield
        finally:
            self.set_paused(True)
        after = self.now()
        self._last_terminal_time = after
        self.last_motion_dt = after - before
        if self.last_motion_dt <= 0:
            raise RuntimeError('UE action did not advance simulation time')

    def wait_for_policy(self, controller, step, pose):
        before = None if self.consolidated_readback_enabled else self.now()
        wait = getattr(controller, 'wait_for_pending_plan', None)
        if wait is not None:
            wait(step, pose)
        elif getattr(controller, '_plan_future', None) is not None:
            raise RuntimeError('asynchronous adapter needs wait_for_pending_plan for the dynamic clock')
        if before is not None and abs(self.now() - before) > 1e-5:
            raise RuntimeError('UE clock advanced during policy computation')

    def advance(self, duration_s):
        if not math.isfinite(duration_s) or duration_s <= 0:
            raise ValueError('motion duration must be finite and positive')
        if not self.paused():
            raise RuntimeError('native tick stepping requires a paused world')
        if self._step_failed:
            raise RuntimeError('cannot continue after a failed UE tick step')
        self.last_requested_dt = duration_s
        self.last_world_ticks = 0
        self.last_motion_dt = 0.
        before = self.now()
        # UE exposes this clock as float32; tolerate rounding, not a spare tick.
        tolerance = 1e-4
        deadline = time.monotonic() + max(self.step_wall_timeout_s, duration_s * 20)
        try:
            if self._player_controller is None:
                controller = self._call('GetPlayerController', {
                    'WorldContextObject': self.actor, 'PlayerIndex': 0},
                    target='class:GameplayStatics')['ReturnValue']
                if not isinstance(controller, dict) or not controller.get('path'):
                    raise RuntimeError('native tick stepping needs a player controller')
                self._player_controller = controller['path']
            while self.last_motion_dt < duration_s - tolerance:
                previous = self.now()
                result = self._call('K2_SetTimerForNextTick', {
                    'Object': self._player_controller, 'FunctionName': 'Pause'})
                self._pending_timer = result.get('ReturnValue')
                if not isinstance(self._pending_timer, dict) or not self._pending_timer.get('Handle'):
                    raise RuntimeError('next-tick pause timer was not acknowledged')
                # It may already have fired before this response arrives. Do not
                # wait for an observable unpaused state or send another resume.
                if self.request('vset /action/game/resume').lower() != 'ok':
                    raise RuntimeError('UE resume was not acknowledged')
                while not self.paused():
                    if time.monotonic() > deadline:
                        raise TimeoutError('UE next-tick pause callback did not fire')
                    time.sleep(.003)
                after = self.now()
                if after <= previous:
                    raise RuntimeError('UE next-tick callback did not advance world time')
                self._pending_timer = None  # one-shot callback has fired
                self.last_world_ticks += 1
                self.last_motion_dt = after - before
                if self.last_motion_dt > duration_s + tolerance:
                    raise RuntimeError(
                        f'UE ticks cannot represent requested action duration: '
                        f'requested={duration_s:.9f}s actual={self.last_motion_dt:.9f}s')
                if time.monotonic() > deadline:
                    raise TimeoutError('UE native tick stepping exceeded its deadline')
            if abs(self.last_motion_dt - duration_s) > tolerance or self.last_world_ticks == 0:
                raise RuntimeError('UE action duration was not verified')
            if self.observation_native_fps is not None:
                measured_tick = self.last_motion_dt / self.last_world_ticks
                expected_tick = 1. / self.observation_native_fps
                # GetGameTimeSinceCreation/GetTimeSeconds expose float32
                # timestamps. Subtracting two rounded times can differ by one
                # ULP even when every engine tick is exactly the requested size.
                exponent = math.frexp(max(abs(before), abs(after)))[1]
                clock_ulp = math.ldexp(1., exponent - 24)
                tick_tolerance = max(1e-5, clock_ulp / self.last_world_ticks)
                if tick_tolerance >= expected_tick / 10.:
                    raise RuntimeError('UE clock precision cannot verify observation FPS')
                if abs(measured_tick - expected_tick) > tick_tolerance:
                    raise RuntimeError(
                        'native tick differs from requested observation FPS: '
                        f'expected={expected_tick:.9f}s actual={measured_tick:.9f}s '
                        f'tolerance={tick_tolerance:.9f}s')
                self.observation_native_fps_configuration.update(
                    native_tick_verified=True, measured_native_tick_dt_s=measured_tick,
                    native_tick_tolerance_s=tick_tolerance)
            self._last_terminal_time = after
            self._cached_sample_time = None
        except BaseException as error:
            self._cleanup_after_error(error)
            raise

    def _call(self, function, arguments, *, target='class:KismetSystemLibrary'):
        return json.loads(self.request(f'vreflect {target} CALL_JSON {function} '
                                      + json.dumps(arguments, separators=(',', ':'))))

    def _sample_at(self, now):
        if now < self.previous - 1e-5:
            raise RuntimeError('UE clock moved backwards')
        self.previous = now
        row = {'policy': 'ue_motion_windows_v1', 'timestamp_s': now - self.origin,
                'motion_dt_s': self.last_motion_dt,
                'stepping': 'engine_next_tick_pause_v1' if self.last_world_ticks is not None else 'legacy_motion_window',
                'requested_motion_dt_s': self.last_requested_dt,
                'world_ticks': self.last_world_ticks,
                'action_duration_verified': (self.last_world_ticks is not None
                                             and self.last_world_ticks > 0
                                             and not self._step_failed),
                'gym_observation_ue_span_s': self.last_observation_dt,
                'fixed_physics_dt_verified': False,
                'unrealcv_verified_reconnects_total': self._verified_transport_reconnects}
        if self._transport_api is not None:
            total = int(getattr(self._transport_api, 'explicit_vbatch_count', 0))
            row.update(
                unrealcv_explicit_vbatch_calls_step=(
                    total - self._transport_step_start_batches),
                unrealcv_explicit_vbatch_calls_total=(
                    total - self._transport_origin_batches),
            )
        if self._intermediate_motion_samples is not None:
            expected_ticks = [sample.get('expected_world_ticks', sample['world_ticks'])
                              for sample in self._intermediate_motion_samples]
            row.update(
                stepping='engine_intermediate_sensing_windows_v1',
                intermediate_sensing_samples=self._intermediate_motion_samples,
                expected_world_ticks=(sum(expected_ticks)
                                      if all(t is not None for t in expected_ticks) else None),
                world_ticks_measured=self.last_world_ticks is not None,
                action_duration_verified=(not self._step_failed and all(
                    sample['action_duration_verified']
                    for sample in self._intermediate_motion_samples)),
            )
        if self.observation_native_fps_configuration is not None:
            row['observation_native_fps'] = dict(self.observation_native_fps_configuration)
        return row

    def sample(self):
        now = self._cached_sample_time
        if now is None:
            now = self.now()
        return self._sample_at(now)

    @property
    def consolidated_readback_enabled(self):
        return self.batch_request is not None

    @property
    def accepts_pre_motion_commands(self):
        return False

    def record_consolidated_readback(self, clock_reply, actor_poses, hit_response):
        """Cache one post-pause state transaction for later loop consumers."""
        now = self.parse_time_response(clock_reply)
        if self._last_terminal_time is None or abs(now - self._last_terminal_time) > 1e-5:
            raise RuntimeError(
                'consolidated readback clock differs from the verified pause boundary')
        self._cached_sample_time = now
        self._consolidated_actor_poses = dict(actor_poses)
        self._consolidated_hit_response = hit_response
        self.last_observation_dt = 0.

    def consolidated_actor_poses(self, names):
        if self._consolidated_actor_poses is None:
            return None
        if any(name not in self._consolidated_actor_poses for name in names):
            return None
        return [self._consolidated_actor_poses[name] for name in names]

    def consolidated_hit_response(self):
        return self._consolidated_hit_response

    def cached_elapsed(self):
        if self._cached_sample_time is None or self.origin is None:
            return None
        return self._cached_sample_time - self.origin

    def attach_transport_api(self, api):
        self._transport_api = api
        count = int(getattr(api, 'explicit_vbatch_count', 0))
        self._transport_origin_batches = count
        self._transport_step_start_batches = count

    def begin_step(self):
        self._sync_transport_client()
        self._intermediate_motion_samples = None
        self._cached_sample_time = None
        self._consolidated_actor_poses = None
        self._consolidated_hit_response = None
        if self._transport_api is not None:
            self._transport_step_start_batches = int(
                getattr(self._transport_api, 'explicit_vbatch_count', 0))

class UESingleTimerMotionClock(UEMotionClock):
    """Use one verified engine timer for representable multi-tick windows.

    The first action retains the established next-tick stepping path and
    measures this package's actual tick.  Subsequent actions use one timer.
    When explicit vbatch is available, robot controls, timer creation and
    resume are submitted together while the world is paused.
    """

    def __init__(self, client, actor, *, batch_request=None, step_wall_timeout_s=5.):
        super().__init__(client, actor, batch_request=batch_request, step_wall_timeout_s=step_wall_timeout_s)
        self.tick_dt = None
        self.timer_step = False
        self.expected_ticks = None
        self._deferred_timer_before = None
        self._deferred_pre_motion_commands = []
        self.short_timer_corrections = 0
        self.profile_teleop_steps = False
        self.teleop_step_timing = None

    def enable_unpaced_fixed_tick(self):
        """Remove wall-time frame waiting after calibrating the native tick."""
        if self.tick_dt is None or not math.isfinite(self.tick_dt) or self.tick_dt <= 0:
            raise RuntimeError('unpaced stepping requires a calibrated native tick')
        if self._step_failed or not self.paused() or self._pending_timer is not None:
            raise RuntimeError('unpaced stepping requires a verified idle pause boundary')
        before = self.now()
        measured_fps = 1.0 / self.tick_dt
        # UE float clock readback can put a nominal 30 Hz tick just above
        # 30. Feeding that noise back through OverrideFPS shortens movement
        # periodically even when the world-time window remains correct.
        nearest_integer_fps = round(measured_fps)
        snap_to_integer = (nearest_integer_fps > 0 and math.isclose(
            measured_fps, nearest_integer_fps, rel_tol=1e-5, abs_tol=0.))
        fps = float(nearest_integer_fps) if snap_to_integer else measured_fps
        commands = ['vrun t.MaxFPS 0', f'vrun t.OverrideFPS {fps:.9g}',
                    'vrun set Engine bUseFixedFrameRate false']
        for command in commands:
            reply = self.request(command)
            if str(reply).strip().lower() != 'ok':
                raise RuntimeError(f'fixed-tick pacing configuration failed: {command}: {reply}')
        after = self.now()
        if abs(after - before) > 1e-5 or not self.paused():
            raise RuntimeError('UE world advanced while configuring fixed-tick pacing')
        return {'policy': 'unpaced_calibrated_native_tick_v1',
                'native_tick_dt_s': self.tick_dt, 'override_fps': fps,
                'measured_native_fps': measured_fps,
                'override_fps_snapped_to_integer': snap_to_integer,
                'world_time_before_s': before, 'world_time_after_s': after}

    @property
    def accepts_pre_motion_commands(self):
        return self.batch_request is not None

    def bind_player_controller_time_source(self):
        """Use world time through the controller before the motion clock starts.

        A Track pawn may be replaced during a long map run. Its
        GetGameTimeSinceCreation then restarts at zero although UE world time
        keeps running.
        """
        if self.origin is not None:
            raise RuntimeError('clock time source must be bound before entering')
        self._ensure_player_controller()
        self._world_clock_context = self._player_controller

    def defer_pre_motion_commands(self, commands):
        """Queue paused-boundary activity controls for the next motion batch."""
        if self.batch_request is None:
            return None
        commands = list(commands)
        self._deferred_pre_motion_commands.extend(commands)
        # The combined pre-motion batch validates the authoritative replies
        # before resume.  Callers only use these placeholders to reject an
        # immediate command failure.
        return [('{"ReturnValue":true}' if command.startswith('vreflect ')
                 and ' CALL_JSON ' in command else 'ok')
                for command in commands]

    def _submit_pre_motion_commands(self, commands):
        if not commands:
            return []
        replies = self.batch_request(
            list(commands), context='dynamic pre-motion controls', timeout=20)
        self._validate_command_replies(commands, replies)
        return replies

    @staticmethod
    def _validate_command_replies(commands, replies):
        if not isinstance(replies, (list, tuple)) or len(replies) != len(commands):
            raise RuntimeError('dynamic motion batch returned an incomplete response')
        for command, reply in zip(commands, replies):
            if reply is None or str(reply).strip().lower().startswith('error'):
                raise RuntimeError(f'{command}: {reply}')
            if command.startswith('vreflect ') and ' CALL_JSON ' in command:
                try:
                    value = json.loads(reply)
                except (ValueError, TypeError) as error:
                    raise RuntimeError(
                        f'dynamic motion batch invalid JSON for {command!r}: {reply!r}') from error
                if not isinstance(value, dict):
                    raise RuntimeError(
                        f'dynamic motion batch invalid reflection reply for {command!r}: {reply!r}')
                if value.get('ReturnValue') is False:
                    raise RuntimeError(f'{command}: returned false')

    def _ensure_player_controller(self):
        if self._player_controller is None:
            # UE can expose the Track pawn before its player controller is
            # registered.  This is still setup time, before the motion clock
            # origin and any episode step, so wait for the authoritative actor.
            deadline = time.monotonic() + 3.0
            last_controller = None
            while self._player_controller is None:
                controller = self._call('GetPlayerController', {
                    'WorldContextObject': self.actor, 'PlayerIndex': 0},
                    target='class:GameplayStatics')['ReturnValue']
                last_controller = controller
                if isinstance(controller, dict) and controller.get('path'):
                    self._player_controller = controller['path']
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        f'timer stepping needs a player controller for {self.actor}: '
                        f'last response={last_controller!r}')
                time.sleep(0.1)

    def _timer_command(self, duration_s):
        arguments = {
            'Object': self._player_controller, 'FunctionName': 'Pause',
            'Time': duration_s - 1.5 * self.tick_dt, 'bLooping': False,
            'bMaxOncePerFrame': False, 'InitialStartDelay': 0.,
            'InitialStartDelayVariance': 0.,
        }
        return ('vreflect class:KismetSystemLibrary CALL_JSON K2_SetTimer '
                + json.dumps(arguments, separators=(',', ':')))

    @staticmethod
    def _timer_handle(reply):
        result = json.loads(reply)
        handle = result.get('ReturnValue')
        if not isinstance(handle, dict) or not handle.get('Handle'):
            raise RuntimeError('UE timer was not acknowledged')
        return handle

    def _complete_short_timer_step(self, before, duration_s):
        """Finish a timer that paused one native tick early, before pose readback."""
        elapsed = self.now() - before
        missing = duration_s - elapsed
        if abs(missing) <= 1e-4:
            return
        if abs(missing - self.tick_dt) > 1e-4:
            raise RuntimeError(
                f'UE timer duration mismatch: requested={duration_s}, actual={elapsed}')
        UEMotionClock.advance(self, self.tick_dt)
        self.last_requested_dt = duration_s
        elapsed = self._last_terminal_time - before
        if abs(elapsed - duration_s) > 1e-4:
            raise RuntimeError(
                f'UE timer correction did not verify full duration: '
                f'requested={duration_s}, actual={elapsed}')
        self.short_timer_corrections += 1

    def advance(self, duration_s, pre_motion_commands=None):
        self._sync_transport_client()
        if not math.isfinite(duration_s) or duration_s <= 0:
            raise ValueError('motion duration must be finite and positive')
        if self._step_failed:
            raise RuntimeError('cannot continue after a failed UE tick step')
        commands = self._deferred_pre_motion_commands + list(pre_motion_commands or [])
        self._deferred_pre_motion_commands = []
        self.timer_step = False
        self.teleop_step_timing = None
        if self.tick_dt is None:
            self._submit_pre_motion_commands(commands)
            super().advance(duration_s)
            self.tick_dt = self.last_motion_dt / self.last_world_ticks
            return
        ticks = round(duration_s / self.tick_dt)
        if ticks < 2 or abs(ticks * self.tick_dt - duration_s) > 1e-5:
            self._submit_pre_motion_commands(commands)
            return super().advance(duration_s)
        # Calibration or the preceding timer step already established this
        # pause boundary.  Nothing between steps resumes the dedicated world;
        # another pause-state RPC would consume one game-thread frame.
        if self._last_terminal_time is None:
            raise RuntimeError('timer stepping has no verified pause boundary')
        self._ensure_player_controller()
        self.timer_step = True
        self.expected_ticks = ticks
        self.last_requested_dt = duration_s
        self.last_world_ticks = None
        self.last_motion_dt = None
        self._cached_sample_time = None
        before = self._last_terminal_time
        if before is None:
            before = self.now()
        timer_command = self._timer_command(duration_s)
        resume_command = 'vset /action/game/resume'
        started = time.perf_counter() if self.profile_teleop_steps else None
        try:
            if self.batch_request is not None:
                combined = commands + [timer_command, resume_command]
                replies = self.batch_request(
                    combined, context='dynamic controls and timer', timeout=20)
                self._validate_command_replies(combined, replies)
                self._pending_timer = self._timer_handle(replies[len(commands)])
                if str(replies[len(commands) + 1]).strip().lower() != 'ok':
                    raise RuntimeError('UE resume was not acknowledged')
            else:
                result = json.loads(self.request(timer_command))
                self._pending_timer = result.get('ReturnValue')
                if not isinstance(self._pending_timer, dict) or not self._pending_timer.get('Handle'):
                    raise RuntimeError('UE timer was not acknowledged')
                if self.request(resume_command).lower() != 'ok':
                    raise RuntimeError('UE resume was not acknowledged')
            deadline = time.monotonic() + max(self.step_wall_timeout_s, duration_s * 20)
            submitted = time.perf_counter() if started is not None else None
            poll_count, poll_rpc_s = 0, 0.
            while True:
                queried = time.perf_counter() if started is not None else None
                paused = self.paused()
                if queried is not None:
                    poll_count += 1
                    poll_rpc_s += time.perf_counter()-queried
                if paused:
                    break
                if time.monotonic() > deadline:
                    raise TimeoutError('UE timer pause did not fire')
                time.sleep(.003)
            self._pending_timer = None
            checked = time.perf_counter() if started is not None else None
            corrections = self.short_timer_corrections
            self._complete_short_timer_step(before, duration_s)
            if started is not None:
                self.teleop_step_timing = dict(control_submit_s=submitted-started,
                    pause_poll_wall_s=checked-submitted, pause_poll_rpc_s=poll_rpc_s,
                    pause_poll_count=poll_count, duration_check_s=time.perf_counter()-checked,
                    short_timer_correction=self.short_timer_corrections != corrections)
            if self.batch_request is not None:
                self._deferred_timer_before = before
                return
            after = self.now()
            self._finish_timer_step(before, after)
        except BaseException as error:
            self._cleanup_after_error(error)
            raise

    def _finish_timer_step(self, before, after):
        self.last_motion_dt = after - before
        if abs(self.last_motion_dt - self.last_requested_dt) > 1e-4:
            self._step_failed = True
            raise RuntimeError(
                f'UE timer duration mismatch: requested={self.last_requested_dt}, '
                f'actual={self.last_motion_dt}')
        self._last_terminal_time = after

    def record_consolidated_readback(self, clock_reply, actor_poses, hit_response):
        now = self.parse_time_response(clock_reply)
        if self._deferred_timer_before is not None:
            before = self._deferred_timer_before
            self._deferred_timer_before = None
            self._finish_timer_step(before, now)
        super().record_consolidated_readback(clock_reply, actor_poses, hit_response)

    def sample(self):
        row = super().sample()
        if self.teleop_step_timing is not None:
            row['teleop_step_timing'] = dict(self.teleop_step_timing)
        if self.timer_step and self._intermediate_motion_samples is None:
            row.update(
                stepping='engine_single_timer_pause_v1',
                expected_world_ticks=self.expected_ticks,
                world_ticks=None,
                world_ticks_measured=False,
                action_duration_verified=(
                    not self._step_failed
                    and self.last_motion_dt is not None
                    and abs(self.last_motion_dt - self.last_requested_dt) <= 1e-4),
                short_timer_corrections_total=self.short_timer_corrections,
            )
        return row


def _advance_with_intermediate_sensing(base, clock, commands, duration_s, hook, wheel_step=None):
    """Pause at a representable midpoint without adding a public action step."""
    if not callable(hook):
        raise TypeError('intermediate_sensing_hook must be callable')
    if not math.isfinite(duration_s) or duration_s <= 0:
        raise ValueError('motion duration must be finite and positive')
    half = duration_s / 2.
    tick = getattr(clock, 'tick_dt', None)
    if tick is not None and abs(round(half / tick) * tick - half) > 1e-5:
        raise RuntimeError('native ticks cannot represent the intermediate sensing interval')
    samples = []
    try:
        if not clock.paused():
            raise RuntimeError('intermediate sensing requires a paused world')
        before = clock.now()
        for segment in range(2):
            if wheel_step is not None:
                wheel_step(half)
            # Set the robot action once. Midpoint activity commands may be
            # deferred by the caller and are submitted by the second advance.
            if clock.accepts_pre_motion_commands:
                clock.advance(half, pre_motion_commands=commands if segment == 0 else [])
            else:
                if segment == 0:
                    base.unrealcv.batch_cmd(commands, None)
                clock.advance(half)
            terminal = clock.now()
            # Finalize a deferred explicit-batch timer before the hook can
            # reconnect the transport or read the activity clock.
            if clock.consolidated_readback_enabled:
                clock.record_consolidated_readback(
                    json.dumps({'ReturnValue': terminal}), {}, None)
            else:
                clock._cached_sample_time = terminal
            sample = clock.sample()
            if (not sample['action_duration_verified']
                    or abs(sample['motion_dt_s'] - half) > 1e-4
                    or abs(terminal - before - (segment + 1) * half) > 1e-4):
                raise RuntimeError('intermediate motion duration was not verified')
            samples.append(sample)
            if segment == 0:
                if not clock.paused():
                    raise RuntimeError('intermediate sensing world is not paused')
                hook(base=base, clock=clock, elapsed_s=terminal - before,
                     duration_s=duration_s)
                if not clock.paused() or abs(clock.now() - terminal) > 1e-5:
                    raise RuntimeError('UE clock advanced during intermediate sensing')
                clock._consolidated_actor_poses = None
                clock._consolidated_hit_response = None
        clock.last_requested_dt = duration_s
        clock.last_motion_dt = terminal - before
        ticks = [sample['world_ticks'] for sample in samples]
        clock.last_world_ticks = sum(ticks) if all(t is not None for t in ticks) else None
        clock._intermediate_motion_samples = samples
    except BaseException as error:
        if not clock._step_failed:
            clock._cleanup_after_error(error)
        raise


def step_base_env_with_clock(base, actions, clock, duration_s, *, observation_camera_ids=None,
                             intermediate_sensing_hook=None):
    """Keep Gym action mapping, but capture observations after motion pauses.

    Optional camera IDs preserve the original observation slots; a negative
    ID uses Gym's Color placeholder without suppressing any actor pose.
    An optional hook runs once at the paused midpoint, with keyword arguments
    ``base, clock, elapsed_s, duration_s``. It may update authored pedestrian
    controls and capture sensors/poses; it must not advance the world. The
    native tick must represent both half-windows exactly (e.g. 60 Hz for .05s).
    """
    import numpy as np

    camera_ids = base.cam_list if observation_camera_ids is None else observation_camera_ids
    if len(camera_ids) != len(base.cam_list):
        raise ValueError('observation camera slots must preserve the Gym agent ordering')
    clock.begin_step()
    info = dict(Collision=0, Done=False, Reward=0., Action=actions, Pose=[],
                Steps=base.count_steps, Direction=None, Distance=None, Color=None,
                Depth=None, Relative_Pose=[], Success=False)
    moves, turns, animations = base.action_mapping(actions, base.player_list)
    wheel_step = None
    drive = getattr(base, 'swept_box_drive', None)
    if drive is not None:
        drive.window_hit = False
        from functools import partial
        move = moves[base.tracker_id]
        if move is not None:
            wheel_step = partial(drive.advance_action, move)
        moves[base.tracker_id] = None
        turns[base.tracker_id] = None
        animations[base.tracker_id] = None
        if wheel_step is not None and intermediate_sensing_hook is None:
            wheel_step(duration_s)
    commands = [base.unrealcv.set_move_bp(obj, moves[i], return_cmd=True)
                for i, obj in enumerate(base.player_list) if moves[i] is not None]
    commands += [base.unrealcv.set_cam(obj, base.agents[obj]['relative_location'], turns[i], return_cmd=True)
                 for i, obj in enumerate(base.player_list) if turns[i] is not None]
    commands += [base.unrealcv.set_animation(obj, animations[i], return_cmd=True)
                 for i, obj in enumerate(base.player_list) if animations[i] is not None]
    if intermediate_sensing_hook is not None:
        _advance_with_intermediate_sensing(
            base, clock, commands, duration_s, intermediate_sensing_hook, wheel_step)
    elif clock.accepts_pre_motion_commands:
        clock.advance(duration_s, pre_motion_commands=commands)
    else:
        base.unrealcv.batch_cmd(commands, None)
        clock.advance(duration_s)
    base.count_steps += 1
    if clock.consolidated_readback_enabled:
        all_names = list(base.player_list)
        readback_names = getattr(clock, 'readback_actor_names', [])
        if callable(readback_names):
            readback_names = readback_names()
        for name in readback_names:
            if name not in all_names:
                all_names.append(name)
        hit_actor = getattr(clock, 'hit_actor', None) if drive is None else None
        extra_commands = [clock.now_command()]
        if hit_actor:
            extra_commands.append(f'vbp {hit_actor} get_hit')
        timing = getattr(clock, 'teleop_step_timing', None)
        readback_at = time.perf_counter() if timing is not None else None
        result = base.unrealcv.get_pose_img_batch(
            all_names, camera_ids, base.cam_flag,
            extra_commands=extra_commands, return_extras=True)
        if timing is not None:
            timing['readback_batch_s'] = time.perf_counter()-readback_at
        all_poses, _cam_poses, imgs, masks, depths, extras = result
        if len(extras) != len(extra_commands):
            raise RuntimeError('consolidated dynamic readback is incomplete')
        obj_poses = all_poses[:len(base.player_list)]
        actor_poses = dict(zip(all_names[len(base.player_list):],
                               all_poses[len(base.player_list):]))
        clock.record_consolidated_readback(
            extras[0], actor_poses, extras[1] if hit_actor else None)
    else:
        capture_time = clock.now()
        obj_poses, _cam_poses, imgs, masks, depths = base.unrealcv.get_pose_img_batch(
            base.player_list, camera_ids, base.cam_flag)
    base.obj_poses = obj_poses
    observations = base.prepare_observation(base.observation_type, imgs, masks, depths, obj_poses)
    base.img_show = base.prepare_img2show(base.protagonist_id, observations)
    pose_obs, relative_pose = base.get_pose_states(obj_poses)
    info.update(Pose=obj_poses, Relative_Pose=relative_pose, Pose_Obs=pose_obs,
                Reward=np.zeros(len(base.player_list)))
    if not clock.consolidated_readback_enabled:
        clock.last_observation_dt = clock.now() - capture_time
        if abs(clock.last_observation_dt) > 1e-5:
            raise RuntimeError('UE clock advanced during Gym observation capture or processing')
    return observations, info['Reward'], info['Done'], info


def with_dynamic_clock(function):
    signature = inspect.signature(function)

    @wraps(function)
    def wrapped(*args, **kwargs):
        bound = signature.bind(*args, **kwargs).arguments
        config, spawner = bound['config'], bound['spawner']
        navigation = config.get('dynamic_navigation', {})
        if navigation.get('clock_policy') != 'ue_motion_windows_v1':
            return function(*args, **kwargs)
        batch_mode = navigation.get('unrealcv_batch_mode', 'legacy')
        step_mode = navigation.get('motion_window_step_mode', 'next_tick_pause_v1')
        if batch_mode not in ('legacy', 'explicit_vbatch'):
            raise ValueError(f'unsupported UnrealCV batch mode: {batch_mode}')
        if step_mode not in ('next_tick_pause_v1', 'single_timer_pause_v1'):
            raise ValueError(f'unsupported motion-window step mode: {step_mode}')
        clock_actor = getattr(spawner.sim_env, 'robot_name', None)
        if not clock_actor and spawner.actors:
            clock_actor = spawner.actors[0]['name']
        if not clock_actor:
            raise ValueError('simulation clock requires the robot or an authored actor')
        api = spawner.api
        old_explicit = getattr(api, 'use_explicit_vbatch', False)
        batch_request = None
        if batch_mode == 'explicit_vbatch':
            batch_request = make_explicit_vbatch_request(api)
            api.use_explicit_vbatch = True
        clock_type = (UESingleTimerMotionClock
                      if step_mode == 'single_timer_pause_v1' else UEMotionClock)
        try:
            clock = clock_type(api.client, clock_actor, batch_request=batch_request)
            if isinstance(clock, UESingleTimerMotionClock):
                clock.profile_teleop_steps = bool(navigation.get('profile_teleop_steps'))
                clock.bind_player_controller_time_source()
            with clock:
                clock.attach_transport_api(api)
                if navigation.get('observation_native_fps') is not None:
                    clock.configure_observation_native_fps(navigation['observation_native_fps'])
                spawner._runtime_clock = clock
                spawner._activity_clock_actor = clock_actor
                spawner._activity_clock_origin_s = clock.origin
                spawner._activity_timestamp_s = 0.0
                clock.readback_actor_names = lambda: [
                    actor['name'] for actor in spawner.actors
                    if not actor.get('_despawned')]
                clock.hit_actor = getattr(spawner.sim_env, 'robot_name', None)
                try:
                    if spawner.actors:
                        initial_states = {name: {'pose': pose} for name, pose
                                          in spawner._snapshot_pose_dict().items()}
                        spawner._update_timed_activity_replays(0, initial_states)
                    return function(*args, **kwargs)
                finally:
                    spawner._runtime_clock = None
        finally:
            if batch_mode == 'explicit_vbatch':
                api.use_explicit_vbatch = old_explicit
    return wrapped
