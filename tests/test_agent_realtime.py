"""Serial, asynchronous and guarded execution on a synthetic world (no simulator, model or network)."""
import json
import math
import queue
import time
from types import SimpleNamespace

import numpy as np
import pytest

from rac_harness import agent_adapter, agent_flux, agent_guard
from rac_harness.agent_bridge import Request, tools
from rac_harness.agent_paired_interface import tools as paired_tools
from rac_harness.agent_realtime import RealtimeController
from rac_harness.agent_realtime_interface import MODES
from rac_harness.agent_session import briefing
from rac_harness.pointgoal_link import passive_command

K = [[320., 0., 319.5], [0., 320., 179.5], [0., 0., 1.]]
FAR = np.full((360, 640), 30.)


def person_depth(x):
    """A 0.5 m wide, 1.7 m tall flat figure x metres ahead of the camera."""
    depth = FAR.copy()
    v, u = np.mgrid[0:360, 0:640]
    lateral, down = (u-K[0][2])/320*x, (v-K[1][2])/320*x
    depth[(np.abs(lateral) < .25) & (down < .5) & (down > -1.2)] = x
    return depth


def make(tmp_path, monkeypatch, execution, task='pointgoal', max_steps=200, goal=(5000, 0, 32), detect_motion=False):
    """Unless `detect_motion`, every upright surface counts as moving, so handover is tested apart from detection."""
    if not detect_motion:
        monkeypatch.setattr(agent_guard.MotionTracker, 'update', lambda self, o, pose: (np.ones(len(o), bool), np.zeros((len(o), 2))))
        monkeypatch.setattr(agent_guard, 'MOTION_MIN_M', 0.)
    monkeypatch.setattr(agent_flux, 'FluxClient', lambda args: SimpleNamespace(close=lambda: None))
    bridge = SimpleNamespace(requests=queue.Queue())
    monkeypatch.setattr(agent_adapter, 'AgentBridge', lambda *a, **k: bridge)
    monkeypatch.setattr(agent_adapter, 'AgentProcess', lambda *a: SimpleNamespace(process=SimpleNamespace(poll=lambda: None)))
    monkeypatch.setattr(agent_adapter.vln_arrival, 'radius', lambda t: 2.)
    path = tmp_path/'config.json'
    path.write_text(json.dumps(dict(task_type=task, execution=execution, harness='local_pointgoal', model='m',
        command=passive_command(), timeout_s=10, sensors=dict(observation_dt_s=.1, views=[
            dict(name='front', width=640, height=360, hfov_deg=90, yaw_deg=0, pitch_deg=0, depth=True)]))))
    geom = dict(collision_geometry=dict(radius_cm=32, half_height_cm=32, movement_settings=dict(MaxStepHeight=35, WalkableFloorAngle=44.7)))
    config = dict(keyboard_control={}, episode=dict(max_steps=max_steps),
                  robot=dict(proxy_camera=dict(runtime_calibration=dict(proxy_geometry=geom))))
    spec = SimpleNamespace(agent_config=path, _agent_task=dict(instruction='Stop at the door.', scene_category='indoor') if task == 'vln' else None)
    c = agent_adapter.build_controller(config, dict(robot=dict(goal=list(goal))), spec, tmp_path/'logs/trace.jsonl')
    assert isinstance(c, RealtimeController)
    c.client = SimpleNamespace(close=lambda: None)
    c.depth, c.test_bridge = FAR, bridge
    pose = [0., 0., 32., 0., 0., 0.]
    c.rig = SimpleNamespace(capture=lambda: {'front': dict(rgb=np.zeros((360, 640, 3), np.uint8), depth_m=c.depth, intrinsic=K,
        camera_pose_cm_deg=[c.pose[0]+20*math.cos(math.radians(c.pose[4])), c.pose[1]+20*math.sin(math.radians(c.pose[4])), 55, 0, c.pose[4], 0],
        geometry={}, capture={})})
    c.recorder = SimpleNamespace(log_event=lambda e: None)
    c.resets = []
    c.plans, c.candidates = [], [[[.1*k, o*(.1*k/2)**1.5, 0.] for k in range(1, 21)] for o in np.linspace(-3., 3., 16)]

    def planned(depth_cm, *a, **k):
        c.plans.append(c.steps)
        c.client.pointgoal_step([5., 0.], None, np.asarray(depth_cm)/100.)
    c.client.pointgoal_step = lambda g, rgb, d: dict(selected=[p[:2] for p in c.candidates[7]], candidates=c.candidates,
                                                     values=list(-np.abs(np.arange(16)-7.5)), selected_index=7)
    c.client.timeout_s = 1
    c.local = SimpleNamespace(wants_rgb_context=True, invalidate_plan_for_new_goal=lambda: c.resets.append(1), set_observation_time=lambda t: None,
        update_context=planned, wait_for_pending_plan=lambda *a, **k: None, get_action=lambda o: ((0., 100.), 0, 0),
        stop=lambda: None, start=lambda: None)
    c.transport_s = 0.
    return c, pose


class World:
    """Drives the controller; `script` is a generator of (tool, args) that receives each reply."""
    def __init__(self, c, pose, script, think=0.):
        self.c, self.pose, self.script, self.think, self.work, self.base, self.replies = c, pose, script, think, None, 0., []
        self.send(next(script))

    def send(self, call):
        self.work = Request(call[0], dict(call[1]))
        think = call[2] if len(call) > 2 else self.think
        self.work.timing = dict(think_s=think, base_sim_s=self.base)
        done = self.work.finish

        def finish(result, work=self.work):
            done(result)
            texts = [json.loads(i['text']) for i in result['content'] if i['type'] == 'text' and i['text'].startswith('{')]
            reply = {k: v for t in texts for k, v in t.items()}
            reply['error'] = result.get('isError', False)
            reply['images'] = sum(i['type'] == 'image' for i in result['content'])
            reply['text'] = result['content'][0]['text']
            self.replies.append((work.name, reply))
            self.base = reply.get('sim_time_s', self.base)
            try:
                self.send(self.script.send(reply))
            except StopIteration:
                self.work, self.c.over = None, True       # script finished
        self.work.finish = finish
        self.c.test_bridge.requests.put(self.work)

    def run(self, steps=400, depth=None):
        c = self.c
        c.set_initial_pose(self.pose)
        while not c.over and c.steps < steps:
            (turn, speed), _, _ = c.get_action(None)
            self.pose[4] += turn and math.copysign(2.5, -turn)
            self.pose[0] += speed*.1*math.cos(math.radians(self.pose[4]))
            self.pose[1] += speed*.1*math.sin(math.radians(self.pose[4]))
            c.depth = depth(self.pose) if depth else FAR
            c.set_observation_time((c.steps+1)*.1)
            c.set_contact_sample(dict(valid=True, hit=False))
            c.update_context(c.depth*100, list(self.pose), [], c.steps, rgb_bgr=np.zeros((360, 640, 3), np.uint8))
            c.wait_for_pending_plan(c.steps, self.pose)
            if self.work is None:
                return


ALL_BLOCKED = np.full((360, 640), .75)     # an upright wall across the whole view


@pytest.mark.parametrize('task', ['pointgoal', 'vln'])
def test_every_arm_has_exactly_the_paired_flux_tools(task):
    base = {t['name']: t for t in paired_tools(task, 'paired_flux')}
    for mode in MODES:
        defs = {t['name']: t for t in tools(task, mode)}
        assert set(defs) == set(base) and all(defs[k]['inputSchema'] == base[k]['inputSchema'] for k in base if k != 'point')
        assert set(defs['point']['inputSchema']['properties']) == {'waypoints', 'mode', 'observation_id', 'view_id', 'u', 'v', 'review_after_s'}
        assert defs == {t['name']: t for t in tools(task, 'realtime_sync')}
        text = briefing(task, 'Stop at the door.' if task == 'vln' else '', 100, execution=mode, radius_cm=32)
        assert all(t['description'] in text for t in defs.values())
        assert ('A guard watches people' in text) == ('guard' in mode) and ('first STOP' in text) == (task == 'vln')
        assert ('does not wait' in text) == mode.startswith('realtime') and 'clear_m' not in text


def test_a_decision_takes_one_call_and_the_reply_carries_the_view_without_new_geometry(tmp_path, monkeypatch):
    for mode in ('realtime_sync', 'realtime_async'):
        (tmp_path/mode).mkdir()
        c, pose = make(tmp_path/mode, monkeypatch, mode)
        got = []

        def script():
            got.append((yield 'point', dict(forward=12., left=0., review_after_s=1.)))
            got.append((yield 'continue', dict(review_after_s=1.)))
            got.append((yield 'step', dict(actions=[1])))
        World(c, pose, script()).run()
        for r in got:
            assert r['images'] == 1 and r['observation_id'] and 'pose' in r and 'pointgoal_forward_left_m' in r
            assert not any('clear_m' in k for k in r)
        assert [r.get('review_reason') for r in got] == ['period', 'period', None]
        assert got[0]['public_steps_executed'] == 10 and got[0]['displacement_xy_m'] > .8


def test_reply_without_elapsed_time_repeats_no_image(tmp_path, monkeypatch):
    c, pose = make(tmp_path, monkeypatch, 'paused')
    got = []

    def script():
        got.append((yield 'point', dict(forward=.3, left=0.)))      # arrived at once
        got.append((yield 'point', dict(forward=.3, left=0.)))
    World(c, pose, script()).run()
    # The first message already carries the view at step 0.
    assert [r['images'] for r in got] == [0, 0] and all(r['review_reason'] == 'arrived' for r in got)


def test_handover_without_elapsed_time_does_not_disturb_flux(tmp_path, monkeypatch):
    """The paused condition stands for both arms: splitting a delegation must change nothing."""
    traces = []
    for split in (False, True):
        (tmp_path/str(split)).mkdir()
        c, pose = make(tmp_path/str(split), monkeypatch, 'paused')

        def script():
            if split:
                yield 'point', dict(forward=12., left=0., review_after_s=.7)
                yield 'get_pose', {}, 9.
                yield 'continue', dict(review_after_s=.5)
                yield 'continue', dict(review_after_s=.3)
            else:
                yield 'point', dict(forward=12., left=0., review_after_s=1.5)
        World(c, pose, script()).run()
        traces.append((c.steps, pose[0], list(c.plans), len(c.resets)))
    assert traces[0] == traces[1]


def test_real_time_arms_reduce_to_paused_when_thinking_takes_no_time(tmp_path, monkeypatch):
    traces = []
    for mode in ('paused', 'realtime_sync', 'realtime_async'):
        (tmp_path/mode).mkdir()
        c, pose = make(tmp_path/mode, monkeypatch, mode)
        marks = []

        def script():
            for call in (('point', dict(forward=12., left=0., review_after_s=.7)), ('continue', dict(review_after_s=.5)),
                         ('step', dict(actions=[2, 1])), ('point', dict(forward=2., left=1., review_after_s=.4))):
                yield call
                marks.append((c.steps, round(pose[0], 6), round(pose[1], 6)))
        World(c, pose, script()).run()
        traces.append(marks)
    assert traces[0] == traces[1] == traces[2]


def test_vln_never_sees_or_drives_to_the_task_goal(tmp_path, monkeypatch):
    c, pose = make(tmp_path, monkeypatch, 'realtime_async', 'vln', goal=(7777, 0, 32))

    def script():
        r = yield 'get_pose', {}
        assert c.mode == 'hold' and c.target_cm is None and 'goal' not in json.dumps(r)
        assert (yield 'navigate', {})['error'] and (yield 'getpointgoal', {})['error']
        r = yield 'point', dict(forward=2., left=0., review_after_s=.2)
        assert 'pointgoal_forward_left_m' not in r and '77' not in json.dumps({k: v for k, v in r.items() if k != 'text'})
    World(c, pose, script()).run()
    assert c.target_cm == [200., 0., 32.]


def test_sync_stands_still_while_thinking_and_async_keeps_driving(tmp_path, monkeypatch):
    moved = {}
    for mode in ('realtime_sync', 'realtime_async'):
        (tmp_path/mode).mkdir()
        c, pose = make(tmp_path/mode, monkeypatch, mode)
        marks = []

        def script():
            yield 'point', dict(forward=12., left=0., review_after_s=.5)
            marks.append((c.timestamp, pose[0]))
            yield 'get_pose', {}, 2.
            marks.append((c.timestamp, pose[0]))
        World(c, pose, script()).run()
        moved[mode] = marks[1][1]-marks[0][1], marks[1][0]-marks[0][0]
    assert moved['realtime_sync'][0] == pytest.approx(0., abs=1e-6)
    assert moved['realtime_async'][0] == pytest.approx(200., abs=15)
    assert all(m[1] == pytest.approx(2., abs=.11) for m in moved.values())


def test_targets_are_anchored_at_the_pose_the_agent_saw(tmp_path, monkeypatch):
    c, pose = make(tmp_path, monkeypatch, 'realtime_async')
    seen = []

    def script():
        yield 'point', dict(forward=14., left=0., review_after_s=1.)
        seen.append(pose[0])
        r = yield 'point', dict(forward=5., left=1., review_after_s=.1), 2.
        seen.append((list(c.target_cm), pose[0]))
        seen.append(((yield 'point', dict(forward=.6, left=0.), 2.), c.mode))
    World(c, pose, script()).run()
    base, (target, now), (passed, mode) = seen
    assert target[0] == pytest.approx(base+500, abs=11) and target[1] == pytest.approx(-100, abs=1) and now > base+180
    assert passed['review_reason'] == 'arrived' and mode == 'hold'


def test_paused_mode_waits_for_the_agent_in_every_arm(tmp_path, monkeypatch):
    for mode, expected in (('paused_async_guard', 100), ('paused', 100)):
        (tmp_path/mode).mkdir()
        c, pose = make(tmp_path/mode, monkeypatch, mode)
        times = []

        def script():
            yield 'get_pose', {}, 30.
            times.append(c.steps)
            yield 'point', dict(forward=30., left=0., review_after_s=10.)
            times.append(c.steps)
        World(c, pose, script()).run()
        assert times == [0, expected]


def test_guard_stops_only_when_all_blocked_and_resumes_by_itself(tmp_path, monkeypatch):
    c, pose = make(tmp_path, monkeypatch, 'paused_async_guard')
    out = []

    def script():
        r = yield 'point', dict(forward=14., left=0.)
        out.append((r, c.mode, c.steps, pose[0]))
        r = yield 'continue', {}                     # wait it out: the wall vanishes
        out.append((r, c.mode, c.steps, pose[0]))
    World(c, pose, script()).run(depth=lambda p: ALL_BLOCKED if 5 <= c.steps < 15 else FAR)
    (r, mode, step, x), (later, mode2, _, x2) = out
    assert r['review_reason'] == 'proximity_guard' and mode == 'guard_hold' and step < 9 and r['mode'] == 'stopped_by_guard'
    assert r['center_clear_m'] < 1.5 and x < 100
    assert any(e['event'] == 'guard_cleared' for e in later['events']) and x2 > x+50


def test_a_repeated_blocked_command_waits_with_time_passing_instead_of_looping(tmp_path, monkeypatch):
    c, pose = make(tmp_path, monkeypatch, 'paused_async_guard')
    out = []

    def script():
        r = yield 'point', dict(forward=14., left=0.)
        out.append((r['review_reason'], c.steps))
        for _ in range(3):
            r = yield 'point', dict(forward=14., left=0.)
            out.append((r['review_reason'], c.steps))
    World(c, pose, script()).run(depth=lambda p: ALL_BLOCKED if c.steps >= 5 else FAR)
    (first, at), *rest = out
    assert first == 'proximity_guard'
    assert all(reason != 'proximity_guard' or step > at for reason, step in rest)
    assert [step for _, step in rest] == sorted(set(step for _, step in rest)) and rest[-1][1] > at+20


def test_person_ahead_is_passed_without_waiting_for_the_agent(tmp_path, monkeypatch):
    c, pose = make(tmp_path, monkeypatch, 'realtime_async_guard')

    def script():
        r = yield 'point', dict(forward=14., left=0., review_after_s=1.5)
        assert r['review_reason'] == 'period' and r['displacement_xy_m'] > 1.
    World(c, pose, script()).run(depth=lambda p: person_depth(1.) if 3 <= c.steps < 12 else FAR)
    assert c.shield.stats['dwa']+c.shield.stats['reselected'] >= 5 and not c.shield.stats['blocked']


def test_commands_older_than_the_stop_are_refused_with_a_fresh_view(tmp_path, monkeypatch):
    c, pose = make(tmp_path, monkeypatch, 'realtime_async_guard')
    out = []

    def script():
        yield 'point', dict(forward=14., left=0., review_after_s=.5)
        out.append((yield 'point', dict(forward=8., left=0.), 2.))   # thought for 2 s; the guard fired meanwhile
        out.append((yield 'step', dict(actions=[2]), 1.))            # based on the refused view: accepted
    World(c, pose, script()).run(depth=lambda p: ALL_BLOCKED if c.steps >= 15 else FAR)
    assert 'refused' in out[0] and out[0]['images'] == 1 and 'left_clear_m' in out[0] and out[0]['public_steps_executed'] == 0
    assert 'refused' not in out[1] and out[1]['executed'] == 1


def test_braking_is_never_refused_and_a_forward_step_passes_the_guard(tmp_path, monkeypatch):
    c, pose = make(tmp_path, monkeypatch, 'realtime_async_guard')
    out = []

    def script():
        yield 'point', dict(forward=14., left=0., review_after_s=.5)
        out.append((yield 'step', dict(actions=[4]), 2.))             # a wait from before the stop still brakes
        out.append((yield 'step', dict(actions=[1, 1]), .1))          # forward into the wall: refused by the guard
    World(c, pose, script()).run(depth=lambda p: ALL_BLOCKED if c.steps >= 15 else FAR)
    assert c.authority_epoch >= 1 and 'refused' not in out[0] and out[0]['executed'] == 1
    assert 'forward blocked' in out[1]['refused'] and out[1]['executed'] == 0


def test_a_static_wall_never_stops_the_guarded_robot(tmp_path, monkeypatch):
    c, pose = make(tmp_path, monkeypatch, 'paused_async_guard', detect_motion=True)

    def script():
        r = yield 'point', dict(forward=14., left=0., review_after_s=2.)
        assert r['review_reason'] == 'period'
    World(c, pose, script()).run(depth=lambda p: ALL_BLOCKED if c.steps >= 5 else FAR)
    assert not c.shield.stats['blocked'] and not c.shield.stats['dwa']


def test_guard_never_acts_in_the_other_arms(tmp_path, monkeypatch):
    c, pose = make(tmp_path, monkeypatch, 'realtime_async')

    def script():
        r = yield 'point', dict(forward=14., left=0., review_after_s=1.5)
        assert r['review_reason'] == 'period'
    World(c, pose, script()).run(depth=lambda p: ALL_BLOCKED)
    assert c.shield is None and not any('guard' in e['event'] for e in c.events)


@pytest.mark.parametrize('mode,checks', [('paused_async_guard', 1), ('realtime_async', 1), ('realtime_sync', 1)])
def test_first_vln_stop_is_checked_once_in_every_arm(tmp_path, monkeypatch, mode, checks):
    c, pose = make(tmp_path, monkeypatch, mode, 'vln')
    seen = []

    def script():
        r = yield 'step', dict(actions=[1, 0])
        seen.append((c.over, r.get('stop_check'), r['images']))
        if not c.over:
            yield 'step', dict(actions=[0])
    World(c, pose, script()).run()
    assert c.over and c.stopped and [bool(s[1]) for s in seen] == [bool(checks)]
    if checks:
        assert not seen[0][0] and seen[0][2] == 1


def test_stop_ends_at_budget_only_when_confirmed(tmp_path, monkeypatch):
    c, pose = make(tmp_path, monkeypatch, 'realtime_sync', 'vln', max_steps=3)

    def script():
        yield 'step', dict(actions=[1, 0])
    World(c, pose, script()).run()
    assert c.over and not c.stopped       # an unchecked first STOP left pending at the budget does not count


def test_empty_trajectory_returns_control(tmp_path, monkeypatch):
    c, pose = make(tmp_path, monkeypatch, 'realtime_sync')
    c.local.wait_for_pending_plan = lambda *a, **k: False
    out = []

    def script():
        r = yield 'point', dict(forward=3., left=0.)
        out.append(r['review_reason'])
    World(c, pose, script()).run()
    assert out == ['no_trajectory'] and c.mode == 'hold' and c.target_cm is None


def test_mcp_clock_charges_successful_time_only(tmp_path):
    import time
    from rac_harness.agent_mcp import AgentClock
    clock = AgentClock(tmp_path/'ledger.jsonl')
    assert clock.timing() is None
    clock.saw(dict(content=[dict(type='text', text=json.dumps(dict(sim_time_s=3.2)))]))
    now = time.time()
    clock.received = now-20.
    rows = [('a', now-19, now-9, None), ('b', now-6, now-1, dict(output_tokens=1))]
    (tmp_path/'ledger.jsonl').write_text('\n'.join(json.dumps(x) for k, a, b, u in rows for x in (
        dict(event='request_started', is_inference=True, attempt_id=k, wall_ns=int(a*1e9)),
        dict(event='request_finished', attempt_id=k, wall_ns=int(b*1e9), usage=u))))
    t = clock.timing()
    assert t['base_sim_s'] == 3.2 and t['think_s'] == pytest.approx(7., abs=.1) and t['excluded_s'] == pytest.approx(13., abs=.1)


def test_a_command_from_before_a_guard_stop_stays_refused_after_the_way_clears(tmp_path, monkeypatch):
    c, pose = make(tmp_path, monkeypatch, 'realtime_async_guard')
    out = []

    def script():
        yield 'point', dict(forward=14., left=0., review_after_s=.5)
        out.append((yield 'point', dict(forward=8., left=0.), 4.))   # the stop came and went while thinking
        out.append((yield 'point', dict(forward=8., left=0.), .1))
    World(c, pose, script()).run(depth=lambda p: ALL_BLOCKED if 15 <= c.steps < 25 else FAR)
    assert 'refused' in out[0] and c.authority_epoch == 1 and 'refused' not in out[1]


@pytest.mark.parametrize('mode', ['paused', 'realtime_sync', 'realtime_async', 'realtime_async_guard'])
def test_driving_without_getting_nearer_returns_no_progress_in_every_arm(tmp_path, monkeypatch, mode):
    c, pose = make(tmp_path, monkeypatch, mode)
    out = []

    def script():
        out.append((yield 'point', dict(forward=-6., left=0., review_after_s=30.)))   # FLUX here only drives away
    World(c, pose, script()).run()
    assert out[0]['review_reason'] == 'no_progress' and 95 <= c.steps <= 110


def test_step_states_action_durations_and_an_over_long_batch_says_what_fits(tmp_path, monkeypatch):
    desc = next(t['description'] for t in tools('pointgoal', 'realtime_async') if t['name'] == 'step')
    assert '1 forward 0.3 s, 2 left 0.6 s, 3 right 0.6 s, 4 wait 0.5 s' in desc and 'at most 3 forwards, 1 turn or 2 waits' in desc
    c, pose = make(tmp_path, monkeypatch, 'realtime_async')
    got = []

    def script():
        got.append((yield 'step', dict(actions=[2, 2])))
        got.append((yield 'step', dict(actions=[1, 1, 1])))
    World(c, pose, script()).run()
    assert got[0]['error'] and 'takes 1.2 s (0.6 + 0.6)' in got[0]['text'] and 'nothing was executed' in got[0]['text']
    assert not got[1]['error'] and got[1]['public_steps_executed'] == 9


def test_city_daylight_is_frozen_at_noon_and_a_moving_sun_fails_the_run(tmp_path):
    from types import SimpleNamespace
    from rac_harness.agent_realtime import RealtimeController
    from rac_harness.metric_contract import InfrastructureFailure
    state = dict(position=300., PlayRate=1., Length=1440., sun='-40 10 0')

    def request(command):
        words = command.split()
        if command.startswith('vreflect') and words[2] == 'get':
            return json.dumps(dict(value=state[words[3].split('.')[-1]]))
        if command.startswith('vreflect') and words[2] == 'set':
            state[words[3].split('.')[-1]] = float(words[4])
        if command.startswith('vget /object/DirectionalLight_0/rotation'):
            return state['sun']
        return 'ok'
    c = RealtimeController.__new__(RealtimeController)
    c.rig = SimpleNamespace(sim=SimpleNamespace(api=SimpleNamespace(client=SimpleNamespace(request=request))))
    c.episode, c.lighting, c.steps, c.trace_path = dict(map_id='ModularVictorianCity'), None, 0, tmp_path/'trace.jsonl'
    c._city_light()
    assert state['position'] == 720. and state['PlayRate'] == 0. and c.lighting['policy'] == 'city_sky_sphere_timeline_fixed_1200_v1'
    c.steps = 1
    c._city_light()
    c.steps, state['sun'] = 50, '-41 10 0'
    with pytest.raises(InfrastructureFailure):
        c._city_light()


def test_low_route_asks_for_the_next_segment_only_where_thinking_overlaps_driving(tmp_path, monkeypatch):
    for mode in ('realtime_async', 'realtime_sync', 'paused'):
        (tmp_path/mode).mkdir()
        c, pose = make(tmp_path/mode, monkeypatch, mode, max_steps=600)
        got, marks = [], []

        def script():
            got.append((yield 'point', dict(waypoints=[[6., 0.], [12., 0.]]), 3.))
            marks.append((c.mode, len(c.resets), pose[0]/100.))
            got.append((yield 'point', dict(waypoints=[[10., 0.]], mode='append'), 3.))
            got.append((yield 'continue', dict(), 3.))
        World(c, pose, script()).run(steps=600)
        if mode != 'realtime_async':                                   # deciding at the end of the route costs nothing more
            assert got[0]['review_reason'] == 'arrived' and abs(marks[0][2]-12.) < 1. and marks[0][1] == 1
            continue
        low = got[0]                                                   # 3 s decisions: asks with about 4 s left
        assert low['review_reason'] == 'route_low' and 3. < low['remaining_s'] <= 4.1 and low['need_next_segment']
        assert 'mode "append"' in low['next_step']
        assert low['pending_forward_left_m'] == [] and marks[0][0] == 'flux'      # the first waypoint was passed
        assert got[1]['review_reason'] == 'route_low' and got[2]['review_reason'] == 'arrived' and c.mode == 'hold'
        assert marks[0][1] == len(c.resets) == 1                       # passing and appending kept the running plan


def test_route_low_never_returns_the_same_view(tmp_path, monkeypatch):
    c, pose = make(tmp_path, monkeypatch, 'realtime_async')
    got = []

    def script():
        got.append((yield 'get_pose', {}, 5.))
        got.append((yield 'point', dict(waypoints=[[3., 0.]]), 5.))  # shorter than a decision: low at once
    World(c, pose, script()).run()
    assert got[1]['review_reason'] == 'route_low' and got[1]['public_steps_executed'] >= 10 and got[1]['images'] == 1


def test_the_route_buffer_is_finite_and_never_drives_on_by_itself(tmp_path, monkeypatch):
    c, pose = make(tmp_path, monkeypatch, 'realtime_async')
    got = []

    def script():
        got.append((yield 'point', dict(waypoints=[[20., 0.], [30., 0.], [40., 0.]], review_after_s=.2)))
        got.append((yield 'point', dict(waypoints=[[5., 0.]], mode='append', review_after_s=.2)))
        got.append((yield 'point', dict(waypoints=[[1., 0.], [2., 0.], [3., 0.], [4., 0.]])))
        got.append((yield 'point', dict(waypoints=[[3., 0.]])))
    World(c, pose, script()).run()
    assert got[0]['review_reason'] == 'period' and got[1]['error'] and 'at most 2 more' in got[1]['text']
    assert got[2]['error'] and got[3]['review_reason'] in ('route_low', 'arrived')


def test_turning_on_the_spot_does_not_pass_a_waypoint(tmp_path, monkeypatch):
    c, pose = make(tmp_path, monkeypatch, 'realtime_async')
    c.pose = [0., 0., 32., 0., 0., 0.]
    c.target_cm, c.target_kind, c.segment_from = [300., 0., 32.], 'waypoint', [0., 0.]
    for heading in (0., 60., 120., 180.):
        c.pose[4] = heading
        assert not c._passed()
    c.pose[:2] = [310., 40.]
    assert c._passed()
    c.pose[:2] = [310., 400.]                                          # far off the line: not this waypoint
    assert not c._passed()


def test_the_first_decision_is_timed_from_the_agent_start(tmp_path, monkeypatch):
    c, pose = make(tmp_path, monkeypatch, 'realtime_async')

    def script():
        yield 'get_pose', {}
    World(c, pose, script()).run()
    state = json.loads((c.directory/'initial_state.json').read_text())
    assert state['pointgoal_forward_left_m'] == [50., 0.] and state['observation_id'] == 'obs_000000'
    c, pose = make(tmp_path/'untimed', monkeypatch, 'realtime_async') if (tmp_path/'untimed').mkdir() is None else None
    c.agent_start, c.last_delivery = time.monotonic()-2., (0., time.monotonic())
    c._ingest(Request('get_pose', {}))
    assert c.requests[-1]['effective'] >= 2.


def test_async_navigate_without_a_review_reports_every_four_seconds(tmp_path, monkeypatch):
    c, pose = make(tmp_path, monkeypatch, 'realtime_async', goal=(5000, 0, 32))
    got = []

    def script():
        got.append((yield 'navigate', dict()))
    World(c, pose, script()).run()
    assert got[0]['review_reason'] == 'period' and got[0]['public_steps_executed'] == 40


def test_a_reply_from_the_tick_of_a_guard_stop_is_not_stale(tmp_path, monkeypatch):
    c, pose = make(tmp_path, monkeypatch, 'realtime_async_guard')
    c.epochs, c.authority_epoch = [(0., 0), (27.4000014, 1)], 1
    c.call_base_s = 27.4                       # the reply reports its time to 0.01 s
    assert not c._stale()
    c.call_base_s = 27.3
    assert c._stale()


def test_control_cycles_exclude_waiting_for_the_agent(tmp_path, monkeypatch):
    c, pose = make(tmp_path, monkeypatch, 'realtime_async_guard')

    def script():
        yield 'point', dict(waypoints=[[6., 0.]]), 1.5
    World(c, pose, script()).run(steps=60)
    rows = [json.loads(x) for x in (c.directory/'control_cycle.jsonl').read_text().splitlines()]
    assert rows and max(r['obs_age_ms'] for r in rows) < 500 and {r['mode'] for r in rows} >= {'hold', 'flux'}
    assert any(r.get('hold_reason') == 'start' for r in rows)
