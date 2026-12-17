import json
import math
import os
from pathlib import Path
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from rac_harness import agent_flux
from rac_harness.agent_adapter import build_controller, configuration
from rac_harness.agent_async import AsyncFluxAgentController, climbable_profile, waypoint_world
from rac_harness.agent_bridge import Request, tools
from rac_harness.agent_session import briefing
from rac_harness.baseline_contracts import goal_world_to_forward_left
from rac_harness.pointgoal_link import passive_command, query


def settings():
    return dict(task_type='pointgoal', execution='flux_async', harness='local_pointgoal',
        model='gpt-6.2-sol', reasoning_effort='medium', command=passive_command(), timeout_s=30,
        sensors=dict(observation_dt_s=.1, views=[dict(name='front', width=640, height=360,
            hfov_deg=90, yaw_deg=0, pitch_deg=0, depth=True)]))


def test_async_configuration_and_briefing(tmp_path):
    path = tmp_path/'config.json'
    path.write_text(json.dumps(settings()))
    assert configuration(SimpleNamespace(agent_config=path))['execution'] == 'flux_async'
    path.write_text(json.dumps(dict(settings(), system2_period_sim_s=4)))
    with pytest.raises(ValueError, match='no fixed'):
        configuration(SimpleNamespace(agent_config=path))
    prompt = briefing('pointgoal', '', 2023, execution='flux_async', local=True, radius_cm=32)
    assert 'does not wait for you' in prompt and 'getpointgoal' not in prompt
    assert all(t['name']+'(' in prompt for t in tools('pointgoal', 'flux_async', True))


def test_waypoint_frame_matches_goal_conversion():
    pose = [100., -50., 30., 0., 37., 0.]
    world = waypoint_world(pose, 3., -1.5)
    assert np.allclose(goal_world_to_forward_left(pose, world), [3., -1.5], atol=1e-4)


def _frame(depth):
    k = [[320., 0., 319.5], [0., 320., 179.5], [0., 0., 1.]]
    return dict(depth_m=depth, camera_pose_cm_deg=[0, 0, 50, 0, 0, 0], pose_cm_deg=[0, 0, 0, 0, 0, 0],
                camera_intrinsics=k)


def _scene(height_of, column=320):
    """Z-depth along one image column for a surface height (robot frame, metres) over forward run."""
    from rac_harness.geometry.pointgoal import camera_to_robot
    frame = _frame(None)
    transform = camera_to_robot(frame['camera_pose_cm_deg'], frame['pose_cm_deg'])
    inverse = np.linalg.inv(np.asarray(frame['camera_intrinsics']))
    depth = np.full((360, 640), 39.)
    for row in range(360):
        ray = transform[:3, :3] @ (inverse @ [column, row, 1.])
        for z in np.linspace(.05, 39, 8000):
            point = ray*z+transform[:3, 3]
            if point[2] <= height_of(np.linalg.norm(point[:2])):
                depth[row] = z
                break
    return depth


def test_climbable_profile_accepts_stairs_and_rejects_a_ledge():
    ground = -.32
    stairs = _scene(lambda d: ground+(0. if d < 2 else min(1.2, .17*math.floor((d-2)/.28+1))))
    ledge = _scene(lambda d: ground+(0. if d < 2 else .5))
    for depth, expected in ((stairs, True), (ledge, False)):
        frame = _frame(depth)
        row = next(r for r in range(359, 185, -1) if depth[r, 320] > 2.6)
        assert climbable_profile([320, row], frame, step_m=.35, slope_deg=44.7) is expected


def test_async_timeline_events_and_blocking_turn(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv('PYTHONPATH', str(root)+os.pathsep+os.environ.get('PYTHONPATH', ''))
    monkeypatch.setattr(agent_flux, 'FluxClient', lambda args: SimpleNamespace(close=lambda: None))
    path = tmp_path/'config.json'
    path.write_text(json.dumps(settings()))
    geom = dict(collision_geometry=dict(radius_cm=32, half_height_cm=32,
        movement_settings=dict(MaxStepHeight=35, WalkableFloorAngle=44.7)))
    config = dict(keyboard_control={}, episode=dict(max_steps=400),
                  robot=dict(proxy_camera=dict(runtime_calibration=dict(proxy_geometry=geom))))
    c = build_controller(config, dict(robot=dict(goal=[5000, 0, 0])), SimpleNamespace(agent_config=path),
                         tmp_path/'logs/trace.jsonl')
    assert isinstance(c, AsyncFluxAgentController)
    flux_calls = []
    c.local = SimpleNamespace(wants_rgb_context=True, invalidate_plan_for_new_goal=lambda: None,
        set_observation_time=lambda t: None, update_context=lambda *a, **k: flux_calls.append(a[3]),
        wait_for_pending_plan=lambda *a: None, get_action=lambda obs: ((0., 100.), 0, 0), stop=lambda: None,
        start=lambda: None)
    c.rig = SimpleNamespace(capture=lambda: {'front': dict(rgb=np.zeros((360, 640, 3), np.uint8),
        depth_m=np.ones((360, 640)), intrinsic=[], geometry={}, capture={})})
    c.recorder = SimpleNamespace(log_event=lambda event: None)
    session = tmp_path/'logs/agent_session'
    replies = []

    def agent():
        until = time.monotonic()+10
        while not (session/'local_link/endpoint.json').exists():
            assert time.monotonic() < until
            time.sleep(.02)
        base = [0.]

        def call(tool, think=0., **args):
            result = query(session, dict(name=tool, arguments=args, timing=dict(think_s=think, base_sim_s=base[0])))
            text = [json.loads(i['text']) for i in result['content'] if i['type'] == 'text' and i['text'].startswith('{')]
            status = {k: v for t in text for k, v in t.items()}
            base[0] = status['sim_time_s']
            replies.append((tool, status, result.get('isError', False)))
            return status
        first = call('status')
        assert first['sim_time_s'] == 0 and first['mode'] == 'flux' and first['target'] == 'goal'
        assert call('navigate', think=.5)['sim_time_s'] == pytest.approx(.5)
        woke = call('wait', max_s=1., until=['arrived'])
        assert woke['woke'] == 'timeout' and woke['sim_time_s'] == pytest.approx(1.5)
        turned = call('turn', think=.2, degrees=30)
        assert turned['motion'] == 'done' and turned['motion_s'] == pytest.approx(1.2) and turned['mode'] == 'flux'
        assert call('goto', forward=1., left=0., then='goal')['target'] == 'waypoint'
        arrived = call('wait', max_s=5.)
        assert arrived['woke'] == 'arrived' and arrived['mode'] == 'flux' and arrived['target'] == 'goal'
        backed = call('backward', meters=.5)
        assert backed['motion'] == 'done' and backed['mode'] == 'flux'
        assert call('turn', degrees=7)['mode'] == 'flux'
        assert call('hold')['mode'] == 'hold'
        assert call('stop', think=.3)['episode_over']

    with ThreadPoolExecutor(1) as pool:
        task = pool.submit(agent)
        pose = [0., 0., 32., 0., 0., 0.]
        try:
            c.start()
            c.transport_s = 0.
            c.set_initial_pose(pose)
            started = time.monotonic()
            while not c.over:
                action = c.get_action(None)
                (turn, forward), _, _ = action
                pose[4] += turn and math.copysign(2.5, -turn)
                pose[0] += forward*.1*math.cos(math.radians(pose[4]))
                pose[1] += forward*.1*math.sin(math.radians(pose[4]))
                c.set_observation_time((c.steps+1)*.1)
                c.set_contact_sample(dict(valid=True, hit=False))
                c.update_context(np.ones((360, 640))*100, list(pose), [], c.steps, rgb_bgr=np.zeros((360, 640, 3), np.uint8))
                c.wait_for_pending_plan(c.steps, pose)
                assert c.timestamp <= time.monotonic()-started+.5
            task.result(timeout=10)
            late = Request('status', {})  # sent before the agent saw episode_over
            c.bridge.requests.put(late)
        finally:
            closing = time.monotonic()
            c.stop()
            assert time.monotonic()-closing < 10
    assert json.loads(late.result['content'][0]['text'])['episode_over']
    calls = [json.loads(l) for l in (tmp_path/'logs/trace.jsonl').read_text().splitlines()]
    executed = [r for r in calls if r['event'] == 'agent_call']
    assert [r['name'] for r in executed] == ['status', 'navigate', 'wait', 'turn', 'goto', 'wait', 'backward', 'turn', 'hold', 'stop']
    assert all(r['late_s'] <= .06 for r in executed[1:])
    assert any(r[2] for r in replies if r[0] == 'turn')
    assert flux_calls


def test_height_map_routes_through_gaps_and_up_stairs_but_not_ledges():
    from rac_harness.agent_map import HeightMap
    m = HeightMap([0, 0, 32, 0, 0, 0], size_m=40.)
    ground = 0.

    def area(x0, x1, y0, y1, low, high=None):
        i0, j0 = m.cell_of([x0, y0]); i1, j1 = m.cell_of([x1, y1])
        m.zmin[i0:i1+1, j0:j1+1] = low
        m.zmax[i0:i1+1, j0:j1+1] = low if high is None else high
    area(-2, 12, -6, 6, ground)
    area(5, 5.4, -6, 6, ground, 1.)                 # wall across the way
    area(5, 5.4, 3, 4.5, ground)                    # with a 1.5 m gap on the left
    start, goal = [0, 0, 32, 0, 0, 0], [1000, 0, 0]
    plan = m.plan(start, goal)
    assert plan['reachable'] and plan['length_m'] > 10.5
    assert max(p[1] for p in plan['path_world_m']) > 3
    clear = m.clearance(start)
    assert 4 <= clear['ahead_m'] <= 5.2
    for k in range(6):                              # 0.17 m stairs beyond the wall
        area(9+k*.3, 9+k*.3+.29, -6, 6, ground+.17*(k+1))
    assert m.plan(start, [1060, 0, 0])['reachable']
    area(9, 12, -6, 6, ground+.6)                   # a 0.6 m ledge instead
    assert not m.plan(start, [1060, 0, 0])['reachable']
    toward = m.plan(start, toward_cm=[3000, 0, 0])
    assert not toward['reachable'] and toward['length_m'] > 1 and len(toward['frontiers_world_m']) >= 2
    picture, scale = m.render(start, goal, path_world_m=plan['path_world_m'])
    assert picture.size == (512, 512) and scale['half_width_m'] >= 10


@pytest.mark.parametrize('yaw,dx,goal_x,expected', [(0, 1, 50, True), (0, 1, -50, False), (90, 1, 0, True), (30, -1, 50, False)])
def test_auto_arrival_only_carries_on_when_goal_is_ahead_of_travel(yaw, dx, goal_x, expected):
    from rac_harness.agent_odometry import OdometryTrace
    c = object.__new__(AsyncFluxAgentController)
    c.odometry = OdometryTrace()
    start = [0., 0., 0., 0., float(yaw), 0.]
    c.odometry.append(start, 0., 0)
    a = math.radians(yaw)
    end = [100*dx*math.cos(a), 100*dx*math.sin(a), 0., 0., 50., 0.]   # heading changed on purpose
    c.odometry.append(end, 1., 10)
    c.pose, c.target_step = end, 0
    goal = [end[0]+100*goal_x*math.cos(a), end[1]+100*goal_x*math.sin(a), 0.]
    if yaw == 90:
        goal = [end[0], end[1]+5000, 0.]
    c.episode = dict(robot=dict(goal=goal))
    assert c._goal_ahead_of_travel() is expected


def test_queued_waypoint_starts_on_arrival_and_is_cleared_by_goto():
    from rac_harness.agent_odometry import OdometryTrace
    c = object.__new__(AsyncFluxAgentController)
    c.pose = [0., 0., 0., 0., 0., 0.]
    c.steps, c.timestamp = 0, 0.
    c.mode, c.target_kind, c.motion_request = 'hold', None, None
    c.route, c.queued_waypoints = deque(), deque()
    c.events, c.reported = [], 0
    c.hit_history, c.contact, c.over = deque(maxlen=4), False, False
    c._log = lambda *_: None
    c.config = dict(episode=dict(max_steps=100))
    c.episode = dict(robot=dict(goal=[1000., 0., 0.]))
    c.odometry = OdometryTrace()
    c.odometry.append(c.pose, c.timestamp, c.steps)

    assert c._set_target('goto', dict(forward=1., left=0., then='hold', queue=True)) == dict(accepted='goto')
    c.prime_needed = False
    assert c._set_target('goto', dict(forward=3., left=0., then='goal', queue=True))['queued'] == 1
    assert c._set_target('goto', dict(forward=5., left=0., queue=True))['queued'] == 2
    assert c.target_cm == [100., 0., 0.] and c.after_route == 'hold' and not c.prime_needed
    assert c._status()['queued_waypoints'] == 2

    c.steps, c.timestamp = 10, 1.
    c.pose = [100., 0., 0., 0., 0., 0.]
    c.odometry.append(c.pose, c.timestamp, c.steps)
    c._detect_events()
    assert c.target_cm == [300., 0., 0.] and c.target_step == 10 and c.after_route == 'goal'
    assert c.mode == 'flux' and c.prime_needed
    status = c._status()
    assert status['queued_waypoints'] == 1
    assert status['events'] == [dict(event='arrived', sim_time_s=1., next='queued')]

    c._set_target('goto', dict(forward=2., left=1.))
    assert c.target_cm == [300., -100., 0.]
    assert 'queued_waypoints' not in c._status()
