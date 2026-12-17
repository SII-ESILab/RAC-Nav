import json
import math
from io import BytesIO
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from urllib.request import Request, urlopen

import numpy as np
import pytest
from PIL import Image

from rac_harness.agent_actions import DT_S, Primitives, validate_actions
from rac_harness.agent_adapter import AgentController
from rac_harness.agent_bridge import AgentBridge, Request as ToolRequest, text_result, tools
from rac_harness.agent_mcp import dispatch
from rac_harness.agent_session import AgentProcess, briefing, codex_usage, episode_usage
from rac_harness.native_sensors import NativeSensorRig, intrinsic, validate_sensors


def sensors():
    return dict(observation_dt_s=.1, views=[dict(name='front', width=96, height=64,
        hfov_deg=90., yaw_deg=0., pitch_deg=0., depth=False)])


def test_claude_episode_usage_counts_cache_once_and_separates_estimated_cost(tmp_path):
    path = tmp_path/'events.jsonl'
    counts = dict(input_tokens=11, output_tokens=4, cache_read_input_tokens=8, cache_creation_input_tokens=3)
    path.write_text('\n'.join(json.dumps(row) for row in (
        dict(type='assistant', usage=counts), dict(type='result', usage=counts, total_cost_usd=.02))))
    result = episode_usage(path)
    assert result['usage'] == dict(input_tokens=22,output_tokens=4,cached_input_tokens=8,cache_write_tokens=3)
    assert result['cli_estimated_cost_usd'] == .02 and result['billed_cost_usd'] is None
    assert result['provider_request_count'] is None
    del counts['cache_read_input_tokens']
    path.write_text(json.dumps(dict(type='result',usage=counts)))
    assert episode_usage(path)['status'] == 'partial'
    ledger = path.with_name('provider_requests.jsonl')
    rows = [dict(attempt_id='a',event='request_started',is_inference=True),
            dict(attempt_id='a',event='request_finished',is_inference=True,usage={'output_tokens':4}),
            dict(attempt_id='b',event='request_started',is_inference=True),
            dict(attempt_id='c',event='request_started',is_inference=False)]
    ledger.write_text('\n'.join(map(json.dumps, rows)))
    result = episode_usage(path)
    assert (result['provider_request_count'],result['provider_calls_without_receipt'],
            result['provider_usage_status']) == (2,1,'partial')


@pytest.mark.parametrize('bad', [[], [True], [5], [0, 1], [0, 0], [1]*6, '1'])
def test_invalid_action_chunks(bad):
    with pytest.raises(ValueError):
        validate_actions(bad)


def test_primitives_use_real_ticks_and_calibrated_turn_sign():
    p = Primitives(2., 1.)
    assert p.v == 1.0
    assert Primitives(.4, 1.).v == .4
    for action, seconds in [(1, .3), (2, .6), (3, .6), (4, .5)]:
        p.start(action)
        commands = []
        while p.remaining_ticks:
            commands.append(p.command()[0])
            p.executed_tick()
        assert len(commands)*DT_S == pytest.approx(seconds)
        distance = sum(x[1]/100.*DT_S for x in commands)
        yaw_deg = sum(math.radians(x[0])*200.*DT_S for x in commands)
        assert distance == pytest.approx(.25 if action == 1 else 0.)
        assert yaw_deg == pytest.approx(-15 if action == 2 else 15 if action == 3 else 0.)
    p.start(0)
    assert p.remaining_ticks == 0
    with pytest.raises(RuntimeError):
        p.command()


class CameraClient:
    def __init__(self):
        self.values = dict(size='640 360', rotation='-10 170 0', fov='90')
        self.requests = []
    def request(self, command, **kwargs):
        self.requests.append(command)
        if command == 'vget /action/game/is_paused':
            return 'true'
        if command.endswith('/location'):
            return '0 0 100'
        action, path, *value = command.split()
        key = path.rsplit('/', 1)[-1]
        if action == 'vset':
            self.values[key] = ' '.join(value)
            return 'ok'
        if key == 'depth':
            w, h = map(int, self.values['size'].split())
            data = BytesIO()
            np.save(data, np.full((h, w), 250., dtype=np.float32))
            return data.getvalue()
        return self.values[key]


def test_native_views_restore_geometry_and_use_original_depth(monkeypatch):
    from rac_harness import runtime_setup
    from rac_navbench.vln import rgb_backends
    monkeypatch.setattr(runtime_setup, 'setup_world_time', lambda sim: 3.)
    client = CameraClient()
    original = dict(client.values)
    taken = []
    def rgb(client, camera, **kwargs):
        taken.append((kwargs, dict(client.values)))
        w, h = kwargs['size']
        return np.full((h, w, 3), 127, np.uint8), {'backend':'fixture'}
    monkeypatch.setattr(rgb_backends, 'transient_mvrc_rgb', rgb)
    spec = sensors()
    spec['views'][0].update(yaw_deg=90, pitch_deg=5, depth=True)
    sim = SimpleNamespace(api=SimpleNamespace(client=client), robot_cam_id=1, robot_name='robot')
    rig = NativeSensorRig(sim, {'sensors':{'rgb_capture_profile':rgb_backends.RELEASE_RGB_PROFILE}}, spec)
    result = rig.capture()['front']
    assert result['rgb'].shape == (64, 96, 3)
    assert np.all(result['depth_m'] == 2.5)
    assert result['intrinsic'][0][0] == pytest.approx(48.)
    assert taken[0][1]['rotation'].split()[:2] == ['-5.000000000', '260.000000000']
    assert client.values == {'size':'640 360', 'rotation':'-10.000000000 170.000000000 0.000000000', 'fov':'90.000000000'}
    def fail(*args, **kwargs):
        raise RuntimeError('camera failure')
    monkeypatch.setattr(rgb_backends, 'transient_mvrc_rgb', fail)
    with pytest.raises(RuntimeError, match='camera failure'):
        rig.capture()
    assert [float(x) for x in client.values['rotation'].split()] == [float(x) for x in original['rotation'].split()]


def test_sensor_validation_and_k():
    spec = sensors()
    assert validate_sensors(spec) is spec
    assert intrinsic(spec['views'][0])[1][2] == 31.5
    spec['views'][0]['hfov_deg'] = float('nan')
    with pytest.raises(ValueError):
        validate_sensors(spec)


def test_fixed_rgb_reuses_calibration_and_falls_back_on_mismatch(monkeypatch):
    from rac_harness import runtime_setup
    from rac_navbench.vln import rgb_backends
    monkeypatch.setattr(runtime_setup, 'setup_world_time', lambda sim: 3.)
    monkeypatch.setattr(rgb_backends, 'transient_mvrc_rgb', lambda *args, **kwargs:
                        (np.zeros((360, 640, 3), np.uint8), {'backend': 'fixture'}))
    client = CameraClient()
    sim = SimpleNamespace(api=SimpleNamespace(client=client), robot_cam_id=1, robot_name='robot')
    config = {'sensors': {'rgb_capture_profile': rgb_backends.RELEASE_RGB_PROFILE}}
    spec = sensors()
    spec['views'][0].update(width=640, height=360, hfov_deg=90)
    fixed = NativeSensorRig(sim, config, spec, fixed_front=True)
    frame = fixed.capture()['front']
    assert frame['rgb'].shape == (360, 640, 3)
    assert not any(request.startswith('vset') for request in client.requests)

    client.values['size'] = '320 180'
    fixed.capture()
    assert 'vset /camera/1/size 640 360' in client.requests
    assert client.values['size'] == '320 180'


def test_fixed_rgb_batches_camera_state_and_still_checks_clock(monkeypatch):
    from rac_navbench.vln import rgb_backends
    monkeypatch.setattr(rgb_backends, 'transient_mvrc_rgb', lambda *args, **kwargs:
                        (np.zeros((360, 640, 3), np.uint8), {'backend':'fixture'}))

    class ClockCamera(CameraClient):
        def request(self, command, **kwargs):
            if 'GetTimeSeconds' in command:
                self.requests.append(command)
                return '{"ReturnValue":3.0}'
            return super().request(command, **kwargs)

    client = ClockCamera()
    calls = []
    def batch(commands, **kwargs):
        calls.append(commands)
        return [client.request(command).encode() for command in commands]
    sim = SimpleNamespace(api=SimpleNamespace(client=client, request_explicit_vbatch=batch),
                          robot_cam_id=1, robot_name='robot')
    spec = sensors()
    spec['views'][0].update(width=640, height=360, hfov_deg=90)
    rig = NativeSensorRig(sim, {'sensors':{'rgb_capture_profile':rgb_backends.RELEASE_RGB_PROFILE}},
                         spec, fixed_front=True)
    assert rig.capture()['front']['rgb'].shape == (360, 640, 3)
    assert len(calls) == 1 and len(calls[0]) == 5
    assert 'GetTimeSeconds' in client.requests[-1]
    assert not any(cmd.startswith('vset') for cmd in client.requests)


def test_human_history_uses_confirmed_frames_only(tmp_path):
    from collections import deque
    from rac_harness.agent_adapter import AgentController
    controller = AgentController.__new__(AgentController)
    calls = []

    def capture():
        calls.append(controller.steps)
        return {'front':dict(rgb=np.zeros((360,640,3), np.uint8), intrinsic=[], geometry={}, capture={})}

    controller.rig = SimpleNamespace(capture=capture)
    controller.human = controller.local_agent = True
    controller.directory, controller.trace_path = tmp_path, tmp_path/'trace.jsonl'
    controller.history_frames = deque(maxlen=9)
    controller.pose = [0]*6
    for step in (0, 6, 12, 18, 24):
        controller.steps, controller.timestamp, controller.observation = step, step*.1, None
        first = controller._requested_observation({'history':True})
        assert first == controller._requested_observation({'history':True})
        controller.steps += 5
        controller._history_tick()
    assert calls == [0,6,12,18,24]
    assert [item['text'].split('step ')[-1] for item in first['content']
            if item.get('text','').startswith('Earlier')] == ['6)', '12)', '18)']


def test_mcp_transport_filters_vln_tools_and_cancels_expired_requests():
    bridge = AgentBridge(.1, 'vln')
    try:
        names = {t['name'] for t in tools('vln')}
        assert names == {'observe', 'step'}
        with pytest.raises(ValueError, match='unavailable'):
            dispatch({'method':'tools/call','params':{'name':'getpointgoal'}}, bridge.url, bridge.token, 'vln', 1)
        def answer():
            bridge.requests.get(timeout=1).finish(text_result({'observation_id':'obs_0'}))
        worker = threading.Thread(target=answer)
        worker.start()
        result = dispatch({'method':'tools/call','params':{'name':'observe'}}, bridge.url, bridge.token, 'vln', 1)
        worker.join()
        assert 'obs_0' in result['content'][0]['text']
        request = Request(bridge.url, data=json.dumps({'name':'observe','arguments':{}}).encode(),
            headers={'Authorization':'Bearer '+bridge.token})
        with urlopen(request, timeout=1) as response:
            assert json.load(response)['isError']
        assert bridge.requests.get(timeout=1).cancelled.is_set()
    finally:
        bridge.close()


def test_agent_shutdown_answers_queued_and_late_pointgoal_queries(tmp_path):
    bridge = AgentBridge(10, 'pointgoal', 'paired_direct')
    child = """
import json
import os
from urllib.request import Request, urlopen

for _ in range(2):
    request = Request(os.environ['SOCIALNAV_AGENT_ENDPOINT'],
        data=b'{"name":"getpointgoal","arguments":{}}',
        headers={'Authorization': 'Bearer ' + os.environ['SOCIALNAV_AGENT_TOKEN']})
    with urlopen(request, timeout=5) as response:
        assert json.loads(json.load(response)['content'][0]['text']) == {'episode_over': True}
"""
    process = AgentProcess([sys.executable, '-c', child], tmp_path/'session', bridge, '')
    try:
        deadline = time.monotonic() + 5
        while bridge.requests.empty() and time.monotonic() < deadline:
            time.sleep(.01)
        assert not bridge.requests.empty()
    finally:
        try:
            process.close(grace_s=5)
        finally:
            bridge.close()
    assert process.process.returncode == 0


def test_stdio_mcp_recovers_after_bad_json(monkeypatch):
    import os
    env = dict(os.environ, SOCIALNAV_AGENT_ENDPOINT='http://127.0.0.1:1/tool',
        SOCIALNAV_AGENT_TOKEN='fixture', SOCIALNAV_AGENT_TASK='vln')
    requests = ['[', json.dumps({'id':1,'method':'initialize','params':{'protocolVersion':'2025-03-26'}}),
                json.dumps({'id':2,'method':'tools/list'})]
    result = subprocess.run([sys.executable, '-m', 'rac_harness.agent_mcp'],
        input='\n'.join(requests)+'\n', env=env, text=True, capture_output=True, timeout=10, check=True)
    rows = [json.loads(x) for x in result.stdout.splitlines()]
    assert rows[0]['error'] and rows[1]['result']['protocolVersion'] == '2025-03-26'
    assert {t['name'] for t in rows[2]['result']['tools']} == {'observe','step'}


def test_persistent_agent_chunks_wait_stop_and_private_inputs(tmp_path):
    worker = tmp_path/'worker.py'
    worker.write_text('''import json, os, sys
from urllib.request import Request, urlopen
assert not os.path.exists('metadata.json')
prompt = sys.stdin.read()
assert 'forward-facing sofa' in prompt and 'SECRET_GOAL' not in prompt
def call(name, arguments=None, *, expect_error=False):
    r = Request(os.environ['SOCIALNAV_AGENT_ENDPOINT'], data=json.dumps(dict(name=name, arguments=arguments or {})).encode(), headers={'Authorization':'Bearer '+os.environ['SOCIALNAV_AGENT_TOKEN']})
    with urlopen(r, timeout=5) as response:
        result = json.load(response)
    assert bool(result.get('isError')) == expect_error, result
    return result
obs = call('observe')
import base64, hashlib
images = [c for c in obs['content'] if c['type']=='image']
assert len(images)==2
print(json.dumps({'odometry_sha256':hashlib.sha256(base64.b64decode(images[1]['data'])).hexdigest()}),flush=True)
call('observe')
call('step', {'actions':[1,2,3,4]})
call('observe')
call('step', {'actions':[4]})
error = call('step', {'actions':[1]}, expect_error=True)
assert 'observe()' in error['content'][0]['text']
final_view = call('observe')
assert json.loads(final_view['content'][0]['text'])['public_step'] == 25
call('step', {'actions':[0]})
print(json.dumps({'type':'turn.completed','usage':{'input_tokens':100,'output_tokens':20,'cached_input_tokens':10}}), flush=True)
''')
    settings = dict(task_type='vln', model='fixture', harness='test_v1', timeout_s=5,
        command=[sys.executable,str(worker)], sensors=sensors())
    path = tmp_path/'agent.json'; path.write_text(json.dumps(settings))
    args = SimpleNamespace(agent_config=path, _agent_task={'instruction':'Go to the forward-facing sofa. Stop there.',
        'scene_category':'indoor', 'stop_context':'indoor', 'protocol_version':'vln_instruction_arrival_v2'})
    controller = AgentController({'keyboard_control':{}, 'episode':{'max_steps':100}, 'robot':{}},
        {'robot':{'goal':[9999,8888,7777]}, 'SECRET_GOAL':'never exposed'}, args, tmp_path/'logs/trace.jsonl')
    captures = []
    def capture():
        captures.append(controller.steps)
        return {'front':dict(rgb=np.zeros((64,96,3),np.uint8), intrinsic=intrinsic(sensors()['views'][0]),
                             geometry=sensors()['views'][0], capture={})}
    controller.rig = SimpleNamespace(capture=capture)
    events = []
    controller.recorder = SimpleNamespace(log_event=events.append)
    try:
        controller.set_initial_pose([0,0,100,0,0,0])
        while not controller.over:
            controller.get_action(None)
            controller.set_observation_time((controller.steps+1)*.1)
            controller.update_context(None, [0,0,100,0,0,0], [], controller.steps)
        assert controller.stopped and controller.steps == 25  # 3 + 6 + 6 + 5 + 5; STOP consumes zero ticks.
        assert captures == [0, 20, 25]
        assert len(events) == 1 and events[0]['public_step'] == 25
    finally:
        controller.stop()
    assert codex_usage(tmp_path/'logs/agent_session/agent_stdout.jsonl')['input_tokens'] == 100
    import hashlib
    png = tmp_path/'logs/agent_observations/obs_000000_odometry.png'
    with Image.open(png) as shot:
        assert shot.width == 1024 and 500 < shot.height < 768
    first = json.loads((tmp_path/'logs/agent_session/agent_stdout.jsonl').read_text().splitlines()[0])
    assert first['odometry_sha256'] == hashlib.sha256(png.read_bytes()).hexdigest()
    rows = [json.loads(x) for x in (tmp_path/'logs/policy_calls.jsonl').read_text().splitlines()]
    assert [x['status'] for x in rows] == ['ok','ok','invalid_output','ok']
    assert all(x['output_ready_ns'] >= x['observation_ready_ns'] for x in rows if x['status']=='ok')
    assert json.loads((tmp_path/'logs/agent_session/tools.json').read_text()) == tools('vln','direct')
    assert 'getpointgoal' not in briefing('vln','Stop at a sofa.',100,stop_radius_m=2.)
    assert 'SECRET_GOAL' not in (tmp_path/'logs/agent_session/prompt.txt').read_text()


def test_task_callback_prevents_pointgoal_auto_success(tmp_path):
    from tests.test_seven_metric_loop import Sim, Spawner, Recorder, Controller
    from rac_harness.simulation.envs.episode_loop import run_episode
    sim = Sim([[0,0,100], [100,0,100], [200,0,100]])
    sim.base_env = SimpleNamespace(tracker_id=0)
    config = dict(episode=dict(max_steps=2,success_distance=50),
        dynamic_navigation=dict(clock_policy='ue_motion_windows_v1'),recording=dict(save_depth_npy=False),sensors={})
    rows = []
    result = run_episode.__wrapped__(sim,config,Controller(),None,Spawner(sim),[],
        {'episode_id':'fixture','goal':[0,0,100]},Recorder(tmp_path),SimpleNamespace(enabled=False),
        task_terminal=lambda row: rows.append(row) or ('failed' if row['public_step']==2 else None))
    assert result == 'failed' and [r['public_step'] for r in rows] == [0,1,2]


def test_stop_at_budget_boundary_counts_the_completed_primitive(tmp_path):
    settings = dict(task_type='vln',model='fixture',harness='fixture',timeout_s=5,
        command=[sys.executable],sensors=sensors())
    path = tmp_path/'agent.json'; path.write_text(json.dumps(settings))
    c = AgentController({'keyboard_control':{},'episode':{'max_steps':5},'robot':{}},
        {'robot':{'goal':[9999,0,0]}},SimpleNamespace(agent_config=path),tmp_path/'logs/trace.jsonl')
    c.recorder = SimpleNamespace(log_event=lambda event: None)
    work = ToolRequest('step',{'actions':[4,0]})
    c.current,c.chunk_start = work,0
    c.pending.extend([4,0]); c._begin_primitive()
    for step in range(5):
        c.update_context(None,[0,0,100,0,0,0],[],step)
    assert c.stopped and c.over and c.steps == 5
    assert json.loads(work.result['content'][0]['text'])['executed'] == 2


def test_pointgoal_initial_arrival_does_not_start_an_agent(tmp_path):
    settings = dict(task_type='pointgoal',model='fixture',harness='fixture',timeout_s=5,
        command=[sys.executable],sensors=sensors())
    path = tmp_path/'agent.json'; path.write_text(json.dumps(settings))
    c = AgentController({'keyboard_control':{},'episode':{'max_steps':5},'robot':{}},
        {'robot':{'goal':[0,0,100]}},SimpleNamespace(agent_config=path),tmp_path/'logs/trace.jsonl')
    c.set_initial_pose([0,0,100,0,0,0])
    assert c.over and c.process is c.bridge is None
    assert c.task_terminal({'sim_time_s':0.,'robot_pose':[0,0,100,0,0,0]}) == 'success'
