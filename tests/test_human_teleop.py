import json
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import threading
import time
from types import SimpleNamespace
import uuid

import pytest

from rac_harness.agent_actions import HUMAN_BATCHES, validate_human_actions
from rac_harness.human_teleop import METHOD, Teleop, handler, localize_queue, read_json, write_json

watch_worker = Teleop.watch

@pytest.mark.parametrize('actions', [[1], [1, 2], [4, 4, 4], [True, True], [1., 1.], [0, 0], [], '11'])
def test_action_whitelist(actions):
    with pytest.raises(ValueError):
        validate_human_actions(actions, 'vln')
    for batch in HUMAN_BATCHES:
        assert validate_human_actions(list(batch), 'vln') == list(batch)
    with pytest.raises(ValueError, match='STOP'):
        validate_human_actions([0, 1], 'pointgoal')


@pytest.fixture
def browser(tmp_path, monkeypatch, request):
    tasks = [dict(task_type=task, practice=idx < 2, episode_id=f'episode{idx}', episode_sha256='test')
             for idx, task in enumerate(('pointgoal', 'vln', 'vln', 'pointgoal'))]
    queue = dict(tasks=tasks, acceptance=False)
    if getattr(request, 'param', None) == 'zh':
        for index, task in enumerate(tasks):
            task.update(map_id='City' if task['practice'] else 'Hotel', descriptor_sha256=str(index))
        localize_queue(queue, dict(maps={'City':'城区', 'Hotel':'酒店'},
                                   instructions={'1':'穿过广场。', '2':'到木门前停下。'}))
        queue['execution'] = 'realtime_continuous'

    def launch(*_):
        return object()

    monkeypatch.setattr(Teleop, 'watch', lambda *args: None)
    monkeypatch.setattr(Teleop, 'stop_process', staticmethod(lambda *args: None))
    service = Teleop(tmp_path, 'operator-1', queue, launch)
    client = str(uuid.uuid4())
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler(service))
    thread = threading.Thread(target=server.serve_forever)
    thread.start()

    def request(path, payload=None, identifier=client, origin=None):
        port = server.server_port
        headers = {'X-Teleop-Client': identifier, 'Content-Type': 'application/json',
                   'Origin': origin or f'http://127.0.0.1:{port}'}
        with_connection = HTTPConnection('127.0.0.1', port, timeout=3)
        try:
            with_connection.request('GET' if payload is None else 'POST', path,
                                    None if payload is None else json.dumps(payload), headers)
            response = with_connection.getresponse()
            return response.status, json.load(response)
        finally:
            with_connection.close()

    yield service, request, tmp_path, queue, launch
    server.shutdown()
    server.server_close()
    thread.join()
    if not service.lock_file.closed:
        service.close()


def ensure_ready(service):
    with service.lock:
        service.active.update(bridge={'max_steps': 20, 'instruction': 'Follow the paved walkway.'},
                              last_activity=time.monotonic())
        service.active['state'].update(status='ready', frame_id='obs_000000', public_step=0, sim_time_s=0.)


def test_http_one_controller_and_idempotence(browser, monkeypatch):
    service, request, _, _, _ = browser
    assert request('/queue')[1]['counts'] == {'practice': [0, 2], 'vln': [0, 1], 'pointgoal': [0, 1]}
    assert request('/session/next', {}, origin='http://other.example')[0] == 403
    code, initial = request('/session/next', {'attempt_id': None})
    assert code == 200
    ensure_ready(service)
    payload = dict(attempt_id=initial['attempt_id'], frame_id='obs_000000', action_seq=1, actions=[1, 1])
    assert request('/action', dict(payload, actions=[0]))[0] == 400
    assert request('/action', payload, str(uuid.uuid4()))[0] == 423

    called, pending = [], threading.Event()
    entered = threading.Event()
    def tool(attempt, name, args):
        called.append((name, args))
        if name == 'observe':
            return [{'type':'text', 'text':json.dumps(dict(observation_id='obs_000002', public_step=2, sim_time_s=.2))},
                    *[dict(type='image', mimeType='image/jpeg', data=f'earlier{i}') for i in range(4)],
                    dict(type='image', mimeType='image/png', data='current')]
        if name == 'getpointgoal':
            return [dict(text=json.dumps(dict(forward_left_m=[1., 0.], height_delta_m=.1,
                                              public_step=2, sim_time_s=.2)))]
        entered.set()
        assert pending.wait(3)
        return [dict(text=json.dumps(dict(public_steps_executed=2, remaining_public_steps=18,
                                         episode_over=False, contact=True, displacement_xy_m=.1,
                                         executed=0, elapsed_sim_s=.2)))]
    monkeypatch.setattr(service, 'tool', tool)

    replies = []
    thread = threading.Thread(target=lambda: replies.append(request('/action', payload)))
    thread.start()
    assert entered.wait(2)
    assert request('/state')[1]['status'] == 'busy'
    assert request('/action', payload)[1]['receipt'] is None
    assert request('/action', dict(payload, actions=[2]))[0] == 409
    assert request('/action', dict(payload, action_seq=2))[0] == 409
    pending.set()
    thread.join()
    receipt = replies[0][1]['receipt']
    assert receipt['contact'] and receipt['end_public_step'] == 2
    assert len(replies[0][1]['state']['history']) == 3
    assert request('/action', payload)[1]['receipt'] == receipt
    assert request('/action', dict(payload, action_seq=2))[0] == 409
    assert [name for name, _ in called] == ['step', 'observe', 'getpointgoal']

    request('/client-event', {'event':'disconnect'})
    state = request('/state', identifier=str(uuid.uuid4()))[1]
    assert state['controller'] and state['public_step'] == 2 and state['last_action_seq'] == 1


def test_reset_preserves_task_then_resume_skips_only_completed(browser, monkeypatch):
    service, request, root, queue, launch = browser
    _, initial = request('/session/next', {'attempt_id': None})
    first = service.active
    _, retry = request('/session/reset', {'attempt_id': initial['attempt_id']})
    assert retry['attempt_id'] != initial['attempt_id']
    assert request('/session/reset', {'attempt_id': initial['attempt_id']})[1]['attempt_id'] == retry['attempt_id']
    assert read_json(first['directory']/'attempt.json')['reason'] == 'operator_reset'
    assert first['record']['task'] == service.active['record']['task']
    assert request('/action', dict(attempt_id=initial['attempt_id'], frame_id=None, action_seq=1, actions=[2]))[0] == 409

    def scored(self, directory, record):
        return {'status': 'success'} if (directory/'score-ready').exists() else None

    monkeypatch.setattr(Teleop, 'scored', scored)
    active = service.active
    (active['directory']/'score-ready').touch()
    service.close()
    resumed = Teleop(root, 'operator-1', queue, launch)
    try:
        assert resumed.queue_status()['counts']['practice'] == [1, 2]
        assert resumed.next(str(uuid.uuid4()), None)['task_type'] == 'vln'
        ensure_ready(resumed)
        def tool(_attempt, name, args):
            assert name == 'observe' and args == {'history':True}
            return [dict(type='text', text=json.dumps(dict(observation_id='frame', public_step=0, sim_time_s=0))),
                    dict(type='image', mimeType='image/png', data='frame')]
        resumed.tool = tool
        state = resumed.observe(resumed.active, 20)
        assert state['instruction'] == 'Follow the paved walkway.'
        assert set(state) == {'frame_id', 'public_step', 'sim_time_s', 'remaining_steps', 'rgb',
                              'history', 'feedback', 'rules', 'instruction'}
    finally:
        resumed.close()


def test_loading_release_and_idle_reopen_same_task(browser, monkeypatch):
    from rac_harness import human_teleop
    service, request, _, _, _ = browser
    _, initial = request('/session/next', {'attempt_id':None})
    first = service.active
    write_json(first['directory']/'loading.json', {'phase':'first_frame'})
    loading = request('/state')[1]
    assert loading['load_phase'] == 'first_frame' and loading['load_elapsed_s'] >= 0
    assert request('/session/release', {'attempt_id':'not-current'})[0] == 409
    assert request('/session/release', {'attempt_id':initial['attempt_id']})[1]['status'] == 'idle'
    assert read_json(first['directory']/'attempt.json')['reason'] == 'operator_released'
    _, second = request('/session/next', {'attempt_id':None})
    assert second['attempt_id'] != initial['attempt_id']
    current = service.active
    assert current['record']['task'] == first['record']['task']
    ensure_ready(service)
    monkeypatch.setattr(human_teleop, 'IDLE_RELEASE_S', .1)
    current['last_activity'] -= 1
    assert request('/state')[1]['status'] == 'ready'
    assert service.release_if_idle(current)
    assert request('/state')[1]['release_reason'] == 'idle_timeout'
    assert read_json(current['directory']/'attempt.json')['reason'] == 'idle_timeout'
    assert request('/queue')[1]['counts']['practice'] == [0,2]


def test_results_expose_only_formal_scores(browser):
    service, request, _, _, _ = browser
    assert request('/results') == (200, [])
    row = dict(task_type='vln', status='success', task_completed=True, SR=False,
               SPL=.8, DCR=None, steps=42, HCR_event_count=1, collision_or_contact_events=2,
               map='HiddenMap', episode_id='hidden_episode')
    service.completed.update({1: ({}, row), 2: ({}, row)})
    assert request('/results') == (200, [dict(order=3, task_type='vln', status='success', steps=42,
        SR=1, SafeSR=0, SPL=.8, DCR=None, HCR_event_count=1, collision_or_contact_events=2)])
    service.queue['acceptance'] = True
    assert request('/results') == (200, [])


@pytest.mark.parametrize('browser', ['zh'], indirect=True)
def test_localized_pair_selection(browser):
    service, request, _, _, _ = browser
    choices = request('/queue')[1]['choices']
    assert choices[2]['map_name'] == '酒店'
    assert choices[2]['status'] == 'available' and choices[3]['status'] == 'awaiting_vln'
    assert all('instruction_zh' not in choice and 'episode_id' not in choice for choice in choices)
    assert request('/session/next', {'attempt_id':None, 'order':4})[0] == 409
    assert request('/session/next', {'attempt_id':None, 'order':True})[0] == 400
    _, started = request('/session/next', {'attempt_id':None, 'order':3})
    assert not started['practice'] and started['map_name'] == '酒店'
    active = service.active
    assert active['record']['task']['instruction_zh'] == '到木门前停下。'
    assert request('/session/next', {'attempt_id':started['attempt_id'], 'order':1})[0] == 409
    service.settle(active, dict(task_completed=True, SR=True, status='success'))
    assert request('/session/next', {'attempt_id':started['attempt_id'], 'order':3})[0] == 409
    assert request('/queue')[1]['choices'][3]['status'] == 'available'
    _, picked = request('/session/next', {'attempt_id':started['attempt_id'], 'order':4})
    assert picked['task_type'] == 'pointgoal'
    assert '自动结束' in service.active['record']['task']['instruction_zh']
    service.active['bridge'] = {}
    service.active['state']['status'] = 'ready'
    assert request('/rt/stop', {'attempt_id':picked['attempt_id']})[0] == 400


def test_realtime_reload_never_revives_expired_motion():
    from rac_harness.human_realtime import DEADMAN_S, RealtimeHub

    hub = RealtimeHub()
    try:
        movement = dict(seq=8, gear=2, turn=0)
        assert hub.handle('/input', movement)['input_seq'] == 8
        hub.input['received'] -= DEADMAN_S + 1
        assert hub.handle('/input', movement)['input_seq'] == 8
        assert hub.command()['gear'] == 0
        with pytest.raises(ValueError, match='different controls'):
            hub.handle('/input', dict(movement, gear=0))
        assert hub.handle('/input', dict(seq=9, gear=0, turn=-1))['input_seq'] == 9
        assert hub.command()['turn'] == -1
    finally:
        hub.close()


def test_runtime_capture_fault_never_enters_human_results(browser, monkeypatch):
    from rac_harness import agent_adapter, unrealzoo_baseline_runner as runner, metrics
    from rac_harness.metric_contract import EvaluatedController

    service, request, root, _, _ = browser
    service.start(2)
    active = service.active
    output = active['directory']/'evaluation'
    write_json(root/'manifest.json', {'evaluation_scope':'candidate',
                                      'metric_contract_version':metrics.VERSION})
    episode = {'schema_version':'racnav_social_activity_episode_v2', 'runtime_accepted':False,
               'dynamic_agents':[], 'map_id':'Demo', 'difficulty':'dynamic_moderate', 'episode_id':'episode2',
               'robot':{'start':[0,0,0], 'goal':[100,0,0], 'yaw':0}}
    config = SimpleNamespace(source_root=root, max_steps=None, canary=False, visualization_only=False,
                             no_video=True, keep_captures=False, sleep_time=0,
                             method=METHOD, robot_type='unitree_go2')
    monkeypatch.setattr(runner, 'resolved_episode_max_steps', lambda *args: 10)
    monkeypatch.setattr(runner, 'unrealzoo_package_root', lambda: root)
    monkeypatch.setattr(runner.episode_setup, 'load_json', lambda *args: {})
    monkeypatch.setattr(runner.calibrated_runner, 'build_runtime_config', lambda *args: {
        'sensors':{'third_person':{}}, 'episode':{}, 'robot':{}, 'recording':{}})

    def capture():
        raise ValueError('invalid UE RGB frame')

    controller = agent_adapter.AgentController.__new__(agent_adapter.AgentController)
    controller.human, controller.observation = True, None
    controller.rig = SimpleNamespace(capture=capture)
    guarded = EvaluatedController(lambda: controller)

    def fake_simulator(*_args, **_kwargs):
        guarded._observe()

    monkeypatch.setattr(runner, 'ExternalPointGoalEnv', fake_simulator)
    row = runner.run_one({'episode':episode, 'episode_index':0}, output, config, None, {})
    metadata = next(output.glob('episodes/*/metadata.json'))
    assert read_json(metadata)['status'] == 'benchmark_invalid'
    assert not row['runtime_valid'] and 'invalid UE RGB frame' in row['notes']
    # Old workers may score the same transport fault as a valid algorithm failure.
    row.update(status='algorithm_failure', runtime_valid=True, algorithm_valid=True,
               latency_status='not_applicable', task_type='vln', episode_input_sha256='test')
    write_json(metadata, {'result_row':row})
    (output/'results.csv').touch()
    write_json(output/'eval_summary.json', {})
    active['process'] = SimpleNamespace(poll=lambda: 0, returncode=0)
    watch_worker(service, active)
    assert read_json(active['directory']/'attempt.json')['status'] == 'infrastructure_failure'
    assert len((root/'human_results.csv').read_text().splitlines()) == 1
    assert request('/results') == (200, [])
