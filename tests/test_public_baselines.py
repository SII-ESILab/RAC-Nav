import csv
import json
from types import SimpleNamespace

import pytest

from baselines import launch
from baselines.native import adapter, camera_rig, vln_controller
from rac_harness import metrics, report, unrealzoo_baseline_runner as runner
from rac_navbench.scripts.prepare_dynamic_miniset_scene import remove_city_doors


def test_registrations():
    entries = launch.registry()
    assert len(entries) == 25
    for key, model in entries.items():
        profile = launch.load_profile(key)
        assert profile['task_type'] == model['task_type']
        assert len(model['revision']) == 40
        assert launch.describe(key)['source'].is_absolute()
        assert model['repository_url'].startswith('https://github.com/')


def test_development_results_not_formal(tmp_path):
    (tmp_path/'manifest.json').write_text('{"evaluation_scope":"development"}')
    assert runner.evaluation_run_kind(SimpleNamespace(source_root=tmp_path)) == 'development'


def test_incomplete_city_is_not_silently_accepted():
    client = SimpleNamespace(request=lambda *a, **kw: 'BA_Door_BP12')
    with pytest.raises(RuntimeError, match='Incomplete'):
        remove_city_doors(client)


def test_portable_report(tmp_path):
    summary = dict(method='a<b', completed=1, expected=1, metric_contract_version=metrics.VERSION,
                   overall=dict(valid_n=1, SR=0))
    (tmp_path/'eval_summary.json').write_text(json.dumps(summary))
    path = tmp_path/'episodes'/'a b'/'visualization'
    path.mkdir(parents=True)
    (path/'dashboard.mp4').touch()
    data = dict(map='City', episode_id='route', episode_index=0, episode_dir='/old/episodes/a b',
                task_type='vln', difficulty='static', status='failed', SR=False)
    with (tmp_path/'results.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(data))
        writer.writeheader()
        writer.writerow(data)
    html = report.build(tmp_path).read_text()
    assert '<video controls' in html
    assert 'a&lt;b' in html and '/old/' not in html
    assert 'episodes/a%20b/visualization/dashboard.mp4' in html and '0.000' in html
    summary['expected'] += 1
    (tmp_path/'eval_summary.json').write_text(json.dumps(summary))
    with pytest.raises(ValueError, match='completed'):
        report.build(tmp_path)


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_provider_tool_roundtrip(provider, monkeypatch, tmp_path):
    import io
    import sys
    from rac_harness import provider_agent as agent

    anthropic = provider == "anthropic"
    requests = []
    calls = []

    def reply(request, timeout):
        body = json.loads(request.data)
        requests.append(body)
        assert body['model'] == 'example'
        if len(requests) == 1:
            if anthropic:
                data = {'content':[dict(type='tool_use', id='t1', name='observe', input={})]}
            else:
                call = dict(id='t1', type='function', function=dict(name='observe', arguments='{}'))
                data = {'choices':[{'message':dict(role='assistant', tool_calls=[call])}]}
        else:
            assert len(requests) == 2
            data = {'content':[]} if anthropic else {'choices':[{'message':{'role':'assistant'}}]}
        return io.BytesIO(json.dumps(data).encode())

    def dispatch(message, *args):
        calls.append(message['params']['name'])
        return {'content':[dict(type='text',text='front'),dict(type='image',mimeType='image/png',data='aQ==')]}

    for key,value in {'ENDPOINT':'http://localhost', 'TOKEN':'example', 'TASK':'vln',
                      'EXECUTION':'direct','TIMEOUT_S':'10','LEDGER':str(tmp_path/'usage.jsonl')}.items():
        monkeypatch.setenv('SOCIALNAV_AGENT_'+key,value)
    monkeypatch.setenv(provider.upper()+'_API_KEY','example')
    monkeypatch.setattr(sys,'argv',['agent','--provider',provider,'--model','example'])
    monkeypatch.setattr(sys,'stdin',io.StringIO('Follow the instruction'))
    monkeypatch.setattr(agent,'urlopen',reply)
    monkeypatch.setattr(agent,'dispatch',dispatch)
    agent.main()
    assert calls == ['observe']
    messages = requests[-1]['messages']
    assert messages[-1]['role'] == 'user'
    if anthropic:
        assert messages[-1]['content'][0]['content'][-1]['type'] == 'image'
    else:
        assert messages[-2] == {'role':'tool','tool_call_id':'t1','content':'front'}
        assert messages[-1]['content'][-1]['type'] == 'image_url'


def test_trajectory_replay_uses_only_saved_predictions():
    from rac_harness.navdp_presentation import recorded_predictions, selected_world

    trace = dict(public_step=3, trajectory_plan=dict(xy_m=[[0, 0], [1, 0]]))
    assert not list(recorded_predictions([trace, dict(event='native_decision')]))
    prediction, = recorded_predictions([dict(trace, robot_pose_cm=[0]*6)])
    assert prediction['installed_step'] == 2
    assert selected_world(prediction, 0).tolist() == [[0, 0, 0], [100, 0, 0]]


def test_single_episode_cli(monkeypatch, tmp_path):
    from rac_harness import standard_eval as cli

    calls = []
    monkeypatch.setattr(cli, 'validate_package', lambda *args: pytest.fail('full scan in preview'))
    monkeypatch.setattr(cli.subprocess, 'call', lambda args: calls.append(args) or 0)
    assert cli.main(['run', '--source-root', str(tmp_path), '--native', 'lightnav-0',
                     '--difficulty', 'static', '--episode-index', '0', '--map-id', 'Storagehouse',
                     '--output-dir', str(tmp_path/'out'), '--video', '--dry-run']) == 0
    command, = calls
    for key, value in [('--episode-index', '0'), ('--map-id', 'Storagehouse'), ('--native', 'lightnav-0')]:
        assert command[command.index(key)+1] == value
    assert '--dry-run' in command and '--all-episodes' not in command and '--no-video' not in command


def test_vln_result_csv_is_machine_readable(tmp_path):
    verdict = dict(explicit_stop=True, radius_m=2)
    path = tmp_path/'results.csv'
    runner.write_csv(path, [dict(metric_contract_version=metrics.VERSION, vln_completion=verdict,
                                  task_type='vln', steps=20, final_dist_cm=254)])
    with path.open(newline='') as stream:
        row = next(csv.DictReader(stream))
    assert json.loads(row['vln_completion']) == verdict
    detail = report.episode_detail(tmp_path, row)
    assert 'STOP issued' in detail and '2.54 m' in detail and 'STOP radius 2 m' in detail


@pytest.mark.parametrize('provider', ['openai', 'anthropic'])
def test_first_realtime_image_and_time(monkeypatch, tmp_path, provider):
    from rac_harness.agent_mcp import AgentClock
    from rac_harness.provider_agent import initial_message
    frame = tmp_path/'first.png'
    frame.write_bytes(b'abc')
    state = tmp_path/'initial_state.json'
    state.write_text(json.dumps(dict(sim_time_s=0., front_rgb=str(frame), observation_id='first')))
    monkeypatch.setenv('SOCIALNAV_AGENT_INITIAL_STATE', str(state))
    clock = AgentClock()
    message = initial_message('Go', clock, provider == 'anthropic')
    assert 'YWJj' in json.dumps(message[-1]) and str(frame) not in json.dumps(message)
    assert json.loads(message[1]['text'])['observation_id'] == 'first'
    assert clock.timing()['base_sim_s'] == 0.


def test_published_dynamic_pair_requires_matching_episode_hashes(tmp_path, monkeypatch):
    from rac_harness.result_integrity import object_sha256
    episode = dict(map_id='Map', route_id='r', difficulty='dynamic_moderate', episode_id='e',
                   schema_version='racnav_social_activity_episode_v2')
    args = SimpleNamespace(source_root=tmp_path)
    monkeypatch.setattr(runner, 'require_persistent_pedestrians', lambda *a, **kw: None)
    manifest = dict(schema='rac_navbench_1_0', evaluation_scope='benchmark',
                    release_id='RAC-NavBench-v1.0', metric_contract_version=metrics.VERSION,
                    task_index='index.json')
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    refs = dict(pointgoal='pg.json', vln='vln.json')
    route = dict(map_id='Map', route_id='r', levels=dict(moderate=refs))
    (tmp_path/'index.json').write_text(json.dumps(dict(routes=[route])))
    for kind, file in refs.items():
        (tmp_path/file).write_text(json.dumps(dict(source_episode_id='e', episode_sha256=object_sha256(episode),
            task_type='sparse_route' if kind == 'vln' else kind)))
    runner.require_evaluation_episode(episode, args)
    with pytest.raises(ValueError, match='dynamic candidates'):
        runner.require_evaluation_episode(dict(episode, modified=True), args)
    (tmp_path/'vln.json').write_text(json.dumps(dict(source_episode_id='e', episode_sha256='wrong')))
    with pytest.raises(ValueError, match='dynamic candidates'):
        runner.require_evaluation_episode(episode, args)


def test_guarded_flux_command(monkeypatch, tmp_path):
    from rac_harness import standard_eval as cli
    calls = []
    monkeypatch.setattr(cli.subprocess, 'call', lambda args: calls.append(args) or 0)
    assert cli.main(['run', '--baseline','flux','--checkpoint','model.ckpt','--guard',
                     '--source-root',str(tmp_path),'--output-dir','out','--dry-run']) == 0
    command, = calls
    assert '--guard' in command and 'shared_mpc_v1' in command and '--server-port' not in command
