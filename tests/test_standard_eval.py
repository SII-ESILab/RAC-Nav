import json
from types import SimpleNamespace

import pytest

from rac_harness import standard_eval as cli
from tests.test_parallel_integrity import lanes
from rac_harness import unrealzoo_baseline_runner as runner
from rac_harness.merge_parallel_results import main as merge
from rac_harness.result_integrity import object_sha256


def test_public_policy_check_command_does_not_validate_or_launch_ue(monkeypatch):
    from rac_harness import policy_check
    calls=[]
    monkeypatch.setattr(policy_check,'run_check',lambda args:calls.append(args) or 0)
    monkeypatch.setattr(cli,'validate_package',lambda *args:pytest.fail('not an input-package check'))
    monkeypatch.setattr(cli.subprocess,'call',lambda *args:pytest.fail('must not launch UE'))
    assert cli.main(['check-policy','--policy','demo:create','--robot-type','unitree_go2','--sample-npz','frame.npz','--output','check.json'])==0
    assert len(calls)==1


def fixture(root, monkeypatch, *, method="NavDP", changed=None):
    lanes(root)
    for lane in (root / "lanes").glob("lane_*"):
        path = lane / "method_manifest.json"
        manifest = json.loads(path.read_text())
        definition = dict(source_manifest_sha256="package", episode_files={"episodes": "bytes"},
            occupancy_files={"Demo": "assets"}, runtime_files={"runner": "code"},
            method=method, checkpoint_sha256=method, adapter_sha256=method,
            robot_type="dingo", seed=0, entrypoint_sha256="entry",
            record_every=5, no_video=False, unpaced_fixed_tick=True)
        definition.update(changed or {})
        signature = object_sha256(definition)
        manifest["execution_binding"] = dict(definition=definition, signature=signature)
        path.write_text(json.dumps(manifest))
        task_path = lane / "task_selection_manifest.json"
        task = json.loads(task_path.read_text())
        task["evaluation_batch_signature"] = signature
        task_path.write_text(json.dumps(task))
        import csv
        with (lane / "results.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            row["evaluation_batch_signature"] = signature
        runner.write_csv(lane / "results.csv", rows)
    monkeypatch.setattr("sys.argv", ["merge", "--output-dir", str(root)])
    assert merge() == 0


def test_compare_allows_model_adapter_and_weights(tmp_path, monkeypatch):
    fixture(tmp_path / "left", monkeypatch)
    fixture(tmp_path / "right", monkeypatch, method="X-NavDP")
    result = cli.compare_results(tmp_path / "left", tmp_path / "right")
    assert result["paired_episodes"] == 2


def test_native_comparison_declares_sensor_differences_but_preserves_robot(tmp_path, monkeypatch):
    fixture(tmp_path/'left', monkeypatch)
    fixture(tmp_path/'right', monkeypatch, method='agent', changed={'native_sensors':{'views':['front','left']}})
    with pytest.raises(ValueError, match='different input'):
        cli.compare_results(tmp_path/'left',tmp_path/'right')
    result = cli.compare_results(tmp_path/'left',tmp_path/'right',input_mode='native',bootstrap_samples=5)
    assert result['input_mode'] == 'native'
    assert result['methods'][1]['declared_inputs']['native_sensors']['views'] == ['front','left']
    fixture(tmp_path/'other',monkeypatch,method='agent',changed={'robot_type':'other'})
    with pytest.raises(ValueError, match='different input'):
        cli.compare_results(tmp_path/'left',tmp_path/'other',input_mode='native',bootstrap_samples=5)
    assert result["methods"][0]["groups"][0]["SR"] == 1
    assert result["paired_differences"]["groups"][0]["metrics"]["SR"]["mean"] == 0
    assert result["methods"][0]["condition_differences"]["status"] == "not_applicable_single_condition"


def test_compare_retains_released_xnavdp_internal_goal_clipping(tmp_path, monkeypatch):
    shared = dict(trajectory_controller="shared_mpc_v1", goal_contract="[forward,left] meters")
    fixture(tmp_path / "left", monkeypatch, changed=shared)
    fixture(tmp_path / "right", monkeypatch, method="X-NavDP", changed=dict(
        shared, goal_contract="[forward,left] meters with released 25 m radial cap"))
    result = cli.compare_results(tmp_path / "left", tmp_path / "right")
    assert result["paired_episodes"] == 2
    assert "25 m radial cap" in result["methods"][1]["model_goal_description"]


@pytest.mark.parametrize("goal", ["[forward,left,up] meters", "[forward,left] meters with released 5 m radial cap"])
def test_compare_still_rejects_other_goal_semantics(tmp_path, monkeypatch, goal):
    shared = dict(trajectory_controller="shared_mpc_v1", goal_contract="[forward,left] meters")
    fixture(tmp_path / "left", monkeypatch, changed=shared)
    fixture(tmp_path / "right", monkeypatch, method="X-NavDP", changed=dict(shared, goal_contract=goal))
    with pytest.raises(ValueError, match="different input"):
        cli.compare_results(tmp_path / "left", tmp_path / "right")


@pytest.mark.parametrize("changed", [dict(occupancy_files={"Demo": "other"}),
    dict(runtime_files={"runner": "other"}), dict(robot_type="unitree_go2"),
    dict(record_every=10), dict(no_video=True), dict(unpaced_fixed_tick=False),
    dict(trajectory_controller="shared_mpc_v1"), dict(trajectory_controller_config={"dt_s": .2})])
def test_compare_rejects_changed_common_conditions(tmp_path, monkeypatch, changed):
    fixture(tmp_path / "left", monkeypatch)
    fixture(tmp_path / "right", monkeypatch, method="X-NavDP", changed=changed)
    with pytest.raises(ValueError, match="different input"):
        cli.compare_results(tmp_path / "left", tmp_path / "right")


def test_compare_rejects_missing_results(tmp_path, monkeypatch):
    fixture(tmp_path, monkeypatch)
    rows = (tmp_path / "results.csv").read_text().splitlines()
    (tmp_path / "results.csv").write_text("\n".join(rows[:-1]) + "\n")
    with pytest.raises(ValueError, match="missing results"):
        cli.load_formal_results(tmp_path)


def test_run_arguments_preserve_formal_protocol():
    args = SimpleNamespace(baseline="navdp", source_root="package", checkpoint="weights",
        output_dir="output", server_port=8090, robot_type="unitree_go2",
        num_shards=16, shard_index=15,
        social_occupancy_root=None, social_navmesh_root=None, resume=True, no_video=False,
        record_every=5, unpaced_fixed_tick=True)
    argv = cli.baseline_arguments(args)
    for option, value in (("--robot-type", "unitree_go2"), ("--seed", "0"),
            ("--unrealcv-batch-mode", "explicit_vbatch"), ("--motion-window-step-mode", "single_timer_pause_v1"),
            ("--num-shards", "16"), ("--shard-index", "15"), ("--record-every", "5")):
        assert argv[argv.index(option) + 1] == value
    assert "--all-episodes" in argv and "--resume-existing-artifact" in argv
    assert "--unpaced-fixed-tick" in argv
    assert "--max-steps" not in argv and "--visualization-only" not in argv


def test_public_run_retains_requested_captures():
    args = SimpleNamespace(baseline="navdp", source_root="package", checkpoint="weights",
        output_dir="output", server_port=8090, robot_type="unitree_go2",
        num_shards=1, shard_index=0, social_occupancy_root=None,
        social_navmesh_root=None, resume=False, no_video=False, keep_captures=True)
    assert "--keep-captures" in cli.baseline_arguments(args)


def test_validation_package_uses_full_budget_without_becoming_a_test_release(tmp_path):
    (tmp_path/'manifest.json').write_text(json.dumps({'evaluation_scope':'validation'}))
    args=SimpleNamespace(source_root=tmp_path,max_steps=None,canary=False)
    assert runner.evaluation_run_kind(args)=='validation'
    args.max_steps=10
    assert runner.evaluation_run_kind(args)=='smoke'
    (tmp_path/'manifest.json').write_text('{}')
    args.max_steps=None
    assert runner.evaluation_run_kind(args)=='formal'


def test_candidate_episodes_can_run_without_becoming_formal(tmp_path, monkeypatch):
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'evaluation_scope': 'candidate', 'runtime_accepted': False}))
    args = SimpleNamespace(source_root=tmp_path, max_steps=None, canary=False, visualization_only=False)
    episode = {'schema_version': 'racnav_social_activity_episode_v2',
               'runtime_accepted': False, 'dynamic_agents': []}
    monkeypatch.setattr(runner, 'require_persistent_pedestrians', lambda value, **kwargs: None)
    runner.require_evaluation_episode(episode, args)
    assert runner.evaluation_run_kind(args) == 'candidate'
    manifest.write_text(json.dumps({'evaluation_scope': 'candidate', 'runtime_accepted': True}))
    assert runner.evaluation_run_kind(args) == 'candidate'
    args.max_steps = 10
    assert runner.evaluation_run_kind(args) == 'smoke'
    manifest.write_text(json.dumps({'runtime_accepted': False}))
    with pytest.raises(ValueError, match='dynamic candidates'):
        runner.require_evaluation_episode(episode, args)


def test_candidate_results_cannot_enter_formal_comparison(tmp_path, monkeypatch):
    fixture(tmp_path, monkeypatch)
    lane = next((tmp_path / 'lanes').glob('lane_*'))
    path = lane / 'task_selection_manifest.json'
    data = json.loads(path.read_text())
    data['run_kind'] = 'candidate'
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='nonformal'):
        cli.load_formal_results(tmp_path)


def test_candidate_run_reaches_simulator_initialization(tmp_path, monkeypatch):
    (tmp_path / 'manifest.json').write_text(json.dumps({'evaluation_scope': 'candidate'}))
    episode = {'schema_version': 'racnav_social_activity_episode_v2',
               'runtime_accepted': False, 'dynamic_agents': [], 'map_id': 'Demo',
               'difficulty': 'dynamic_moderate', 'episode_id': 'candidate',
               'robot': {'start': [0, 0, 0], 'goal': [100, 0, 0], 'yaw': 0}}
    args = SimpleNamespace(source_root=tmp_path, max_steps=None, canary=False,
        visualization_only=False, no_video=True, keep_captures=False, sleep_time=0,
        method='test', robot_type='unitree_go2')
    monkeypatch.setattr(runner, 'resolved_episode_max_steps', lambda *a: 1)
    monkeypatch.setattr(runner, 'unrealzoo_package_root', lambda: tmp_path)
    monkeypatch.setattr(runner.episode_setup, 'load_json', lambda *a: {})
    monkeypatch.setattr(runner.calibrated_runner, 'build_runtime_config', lambda *a: {
        'sensors': {'third_person': {}}, 'episode': {}, 'robot': {}, 'recording': {}})
    def simulator(*args, **kwargs):
        raise RuntimeError('reached simulator initialization')
    monkeypatch.setattr(runner, 'ExternalPointGoalEnv', simulator)
    def metrics(episode, status, result, directory, elapsed, max_steps, error, **kwargs):
        return {'runtime_valid': False, 'algorithm_valid': False, 'notes': error}
    monkeypatch.setattr(runner.calibrated_runner, 'compute_metrics', metrics)
    row = runner.run_one({'episode': episode, 'episode_index': 0}, tmp_path / 'output', args, None, {})
    assert row['notes'] == 'reached simulator initialization'
    assert row['run_kind'] == 'candidate' and row['reportable'] is False


def test_formal_package_requires_exact_validated_candidate_input(tmp_path, monkeypatch):
    episode = {'schema_version': 'racnav_social_activity_episode_v2',
        'runtime_accepted': False, 'dynamic_agents': [], 'map_id': 'Demo',
        'route_id': 'route_1', 'difficulty': 'dynamic_moderate'}
    path = tmp_path / 'routes' / 'Demo' / 'route_1' / 'moderate.json'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(episode))
    from rac_harness.baseline_contracts import sha256_file
    (tmp_path / 'receipts.json').write_text(json.dumps({
        'Demo/route_1/moderate': {'input_sha256': sha256_file(path)}}))
    manifest = {'evaluation_scope': 'formal', 'runtime_accepted': True,
                'ready_for_formal_start': True, 'reviewed_lifecycle_receipts': 'receipts.json'}
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))
    args = SimpleNamespace(source_root=tmp_path, max_steps=None, canary=False, visualization_only=False)
    monkeypatch.setattr(runner, 'require_persistent_pedestrians', lambda value, **kwargs: None)
    runner.require_evaluation_episode(episode, args)
    assert runner.evaluation_run_kind(args) == 'formal'
    with pytest.raises(ValueError, match='dynamic candidates'):
        runner.require_evaluation_episode({**episode, 'extra': 'changed'}, args)
    path.write_text(json.dumps({**episode, 'extra': 'changed'}))
    with pytest.raises(ValueError, match='dynamic candidates'):
        runner.require_evaluation_episode(episode, args)
    manifest['ready_for_formal_start'] = False
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))
    assert not runner.has_reviewed_lifecycle_receipt(episode, args)
    with pytest.raises(ValueError, match='formal package is not approved'):
        runner.require_evaluation_episode(episode, args)


def test_actor_option_is_forwarded_without_changing_the_protocol():
    args=SimpleNamespace(baseline='navdp',source_root='package',checkpoint='original',
        actor_weights='actor.pt',output_dir='output',server_port=8090,robot_type='unitree_go2',
        num_shards=1,shard_index=0,social_occupancy_root=None,social_navmesh_root=None,
        resume=False,no_video=False)
    argv=cli.baseline_arguments(args)
    assert argv[argv.index('--actor-weights')+1]=='actor.pt'
    assert argv[argv.index('--checkpoint')+1]=='original'
    assert argv[argv.index('--trajectory-controller')+1]=='official'
    assert '--max-steps' not in argv

def test_standard_cli_can_keep_historical_engine_pacing():
    args = SimpleNamespace(baseline="navdp", source_root="package", checkpoint="weights",
        output_dir="output", server_port=8090, robot_type="unitree_go2",
        num_shards=1, shard_index=0,
        social_occupancy_root=None, social_navmesh_root=None, resume=False, no_video=False,
        record_every=5, unpaced_fixed_tick=False)
    assert "--unpaced-fixed-tick" not in cli.baseline_arguments(args)


def test_run_medium_preserves_full_package_validation_and_worker_selection(monkeypatch):
    validated = []
    launched = []
    monkeypatch.setattr(cli, "validate_package", lambda *args: validated.append(args))
    monkeypatch.setattr(cli.subprocess, "call", lambda argv: launched.append(argv) or 0)
    assert cli.main(["run", "--baseline", "navdp", "--robot-type", "unitree_go2",
        "--source-root", "/package", "--checkpoint", "/weights", "--server-port", "8090",
        "--output-dir", "/output", "--difficulty", "dynamic_moderate", "--resume"]) == 0
    assert len(validated) == len(launched) == 1
    argv = launched[0]
    assert argv[argv.index("--difficulty") + 1] == "dynamic_moderate"
    assert "--all-episodes" in argv and "--resume-existing-artifact" in argv
    assert "--max-steps" not in argv


def test_validate_rejects_incomplete_package(tmp_path):
    (tmp_path / "episodes").mkdir()
    (tmp_path / "manifest.json").write_text(json.dumps({"social_occupancy": "occupancy"}))
    with pytest.raises(ValueError, match="32 maps / 807"):
        cli.validate_package(tmp_path)


def test_package_inventory_rejects_changed_content_and_escaping_paths(tmp_path):
    import hashlib
    path = tmp_path/'labels.npz'
    path.write_bytes(b'original')
    record = dict(path=path.name, bytes=8, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    inventory = tmp_path/'checksums.json'
    inventory.write_text(json.dumps(dict(files=[record])))
    manifest = dict(asset_checksums=inventory.name)
    assert cli.validate_package_checksums(tmp_path, manifest) == dict(status='verified', files=1)
    path.write_bytes(b'modified')
    with pytest.raises(ValueError, match='checksum mismatch'):
        cli.validate_package_checksums(tmp_path, manifest)
    record['path'] = '../labels.npz'
    inventory.write_text(json.dumps(dict(files=[record])))
    with pytest.raises(ValueError, match='inside the package'):
        cli.validate_package_checksums(tmp_path, manifest)


@pytest.mark.parametrize('records', [[], {}])
def test_package_inventory_requires_nonempty_file_list(tmp_path, records):
    (tmp_path/'checksums.json').write_text(json.dumps(dict(files=records)))
    with pytest.raises(ValueError, match='nonempty file list'):
        cli.validate_package_checksums(tmp_path, dict(asset_checksums='checksums.json'))


def test_compare_keeps_algorithm_failures_in_denominator(tmp_path, monkeypatch):
    fixture(tmp_path / "left", monkeypatch)
    fixture(tmp_path / "right", monkeypatch, method="X-NavDP")
    import csv
    path = tmp_path / "right" / "results.csv"
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    rows[0].update(status="algorithm_failure", SR=0, SPL=0, DCR=0, TCR=0, NCT=1)
    runner.write_csv(path, rows)
    result = cli.compare_results(tmp_path / "left", tmp_path / "right")
    assert result["methods"][1]["groups"][0]["SR"] == .5
    assert result["paired_differences"]["groups"][0]["metrics"]["SR"]["mean"] == -.5
    rows[0].update(status="benchmark_invalid", algorithm_valid=False)
    runner.write_csv(path, rows)
    with pytest.raises(ValueError, match="infrastructure failure"):
        cli.compare_results(tmp_path / "left", tmp_path / "right")


def test_compare_rejects_analysis_fields_that_disagree_with_input_manifest(tmp_path, monkeypatch):
    fixture(tmp_path, monkeypatch)
    for lane in (tmp_path / "lanes").glob("lane_*"):
        path = lane / "task_selection_manifest.json"
        manifest = json.loads(path.read_text())
        for task in manifest["tasks"]:
            task["route_id"] = "frozen_route"
        path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="analysis field"):
        cli.load_formal_results(tmp_path)


def test_run_binds_package_navmesh_instead_of_checkout_default(tmp_path):
    args = SimpleNamespace(baseline="navdp", source_root=tmp_path, checkpoint="weights",
        output_dir="output", server_port=8090, robot_type="unitree_go2",
        num_shards=8, shard_index=0,
        social_occupancy_root=None, social_navmesh_root=None, resume=False, no_video=False)
    argv = cli.baseline_arguments(args)
    assert argv[argv.index("--social-navmesh-root") + 1] == str(tmp_path / "navmesh")
    (tmp_path / "navmesh" / "benchmark").mkdir(parents=True)
    argv = cli.baseline_arguments(args)
    assert argv[argv.index("--social-navmesh-root") + 1] == str(tmp_path / "navmesh" / "benchmark")


def test_run_defaults_to_go2_without_video(monkeypatch):
    commands = []
    monkeypatch.setattr(cli, "validate_package", lambda *args: {})
    monkeypatch.setattr(cli.subprocess, "call", lambda command: commands.append(command) or 0)
    assert cli.main(["run", "--baseline", "navdp", "--source-root", "/unused",
        "--checkpoint", "/unused", "--server-port", "8090", "--output-dir", "/unused"]) == 0
    assert commands[0][commands[0].index("--robot-type")+1] == "unitree_go2"
    assert "--no-video" in commands[0]

    with pytest.raises(SystemExit) as error:
        cli.main([
            "run", "--baseline", "navdp", "--robot-type", "dingo",
            "--source-root", "/unused", "--checkpoint", "/unused",
            "--server-port", "8090", "--output-dir", "/unused",
        ])
    assert error.value.code == 2


@pytest.mark.parametrize("robot_type,offset", [
    ("unitree_g1", [20.0, 0.0, 90.0]),
    ("unitree_go2", [20.0, 0.0, 23.0]),
    ("unitree_go2w", [23.0, 0.0, 19.5]),
    ("dingo_o", [24.0, 0.0, 2.5]),
])
def test_policy_camera_uses_calibrated_embodiment_profile(robot_type, offset):
    original = list(offset)
    if robot_type == "unitree_g1":
        from rac_harness._runtime.unrealzoo.robot_geometry import G1_ACTOR_UNIFORM_SCALE
        offset = [v * G1_ACTOR_UNIFORM_SCALE for v in offset]
    config = {"robot": {}}
    record = runner.configure_proxy_camera(config, robot_type, episode_seed=123)
    assert config["robot"]["camera_offset"] == offset
    assert config["robot"]["camera_rotation"] == [0.0, -10.0, 0.0]
    assert config["robot"]["horizontal_fov_deg"] == 90.0
    assert record["target_actor_local_cm"] == offset
    assert record["calibrated_unscaled_actor_local_cm"] == original
    assert record["camera_readback_required"] is True


@pytest.mark.parametrize('mode', ['shared_mpc_v1', 'xnavdp_feedback_v1'])
def test_shared_controller_option_reaches_real_baseline_entry(monkeypatch, mode):
    monkeypatch.setattr(cli, "validate_package", lambda *args: {})
    commands = []
    monkeypatch.setattr(cli.subprocess, "call", lambda argv: commands.append(argv) or 0)
    assert cli.main(["run", "--baseline", "navdp", "--robot-type", "unitree_go2",
        "--source-root", "/package", "--checkpoint", "/weights", "--server-port", "8090",
        "--output-dir", "/output", "--difficulty", "dynamic_moderate",
        "--trajectory-controller", mode, "--resume"]) == 0
    argv = commands[0]
    assert argv[argv.index("--trajectory-controller") + 1] == mode
    assert "--resume-existing-artifact" in argv


def test_compact_go2_sets_inset_camera_for_the_native_capsule():
    from rac_harness._runtime.unrealzoo.robot_geometry import GO2_COMPACT_CAPSULE, validate_camera_inside_capsule
    config = {"robot": {}}
    runner.configure_proxy_camera(config, "unitree_go2", episode_seed=0, go2_compact_capsule=True)
    offset = config["robot"]["camera_offset"]
    assert offset == [15., 0., 16.]
    assert validate_camera_inside_capsule(
        offset, GO2_COMPACT_CAPSULE["radius_cm"], GO2_COMPACT_CAPSULE["half_height_cm"]) > 4
