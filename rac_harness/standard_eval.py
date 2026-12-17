"""RAC-NavBench evaluation commands."""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from .metric_contract import METRIC_CONTRACT_VERSION, PRIMARY_METRICS, validate_result, reject_legacy_metrics
from .baseline_contracts import DEFAULT_PRESENTATION_RECORD_EVERY
from . import metrics
from .result_integrity import object_sha256, file_sha256


def read_json(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    reject_legacy_metrics(value)
    return value


def package_navmesh_root(source, override=None):
    """Resolve a package-local geometry root; never fall back to checkout data."""
    source = Path(source).resolve()
    if override is not None:
        return Path(override).resolve()
    nested = source / "navmesh" / "benchmark"
    return nested if nested.is_dir() else source / "navmesh"


def validate_package_checksums(source, manifest):
    declared = manifest.get('asset_checksums')
    if not declared:
        return dict(status='not_declared', files=0)
    root = Path(source).resolve()
    inventory_path = Path(declared)
    if inventory_path.is_absolute() or '..' in inventory_path.parts:
        raise ValueError('checksum inventory path must stay inside the package')
    records = read_json(root/inventory_path)['files']
    if not isinstance(records, list) or not records:
        raise ValueError('checksum inventory must contain a nonempty file list')
    names, mismatches = set(), []
    for record in records:
        path = Path(record['path'])
        if path.is_absolute() or '..' in path.parts or str(path) in names:
            raise ValueError('checksum file paths must be unique and inside the package')
        names.add(str(path))
        actual = root/path
        if (not actual.is_file() or actual.stat().st_size != record['bytes']
                or file_sha256(actual) != record['sha256']):
            mismatches.append(str(path))
    if mismatches:
        raise ValueError(f'package checksum mismatch ({len(mismatches)} files): {mismatches[:5]}')
    return dict(status='verified', files=len(records))


def validate_navmesh_assets(source, maps, override=None):
    import numpy as np

    root = package_navmesh_root(source, override)
    for map_id in maps:
        folder = root / map_id
        manifest = read_json(folder / "manifest.json")
        if manifest.get("map_id", map_id) != map_id:
            raise ValueError(f"geometry map identity mismatch: {map_id}")
        # This is planning geometry, not the retired NavMesh compliance scorer.
        with np.load(folder / "surface.npz", allow_pickle=False) as data:
            xyz = data["actor_xyz_cm"]
            if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
                raise ValueError(f"invalid geometry actor positions: {map_id}")
    return root


def validate_package(source, occupancy=None, navmesh=None):
    """CPU-only input/asset check, without importing or starting a policy."""
    if json.loads((Path(source)/'manifest.json').read_text()).get('schema') == 'rac_navbench_1_0':
        if occupancy is not None or navmesh is not None:
            raise ValueError('RAC-NavBench validates its packaged geometry')
        from rac_navbench.dataset import Dataset
        return Dataset(source).validate()
    from . import unrealzoo_baseline_runner as runner
    from .occupancy_compliance import SocialOccupancy

    source = Path(source).resolve()
    manifest = read_json(source / "manifest.json")
    version = manifest.get('metric_contract_version', METRIC_CONTRACT_VERSION)
    if version not in (METRIC_CONTRACT_VERSION, metrics.VERSION):
        raise ValueError('unsupported package metric version')
    if version == metrics.VERSION:
        if read_json(source/'configs/metric_contract.json') != metrics.contract():
            raise ValueError('1.0 metric definition differs from the installed scorer')
        evaluation = read_json(source/'configs/evaluation.json')
        if evaluation.get('metric_contract_version') != version:
            raise ValueError('evaluation and manifest metric versions differ')
        from rac_harness._runtime.unrealzoo.robot_geometry import GO2_COMPACT_CAPSULE_MODEL
        from .go2_drive import MODEL as GO2_BOX_MODEL
        if (manifest.get('go2_collision') != evaluation.get('go2_collision')
                or manifest.get('go2_collision') not in (None, GO2_BOX_MODEL, GO2_COMPACT_CAPSULE_MODEL)):
            raise ValueError('unknown or inconsistent Go2 collision geometry')
    checksums = validate_package_checksums(source, manifest)
    from .scene_runtime import load_scene_runtime
    scene_settings, scene_config_sha256 = load_scene_runtime(source)
    if manifest.get('robot_visuals'):
        from .robot_visuals import load_visual_profile
        for robot_type in manifest.get('supported_robot_types', ('unitree_go2', 'unitree_g1')):
            if load_visual_profile(source, robot_type) is None:
                raise ValueError(f'package has no visual profile for {robot_type}')
    declared = occupancy or manifest.get("social_occupancy")
    if not declared:
        raise ValueError("package must declare social_occupancy or supply --social-occupancy-root")
    assets = Path(declared)
    if not assets.is_absolute():
        assets = source / assets
    levels = ["static", "dynamic_moderate", "dynamic_high"]
    maps = sorted({m for level in levels for m in runner.discover_maps(source, level)})
    geometry = validate_navmesh_assets(source, maps, navmesh)
    selected = runner.load_selection(SimpleNamespace(source_root=source, maps=maps,
        difficulties=levels, episode_index=None, canary=False, episodes_per_map=None,
        num_shards=1, shard_index=0))
    if version == metrics.VERSION and any(item['episode'].get('metric_contract_version') != metrics.EPISODE_VERSION
                                            for item in selected):
        raise ValueError('unsupported frozen episode version for 1.0 scoring')
    if len(maps) != 32 or len(selected) != 807:
        raise ValueError(f"v3 complete package requires 32 maps / 807 episodes; got {len(maps)} / {len(selected)}")
    counts = {level: sum(item["difficulty"] == level for item in selected) for level in levels}
    if set(counts.values()) != {269}:
        raise ValueError(f"v3 requires 269 episodes in each condition: {counts}")
    for map_id in maps:
        asset = SocialOccupancy(assets / map_id)
        categories = {item["episode"].get("scene_category") for item in selected if item["map_id"] == map_id}
        if categories != {asset.category}:
            raise ValueError(f"occupancy/episode category mismatch: {map_id}")
    from .scene_doors import _load_instance_catalog, resolve_door_paths
    door_paths = resolve_door_paths(source)
    door_catalog = _load_instance_catalog(*door_paths)
    if not set(maps) <= set(door_catalog['maps']):
        raise ValueError('fixed door catalog does not cover the selected test maps')
    from .paired_statistics import episode_analysis_fields
    tasks = [dict(map_id=item['map_id'], episode_id=item['episode']['episode_id'],
                  **episode_analysis_fields(item['episode']))
             for item in selected if item['difficulty'] == 'static']
    return dict(metric_contract_version=manifest.get("metric_contract_version", METRIC_CONTRACT_VERSION), maps=len(maps),
                episodes=len(selected), conditions=counts, social_occupancy_root=str(assets.resolve()),
                social_navmesh_root=str(geometry), navmesh_maps_checked=len(maps),
                fixed_door_maps_checked=len(maps),
                scene_door_instances=str(door_paths[0]) if door_paths[0] else None,
                preserved_door_components=sum(len(door_catalog['maps'][m].get('preserved_components', []))
                                              for m in maps),
                package_checksums=checksums,
                scene_runtime_settings=scene_settings, scene_runtime_sha256=scene_config_sha256,
                goal_interface_audit=dict(route_families=len(tasks),
                    height_change_over_1m=sum(row['goal_height_change_cm'] > 100 for row in tasks),
                    wrong_height_reference_near_goal=[row for row in tasks if row['wrong_height_reference_near_goal']],
                    scope='Reference-route diagnostics only; not robot feasibility or goal observability certification'),
                scope="CPU input and occupancy check; no UE rollout or acceptance")


def baseline_arguments(args):
    """Pure argv builder for workers that install UE isolation before main()."""
    command = [
        "--source-root", str(args.source_root), "--output-dir", str(args.output_dir),
        "--robot-type", args.robot_type, "--seed", "0",
        "--trajectory-controller", getattr(args, "trajectory_controller", "official"),
        "--difficulty", getattr(args, "difficulty", "all"), "--unrealcv-batch-mode", "explicit_vbatch",
        "--motion-window-step-mode", "single_timer_pause_v1", "--num-shards", str(args.num_shards),
        "--shard-index", str(args.shard_index),
        "--record-every", str(getattr(args, "record_every", DEFAULT_PRESENTATION_RECORD_EVERY))]
    if getattr(args, 'episode_index', None) is None:
        command.append('--all-episodes')
    else:
        command.extend(['--episode-index', str(args.episode_index)])
    for scene in getattr(args, 'maps', None) or []:
        command.extend(['--map-id', scene])
    if getattr(args, 'max_steps', None) is not None:
        command.extend(['--max-steps', str(args.max_steps)])
    if getattr(args, 'dry_run', False):
        command.append('--dry-run')
    if getattr(args, 'native', None):
        command.extend(['--native', args.native])
    elif getattr(args, "policy", None):
        command.extend(["--policy", args.policy, "--method", args.method])
        if args.policy_config:
            command.extend(["--policy-config", str(args.policy_config)])
        for path in args.policy_code or []:
            command.extend(["--policy-code", str(path)])
    elif getattr(args, 'agent_config', None):
        command.extend(['--agent-config', str(args.agent_config), '--method', args.method])
    else:
        command.extend(["--baseline", args.baseline])
        if getattr(args, 'guard', False):
            command.append('--guard')
    if args.checkpoint:
        command.extend(["--checkpoint", str(args.checkpoint)])
    if getattr(args,'actor_weights',None):
        command.extend(['--actor-weights',str(args.actor_weights)])
    if args.server_port is not None:
        command.extend(["--server-port", str(args.server_port)])
    if getattr(args, "unpaced_fixed_tick", True):
        command.append("--unpaced-fixed-tick")
    if args.social_occupancy_root:
        command.extend(["--social-occupancy-root", str(args.social_occupancy_root)])
    command.extend(["--social-navmesh-root", str(package_navmesh_root(args.source_root, args.social_navmesh_root))])
    if args.resume:
        command.append("--resume-existing-artifact")
    if args.no_video:
        command.append("--no-video")
    if getattr(args, "keep_captures", False):
        command.append("--keep-captures")
    if getattr(args, "selection_index", None):
        command.extend(["--selection-index", str(args.selection_index),
                        "--selection-index-sha256", args.selection_index_sha256])
    if getattr(args, "shard_costs", None):
        command.extend(["--shard-costs", str(args.shard_costs), "--shard-costs-sha256", args.shard_costs_sha256])
    return command


def run_command(args):
    return [sys.executable, "-m", "rac_harness.baseline_eval", *baseline_arguments(args)]


def load_formal_results(folder):
    """Check complete task coverage and bindings before cross-method comparison."""
    folder = Path(folder)
    lane_dirs = sorted((folder / "lanes").glob("lane_*")) or [folder]
    inventory = None
    definition = None
    tasks = {}
    bindings = {}
    analysis = {}
    indices = set()
    expected_version = None
    for lane in lane_dirs:
        task_manifest = read_json(lane / "task_selection_manifest.json")
        method_manifest = read_json(lane / "method_manifest.json")
        binding = method_manifest.get("execution_binding", {})
        current = binding.get("definition")
        signature = binding.get("signature")
        required = {"source_manifest_sha256", "episode_files", "occupancy_files", "runtime_files",
                    "robot_type", "seed", "entrypoint_sha256", "method", "adapter_sha256",
                    "checkpoint_sha256", "record_every", "no_video", "unpaced_fixed_tick"}
        if not current or not required.issubset(current) or object_sha256(current) != signature:
            raise ValueError("missing or corrupt execution binding")
        if method_manifest.get("metric_contract_version") not in (METRIC_CONTRACT_VERSION, metrics.VERSION):
            raise ValueError("metric version mismatch")
        version = method_manifest['metric_contract_version']
        if expected_version is not None and version != expected_version:
            raise ValueError('lanes disagree on metric version')
        expected_version = version
        if (version == metrics.VERSION or 'metric_contract_version' in task_manifest) and task_manifest.get('metric_contract_version') != version:
            raise ValueError('task and method metric versions differ')
        if task_manifest.get("run_kind") != "formal" or task_manifest.get("evaluation_batch_signature") != signature:
            raise ValueError("nonformal or unbound task manifest")
        if definition is None:
            definition = current
            inventory = task_manifest.get("selection_inventory")
        elif current != definition or task_manifest.get("selection_inventory") != inventory:
            raise ValueError("lanes disagree on input/execution selection")
        shard = task_manifest.get("shard", {})
        index, count = shard.get("index"), shard.get("count")
        if not isinstance(index, int) or count != len(lane_dirs) or not 0 <= index < count or index in indices:
            raise ValueError("incomplete or duplicate shard set")
        indices.add(index)
        for task in task_manifest.get("tasks", []):
            key = (task["map_id"], task["difficulty"], task["episode_id"])
            if key in tasks or not task.get("episode_input_sha256"):
                raise ValueError("duplicate or unbound task")
            tasks[key] = task["episode_input_sha256"]
            bindings[key] = signature
            analysis[key] = {field: task[field] for field in ("route_id", "goal_height_change_cm") if field in task}
    if not inventory or len(set(map(tuple, inventory))) != len(inventory) or set(tasks) != set(map(tuple, inventory)):
        raise ValueError("task inventory coverage mismatch")
    with (folder / "results.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        reject_legacy_metrics(dict.fromkeys(reader.fieldnames or []))
        rows = list(reader)
    seen = set()
    for row in rows:
        if row.get('metric_contract_version') != expected_version:
            raise ValueError('result and method metric versions differ')
        key = (row["map"], row["difficulty"], row["episode_id"])
        if key in seen or key not in tasks or row.get("episode_input_sha256") != tasks[key] or row.get("evaluation_batch_signature") != bindings[key]:
            raise ValueError("result input/execution coverage mismatch")
        if row.get("run_kind") != "formal" or str(row.get("reportable")).lower() not in {"true", "1"}:
            raise ValueError("nonformal result")
        if not validate_result(row):
            raise ValueError("unresolved infrastructure failure or exclusion; compare requires complete common inputs")
        for field, value in analysis[key].items():
            recorded = row.get(field)
            matches = (float(recorded) == float(value) if field == "goal_height_change_cm" and recorded not in (None, "")
                       else (recorded or None) == (value or None))
            if not matches:
                raise ValueError(f"result analysis field disagrees with selected input: {field}")
        seen.add(key)
    if seen != set(tasks):
        raise ValueError("missing results")
    return definition, tasks, rows


def compare_results(left, right, *, bootstrap_samples=2000, seed=0, input_mode='matched'):
    from .aggregate_metrics import aggregate_rows
    from .paired_statistics import paired_method_differences, condition_differences, method_statistics

    a, tasks_a, rows_a = load_formal_results(left)
    b, tasks_b, rows_b = load_formal_results(right)
    # Method, adapter and weights are precisely the independent variables.
    varying = {"method", "adapter_sha256", "checkpoint_sha256", "policy_definition"}
    if input_mode not in ('matched','native'):
        raise ValueError('input mode must be matched or native')
    native_fields = {'native_sensors','observation_contract','observation_protocol','goal_contract',
        'observation_dt_s','planning_interval_steps','planning_schedule','sensor_geometry_source'}
    if input_mode == 'native':
        varying |= native_fields
    def common_inputs(definition):
        shared = {k: v for k, v in definition.items() if k not in varying}
        shared['task_type'] = definition.get('task_type','pointgoal')
        # The released X-NavDP server clips the supplied 2D goal internally.
        # Legacy manifests included that model preprocessing in the external
        # goal description. Recognize only this exact, verified legacy form;
        # all other goal/observation differences remain comparison errors.
        if (definition.get("method") == "X-NavDP"
                and definition.get("trajectory_controller") == "shared_mpc_v1"
                and shared.get("goal_contract") == "[forward,left] meters with released 25 m radial cap"):
            shared["goal_contract"] = "[forward,left] meters"
        return shared
    if common_inputs(a) != common_inputs(b) or tasks_a != tasks_b or rows_a[0]["metric_contract_version"] != rows_b[0]["metric_contract_version"]:
        raise ValueError("methods use different input, robot, seed or shared execution versions")
    results = []
    for folder, rows, definition in ((left, rows_a, a), (right, rows_b, b)):
        groups = aggregate_rows(rows)
        results.append(dict(method=definition["method"], result_dir=str(Path(folder).resolve()), expected=len(tasks_a), completed=len(rows),
            model_goal_description=definition.get("goal_contract"),
            declared_inputs={k:definition.get(k) for k in sorted(native_fields)},
            groups=[{k: row[k] for k in ("group", "episodes", "algorithm_valid_episodes", "dynamic_safety_valid_episodes", *(metrics.PRIMARY_METRICS if rows[0]["metric_contract_version"] == metrics.VERSION else PRIMARY_METRICS))} for row in groups],
            condition_differences=condition_differences(rows, bootstrap_samples=bootstrap_samples, seed=seed),
            estimates=method_statistics(rows, bootstrap_samples=bootstrap_samples, seed=seed)))
    return dict(metric_contract_version=rows_a[0]["metric_contract_version"], input_mode=input_mode, paired_episodes=len(tasks_a), methods=results,
                paired_differences=paired_method_differences(rows_a, rows_b, bootstrap_samples=bootstrap_samples, seed=seed))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    from .policy_check import add_arguments
    add_arguments(commands.add_parser("check-policy", help="offline policy interface check on supplied RGB-D; no UE execution"))
    validate = commands.add_parser("validate", help="CPU-only benchmark integrity check")
    validate.add_argument("--source-root", type=Path, required=True)
    validate.add_argument("--social-occupancy-root", type=Path)
    validate.add_argument("--social-navmesh-root", type=Path)
    run = commands.add_parser("run", help="complete selected conditions, optionally one deterministic shard")
    run.add_argument("--source-root", type=Path, required=True)
    run.add_argument("--social-occupancy-root", type=Path)
    run.add_argument("--social-navmesh-root", type=Path)
    method = run.add_mutually_exclusive_group(required=True)
    run.add_argument("--guard", action="store_true", help="10 Hz people guard for --baseline proposals")
    method.add_argument("--baseline", choices=("flux", "navdp", "x-navdp", "navol"))
    method.add_argument("--native", help="registered model key from rac-baseline list")
    run.add_argument("--map-id", dest="maps", action="append", help="restrict to one scene, repeat for more")
    run.add_argument("--episode-index", type=int, help="zero-based episode per scene and difficulty, default all")
    run.add_argument("--max-steps", type=int, help="cap an integration check, excluded from formal results")
    run.add_argument("--dry-run", action="store_true", help="preview selected episodes without a full asset scan or UE")
    method.add_argument("--policy", help="public SDK policy as importable.module:factory")
    method.add_argument('--agent-config', type=Path, help='persistent navigation agent JSON configuration')
    run.add_argument("--method", help="method name required with --policy or --agent-config")
    run.add_argument("--policy-config", type=Path, help="JSON policy configuration")
    run.add_argument("--policy-code", type=Path, action="append")
    run.add_argument(
        "--robot-type",
        choices=("unitree_g1", "unitree_go2", "unitree_go2w", "dingo_o"),
        default="unitree_go2",
        help="robot appearance and camera condition used by this evaluation",
    )
    run.add_argument("--checkpoint", type=Path)
    run.add_argument('--actor-weights',type=Path,help='Optional NavDP spatial Actor export; original Critic and runner unchanged')
    run.add_argument("--server-port", type=int)
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--trajectory-controller", choices=("official", "shared_mpc_v1", "xnavdp_feedback_v1"), default="official")
    run.add_argument("--difficulty", choices=("static", "dynamic_moderate", "dynamic_high", "all"), default="all")
    run.add_argument("--selection-index", type=Path)
    run.add_argument("--selection-index-sha256")
    run.add_argument("--shard-costs", type=Path)
    run.add_argument("--shard-costs-sha256")
    run.add_argument("--num-shards", type=int, default=1)
    run.add_argument("--shard-index", type=int, default=0)
    run.add_argument("--resume", action="store_true")
    run.add_argument(
        "--record-every", type=int, default=DEFAULT_PRESENTATION_RECORD_EVERY,
        help=("save presentation views and audit depth every N control steps; "
              "policy RGB-D observations keep their normal schedule"),
    )
    run.add_argument(
        "--paced-fixed-tick", dest="unpaced_fixed_tick", action="store_false",
        help="retain engine wall-time frame pacing instead of the calibrated fast tick",
    )
    run.set_defaults(unpaced_fixed_tick=True)
    video = run.add_mutually_exclusive_group()
    video.add_argument("--video", dest="no_video", action="store_false", help="load presentation meshes and record third-person views")
    video.add_argument("--no-video", dest="no_video", action="store_true")
    run.set_defaults(no_video=True)
    run.add_argument("--keep-captures", action="store_true", help="retain raw observations after dashboard rendering")
    parallel = commands.add_parser("parallel", help="supervise configured isolated workers with persistent retries")
    parallel.add_argument("--config", type=Path, required=True)
    parallel.add_argument("--output-dir", type=Path, required=True)
    parallel.add_argument("--resume", action="store_true")
    merge = commands.add_parser("merge", help="reuse strict complete-lane merger")
    merge.add_argument("--output-dir", type=Path, required=True)
    compare = commands.add_parser("compare", help="read-only paired method comparison; writes JSON to stdout")
    compare.add_argument("--left", type=Path, required=True)
    compare.add_argument("--right", type=Path, required=True)
    compare.add_argument("--bootstrap-samples", type=int, default=2000)
    compare.add_argument("--bootstrap-seed", type=int, default=0)
    compare.add_argument('--input-mode', choices=('matched','native'), default='matched',
        help='matched inputs for controlled ablations; native inputs for complete-system comparison')
    args = parser.parse_args(argv)
    if args.command == "parallel":
        from .parallel_eval import run as run_parallel
        return run_parallel(read_json(args.config), args.output_dir, resume=args.resume)
    if args.command == "check-policy":
        from .policy_check import run_check
        return run_check(args)
    if args.command == "validate":
        result = validate_package(args.source_root, args.social_occupancy_root, args.social_navmesh_root)
    elif args.command == "compare":
        if args.bootstrap_samples < 1:
            parser.error("--bootstrap-samples must be positive")
        result = compare_results(args.left, args.right, bootstrap_samples=args.bootstrap_samples,
                                 seed=args.bootstrap_seed, input_mode=args.input_mode)
    elif args.command == "merge":
        return subprocess.call([sys.executable, "-m", "rac_harness.merge_parallel_results", "--output-dir", str(args.output_dir)])
    else:
        if bool(args.selection_index) != bool(args.selection_index_sha256):
            parser.error("--selection-index and --selection-index-sha256 must be supplied together")
        if bool(args.shard_costs) != bool(args.shard_costs_sha256):
            parser.error("--shard-costs and --shard-costs-sha256 must be supplied together")
        if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
            parser.error("invalid shard index/count")
        if args.max_steps is not None and args.max_steps < 1:
            parser.error("--max-steps must be positive")
        if args.episode_index is not None and args.episode_index < 0:
            parser.error("--episode-index must be non-negative")
        if args.native and (args.server_port is not None or args.trajectory_controller != 'official'):
            parser.error("--native provides its own controller and model process")
        if args.guard and not args.baseline:
            parser.error('--guard applies to --baseline proposals only')
        if args.baseline and args.trajectory_controller == 'official':
            args.trajectory_controller = 'shared_mpc_v1'
        if args.baseline == 'flux' and args.checkpoint is None:
            parser.error('--baseline flux requires --checkpoint')
        if args.baseline and args.baseline != 'flux' and (args.checkpoint is None or args.server_port is None):
            parser.error("--baseline requires --checkpoint and --server-port")
        if (args.policy or args.agent_config) and not args.method:
            parser.error("--policy/--agent-config requires --method")
        if args.baseline and (args.method or args.policy_config or args.policy_code):
            parser.error("--method/--policy-config/--policy-code require --policy")
        if args.agent_config and (args.policy_config or args.policy_code):
            parser.error('--agent-config cannot use --policy-config/--policy-code')
        if args.server_port is not None and not 1 <= args.server_port <= 65535:
            parser.error("server port must be in [1,65535]")
        if args.record_every < 1:
            parser.error("--record-every must be positive")
        if not args.dry_run:
            validate_package(args.source_root, args.social_occupancy_root, args.social_navmesh_root)
        return subprocess.call(run_command(args))
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
