#!/usr/bin/env python3
"""Unified NavDP/X-NavDP UnrealZoo evaluation entrypoint.

The policy server is started separately.  This process selects packaged
episodes, runs the UnrealZoo adapter, renders the standard multiview
dashboard, and removes raw capture frames after rendering.
"""

from __future__ import annotations

import argparse
import importlib
import sys
import time
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from rac_harness import unrealzoo_baseline_runner as runner
from rac_navbench.algorithm_source import ALGORITHM_ROOT, add_algorithm_source
from rac_harness.baseline_contracts import (
    DEFAULT_DASHBOARD_MAX_FRAMES,
    DEFAULT_EPISODE_STARTUP_SLEEP_S,
    DEFAULT_PRESENTATION_RECORD_EVERY,
    DEFAULT_SERVER_TIMEOUT_S,
)

BASELINE_SPECS = {
    "flux": {"method":"FLUX", "adapter":"rac_harness.agent_flux", "port":0, "checkpoint":None},
    "navol": {
        "method": "NavOL",
        "adapter": "rac_harness.trajectory_guard_adapter",
        "port": 8092,
        "checkpoint": ALGORITHM_ROOT / "baselines" / "navol" / "checkpoints" / "navol-mpc-iter1000.pt",
    },
    "navdp": {
        "method": "NavDP",
        "adapter": "rac_harness.trajectory_guard_adapter",
        "port": 8090,
        "checkpoint": ALGORITHM_ROOT / "baselines" / "navdp" / "checkpoints" / "navdp-cross-modal.ckpt",
    },
    "x-navdp": {
        "method": "X-NavDP",
        "adapter": "rac_harness.trajectory_guard_adapter",
        "port": 8091,
        "checkpoint": ALGORITHM_ROOT / "baselines" / "x_navdp" / "checkpoints" / "x-navdp_posttrain.ckpt",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    method = parser.add_mutually_exclusive_group(required=True)
    parser.add_argument("--guard", action="store_true", help="apply the 10 Hz people guard to --baseline")
    method.add_argument("--baseline", choices=tuple(BASELINE_SPECS))
    method.add_argument("--native", help="registered PointGoal or VLN model (see baselines/README.md)")
    method.add_argument("--policy", help="public SDK policy as importable.module:factory")
    method.add_argument("--agent-config", type=Path, help="persistent navigation agent JSON configuration")
    parser.add_argument("--method", help="method name required with --policy or --agent-config")
    parser.add_argument("--policy-config", type=Path, help="policy-only JSON configuration")
    parser.add_argument("--policy-code", type=Path, action="append", help="additional method implementation file to bind")
    parser.add_argument("--map-id", action="append", dest="maps", help="repeat to evaluate multiple maps")
    parser.add_argument("--trajectory-controller", choices=("official", "shared_mpc_v1", "xnavdp_feedback_v1"), default="official")
    parser.add_argument("--difficulty", choices=(*runner.DIFFICULTIES, "all"), default="all")
    parser.add_argument("--episode-index", type=int, default=0)
    parser.add_argument("--episodes-per-map", type=int, default=None)
    parser.add_argument("--all-episodes", action="store_true")
    parser.add_argument("--contact-stuck-early-stop", action="store_true",
                        help="fail after five simulated seconds of stationary human contact")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="debug-only per-episode step cap; capped results are marked smoke",
    )
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--source-root", type=Path, default=runner.SOURCE_ROOT)
    parser.add_argument("--social-navmesh-root", type=Path,
                        help="Released navmesh/<split> with per-map surface.npz")
    parser.add_argument("--social-occupancy-root", type=Path,
                        help="Released Social Occupancy assets; defaults to package manifest")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--actor-weights",type=Path,
                        help="NavDP spatial SFT export; keep the same server checkpoint as independent Critic")
    parser.add_argument("--server-port", type=int, default=None)
    parser.add_argument(
        "--server-timeout-s", type=float, default=DEFAULT_SERVER_TIMEOUT_S
    )
    parser.add_argument(
        "--robot-type",
        choices=("dingo", "unitree_g1", "unitree_go2", "unitree_go2w", "dingo_o"),
        default="unitree_go2",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--selection-index", type=Path)
    parser.add_argument("--selection-index-sha256")
    parser.add_argument("--shard-costs", type=Path)
    parser.add_argument("--shard-costs-sha256")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--runtime-error-retries", type=int, default=2)
    parser.add_argument(
        "--unrealcv-batch-mode",
        choices=("legacy", "explicit_vbatch"),
        default="legacy",
    )
    parser.add_argument(
        "--motion-window-step-mode",
        choices=("next_tick_pause_v1", "single_timer_pause_v1"),
        default="next_tick_pause_v1",
    )
    parser.add_argument(
        "--sleep-time", type=int, default=DEFAULT_EPISODE_STARTUP_SLEEP_S
    )
    parser.add_argument(
        "--dashboard-max-frames", type=int, default=DEFAULT_DASHBOARD_MAX_FRAMES
    )
    parser.add_argument(
        "--record-every", type=int, default=DEFAULT_PRESENTATION_RECORD_EVERY
    )
    parser.add_argument(
        "--unpaced-fixed-tick", action="store_true",
        help="remove engine frame waiting after calibrating the native tick",
    )
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--keep-captures", action="store_true")
    parser.add_argument(
        "--pedestrian-control-mode",
        choices=("navmesh", "scripted"),
        default=None,
        help="optional dynamic visualization override",
    )
    parser.add_argument(
        "--visualization-only",
        action="store_true",
        help="mark output as qualitative visualization only",
    )
    parser.add_argument("--visualization-max-steps", type=int, default=None)
    parser.add_argument(
        "--preopen-doors",
        action="store_true",
        default=True,
        help="pre-open configured interactive doors before every UE rollout (mandatory)",
    )
    parser.add_argument("--door-preopen-settle-s", type=float, default=0.15)
    parser.add_argument("--resume-existing-artifact", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.guard:
        if not args.baseline or args.trajectory_controller != 'shared_mpc_v1':
            parser.error('--guard requires --baseline and --trajectory-controller shared_mpc_v1')
        from .flux_shield import DETECTOR_ENV
        import os
        if not Path(os.environ.get(DETECTOR_ENV, '')).is_file():
            parser.error(f'--guard requires {DETECTOR_ENV} pointing to a local detector checkpoint')
    if args.native:
        from baselines.launch import configure
        configure(args, parser)
    if args.trajectory_controller == 'xnavdp_feedback_v1' and args.baseline != 'navdp':
        parser.error('--trajectory-controller xnavdp_feedback_v1 requires --baseline navdp')
    if args.baseline == 'flux' and (args.checkpoint is None or args.trajectory_controller != 'shared_mpc_v1'):
        parser.error('FLUX requires --checkpoint and --trajectory-controller shared_mpc_v1')
    if args.actor_weights is not None and args.baseline != 'navdp':
        parser.error('--actor-weights requires --baseline navdp')
    if bool(args.selection_index) != bool(args.selection_index_sha256):
        parser.error("--selection-index and --selection-index-sha256 must be supplied together")
    if bool(args.shard_costs) != bool(args.shard_costs_sha256):
        parser.error("--shard-costs and --shard-costs-sha256 must be supplied together")
    if (args.policy or args.agent_config) and not args.method:
        parser.error("--policy/--agent-config requires --method")
    if args.baseline and (args.method or args.policy_config or args.policy_code):
        parser.error("--method/--policy-config/--policy-code require --policy")
    if args.agent_config and (args.policy_config or args.policy_code):
        parser.error('--agent-config cannot use --policy-config/--policy-code')
    if args.episodes_per_map is not None and args.episodes_per_map < 1:
        parser.error("--episodes-per-map must be positive")
    if args.episode_index < 0:
        parser.error("--episode-index must be non-negative")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if args.record_every < 1:
        parser.error("--record-every must be positive")
    if args.unpaced_fixed_tick and args.motion_window_step_mode != "single_timer_pause_v1":
        parser.error("--unpaced-fixed-tick requires --motion-window-step-mode single_timer_pause_v1")
    if args.num_shards < 1:
        parser.error("--num-shards must be positive")
    if not 0 <= args.shard_index < args.num_shards:
        parser.error("--shard-index must be in [0, --num-shards)")
    if args.all_episodes and args.episodes_per_map is not None:
        parser.error("--all-episodes and --episodes-per-map are mutually exclusive")
    if args.all_episodes and args.episode_index != 0:
        parser.error("--all-episodes cannot be combined with --episode-index")
    if args.seed != 0:
        parser.error("the standardized benchmark requires seed=0")
    return args


def selection_args(args: argparse.Namespace) -> SimpleNamespace:
    difficulties = (["static", "dynamic_moderate", "dynamic_high"]
                    if args.difficulty == "all" else [args.difficulty])
    maps = args.maps or sorted({map_id for level in difficulties
                               for map_id in runner.discover_maps(args.source_root.resolve(), level)})
    return SimpleNamespace(
        source_root=args.source_root.resolve(),
        selection_index=getattr(args, 'selection_index', None),
        selection_index_sha256=getattr(args, 'selection_index_sha256', None),
        shard_costs=getattr(args, 'shard_costs', None),
        shard_costs_sha256=getattr(args, 'shard_costs_sha256', None),
        maps=maps,
        difficulties=difficulties,
        episode_index=None if args.all_episodes or args.episodes_per_map else args.episode_index,
        episodes_per_map=args.episodes_per_map,
        canary=False,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
    )


def print_selection(args: argparse.Namespace) -> int:
    selected = runner.load_selection(selection_args(args))
    print(f"Selected episodes: {len(selected)}")
    for item in selected:
        episode = item["episode"]
        print(
            f"- map={item['map_id']} difficulty={item['difficulty']} "
            f"episode_index={item['episode_index']} episode_id={episode['episode_id']} "
            f"start={episode['robot']['start']} goal={episode['robot']['goal']}"
        )
    return 0


def output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir is not None:
        return args.output_dir
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return (
        PROJECT_ROOT
        / "recordings"
        / "baselines"
        / f"{runner.safe_name(args.baseline or args.method)}_{args.robot_type}_{stamp}"
    )


def main() -> int:
    args = parse_args()
    args.source_root = args.source_root.resolve()
    if args.dry_run:
        return print_selection(args)

    spec = BASELINE_SPECS.get(args.baseline)
    checkpoint = ((args.checkpoint or spec["checkpoint"]).resolve() if spec
                  else args.checkpoint.resolve() if args.checkpoint else None)
    port = int(args.server_port or (spec["port"] if spec else 0))
    selected = selection_args(args)
    if not selected.maps:
        raise SystemExit(f"no maps found under {args.source_root}")

    resolved = argparse.Namespace(
        method=(spec["method"] + (" + Guard" if args.guard else "")) if spec else args.method,
        rac_policy=args.baseline,
        rac_guard=args.guard,
        policy=args.policy,
        policy_config=args.policy_config,
        policy_code=args.policy_code,
        checkpoint=checkpoint,
        actor_weights=args.actor_weights,
        server_port=port,
        server_timeout_s=float(args.server_timeout_s),
        robot_type=args.robot_type,
        trajectory_controller=args.trajectory_controller,
        seed=int(args.seed),
        output_dir=output_dir(args),
        source_root=args.source_root,
        agent_config=args.agent_config,
        selection_index=args.selection_index,
        selection_index_sha256=args.selection_index_sha256,
        shard_costs=args.shard_costs,
        shard_costs_sha256=args.shard_costs_sha256,
        social_navmesh_root=getattr(args, "social_navmesh_root", None),
        social_occupancy_root=getattr(args, "social_occupancy_root", None),
        maps=list(selected.maps),
        difficulties=list(selected.difficulties),
        episode_index=selected.episode_index,
        episodes_per_map=selected.episodes_per_map,
        max_steps=args.max_steps,
        contact_stuck_early_stop=args.contact_stuck_early_stop,
        num_shards=int(args.num_shards),
        shard_index=int(args.shard_index),
        canary=bool(
            not args.all_episodes
            and selected.episode_index is None
            and selected.episodes_per_map is None
        ),
        sleep_time=int(args.sleep_time),
        no_video=bool(args.no_video),
        keep_captures=bool(args.keep_captures),
        dashboard_max_frames=int(args.dashboard_max_frames),
        record_every=int(args.record_every),
        unpaced_fixed_tick=bool(args.unpaced_fixed_tick),
        runtime_error_retries=int(getattr(args, "runtime_error_retries", 0)),
        unrealcv_batch_mode=args.unrealcv_batch_mode,
        motion_window_step_mode=args.motion_window_step_mode,
        pedestrian_control_mode=getattr(args, "pedestrian_control_mode", None),
        visualization_only=bool(getattr(args, "visualization_only", False)),
        visualization_max_steps=getattr(args, "visualization_max_steps", None),
        preopen_doors=bool(getattr(args, "preopen_doors", True)),
        door_preopen_settle_s=float(
            getattr(args, "door_preopen_settle_s", 0.15)
        ),
        resume_existing_artifact=bool(args.resume_existing_artifact),
    )
    if spec:
        add_algorithm_source()
    adapter_module = importlib.import_module("rac_harness.trajectory_guard_adapter" if args.guard else spec["adapter"] if spec else
        "baselines.native.adapter" if args.native else
        "rac_harness.agent_adapter" if args.agent_config else "rac_harness.policy_adapter")
    if args.native:
        from baselines.native.camera_rig import install_private_cameras
        from baselines.native.camera_profiles import load_profile
        install_private_cameras(runner, load_profile(args.native))
    return runner.run(resolved, adapter_module)


if __name__ == "__main__":
    raise SystemExit(main())
