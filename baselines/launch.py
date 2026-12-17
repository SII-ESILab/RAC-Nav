"""Prepare a registered model for the standard RAC-Nav episode runner."""
import json
from pathlib import Path

from .native.camera_profiles import load_profile
from .native.camera_visibility import EGO_EXCLUDED
from .native.model_registry import evaluation_checkpoint, projects_root, registry


def describe(key):
    model = registry()[key]
    root = projects_root().expanduser().resolve()
    assets = {
        'socialnav-map': ['.weights/maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth', 'deployment/vendor/huatu3.py'],
        'navol': ['.weights/models/navdp-cross-modal.ckpt'],
        'viplanner': ['.weights/model.yaml', 'deployment/mask2former/model.pth',
                      'deployment/mask2former/mask2former_r50_coco.py',
                      'deployment/_base_/datasets/coco_panoptic.py', 'deployment/_base_/default_runtime.py'],
    }
    extra = [root/model['project']/path for path in assets.get(key, [])]
    shared = root/'_shared/weights'
    if key == 'streamvln':
        extra.extend([shared/'siglip-so400m-patch14-384/config.json', shared/'streamvln-tokenizer/tokenizer.json'])
    if key == 'internvla-n1':
        extra.append(shared/'depth-anything-v2-small/depth_anything_v2_metric_hypersim_vits.pth')
    return dict(auxiliary=extra, name=model['name'], task=model['task_type'], upstream=model['repository_url'],
                source=root/model['source'], python=root/model['environment']/'bin/python',
                checkpoint=evaluation_checkpoint(key, model, root))


def configure(args, parser):
    key = args.native
    if key not in registry():
        parser.error(f"Unknown method {key}. Available methods: {', '.join(registry())}")
    if args.method or args.policy_config or args.checkpoint or args.policy_code or args.actor_weights:
        parser.error('--native uses the registered configuration and checkpoint')
    info = describe(key)
    profile = load_profile(key)
    if not args.dry_run:
        for field in ('python','source','checkpoint'):
            path = info[field]
            if path is not None and not path.exists():
                parser.error(f'{key}: missing {field} at {path}. See baselines/README.md')
        for path in info['auxiliary']:
            if not path.is_file() or not path.stat().st_size:
                parser.error(f'{key}: missing auxiliary asset at {path}. See baselines/README.md')
    args.trajectory_controller = 'official' if key in ('falcon', 'socialnav-map') else 'shared_mpc_v1'
    args.method = info['name']
    args.policy = 'baselines.native.remote:create_policy'
    args.checkpoint = info['checkpoint']
    args.policy_code = sorted(Path(__file__).with_name('native').glob('*.py'))
    if args.dry_run:
        return
    if args.output_dir is None:
        parser.error('--native requires --output-dir')
    config = dict(method_key=key, task_type=info['task'], trajectory_controller=args.trajectory_controller,
                  episode_local_model_logs=True, array_transport='mmap', depth_capture_mode='direct',
                  observation_dt_s=profile['observation_dt_s'], camera_profile=profile,
                  ego_visibility=EGO_EXCLUDED, exclude_ego_depth=True,
                  navigation_output_revision='native_actions_pose_yaw_v3')
    args.policy_config = args.output_dir.resolve()/'.runtime_native'/'policy.json'
    args.policy_config.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(config, indent=2, sort_keys=True)+'\n'
    if args.policy_config.exists():
        if args.policy_config.read_text() != body:
            parser.error('output contains a different model configuration')
    else:
        with args.policy_config.open('x') as f:
            f.write(body)
