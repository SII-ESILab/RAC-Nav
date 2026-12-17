"""Offline public-policy integration check using explicitly supplied sensor data.

This command never opens UE. Supplied recordings do not independently verify
camera binding, optical depth geometry, movement or collision behavior.
"""
import argparse
from dataclasses import asdict, fields, replace
import hashlib
import json
from pathlib import Path

import numpy as np

from .baseline_contracts import BENCHMARK_MAX_LINEAR_SPEED_MPS, BENCHMARK_MAX_ANGULAR_SPEED_RPS
from .policy_adapter import policy_factory
from .policy_sdk import (ActionSpec, ObservationSpec, PolicyObservation,
                         VelocityAction, TrajectoryAction, make_observation, to_unreal_action, measured_velocity, V4ObservationSpec, V4PolicyObservation, make_v4_observation, V4_OBSERVATION_PROTOCOL, LEGACY_OBSERVATION_PROTOCOL)


def check_policy(policy, samples, *, seed=19, observation_spec=None, action_spec=None,
                 trajectory_controller=None):
    """Exercise the actual reset/act implementation on allowed observations.

    Replaying seed A after seed B checks observable reset reproducibility only;
    it cannot inspect hidden model state or certify asynchronous shutdown.
    """
    observation_spec = observation_spec or ObservationSpec(
        camera_offset_cm=(20., 0., 23.), camera_rotation_deg=(0., -10., 0.))
    action_spec = action_spec or ActionSpec(.1, BENCHMARK_MAX_LINEAR_SPEED_MPS, BENCHMARK_MAX_ANGULAR_SPEED_RPS)
    samples = list(samples)
    if not samples:
        raise ValueError("at least one sensor sample is required")
    interval = float(getattr(policy, 'observation_dt_s', observation_spec.observation_dt_s))
    if interval not in (.05, .1):
        raise ValueError('public policy check supports .05 or .1 s sensor samples')
    observation_spec = replace(observation_spec, observation_dt_s=interval)
    v4 = isinstance(observation_spec, V4ObservationSpec)
    observations = []
    for i, sample in enumerate(samples):
        timestamp = float(sample["sim_time_s"]) if v4 else i*interval
        ego = np.zeros(2, np.float32) if i == 0 else measured_velocity(
            samples[i-1]['robot_pose_cm'], sample['robot_pose_cm'], interval)
        if v4:
            observations.append(make_v4_observation(sample['rgb_bgr'], sample['depth_cm'],
                sample['robot_pose_cm'], sample['goal_world_cm'], public_step=int(np.ceil(timestamp/.1-1e-8)),
                spec=observation_spec, sim_time_s=timestamp, previous_pose_cm=sample['previous_pose_cm'],
                previous_time_s=sample['previous_time_s'], intrinsic=sample['intrinsic'],
                camera_to_navigation_anchor=sample['camera_to_navigation_anchor'],
                sensor_geometry_source=str(sample['sensor_geometry_source'])))
            continue
        observations.append(make_observation(sample['rgb_bgr'], sample['depth_cm'],
            sample['robot_pose_cm'], sample['goal_world_cm'], public_step=int(np.ceil(timestamp/.1-1e-8)),
            spec=observation_spec, sim_time_s=timestamp, measured_ego_vw=ego))
    if v4 and any(b.sim_time_s <= a.sim_time_s for a,b in zip(observations, observations[1:])):
        raise ValueError("v4 offline sensor frames must have strictly increasing actual timestamps")
    sequences = []
    for episode_seed in (int(seed), (int(seed)+1) % 2**32, int(seed)):
        policy.reset(observation_spec, action_spec, seed=episode_seed)
        sequence = []
        next_plan_time = observations[0].sim_time_s
        for obs in observations:
            if v4 and obs.sim_time_s < next_plan_time - 1e-9:
                policy.observe(obs)
                continue
            if interval < .1 and not np.isclose(obs.sim_time_s/.1, round(obs.sim_time_s/.1)):
                policy.observe(obs)
                continue
            action = policy.act(obs)
            if v4:
                next_plan_time = obs.sim_time_s + .5
            mode = trajectory_controller or getattr(policy, 'trajectory_controller', 'official')
            if mode == 'shared_mpc_v1':
                if not isinstance(action, TrajectoryAction):
                    raise ValueError('shared MPC public policies must return TrajectoryAction')
                sequence.append({'requested':action.plan.to_dict(),
                                 'trajectory_controller':mode,
                                 'mpc_execution_verified':False})
            else:
                if mode != 'official':
                    raise ValueError('unsupported public trajectory controller')
                applied = to_unreal_action(action, action_spec)
                sequence.append({'requested':asdict(action), 'applied_unreal':applied})
        sequences.append(sequence)
    reproducible = sequences[0] == sequences[2]
    return {'schema_version':'public_policy_check_v1',
            'status':'passed' if reproducible else 'failed',
            'scope':'offline policy reset/act and sensor conversion; no UE execution or geometry verification',
            'observation_spec':asdict(observation_spec), 'action_spec':asdict(action_spec),
            'allowed_observation_fields':[f.name for f in fields(V4PolicyObservation if v4 else PolicyObservation)],
            'sample_count':len(observations), 'reset_seeds':[int(seed),(int(seed)+1)%2**32,int(seed)],
            'reset_sequence_reproducible':reproducible,
            'issues':[] if reproducible else ['same_seed_after_intervening_episode_changed_action_sequence'],
            'sequences':sequences,
            'sensor_checks':[{'public_step':o.public_step, 'rgb_shape':list(o.rgb.shape),
                'rgb_dtype':str(o.rgb.dtype), 'depth_shape':list(o.depth_m.shape),
                'depth_dtype':str(o.depth_m.dtype), 'depth_unit':'meters',
                'valid_depth_fraction':float(o.depth_valid.mean()),
                'depth_valid_min_m':float(o.depth_m[o.depth_valid].min()),
                'depth_valid_max_m':float(o.depth_m[o.depth_valid].max()),
                'goal_forward_left_m':o.goal_forward_left_m.tolist(),
                'readonly':all(not a.flags.writeable for a in (o.rgb,o.depth_m,o.depth_valid,o.goal_forward_left_m,o.intrinsic)),
                'bgr_to_rgb_exact':bool(np.array_equal(o.rgb,np.asarray(s['rgb_bgr'])[...,::-1])),
                'cm_to_m_exact':bool(np.array_equal(o.depth_m[o.depth_valid],
                    np.asarray(s['depth_cm'],dtype=np.float32).squeeze()[o.depth_valid]/100.))}
                for o,s in zip(observations,samples)],
            'observation_protocol':V4_OBSERVATION_PROTOCOL if v4 else LEGACY_OBSERVATION_PROTOCOL,
            'planning_interval_steps':5 if v4 else 1,
            'v4_sensor_checks':[{'sim_time_s':o.sim_time_s, 'previous_time_s':o.previous_time_s,
                'goal_forward_left_up_m':o.goal_forward_left_up_m.tolist(),
                'camera_to_navigation_anchor':o.camera_to_navigation_anchor.tolist(),
                'previous_from_current':o.previous_from_current.tolist(),
                'sensor_geometry_source':o.sensor_geometry_source} for o in observations] if v4 else [],
            'ue_sensor_geometry_verified':False, 'ue_action_response_verified':False,
            'reset_internal_state_inspected':False}


def check_planar_depth(depth_m, intrinsic, pixel_mask):
    """Compare axial/radial hypotheses on a caller-identified planar region.

    Residuals alone do not identify the surface or prove its real-world geometry.
    The caller must independently identify the plane and actual camera/binary.
    """
    depth=np.asarray(depth_m,dtype=float); k=np.asarray(intrinsic,dtype=float)
    mask=np.asarray(pixel_mask,dtype=bool)
    if depth.ndim!=2 or mask.shape!=depth.shape or k.shape!=(3,3) or not np.isfinite(k).all() or k[0,0]<=0 or k[1,1]<=0:
        raise ValueError('invalid depth, intrinsic or planar mask')
    valid=mask & np.isfinite(depth) & (depth>0)
    if valid.sum()<100:
        raise ValueError('planar comparison requires at least 100 valid pixels')
    v,u=np.nonzero(valid)
    rays=np.column_stack(((u-k[0,2])/k[0,0],(v-k[1,2])/k[1,1],np.ones(len(u))))
    results={}
    for name,points in [('distance_to_image_plane',rays*depth[valid,None]),
                        ('distance_to_camera',rays*depth[valid,None]/np.linalg.norm(rays,axis=1)[:,None])]:
        center=points.mean(axis=0);_,_,right=np.linalg.svd(points-center,full_matrices=False)
        normal=right[-1];normal=normal if normal[2]>=0 else -normal
        residual=np.abs((points-center)@normal)
        results[name]={'normal_camera_xyz':normal.tolist(), 'plane_offset_m':float(-center@normal),
                       'rms_residual_m':float(np.sqrt(np.mean(residual**2))),
                       'max_residual_m':float(residual.max())}
    return {'kind':'offline_planar_depth_hypothesis_comparison','valid_pixels':int(valid.sum()),
            'hypotheses':results,'geometry_verified':False,
            'scope':'requires independently identified real plane and camera/binary binding'}


def add_arguments(parser):
    parser.add_argument('--policy',required=True,help='importable.module:factory')
    parser.add_argument('--robot-type',default='unitree_go2',choices=('unitree_g1','unitree_go2','unitree_go2w','dingo_o'))
    parser.add_argument('--policy-config',type=Path)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--sample-npz',type=Path,action='append',required=True,
                        help='raw rgb_bgr, depth_cm, robot_pose_cm, goal_world_cm; repeat for a sequence')
    parser.add_argument('--seed',type=int,default=19)
    parser.add_argument('--max-linear-mps',type=float,default=BENCHMARK_MAX_LINEAR_SPEED_MPS)
    parser.add_argument('--max-angular-rps',type=float,default=BENCHMARK_MAX_ANGULAR_SPEED_RPS)
    parser.add_argument('--output',type=Path,required=True)
    return parser


def run_check(args):
    from rac_harness._runtime.unrealzoo.embodiment import embodiment_profile
    profile=embodiment_profile(args.robot_type)
    camera_offset_cm=profile.policy_camera_target_actor_local_cm
    if args.robot_type == 'unitree_go2':
        from rac_harness._runtime.unrealzoo.robot_geometry import GO2_POLICY_CAMERA_CM
        camera_offset_cm=GO2_POLICY_CAMERA_CM
    if args.robot_type == 'unitree_g1':
        from rac_harness._runtime.unrealzoo.robot_geometry import G1_ACTOR_UNIFORM_SCALE
        camera_offset_cm=tuple(v*G1_ACTOR_UNIFORM_SCALE for v in camera_offset_cm)
    observation_spec=ObservationSpec(horizontal_fov_deg=profile.policy_camera_horizontal_fov_deg,
        camera_offset_cm=camera_offset_cm,
        camera_rotation_deg=profile.policy_camera_rotation_deg)
    config=json.loads(args.policy_config.read_text()) if args.policy_config else {}
    if not isinstance(config,dict):raise ValueError('policy config must be a JSON object')
    protocol=config.get('observation_protocol', LEGACY_OBSERVATION_PROTOCOL)
    if protocol not in (LEGACY_OBSERVATION_PROTOCOL,V4_OBSERVATION_PROTOCOL):
        raise ValueError('unsupported observation_protocol')
    v4=protocol==V4_OBSERVATION_PROTOCOL
    if v4:
        if config.get('trajectory_controller') != 'shared_mpc_v1':
            raise ValueError('v4 requires shared_mpc_v1')
        observation_spec=V4ObservationSpec(horizontal_fov_deg=observation_spec.horizontal_fov_deg,
            camera_offset_cm=observation_spec.camera_offset_cm,
            camera_rotation_deg=observation_spec.camera_rotation_deg)
    if not 0<=args.seed<2**32:raise ValueError('seed must be in [0,2**32)')
    samples=[];sources=[]
    for path in args.sample_npz:
        with np.load(path,allow_pickle=False) as z:
            keys=('rgb_bgr','depth_cm','robot_pose_cm','goal_world_cm')
            if v4:
                keys+=('sim_time_s','previous_pose_cm','previous_time_s','intrinsic',
                       'camera_to_navigation_anchor','sensor_geometry_source')
            samples.append({k:z[k].copy() for k in keys})
        sources.append({'path':str(path.resolve()),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    policy=policy_factory(args.policy)(config=config,checkpoint=str(args.checkpoint) if args.checkpoint else None)
    try:
        report=check_policy(policy,samples,seed=args.seed,observation_spec=observation_spec,
                            action_spec=ActionSpec(.1,args.max_linear_mps,args.max_angular_rps),
                            trajectory_controller=config.get('trajectory_controller','official'))
    finally:
        if callable(getattr(policy,'close',None)):policy.close()
    report['sample_sources']=sources
    report['entrypoint']=args.policy
    report['robot_type']=args.robot_type
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    return 0 if report['status']=='passed' else 1


def main(argv=None):
    return run_check(add_arguments(argparse.ArgumentParser(description=__doc__)).parse_args(argv))


if __name__=='__main__':raise SystemExit(main())
