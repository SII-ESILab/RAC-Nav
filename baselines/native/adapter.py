"""Native model bridge on the benchmark's existing sensor/control/scoring path."""
from __future__ import annotations

import math
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from rac_harness import policy_adapter as public
from .common import ROOT,registry,HOME,read_json,write_json
from .native_context import uses_native_context,native_control_context
from .trajectory_control import NativeTrajectoryTracker,NativeStopAction
from .model_startup import ModelStartup

policy_factory = public.policy_factory
policy_config = public.policy_config
validate_server = public.validate_server
close_policy = public.close_policy


def adapter_identity(args):
    config=public.policy_config(args)
    method=registry()[config['method_key']]
    checkpoint=getattr(args,'checkpoint',None)
    directory=checkpoint is not None and Path(checkpoint).is_dir()
    target=SimpleNamespace(**vars(args)) if directory else args
    if directory:target.checkpoint=None
    identity = public.adapter_identity(target)
    if directory:
        args._bound_policy_config=target._bound_policy_config;args._bound_policy_factory=target._bound_policy_factory
        paths=sorted(p for p in Path(checkpoint).rglob('*') if p.is_file() and '.cache' not in p.parts and p.suffix not in ('.aria2',))
        stats={str(p.relative_to(checkpoint)):[p.stat().st_size,p.stat().st_mtime_ns] for p in paths}
        cache=HOME/'checkpoint_bindings'/(config['method_key']+'.json')
        previous=read_json(cache,{})
        if previous.get('file_stats')!=stats:
            from rac_harness.result_integrity import file_sha256,object_sha256
            files={str(p.relative_to(checkpoint)):file_sha256(p) for p in paths}
            previous=dict(file_stats=stats,files=files,sha256=object_sha256(files));write_json(cache,previous)
        identity['checkpoint_sha256']=previous['sha256']
        identity['policy_definition']['checkpoint_files']=previous['files']
    identity['policy_state_inputs'] = {'odometry': 'actual own pose relative to initial pose; no route or actor state'}
    identity['task_type'] = method['task_type']
    if config['method_key']=='navid':
        from .navid_adapter import REVISION
        identity['method_adapter_revision']=REVISION
        identity['native_text_parser']='complete generated text, strip whitespace and lowercase; no final-character deletion'
    if config['method_key']=='navida':
        from .navida_adapter import REVISION,HISTORY_WINDOW
        identity['method_adapter_revision']=REVISION
        identity['visual_history']=dict(observation_window=HISTORY_WINDOW,historical_images=8,
            current_frame_additional=True,sampling='released uniform_sample_with_ends')
    if config['method_key']=='viplanner':
        from .viplanner_adapter import REVISION,auxiliary_identity
        identity['method_adapter_revision']=REVISION
        identity['viplanner_auxiliary_sha256']=auxiliary_identity(ROOT/method['project'],ROOT/method['weights'])
    if config['method_key']=='omninav':
        from .omni_polar import REVISION
        identity['method_adapter_revision']=REVISION
        identity['native_polar_action']=dict(radius='norm(action[0])',bearing='recover_angle[0]',
            execution='physical shared MPC; retain learned bearing and facing; no NavMesh/teleport',
            pacing='one native decision per reached waypoint (released GO_TOWARD_POINT), bounded re-query when blocked')
    if config['method_key']=='socialnav':
        from .socialnav_weights import REVISION
        identity['method_adapter_revision']=REVISION
        identity['released_loader_repair']='restore action-expert tensors re-initialized by from_pretrained (AMAP-EAI/SocialNav#10)'
    if config['method_key']=='janusvln':
        from .janus_history import REVISION
        identity['method_adapter_revision']=REVISION
        identity['visual_history']=dict(historical_frames=8,current_frame_additional=True,
            sampling='released linspace(0, history_length, num_history + 1)')
    if config['method_key']=='navol':
        from .navol_adapter import REVISION,initialization_path
        from rac_harness.result_integrity import file_sha256
        identity['method_adapter_revision']=REVISION
        identity['encoder_initialization_sha256']=file_sha256(initialization_path(ROOT))
    if config['method_key']=='socialnav-map':
        from .socialmap_adapter import REVISION
        from .socialmap_perception import weights_path
        from rac_harness.result_integrity import file_sha256
        identity['method_adapter_revision']=REVISION
        identity['perceived_humans']=dict(source='native RGB-D and own odometry only',
            checkpoint_sha256=file_sha256(weights_path(ROOT)),privileged_actor_state=False,
            detector='torchvision MaskRCNN ResNet50 FPN COCO_V1')
    if config['method_key'] in ('flux','limo','lightnav-0','navgpt-vla'):
        identity['native_heading_tracking']=dict(source='native path_yaw_rad',
            alignment='measured_se2_path_progress_v1',stationary_rotations='retained',model_timestamps='not supplied')
    if config['method_key']=='falcon':
        from .falcon_actions import FORWARD_M,TURN_RAD
        identity['native_discrete_actions']=dict(source_commit='d15ef512c4b1451f9daeaf6d4d7ecc702ed57430',
            forward_m=FORWARD_M,turn_rad=TURN_RAD,goal_bearing='atan2(left,forward)',
            stop='terminate immediately; success still requires the frozen goal region',
            execution='bounded UE velocities over integer 0.1 s control steps; physical inertia/collisions retained')
    if method['task_type']=='vln':
        identity.update(goal_contract='none; full language instruction only',
            online_policy_inputs=['RGB observations','complete instruction','permitted native history'],
            native_sensors={'observation_dt_s':.1,'views':[dict(name='front',width=640,height=360,hfov_deg=90.,yaw_deg=0.,pitch_deg=0.,depth=False)]})
        if config.get('sensors'):identity['native_sensors']=config['sensors']
    if config.get('camera_profile'):
        profile=config['camera_profile']
        # camera_profile is the runner's reserved benchmark body-camera key.
        # Keep it intact; method observations use their separate paused rig.
        identity['method_camera_profile']=profile
        identity['method_ego_visibility']=config.get('ego_visibility')
        identity['native_sensors']={'schema':profile['schema'],
            'observation_dt_s':profile['observation_dt_s'],'views':profile['views']}
        identity['online_policy_inputs']=['declared method camera observations',
            'complete instruction' if method['task_type']=='vln' else '2D robot-forward-left PointGoal',
            'permitted native history and actual own odometry']
    identity["native_output"] = method["output"]
    identity["observation_contract"] = "native_" + method["task_type"] + "_camera_v1"
    if method["task_type"] == "vln":
        identity["planning_schedule"] = "native_vln_controller"
        identity["policy_action_type"] = method["output"]
    return identity


class NativeController(public.PolicyController):
    def __init__(self, config, episode, args, trace_path):
        super().__init__(config, episode, args, trace_path)
        self.runtime_config = config
        self.method_rig = None
        self.native_context=uses_native_context(self.config,v4=False)
        self.native_stopped=False
        self.observation_dt_s=float(self.config.get('observation_dt_s',.1))
        self.model_startup=ModelStartup(self.config.get('parallel_model_startup',False),
            self.trace_path.parent/'model_startup.json')
        if self.tracker is not None:self.tracker=NativeTrajectoryTracker(self.tracker.config)
        if self.config.get('method_key') in ('falcon','socialnav-map'):self.task_terminal=self._falcon_terminal

    @property
    def wants_rgb_context(self):
        return not self.native_context

    @property
    def supports_sensorless_context_update(self):
        return self.native_context

    def bind_environment(self, sim, camera, recorder):
        profile = self.config.get('camera_profile')
        if profile:
            from .camera_rig import MethodCameraRig
            self.method_rig = MethodCameraRig(sim, self.runtime_config, profile,
                self.trace_path.parent, record_every=getattr(self.args, 'record_every', 10),
                exclude_ego_depth=self.config.get('exclude_ego_depth', False))
        self.model_startup.wait()

    def start(self):
        self.model_startup.start(self._start)

    def _start(self):
        # The public SDK owns reuse/reset. Bind its policy's evidence directory
        # before start() invokes reset, for both fresh and resident instances.
        policy=getattr(self.args,'_policy_instance',None)
        if policy is None:
            policy=self.factory(config=self.config,checkpoint=self.checkpoint)
            self.args._policy_instance=policy
        bind=getattr(policy,'bind_episode',None)
        if bind is not None and self.config.get('episode_local_model_logs'):
            bind(self.trace_path.parent)
        super().start()

    def stop(self):
        try:
            if self.model_startup.started is not None:self.model_startup.wait()
        finally:
            super().stop()

    def _observation(self, depth_cm, pose, step, rgb, timestamp):
        if self.native_context:
            velocity=(np.zeros(2,np.float32) if self._previous_pose is None else
                public.measured_velocity(self._previous_pose,pose,timestamp-self._previous_time))
            observation=native_control_context(pose,self.goal,int(step)+1,timestamp,velocity)
            self._previous_pose,self._previous_time=list(pose),timestamp
        else:
            observation = super()._observation(depth_cm, pose, step, rgb, timestamp)
        if observation is not None and self.method_rig is not None:
            if getattr(self.policy,'requires_camera',True):
                self.policy.sensor_arrays = self.method_rig.capture(pose,
                    public_step=int(step)+1, sim_time_s=timestamp)
            import time
            self.native_observation_ready_ns = time.perf_counter_ns()
        return observation

    def _policy_act(self, observation, ready_ns):
        prediction=super()._policy_act(observation,
            getattr(self, 'native_observation_ready_ns', ready_ns))
        if isinstance(prediction,NativeStopAction):
            self.native_stopped=True
            self.trace.write(json.dumps(dict(event='native_STOP',public_step=observation.public_step,
                sim_time_s=observation.sim_time_s,source='native policy output'))+'\n')
        return prediction

    def _falcon_terminal(self,row):
        from rac_harness.metric_contract import goal_success
        if goal_success(row['robot_pose'],self.goal):return 'success'
        if self.native_stopped:return 'failed'
        return None

    def set_initial_pose(self, pose):
        super().set_initial_pose(pose)
        self.anchor = np.asarray(pose, float)

    def update_context(self, depth_cm, robot_pose_cm, _agent_states, step, rgb_bgr=None):
        pose = np.asarray(robot_pose_cm, float)
        dx, dy, dz = (pose[:3]-self.anchor[:3])/100.
        yaw = math.radians(self.anchor[4])
        self.policy.ego_pose = np.array([dx*math.cos(yaw)+dy*math.sin(yaw),
            dx*math.sin(yaw)-dy*math.cos(yaw), dz, math.radians(self.anchor[4]-pose[4])])
        return super().update_context(depth_cm, robot_pose_cm, _agent_states, step, rgb_bgr=rgb_bgr)


def build_controller(config, episode, args, trace_path):
    method=registry()[public.policy_config(args)['method_key']]
    if method['task_type']=='vln':
        from .vln_controller import NativeVLNController
        return NativeVLNController(config,episode,args,trace_path)
    return NativeController(config, episode, args, trace_path)


def prepare_episode(episode,args):
    if registry()[public.policy_config(args)['method_key']]['task_type']=='vln':
        from rac_harness.vln_arrival import load_task
        return load_task(args.source_root,episode)
    return None


def score_episode(episode,status,result,episode_dir,runtime_s,max_steps,error=None,**kwargs):
    from rac_harness import metrics
    task=Path(episode_dir)/'vln_task.json'
    if task.is_file():kwargs['vln_task']=json.loads(task.read_text())
    row=metrics.compute_metrics(episode,status,result,episode_dir,runtime_s,max_steps,error,**kwargs)
    metadata=read_json(Path(episode_dir)/'metadata.json',{})
    termination=metadata.get('evaluation_only_stuck_early_stop',{})
    if termination.get('evaluation_termination_version'):
        row.update(evaluation_termination_version=termination['evaluation_termination_version'],
            early_stop_triggered=termination.get('early_stop_triggered',False),
            termination_reason=termination.get('reason'),contact_duration_censored=status=='stuck_timeout')
    return row
