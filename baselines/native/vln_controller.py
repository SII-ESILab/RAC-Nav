"""Instruction-only native VLN with explicit native STOP and real control ticks."""
from __future__ import annotations

from collections import deque
import json
import math
from pathlib import Path
import time

import numpy as np
from rac_harness.agent_actions import Primitives
from rac_harness.policy_sdk import ActionSpec, VelocityAction, to_unreal_action, measured_velocity
from rac_harness.policy_call_log import PolicyCallLog
from rac_harness.shared_trajectory_control import SharedTrajectoryTracker, SharedControlConfig
from rac_harness.trajectory_plan import TrajectoryPlan
from rac_harness.baseline_contracts import UNREAL_CHARACTER_TURN_RATE_DEG_S, unreal_render_intrinsic
from rac_harness import vln_arrival
from .common import registry
from .remote import NativeProcess
from .native_context import uses_native_context
from .trajectory_control import NativeTrajectoryTracker,plan_from_output
from .omni_polar import arrival_paced_output
from rac_harness.shared_trajectory_control import _pose
from .model_startup import ModelStartup


class NativeVLNController:
    uses_gym_observations=False
    observation_dt_s=.1
    @property
    def wants_rgb_context(self):
        return not uses_native_context(self.settings)

    @property
    def supports_sensorless_context_update(self):
        return uses_native_context(self.settings)

    def __init__(self,config,episode,args,trace_path):
        self.config=config;self.episode=episode;self.args=args;self.task=args._agent_task
        self.settings=json.loads(Path(args.policy_config).read_text());self.key=self.settings['method_key']
        self.info=registry()[self.key]
        self.path=Path(trace_path);self.path.parent.mkdir(parents=True,exist_ok=True)
        self.model_startup=ModelStartup(self.settings.get('parallel_model_startup',False),
            self.path.parent/'model_startup.json')
        self.calls=PolicyCallLog(self.path.parent/'policy_calls.jsonl')
        limits=config['keyboard_control']
        max_v=float(limits.get('movement_speed',100.))/100.
        max_w=math.radians(math.radians(float(limits.get('turn_speed',30.))))*UNREAL_CHARACTER_TURN_RATE_DEG_S
        self.action_spec=ActionSpec(.1,max_v,max_w)
        self.primitives=Primitives(max_v,max_w)
        self.tracker=NativeTrajectoryTracker(SharedControlConfig())
        self.pending=deque();self.mode='idle';self.stopped=False;self.over=False;self.steps=0;self.timestamp=0.
        self.arrival_decision=None
        self.next_decision=0.;self.current_action=((0.,0.),0,0);self.trace=[];self.last_usage=None
        self.observation_spec=dict(rgb_shape=[360,640,3],horizontal_fov_deg=90.,depth_unit='meters')
        if self.settings.get('camera_profile'):
            from .camera_profiles import observation_spec
            self.observation_spec=observation_spec(self.settings['camera_profile'])

    def start(self):
        self.model_startup.start(self._start)

    def _start(self):
        self.native=getattr(self.args,'_policy_instance',None)
        if self.native is None:
            self.native=NativeProcess(self.key,self.path.parent,timeout_s=300,
                camera_profile=self.settings.get('camera_profile'))
            self.args._policy_instance=self.native
        self.native.begin_episode(self.path.parent)
        self.native.request('reset',seed=int(self.episode.get('episode_seed',0)),
            instruction=self.task['instruction'],observation_spec=self.observation_spec)
        self.stream=self.path.open('w')

    def bind_environment(self,sim,camera,recorder):
        self.recorder=recorder
        self.rig=None
        self.method_rig=None
        if self.settings.get('camera_profile'):
            from .camera_rig import MethodCameraRig
            self.method_rig=MethodCameraRig(sim,self.config,self.settings['camera_profile'],
                self.path.parent,record_every=getattr(self.args,'record_every',10),
                exclude_ego_depth=self.settings.get('exclude_ego_depth',False))
        elif self.settings.get('sensors'):
            from rac_harness.native_sensors import NativeSensorRig
            self.rig=NativeSensorRig(sim,self.config,self.settings['sensors'])
        self.model_startup.wait()

    def set_initial_pose(self,pose):
        self.pose=list(pose);self.previous_pose=list(pose);self.previous_time=0.

    def set_observation_time(self,timestamp):
        self.timestamp=float(timestamp)

    def _log(self,row):
        self.stream.write(json.dumps(row,allow_nan=False)+'\n');self.stream.flush()

    def _stop(self):
        self.stopped=self.over=True;self.mode='stop';self.current_action=((0.,0.),0,0)
        self._log(dict(event='STOP',public_step=self.steps,sim_time_s=self.timestamp))
        if getattr(self,'recorder',None):
            self.recorder.log_event(dict(event='policy_stop',public_step=self.steps,sim_time_s=self.timestamp))

    def _begin_primitive(self):
        if self.pending:
            action=self.pending.popleft()
            if action==0:self._stop()
            else:self.primitives.start(action);self.mode='discrete'
        else:
            self.mode='idle'

    def update_context(self,depth_cm,pose,_humans,step,rgb_bgr=None):
        ready=time.perf_counter_ns()
        self.steps=int(step)+1
        if not self.timestamp:self.timestamp=self.steps*.1
        ego=measured_velocity(self.previous_pose,pose,self.timestamp-self.previous_time)
        self.previous_pose=list(pose);self.previous_time=self.timestamp;self.pose=list(pose)
        primitive_boundary=False
        if self.mode=='discrete' and self.primitives.remaining_ticks:
            self.primitives.executed_tick()
            if not self.primitives.remaining_ticks:
                self._begin_primitive();primitive_boundary=self.mode=='discrete'
        if self.stopped:return
        if self.mode=='trajectory' and self.arrival_decision is not None:
            need_decision=self._native_waypoint_reached(pose)
        else:
            need_decision=self.mode=='idle' or (self.mode=='trajectory' and self.timestamp+1e-7>=self.next_decision)
        observe_boundary=primitive_boundary and self.key in ('streamvln','navila','awarevln')
        capture_needed=(not self.settings.get('demand_driven_cameras') or need_decision
                        or observe_boundary or self.key=='lightnav-0')
        if getattr(self,'method_rig',None) and not capture_needed:
            arrays=None
        elif getattr(self,'method_rig',None):
            arrays=self.method_rig.capture(pose,public_step=self.steps,sim_time_s=self.timestamp)
            ready=time.perf_counter_ns()
        else:
            if rgb_bgr is None:raise ValueError('A native VLN consumer requires fresh RGB')
            arrays=dict(rgb=np.asarray(rgb_bgr)[...,::-1].copy(),intrinsic=unreal_render_intrinsic(90.))
            if 'RGB-D' in self.info['modality']:
                depth=np.asarray(depth_cm,np.float32).squeeze()/100.
                arrays['depth_m']=np.where(np.isfinite(depth)&(depth>0),depth,0.)
        # Deliberately no goal, route, endpoint, human or score labels here.
        if observe_boundary:
            self.native.request('observe',arrays,sim_time_s=self.timestamp,event='primitive_completed')
        if self.key=='lightnav-0':
            self.native.request('observe',arrays,sim_time_s=self.timestamp)
        if need_decision:
            views=None
            if self.rig:
                views=self.rig.capture()
                arrays['rgb']=views['front']['rgb']
                arrays['intrinsic']=np.asarray(views['front']['intrinsic'])
                for name,view in views.items():
                    if name!='front':arrays['rgb_'+name]=view['rgb']
                ready=time.perf_counter_ns()
            with self.calls.call(self.steps,role='policy',observation_ready_ns=ready,
                    sim_time_s=self.timestamp,supports_token_usage=True) as call:
                result=self.native.request('act',arrays,sim_time_s=self.timestamp,public_step=self.steps)['result']
                call['response_received_ns']=time.perf_counter_ns();call['raw_output']=result
                # Represent unavailable token counters by absent keys.
                usage=result.get('usage')
                call['usage']={k:v for k,v in usage.items() if v is not None} if usage else None
                kind=result['kind']
                if kind=='trajectory':
                    executed,arrival=arrival_paced_output(result,self.tracker.config)
                    plan=plan_from_output(executed)
                elif kind=='discrete':
                    native_actions=result['actions']
                    if not native_actions or any(a not in ('forward','left','right','stop','wait') for a in native_actions):
                        raise ValueError('Invalid native language action chunk')
                elif kind!='stop':
                    raise ValueError('Unsupported native VLN output kind')
            if views:
                directory=self.path.parent/'native_views';directory.mkdir(exist_ok=True)
                from PIL import Image
                for name,view in views.items():Image.fromarray(view['rgb']).save(directory/f'{name}.png')
            self._log(dict(event='native_decision',public_step=self.steps,sim_time_s=self.timestamp,
                           model_input_keys=list(arrays),native_output=result))
            if kind=='stop':self._stop();return
            if kind=='trajectory':
                self.tracker.install(plan,pose,pose,step,request_time_s=self.timestamp,installed_time_s=self.timestamp)
                self.mode='trajectory';self.next_decision=(math.floor(self.timestamp/.25)+1)*.25
                self.arrival_decision=None if arrival is None else dict(arrival,
                    deadline_s=self.timestamp+arrival['timeout_s'])
                self._log(dict(public_step=self.steps,sim_time_s=self.timestamp,trajectory_plan=plan.to_dict(),robot_pose_cm=list(pose),native_output=result,
                               arrival_decision=self.arrival_decision))
            else:
                forward_repeat=int(round(float(result.get('distance_m',.25))/.25))
                turn_repeat=int(round(float(result.get('turn_deg',15.))/15.))
                for a in native_actions:
                    if a=='stop':self.pending.append(0);break
                    ident={'forward':1,'left':2,'right':3,'wait':4}[a]
                    self.pending.extend([ident]*(forward_repeat if ident==1 else turn_repeat if ident in (2,3) else 1))
                self._begin_primitive()
        if self.mode=='trajectory':
            v,w=self.tracker.control(pose,step,sim_time_s=self.timestamp,measured_velocity=ego)
            self.current_action=to_unreal_action(VelocityAction(float(v),float(w)),self.action_spec)

    def _native_waypoint_reached(self,pose):
        """Next native decision once the commanded waypoint is reached.

        Mirrors the released GoTowardPoint executor: one model call per native
        waypoint. A blocked robot re-queries after a bounded time, like the
        released action leaving the agent in place.
        """
        tracker=self.tracker
        if tracker.pose_path is None:return True
        tracker._project_pose(pose,_pose(pose)[0])
        target=float(self.arrival_decision['native_waypoint_equivalent_m'])
        reached=tracker.progress>=target-self.arrival_decision['tolerance_m']
        timed_out=self.timestamp+1e-7>=self.arrival_decision['deadline_s']
        if reached or timed_out:
            self._log(dict(event='native_waypoint_boundary',public_step=self.steps,sim_time_s=self.timestamp,
                reached=bool(reached),timed_out=bool(timed_out and not reached),progress_equivalent_m=float(tracker.progress),
                target_equivalent_m=target))
            return True
        return False

    def task_terminal(self,row):
        if self.stopped or self.steps>=self.config['episode']['max_steps']:
            verdict=vln_arrival.evaluate(self.task,row['robot_pose'],stopped=self.stopped)
            (self.path.parent/'vln_task_result.json').write_text(json.dumps(verdict,indent=2)+'\n')
            return 'success' if verdict['success'] else 'failed' if self.stopped else None
        return None

    def get_action(self,_obs):
        return self.primitives.command() if self.mode=='discrete' and self.primitives.remaining_ticks else self.current_action

    def get_action_source(self):return 'native_vln_'+self.mode
    def get_debug_info(self):return dict(status=self.mode,task_type='vln',explicit_stop=self.stopped)
    def should_quit(self):return False
    def should_reset(self):return False
    def handle_cv2_key(self,_key):pass
    def stop(self):
        try:
            if self.model_startup.started is not None:self.model_startup.wait()
        finally:
            if getattr(self,'stream',None):self.stream.close()
