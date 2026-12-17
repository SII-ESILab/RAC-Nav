"""Fixed-cadence MLLM pixel goals, executed by the existing NavDP controller."""
import math
import queue
import time

import numpy as np

from .agent_actions import DT_S
from .agent_adapter import AgentController
from .agent_session import DEFAULT_SYSTEM2_PERIOD_SIM_S
from .agent_bridge import text_result
from .baseline_contracts import goal_world_to_forward_left
from .metric_contract import AlgorithmFailure, goal_success
from .shared_trajectory_control import SharedTrajectoryController
from rac_harness.simulation.envs.navigation_pose import navigation_reference_pose


def navdp_module():
    from . import navdp_http
    return navdp_http



class NavDPAgentController(AgentController):
    def __init__(self, config, episode, args, trace_path):
        super().__init__(config,episode,args,trace_path)
        self.period_steps = round(self.settings.get('system2_period_sim_s',DEFAULT_SYSTEM2_PERIOD_SIM_S)/DT_S)
        self.next_review = 0
        self.local_goal_cm = None
        self.turning = False
        self.parent_decision = None
        self.policy_name = 'flux' if self.settings['execution'] == 'paired_flux' else self.settings['execution']
        if self.policy_name == 'flux':
            from .agent_flux import FluxClient
            self.client = FluxClient(args)
        else:
            self.client = navdp_module().NavDPHttpClient(args.server_port,args.server_timeout_s)
        # The local controller never receives the task endpoint, reference or crowd state.
        local_episode = dict(episode_seed=int(episode.get('episode_seed',0)),robot=dict(goal=[0.,0.,0.]))

        def request(plan):
            with self.calls.call(plan['step'],role='s1',observation_ready_ns=plan['observation_ready_ns'],
                    sim_time_s=plan['observation_sim_time_s'],is_decision=False,parent_call_id=self.parent_decision) as call:
                response = self.client.pointgoal_step(plan['goal_forward_left_m'],plan['rgb_rgb'],plan['depth_m'])
                call['raw_output'] = {k:v for k,v in response.items() if self.policy_name=='flux' or k!='candidates'}
                return response

        self.local = SharedTrajectoryController(config,local_episode,args,self.directory/(self.policy_name+'_trace.jsonl'),
            method=self.policy_name,client=self.client,
            immediate_replan=self.policy_name=='flux',
            reset_policy=lambda k: self.client.reset(k,episode_seed=local_episode['episode_seed']),
            request_policy=request, extra_plan_state=lambda pose:
                dict(goal_forward_left_m=goal_world_to_forward_left(pose,self.local_goal_cm)))
        self.local.call_log = None  # S1 calls above are children of the high-level decision.

    @property
    def wants_rgb_context(self):
        return self.local_goal_cm is not None and not self.turning and self.local.wants_rgb_context

    def start(self):
        self.local.start()

    def bind_environment(self, sim, camera, recorder):
        super().bind_environment(sim,camera,recorder)
        front = next(v for v in self.settings['sensors']['views'] if v['name']=='front')
        if not math.isclose(front['hfov_deg'],self.local.camera_horizontal_fov_deg,abs_tol=.01):
            raise ValueError('NavDP front view must match the installed camera FOV')

    def _point(self, arguments):
        from rac_harness.geometry.subgoal import pixel_ground_world
        if set(arguments) != {'observation_id','view_id','u','v'}:
            raise ValueError('point requires observation_id, view_id, u and v')
        if arguments['observation_id'] != self.last_observation_id or self.observation is None:
            raise ValueError('point must refer to the current observation')
        if not isinstance(arguments['view_id'],str):
            raise ValueError('view_id must name an observed view')
        view = self.observed_views.get(arguments['view_id'])
        if view is None or any(type(arguments[k]) is not int for k in ('u','v')):
            raise ValueError('point requires an existing view and integer pixels')
        geometry = self.config['robot']['proxy_camera']['runtime_calibration']['proxy_geometry']['collision_geometry']
        frame = dict(frame_id=self.last_observation_id, depth_m=view['depth_m'],
            camera_pose_cm_deg=view['camera_pose_cm_deg'],pose_cm_deg=self.observed_pose,
            camera_intrinsics=view['intrinsic'])
        return pixel_ground_world([arguments['u'],arguments['v']],frame,
            source_frame_id=arguments['observation_id'], embodiment=dict(
                half_height_cm=float(geometry['half_height_cm']), floor_gap_cm=0.,
                step_height_cm=float(geometry['movement_settings']['MaxStepHeight']),
                floor_angle_deg=float(geometry['movement_settings']['WalkableFloorAngle'])))

    def _prime_local(self):
        view = self.observed_views['front']
        self.local.set_observation_time(self.timestamp)
        self.local.update_context(np.asarray(view['depth_m'])*100.,self.pose,[],self.steps,
            rgb_bgr=np.asarray(view['rgb'])[:,:,::-1].copy())
        self.local.wait_for_pending_plan(self.steps,self.pose)

    def _receive(self):
        deadline = time.monotonic()+self.settings['timeout_s']
        while not self.over:
            try:
                work = self.bridge.requests.get(timeout=.1)
            except queue.Empty:
                exited = self.process.process.poll() is not None
                if exited or time.monotonic() >= deadline:
                    with self.calls.call(self.last_observation_id,role='s2',observation_ready_ns=self.ready_ns,
                            sim_time_s=self.timestamp,supports_token_usage=self.settings.get('supports_token_usage',True)):
                        if exited:
                            raise AlgorithmFailure('high-level agent exited without a valid decision')
                        raise TimeoutError('high-level decision timed out')
                continue
            if work.cancelled.is_set():
                continue
            try:
                if work.name == 'observe':
                    work.finish(self._requested_observation(work.arguments))
                    continue
                if self.local_agent and work.name == 'odometry':
                    work.finish(self._read_odometry(work.arguments))
                    continue
                if work.name == 'getpointgoal' and self.task_type == 'pointgoal':
                    if work.arguments:
                        raise ValueError('getpointgoal takes no arguments')
                    goal = goal_world_to_forward_left(self.pose,self.episode['robot']['goal']).tolist()
                    self._log('pointgoal_query',dict(public_step=self.steps,sim_time_s=self.timestamp,forward_left_m=goal))
                    work.finish(text_result(dict(forward_left_m=goal)))
                    continue
                if not self.local_agent and (self.last_observation_id is None or self.observation is None):
                    raise ValueError('observe before every motion decision')
                with self.calls.call(self.last_observation_id,role='s2',observation_ready_ns=self.ready_ns,
                        sim_time_s=self.timestamp,supports_token_usage=self.settings.get('supports_token_usage',True)) as call:
                    call['raw_output'] = dict(tool=work.name,arguments=work.arguments)
                    arguments = dict(work.arguments)
                    if self.local_agent and work.name in ('point','continue'):
                        duration = arguments.pop('review_after_s',None)
                        if (type(duration) not in (int,float) or not DT_S <= duration <= 4 or
                                not math.isclose(duration/DT_S,round(duration/DT_S),rel_tol=0,abs_tol=1e-8)):
                            raise ValueError('review_after_s must be 0.1 to 4.0 in 0.1s increments')
                        review_step = self.steps+round(duration/DT_S)
                    if work.name == 'point':
                        point = self._point(arguments)
                        previous_distance = (None if self.local_goal_cm is None else
                            float(np.linalg.norm(goal_world_to_forward_left(self.pose,self.local_goal_cm))))
                        self.local.invalidate_plan_for_new_goal()
                        self.local_goal_cm = point.tolist()
                        self.parent_decision = call['call_id']
                        self.goal_start_step = self.steps
                        self._prime_local()
                        self.next_review = (review_step if self.local_agent else
                                            (self.steps//self.period_steps+1)*self.period_steps)
                        self._log('local_goal_replaced',dict(public_step=self.steps,goal_cm=self.local_goal_cm,
                            previous_remaining_m=previous_distance,next_review_step=self.next_review,
                            source_observation_id=self.last_observation_id,source=work.arguments))
                    elif self.local_agent and work.name == 'continue':
                        if arguments or self.local_goal_cm is None or self.review_reason == 'local_arrival':
                            raise ValueError('continue requires an active, unreached point and only review_after_s')
                        self.next_review = review_step
                        self.parent_decision = call['call_id']
                        depth, rgb = self.review_rgbd
                        self.local.set_observation_time(self.timestamp)
                        self.local.update_context(depth,self.pose,[],self.steps,rgb_bgr=rgb)
                        self.local.wait_for_pending_plan(self.steps,self.pose)
                        self._log('local_goal_continued',dict(public_step=self.steps,next_review_step=review_step,
                            goal_cm=self.local_goal_cm))
                    elif work.name == 'turn':
                        if set(work.arguments) != {'direction'} or work.arguments['direction'] not in ('TURN_LEFT','TURN_RIGHT'):
                            raise ValueError('turn requires TURN_LEFT or TURN_RIGHT')
                        self.local.invalidate_plan_for_new_goal()
                        if self.local_agent:
                            self.local_goal_cm = None
                        self.turning = True
                        self.primitives.start(2 if work.arguments['direction']=='TURN_LEFT' else 3)
                    elif work.name == 'stop':
                        if work.arguments:
                            raise ValueError('stop takes no arguments')
                        self.over = self.stopped = True
                        self.recorder.log_event(dict(event='policy_stop',public_step=self.steps,sim_time_s=self.timestamp,
                            source='agent_explicit_stop'))
                    else:
                        raise ValueError('only POINT, TURN_LEFT, TURN_RIGHT and STOP are available')
                self.current, self.chunk_start, self.executed = work,self.steps,0
                if self.over:
                    self._finish_chunk()
                return
            except ValueError as error:
                work.finish(dict(content=[dict(type='text',text=str(error))],isError=True))
            except Exception:
                work.finish(dict(content=[dict(type='text',text='local execution failed')],isError=True))
                raise

    def update_context(self, depth, pose, humans, step, rgb_bgr=None):
        if self.current is not None and self.current.cancelled.is_set():
            raise AlgorithmFailure('high-level tool call expired')
        self.steps, self.pose = int(step)+1,list(pose)
        self.odometry.append(pose,self.timestamp,self.steps)
        self.observation = None
        if (self.task_type == 'pointgoal' and goal_success(navigation_reference_pose(pose,self.config),self.episode['robot']['goal'])) or self.steps >= self.config['episode']['max_steps']:
            self.over = True
            self._finish_chunk()
            return
        self.review_reason = None
        if self.local_agent and not self.turning:
            if self.contact:
                self.review_reason = 'contact'
            elif np.linalg.norm(goal_world_to_forward_left(self.pose,self.local_goal_cm)) <= .5:
                self.review_reason = 'local_arrival'
            elif self.steps-self.goal_start_step >= 10:
                recent = np.array([r['forward_left_up_m'][:2] for r in self.odometry.rows[-11:]])
                headings = [row['heading_right_deg'] for row in self.odometry.rows[-11:]]
                yaw_change = max(abs((yaw-headings[0]+180)%360-180) for yaw in headings)
                if np.max(np.linalg.norm(recent-recent[0],axis=1)) < .05 and yaw_change < 5:
                    self.review_reason = 'no_progress'
        self._history_tick(rgb_bgr)
        if self.turning:
            self.primitives.executed_tick()
            if self.primitives.remaining_ticks:
                return
            self.turning = False
        elif self.steps < self.next_review and self.review_reason is None:
            self.local.set_observation_time(self.timestamp)
            self.local.update_context(depth,pose,[],self.steps,rgb_bgr=rgb_bgr)
            return
        if self.local_agent:
            self.review_rgbd = (depth,rgb_bgr)
        self._finish_chunk()
        self._receive()

    def _finish_chunk(self):
        if self.current is None:
            return
        result = dict(public_steps_executed=self.steps-self.chunk_start,
            remaining_public_steps=max(0,self.config['episode']['max_steps']-self.steps),episode_over=self.over)
        if self.local_goal_cm is not None:
            result['local_goal_remaining_m'] = float(np.linalg.norm(goal_world_to_forward_left(self.pose,self.local_goal_cm)))
        if self.local_agent:
            result['review_reason'] = ('terminal' if self.over else self.review_reason or ('turn' if self.current.name=='turn' else 'period'))
        self._log('s2_execution_returned',dict(public_step=self.steps,tool=self.current.name,**result))
        self.current.finish(self._motion_reply(result))
        self.current = None

    def wait_for_pending_plan(self, _step, pose):
        if not self.over and not self.turning:
            self.local.wait_for_pending_plan(self.steps,pose)

    def get_action(self, observation):
        return self.primitives.command() if self.turning else self.local.get_action(observation)

    def get_action_source(self):
        return 'agent_turn' if self.turning else 'agent_'+self.policy_name+'_shared_mpc'

    def stop(self):
        try:
            super().stop()
        finally:
            self.local.stop()
