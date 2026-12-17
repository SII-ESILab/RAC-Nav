"""Persistent navigation agents on the existing simulator, clock and scorer."""
import base64
from collections import deque
import json
import math
import os
from pathlib import Path
import queue
import shutil
import subprocess
import time

from PIL import Image

from .agent_paired_interface import MODES as PAIRED
from .agent_realtime_interface import MODES as REALTIME
from .agent_actions import Primitives, validate_actions, validate_human_actions
from .agent_bridge import AgentBridge, text_result
from .agent_session import DEFAULT_SYSTEM2_PERIOD_SIM_S, AgentProcess, briefing, episode_usage
from .agent_odometry import OdometryTrace, odometry_browser
from .baseline_contracts import goal_world_to_forward_left, UNREAL_CHARACTER_TURN_RATE_DEG_S
from .metric_contract import AlgorithmFailure, InfrastructureFailure, goal_success
from .native_sensors import NativeSensorRig, validate_sensors
from .policy_call_log import PolicyCallLog
from .result_integrity import file_sha256, object_sha256
from rac_harness.simulation.envs.navigation_pose import navigation_reference_pose
from . import vln_arrival

HUMAN_HARNESS = 'human_teleop'
HUMAN_EXECUTIONS = ('paired_direct', 'realtime_continuous')
HUMAN_FRONT = dict(name='front', width=640, height=360, hfov_deg=90, yaw_deg=0, pitch_deg=0, depth=False)


def configuration(args):
    value = json.loads(Path(args.agent_config).read_text())
    required = {'task_type','model','harness','command','timeout_s','sensors'}
    if not isinstance(value, dict) or not required <= set(value) or set(value)-required-{'supports_token_usage','execution','system2_period_sim_s','reasoning_effort'}:
        raise ValueError('unknown or missing agent configuration fields')
    if type(value.get('supports_token_usage', True)) is not bool:
        raise ValueError('supports_token_usage must be boolean')
    if value['task_type'] not in ('pointgoal','vln') or any(not isinstance(value[k],str) or not value[k].strip() for k in ('model','harness')):
        raise ValueError('declare task type, exact model and harness')
    if value['harness'] == 'custom_vln' and (value['task_type'] != 'vln' or value.get('execution') != 'direct'):
        raise ValueError('custom_vln requires a direct VLN agent')
    human = value['harness'] == HUMAN_HARNESS
    if not isinstance(value['command'],list) or (not human and not value['command']) or any(not isinstance(x,str) or not x for x in value['command']):
        raise ValueError('agent command must be an argv list, never a shell command')
    if not human and shutil.which(value['command'][0]) is None:
        raise FileNotFoundError(value['command'][0])
    if type(value['timeout_s']) not in (int,float) or not math.isfinite(value['timeout_s']) or not 1 <= value['timeout_s'] <= 7200:
        raise ValueError('agent timeout must be 1..7200 seconds')
    if value['harness'] == 'local_pointgoal':
        from .pointgoal_link import passive_command
        if value.get('execution') in PAIRED or value.get('execution') in REALTIME:
            if value['command'] != passive_command():
                raise ValueError('local agents require the passive bridge')
        elif (value['model'] != 'gpt-6.2-sol' or value.get('reasoning_effort') != 'medium' or value['task_type'] != 'pointgoal' or
                value.get('execution') not in ('direct','flux','flux_async','flux_async_map') or value['command'] != passive_command()):
            raise ValueError('local PointGoal accepts only the passive local-subagent bridge')
    if value['harness']=='local_pointgoal' and value['execution']=='flux' and value.get('system2_period_sim_s') != 4:
        raise ValueError('local FLUX review horizon is four simulation seconds')
    validate_sensors(value['sensors'])
    mode = value.get('execution', 'direct')
    if human:
        if (mode not in HUMAN_EXECUTIONS or value['command'] or value.get('supports_token_usage') is not False or
                value['sensors'] != dict(views=[HUMAN_FRONT], observation_dt_s=.1) or 'system2_period_sim_s' in value):
            raise ValueError('human teleoperation requires paired direct primitives and the calibrated RGB view')
        return value
    if mode not in ('direct','navdp','flux','flux_async','flux_async_map', *PAIRED, *REALTIME) or value['sensors']['observation_dt_s'] != .1:
        raise ValueError('agents require direct/navdp execution on public .1s boundaries')
    if mode in PAIRED or mode in REALTIME:
        views = value['sensors']['views']
        if len(views) != 1 or 'system2_period_sim_s' in value:
            raise ValueError('paired agents require a single front RGB-D view and agent-selected review')
    if mode == 'direct' and any(v['depth'] for v in value['sensors']['views']):
        raise ValueError('direct-agent views expose RGB only')
    if mode == 'direct' and 'system2_period_sim_s' in value:
        raise ValueError('a System2 period is only valid with NavDP')
    if mode in ('flux_async','flux_async_map') and 'system2_period_sim_s' in value:
        raise ValueError('asynchronous FLUX has no fixed System2 period')
    if mode in ('navdp','flux','flux_async','flux_async_map', *PAIRED, *REALTIME):
        period = value.get('system2_period_sim_s',DEFAULT_SYSTEM2_PERIOD_SIM_S)
        if (type(period) not in (int,float) or not math.isfinite(period) or period < .1 or
                not math.isclose(period/.1,round(period/.1))):
            raise ValueError('System2 period must be positive whole public steps')
        front = [v for v in value['sensors']['views'] if v['name']=='front']
        if not front or not front[0]['depth'] or (front[0]['width'],front[0]['height']) != (640,360) or front[0]['yaw_deg'] or front[0]['pitch_deg']:
            raise ValueError('NavDP requires a calibrated 640x360 front RGB-D view')
        if any(not v['depth'] for v in value['sensors']['views']):
            raise ValueError('NavDP pointable views need aligned depth; depth is not sent to the MLLM')
    return value


def validate_server(args):
    from .metrics import VERSION
    if getattr(args,'metric_contract_version',VERSION) != VERSION:
        raise ValueError('navigation agent evaluation requires the 1.0 five-metric protocol')
    settings = configuration(args)
    result = {'transport':('local_subagent_private_http' if settings['harness']=='local_pointgoal' else 'persistent_agent_mcp'), 'model':settings['model']}
    if settings.get('execution') in ('flux','flux_async','flux_async_map','paired_flux', *REALTIME):
        from .agent_flux import identity
        result['local_policy'] = identity(args)
    elif settings.get('execution','direct') == 'navdp':
        from .agent_navdp import navdp_module
        result['local_policy'] = navdp_module().validate_server(args)
    return result


def adapter_identity(args):
    config = configuration(args)
    hybrid = config.get('execution','direct') in ('navdp','flux','flux_async','flux_async_map','paired_flux', *REALTIME)
    if args.trajectory_controller != ('shared_mpc_v1' if hybrid else 'official'):
        raise ValueError('direct agents require official primitives; NavDP agents require shared_mpc_v1')
    files = ['agent_adapter.py','agent_actions.py','agent_bridge.py','agent_mcp.py','agent_session.py','agent_odometry.py','agent_odometry_view.html','native_sensors.py','vln_arrival.py']
    paired = config.get('execution') in PAIRED or config.get('execution') in REALTIME
    if config.get('execution') in REALTIME:
        files += ['agent_realtime.py', 'agent_realtime_interface.py', 'agent_guard.py', 'agent_timing.py', 'flux_shield.py']
    if paired:
        files += ['agent_map.py', 'agent_paired.py', 'agent_paired_interface.py', 'agent_async.py']
    if config['harness'] == 'local_pointgoal':
        files.append('pointgoal_link.py')
    human = config['harness'] == HUMAN_HARNESS
    human_realtime = human and config['execution'] == 'realtime_continuous'
    if human:
        files += ['human_teleop.py', 'human_teleop_worker.py', 'human_teleop.html']
        if human_realtime:
            files += ['human_realtime.py', 'human_teleop_rt.html', 'human_teleop_zh.json']
    local_identity = None
    if hybrid:
        from .agent_navdp import navdp_module
        if config['execution'] in ('flux','flux_async','flux_async_map','paired_flux', *REALTIME):
            from rac_navbench.algorithm_source import add_algorithm_source
            add_algorithm_source()
            from .agent_flux import identity
            local_identity = identity(args)
            if config['execution'] in REALTIME and REALTIME[config['execution']][2]:
                from .flux_shield import DETECTOR_ENV
                detector = Path(os.environ.get(DETECTOR_ENV, ''))
                if not detector.is_file():
                    raise ValueError(f'{DETECTOR_ENV} must point to the person detector checkpoint')
                local_identity['person_detector_sha256'] = file_sha256(detector)
            files.append('agent_flux.py')
            if config['execution'] in ('flux_async','flux_async_map'):
                files += ['agent_async.py','agent_map.py']
        else:
            local_identity = navdp_module().adapter_identity(args)
        files += ['agent_navdp.py','shared_trajectory_control.py']
        from rac_harness.geometry import subgoal, pointgoal
        local_identity['pixel_geometry_code'] = {str(Path(m.__file__).resolve()):file_sha256(m.__file__)
                                                for m in (subgoal,pointgoal)}
    rgb_only = config['harness'] == 'custom_vln'
    if config['harness'] == 'provider_tools':
        files.append('provider_agent.py')
    return dict(method=args.method, proxy_robot_type=args.robot_type,
        camera_profile='unrealzoo_embodiment_profile_v1', adapter_sha256=file_sha256(__file__),
        checkpoint_sha256=local_identity['checkpoint_sha256'] if hybrid else None, task_type=config['task_type'], native_sensors=config['sensors'],
        observation_contract='instruction_rgb_v1' if rgb_only else (('front_rgb_realtime_stream_v1' if human_realtime else 'front_rgb_three_history_v1') if human else 'front_rgb_history_pose_trajectory_heightmap_v1' if paired else 'front_rgb_history_optional_odometry_v1' if config['harness']=='local_pointgoal' else 'native_rgb_html_odometry_v3'),
        online_policy_inputs=['declared_rgb_views', 'full_instruction'] if rgb_only else (['front_rgb', 'executed_ideal_odometry' if human_realtime else 'rgb_history',
                               'zh_CN_instruction' if human_realtime and config['task_type']=='vln' else
                               'full_instruction' if config['task_type']=='vln' else 'local_pointgoal_3d'] if human else
            ['declared_rgb_views', ('optional_pose_trajectory_depth_odometry_map' if paired else 'optional_odometry_text_or_map' if config['harness']=='local_pointgoal' else 'executed_ideal_odometry_map'),
             'full_instruction' if config['task_type']=='vln' else 'local_pointgoal_2d']),
        goal_contract='none' if config['task_type']=='vln' else '[forward,left,up] meters' if human else '[forward,left] meters',
        policy_state_inputs={}, observation_dt_s=.1, trajectory_controller='shared_mpc_v1' if hybrid else 'official',
        local_policy_identity=local_identity,
        policy_definition=dict(config=config, config_sha256=object_sha256(config),
            odometry_browser_version=None if paired or human or rgb_only else subprocess.check_output([odometry_browser(),'--version'], text=True, timeout=10).strip(),
            code={name:file_sha256(Path(__file__).with_name(name)) for name in files},
            command_binary_sha256=None if human else file_sha256(shutil.which(config['command'][0])),
            command_files={arg:file_sha256(arg) for arg in config['command'][1:]
                           if Path(arg).is_absolute() and Path(arg).is_file()}))


def prepare_episode(episode, args):
    config = configuration(args)
    if config['task_type'] != 'vln':
        return None
    return vln_arrival.load_task(args.source_root, episode)


class AgentController:
    wants_rgb_context = False
    uses_gym_observations = False
    supports_sensorless_context_update = True
    observation_dt_s = .1

    def __init__(self, config, episode, args, trace_path):
        self.config, self.episode, self.args = config, episode, args
        self.settings = configuration(args)
        self.task_type = self.settings['task_type']
        self.human = self.settings['harness'] == HUMAN_HARNESS
        self.paired = self.settings.get('execution') in PAIRED
        self.local_agent = self.paired or self.settings['harness'] == 'local_pointgoal'
        self.history_frames = deque(maxlen=9)
        self.contact = False
        self.review_reason = None
        self.task = getattr(args, '_agent_task', None)
        self.trace_path = Path(trace_path)
        self.directory = self.trace_path.parent
        self.directory.mkdir(parents=True, exist_ok=True)
        self.calls = PolicyCallLog(self.directory/'policy_calls.jsonl')
        limits = config['keyboard_control']
        max_w = math.radians(math.radians(float(limits.get('turn_speed',30.))))*UNREAL_CHARACTER_TURN_RATE_DEG_S
        self.primitives = Primitives(float(limits.get('movement_speed',100.))/100., max_w)
        self.pending, self.current = deque(), None
        self.executed = self.steps = 0
        self.over = self.stopped = False
        self.observation = None
        self.last_observation_id = None
        self.trace = []
        self.odometry = OdometryTrace()
        self.timestamp = 0.
        self.ready_ns = time.perf_counter_ns()
        self.process = self.bridge = None

    def start(self):
        pass

    def bind_environment(self, sim, camera, recorder):
        self.rig = NativeSensorRig(sim, self.config, self.settings['sensors'], fixed_front=self.human)
        self.recorder = recorder

    def set_initial_pose(self, pose):
        self.pose = list(pose)
        self.odometry.append(pose, self.timestamp, 0)
        if self.task_type == 'pointgoal' and goal_success(navigation_reference_pose(pose, self.config), self.episode['robot']['goal']):
            self.over = True
            return
        mode = self.settings.get('execution','direct')
        instruction = self.task['instruction'] if self.task else ''
        if self.human:
            from .human_teleop import write_json
            try:
                self.bridge = AgentBridge(self.settings['timeout_s'], self.task_type, mode, self.local_agent,
                                          allowed_tools=('observe', 'step', 'getpointgoal'))
                write_json(Path(os.environ['SOCIALNAV_TELEOP_BRIDGE']),
                           dict(endpoint=self.bridge.url, token=self.bridge.token, instruction=instruction,
                                max_steps=self.config['episode']['max_steps']))
            except Exception as error:
                raise InfrastructureFailure(f'human teleoperation bridge setup failed: {error}') from error
            self._receive()
            return
        self.bridge = AgentBridge(self.settings['timeout_s'], self.task_type, mode, self.local_agent)
        self.process = AgentProcess(self.settings['command'], self.directory/'agent_session', self.bridge,
            briefing(self.task_type, instruction, self.config['episode']['max_steps'],
                scene_category=self.task['scene_category'] if self.task else self.episode.get('scene_category', 'unspecified'),
                local=self.local_agent, radius_cm=(self.config['robot']['proxy_camera']['runtime_calibration']
                    ['proxy_geometry']['collision_geometry']['radius_cm'] if self.local_agent else None),
                stop_radius_m=vln_arrival.radius(self.task) if self.task else None, execution=mode,
                system2_period_sim_s=self.settings.get('system2_period_sim_s',DEFAULT_SYSTEM2_PERIOD_SIM_S)),
            {'SOCIALNAV_AGENT_ENGINEERING':'1' if getattr(self.args,'max_steps',None) is not None else '0',
             'SOCIALNAV_AGENT_INSTRUCTION':instruction})
        self._receive()

    def _observe(self):
        if self.observation is not None:
            return self.observation
        try:
            views = self.rig.capture()
        except Exception as error:
            if self.human:
                raise InfrastructureFailure(f'human teleoperation RGB capture failed: {error}') from error
            raise
        ident = f'obs_{self.steps:06d}'
        content, records = [], []
        for name, value in views.items():
            path = self.directory/'agent_observations'/f'{ident}_{name}.png'
            path.parent.mkdir(exist_ok=True)
            image = Image.fromarray(value['rgb'])
            image.save(path)
            if self.human and name == 'front':
                self._save_history(image.copy())
            raw = path.read_bytes()
            records.append(dict(name=name, path=path.relative_to(self.directory).as_posix(),
                sha256=file_sha256(path), intrinsic=value['intrinsic'], geometry=value['geometry'],
                capture=value['capture'], camera_pose_cm_deg=value.get('camera_pose_cm_deg')))
            if value.get('depth_m') is not None:
                import numpy as np
                depth_path = path.with_suffix('.depth.npy')
                np.save(depth_path,value['depth_m'],allow_pickle=False)
                records[-1].update(depth_path=depth_path.relative_to(self.directory).as_posix(),
                                   depth_sha256=file_sha256(depth_path))
            content += [{'type':'text','text':f'{name}: {image.width}x{image.height} RGB; pixels u right, v down, origin at top left'},
                        {'type':'image','mimeType':'image/png','data':base64.b64encode(raw).decode()}]
        self.observed_views, self.observed_pose = views, list(self.pose)
        metadata = dict(observation_id=ident, public_step=self.steps, sim_time_s=self.timestamp, views=records)
        if not self.local_agent and self.settings['harness'] != 'custom_vln':
            description, map_image, metadata['odometry'] = self._map(ident)
            content.extend([description,map_image])
        self._log('observation', metadata)
        self.ready_ns = time.perf_counter_ns()
        self.last_observation_id = ident
        self.observation = {'content':[{'type':'text','text':json.dumps({k:metadata[k] for k in ('observation_id','public_step','sim_time_s')})}, *content]}
        return self.observation

    def _requested_observation(self, arguments):
        if set(arguments)-({'history'} if self.local_agent else set()) or type(arguments.get('history',False)) is not bool:
            raise ValueError('invalid observe arguments')
        current = self._observe()
        if not self.local_agent:
            return current
        earlier = []
        if arguments.get('history'):
            for step, timestamp, path in [frame for frame in self.history_frames if frame[0]<self.steps][-(3 if self.human else 8):]:
                earlier.extend([dict(type='text',text=f'Earlier front RGB at {timestamp:.1f}s (step {step})'),
                    dict(type='image',mimeType='image/jpeg',data=base64.b64encode(path.read_bytes()).decode())])
        self._log('observe_query',dict(public_step=self.steps,history_frames=len(earlier)//2))
        return {'content':[current['content'][0],*earlier,*current['content'][1:]]}

    def _map(self, ident):
        map_path = self.directory/'agent_observations'/f'{ident}_odometry.png'
        map_path.parent.mkdir(exist_ok=True)
        map_data = self.odometry.save_observation(map_path,
            goal_cm=self.episode['robot']['goal'] if self.task_type == 'pointgoal' else None,
            local_goal_cm=getattr(self, 'local_goal_cm', None))
        map_path.with_suffix('.json').write_text(json.dumps(map_data, allow_nan=False)+'\n')
        return (dict(type='text',text='Executed odometry map; current pose: '+json.dumps(map_data['rows'][-1])),
                dict(type='image',mimeType='image/png',data=base64.b64encode(map_path.read_bytes()).decode()),
                dict(path=map_path.relative_to(self.directory).as_posix(), sha256=file_sha256(map_path),
                     data_sha256=file_sha256(map_path.with_suffix('.json')), source='ideal_odometry'))

    def _read_odometry(self, args):
        if set(args)-{'map'} or type(args.get('map',False)) is not bool:
            raise ValueError('optional map argument must be boolean')
        now = self.odometry.rows[-1]
        then = self.odometry.rows[max(0,self.steps-10)]
        xy = now['forward_left_up_m'][:2]
        result = text_result(dict(public_step=self.steps, start_forward_left_m=[round(x,2) for x in xy],
            heading_right_deg=round(now['heading_right_deg'],1), since_step=then['public_step'],
            delta_forward_left_m=[round(x-y,2) for x,y in zip(xy,then['forward_left_up_m'])]))
        if args.get('map'):
            desc,img,_ = self._map(f'obs_{self.steps:06d}')
            result['content'].extend([desc,img])
        self._log('odometry_query',dict(public_step=self.steps,map=args.get('map',False)))
        return result

    def set_contact_sample(self, sample):
        self.contact = sample['valid'] and sample['hit']

    def _save_history(self, image, started=None):
        if started is None:
            started = time.perf_counter()
        image.thumbnail((320,180))
        path = self.directory/'agent_observations'/f'history_{self.steps:06d}.jpg'
        path.parent.mkdir(exist_ok=True)
        image.save(path,format='JPEG',quality=80)
        self._log('history_frame',dict(public_step=self.steps,sim_time_s=self.timestamp,
            path=str(path.relative_to(self.directory)), sample_wall_s=time.perf_counter()-started))
        self.history_frames.append((self.steps,self.timestamp,path))

    def _history_tick(self, rgb_bgr=None):
        if self.local_agent and not self.human and self.steps % 5 == 0:
            started = time.perf_counter()
            rgb = self.rig.capture()['front']['rgb'] if rgb_bgr is None else rgb_bgr[:,:,::-1]
            self._save_history(Image.fromarray(rgb), started)

    def _motion_reply(self, result):
        if self.local_agent:
            start = self.odometry.rows[self.chunk_start]['forward_left_up_m']
            end = self.odometry.rows[-1]['forward_left_up_m']
            result.update(displacement_xy_m=round(math.dist(start[:2],end[:2]),3),
                          elapsed_sim_s=round((self.steps-self.chunk_start)*.1,1))
            self.ready_ns = time.perf_counter_ns()
        return text_result(result)

    def _log(self, event, value):
        with self.trace_path.open('a') as stream:
            stream.write(json.dumps(dict(event=event, **value), allow_nan=False)+'\n')

    def _receive(self):
        deadline = time.monotonic()+self.settings['timeout_s']
        while not self.over:
            try:
                work = self.bridge.requests.get(timeout=.1)
            except queue.Empty:
                if self.human:
                    continue
                exited = self.process.process.poll() is not None
                if exited or time.monotonic() >= deadline:
                    with self.calls.call(self.last_observation_id, role='agent', observation_ready_ns=self.ready_ns,
                                         sim_time_s=self.timestamp, supports_token_usage=self.settings.get('supports_token_usage', True)):
                        if exited:
                            raise AlgorithmFailure('agent exited without STOP or automatic PointGoal arrival')
                        raise TimeoutError('agent decision timed out')
                continue
            if work.cancelled.is_set():
                continue
            try:
                if work.name == 'observe':
                    work.finish(self._requested_observation(work.arguments))
                elif self.paired and work.name in ('get_pose', 'get_trajectory', 'get_map', 'preview_path'):
                    work.finish(self.spatial_query(work.name, work.arguments))
                elif self.paired and work.name in ('navigate', 'point', 'continue'):
                    if self.start_delegation(work):
                        return
                elif self.local_agent and work.name == 'odometry':
                    work.finish(self._read_odometry(work.arguments))
                elif work.name == 'getpointgoal':
                    if work.arguments or self.task_type != 'pointgoal':
                        raise ValueError('PointGoal query is unavailable')
                    goal = goal_world_to_forward_left(self.pose, self.episode['robot']['goal']).tolist()
                    self._log('pointgoal_query', dict(public_step=self.steps, sim_time_s=self.timestamp, forward_left_m=goal))
                    result = dict(forward_left_m=goal, public_step=self.steps, sim_time_s=self.timestamp)
                    if self.human:
                        reference = navigation_reference_pose(self.observed_pose, self.config)
                        result['height_delta_m'] = (self.episode['robot']['goal'][2]-reference[2])/100.
                    work.finish(text_result(result))
                else:
                    with self.calls.call(self.last_observation_id, role='agent', observation_ready_ns=self.ready_ns,
                                         sim_time_s=self.timestamp, supports_token_usage=self.settings.get('supports_token_usage', True)) as call:
                        call['raw_output'] = dict(tool='step', arguments=work.arguments)
                        if set(work.arguments) != {'actions'}:
                            raise ValueError('step requires only actions')
                        actions = (validate_human_actions(work.arguments['actions'], self.task_type) if self.human
                                   else validate_actions(work.arguments['actions']))
                        if self.local_agent and not self.human and sum(map(self.primitives.tick_count,actions)) > 10:
                            raise ValueError('batch exceeds 1 simulation second; shorten it')
                        if (self.human or not self.local_agent) and self.observation is None:
                            raise ValueError('call observe() before each action batch')
                    if self.paired and getattr(self, 'local_goal_cm', None) is not None:
                        self.local.invalidate_plan_for_new_goal()
                        self.local_goal_cm = None
                    self.current, self.executed = work, 0
                    self.chunk_start = self.steps
                    self._log('action_chunk', dict(public_step=self.steps, actions=actions))
                    self.pending.extend(actions)
                    self._begin_primitive()
                    return
            except ValueError as error:
                work.finish({'content':[{'type':'text','text':str(error)}], 'isError':True})
                self._log('invalid_tool_call', dict(name=work.name, arguments=work.arguments, error=str(error)))
            except Exception as error:
                work.finish({'content':[{'type':'text','text':'environment observation failed'}], 'isError':True})
                if self.human and not isinstance(error, InfrastructureFailure):
                    raise InfrastructureFailure(f'human teleoperation bridge failed: {error}') from error
                raise

    def _begin_primitive(self):
        self.primitives.start(self.pending.popleft())
        if self.primitives.action_id == 0:
            self.stopped = self.over = True
            self.executed += 1
            self._log('STOP', dict(public_step=self.steps, sim_time_s=self.timestamp))
            self.recorder.log_event(dict(event='policy_stop', public_step=self.steps, sim_time_s=self.timestamp,
                                         source='agent_explicit_action_0'))
            self._finish_chunk()

    def _finish_chunk(self):
        if self.current is not None:
            self.ready_ns = time.perf_counter_ns()
            self._log('action_chunk_completed', dict(public_step=self.steps, start_public_step=self.chunk_start,
                executed=self.executed, episode_over=self.over))
            result = dict(executed=self.executed, remaining_public_steps=max(0,self.config['episode']['max_steps']-self.steps), episode_over=self.over)
            if self.local_agent:
                result.update(public_steps_executed=self.steps-self.chunk_start, contact=self.contact)
            self.current.finish(self._motion_reply(result))
            self.current = None

    def set_observation_time(self, timestamp):
        self.timestamp = float(timestamp)

    def update_context(self, _depth, pose, _humans, step, rgb_bgr=None):
        if self.current is not None and self.current.cancelled.is_set():
            if self.human:
                raise InfrastructureFailure('human teleoperation action timed out')
            raise AlgorithmFailure('agent tool call expired; its remaining actions are cancelled')
        self.steps, self.pose = int(step)+1, list(pose)
        self.odometry.append(pose, self.timestamp, self.steps)
        self.observation = None
        self.primitives.executed_tick()
        if not self.primitives.remaining_ticks:
            self.executed += 1
        nav_pose = navigation_reference_pose(self.pose, self.config)
        if (self.task_type == 'pointgoal' and goal_success(nav_pose, self.episode['robot']['goal'])) or self.steps >= self.config['episode']['max_steps']:
            if self.task_type == 'vln' and not self.primitives.remaining_ticks and self.pending and self.pending[0] == 0:
                self._begin_primitive()
            self.over = True
            self._finish_chunk()
            return
        self._history_tick()
        if self.local_agent and self.contact:
            self.pending.clear()
            self._finish_chunk()
            self._receive()
            return
        if self.primitives.remaining_ticks:
            return
        if self.pending:
            self._begin_primitive()
        else:
            self._finish_chunk()
            self._receive()

    def task_terminal(self, row):
        trace = dict(time_s=row['sim_time_s'], navigation_xyz_m=[x/100. for x in row['robot_pose'][:3]],
                     support_id=None, side_id=None)
        if self.stopped:
            trace['event'] = dict(kind='STOP')
        self.trace.append(trace)
        if self.task_type == 'pointgoal':
            if goal_success(row['robot_pose'], self.episode['robot']['goal']):
                return 'success'
            return 'failed' if self.stopped else None
        if self.stopped or self.over:
            verdict = vln_arrival.evaluate(self.task, row['robot_pose'], stopped=self.stopped)
            (self.directory/'vln_task_result.json').write_text(json.dumps(verdict, indent=2)+'\n')
            return 'success' if verdict['success'] is True else 'failed' if self.stopped else None
        return None

    def get_action(self, _obs):
        return self.primitives.command()

    def get_action_source(self):
        return 'agent_primitive'

    def get_debug_info(self):
        return dict(status='agent_primitive', action_id=self.primitives.action_id, task_type=self.task_type)

    def should_quit(self):
        return False

    def should_reset(self):
        return False

    def stop(self):
        # At normal termination the last tool reply may still be in transit to the provider.
        grace_s = self.settings['timeout_s'] if self.over else 2
        self.over = True
        self._finish_chunk()
        try:
            if self.process:
                self.process.close(grace_s=grace_s)
                accounting = episode_usage(self.directory/'agent_session/agent_stdout.jsonl')
                (self.directory/'agent_usage.json').write_text(json.dumps(accounting, allow_nan=False)+'\n')
        finally:
            if self.bridge:
                self.bridge.close()


def build_controller(config, episode, args, trace_path):
    settings = configuration(args)
    mode = settings.get('execution')
    if settings['harness'] == HUMAN_HARNESS:
        if mode == 'realtime_continuous':
            from .human_realtime import HumanRealtimeController
            return HumanRealtimeController(config, episode, args, trace_path)
        return AgentController(config, episode, args, trace_path)
    if mode in PAIRED:
        from .agent_paired import PairedDirect, PairedFlux
        controller = PairedFlux if mode == 'paired_flux' else PairedDirect
        return controller(config, episode, args, trace_path)
    if mode in REALTIME:
        from .agent_realtime import RealtimeController
        return RealtimeController(config, episode, args, trace_path)
    if mode in ('flux_async','flux_async_map'):
        from .agent_async import AsyncFluxAgentController
        return AsyncFluxAgentController(config,episode,args,trace_path)
    if configuration(args).get('execution','direct') in ('navdp','flux'):
        from .agent_navdp import NavDPAgentController
        return NavDPAgentController(config,episode,args,trace_path)
    return AgentController(config, episode, args, trace_path)


def score_episode(episode, status, result, episode_dir, runtime_s, max_steps, error=None, **kwargs):
    from . import metrics
    metadata = Path(episode_dir)/'metadata.json'
    saved = json.loads(metadata.read_text()) if metadata.is_file() else {}
    if saved.get('task_type') == 'vln':
        task = json.loads((Path(episode_dir)/'vln_task.json').read_text())
        kwargs['vln_task'] = task
    if saved.get('method') == 'Human Teleoperation':
        kwargs['latency_applicable'] = False
    return metrics.compute_metrics(episode,status,result,episode_dir,runtime_s,max_steps,error,**kwargs)
