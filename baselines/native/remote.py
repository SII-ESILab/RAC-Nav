"""Isolate each released model in its own installed environment."""
from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
import select
import shutil
import subprocess
import tempfile
import time

import numpy as np

from .common import ROOT, HOME, registry
from .array_transport import ArrayWriter


def native_environment(model):
    """Select a declared architecture-specific environment without changing 4090 installs."""
    environments=model.get('environment_by_compute_capability',{})
    if environments:
        device=os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',')[0]
        capability=subprocess.check_output(['nvidia-smi','--query-gpu=compute_cap','--format=csv,noheader,nounits',
            '--id='+device],text=True,timeout=10).strip()
        return environments.get(capability,model['environment']),capability
    return model['environment'],None


class NativeProcess:
    def __init__(self, key, log_directory, *, timeout_s=180, camera_profile=None, array_transport=None,
                 elide_noop_observe=None):
        started = time.perf_counter()
        self.array_transport = array_transport or os.environ.get('SOCIALNAV_ARRAY_TRANSPORT', 'mmap')
        if self.array_transport not in ('mmap', 'npz'):
            raise ValueError('SOCIALNAV_ARRAY_TRANSPORT must be mmap or npz')
        self.key = key
        self.elide_noop_observe = (os.environ.get('SOCIALNAV_ELIDE_NOOP_OBSERVE','1') == '1'
            if elide_noop_observe is None else elide_noop_observe)
        self.observe_required = True
        self.needs_observation = True
        self.elided_observe_count = 0
        self.model = registry()[key]
        environment,capability=native_environment(self.model)
        self.timeout_s = timeout_s
        self.directory = Path(tempfile.mkdtemp(prefix='socialnav-model-', dir='/dev/shm'))
        self.sequence = 0
        self.array_writer = ArrayWriter(self.directory/'arrays.bin') if self.array_transport == 'mmap' else None
        self.timings = {}
        self.episode_index = 0
        self.closed = False
        self.camera_profile = camera_profile
        log_directory = Path(log_directory).resolve()
        self.log_directory = log_directory
        self.model_log_path = log_directory/'native_model.log'
        self.timing_path = log_directory/'native_performance.json'
        log_directory.mkdir(parents=True, exist_ok=True)
        self.log = self.model_log_path.open('ab')
        read_fd, write_fd = os.pipe()
        env = dict({key:value for key,value in os.environ.items() if key not in ('PYTHONPATH','PYTHONHOME','OPENAI_API_KEY','ANTHROPIC_API_KEY')}, SOCIALNAV_RESPONSE_FD=str(write_fd), PYTHONUNBUFFERED='1',
                   SOCIALNAV_MODEL_LOG_DIRECTORY=str(log_directory.resolve()),
                   TORCH_HOME=str(ROOT/'_shared/cache/torch'), HF_HOME=str(ROOT/'_shared/cache/huggingface'),
                   PYTHONNOUSERSITE='1',SSL_CERT_FILE='/etc/ssl/certs/ca-certificates.crt',
                   REQUESTS_CA_BUNDLE='/etc/ssl/certs/ca-certificates.crt')
        # Janus's native VGGT cache grows to 56 frames. Expand segments as it
        # grows so old cache sizes do not strand several GiB between layers.
        if key=='janusvln' and not any(name in env for name in ('PYTORCH_ALLOC_CONF','PYTORCH_CUDA_ALLOC_CONF')):
            env['PYTORCH_ALLOC_CONF']='expandable_segments:True'
        env['PATH'] = str(ROOT/environment/'bin')+os.pathsep+env.get('PATH','')
        if camera_profile:
            from .common import write_json
            camera_path = log_directory / 'model_camera_profile.json'
            write_json(camera_path, camera_profile)
            env['SOCIALNAV_NATIVE_CAMERA_PROFILE'] = str(camera_path.resolve())
        else:
            env.pop('SOCIALNAV_NATIVE_CAMERA_PROFILE', None)
        library=None
        if environment!=self.model['environment']:
            # Some H200 containers prepend the system Python 3.12 torch/lib.
            # Resolve the selected environment without importing torch, then
            # prefer its libraries so a Python 3.8 extension cannot load 3.12's libtorch.
            script="import importlib.util,pathlib; print(pathlib.Path(importlib.util.find_spec('torch').origin).parent/'lib')"
            library=subprocess.check_output([str(ROOT/environment/'bin/python'),'-c',script],
                env=env,text=True,timeout=30).strip()
            env['LD_LIBRARY_PATH']=library+os.pathsep+env.get('LD_LIBRARY_PATH','')
        (log_directory/'native_environment.json').write_text(json.dumps(dict(environment=environment,
            compute_capability=capability,default_environment=self.model['environment'],
            library_path_prefix=library,
            pytorch_allocator_config=env.get('PYTORCH_ALLOC_CONF',env.get('PYTORCH_CUDA_ALLOC_CONF'))),indent=2)+'\n')
        self.process = subprocess.Popen([str(ROOT/environment/'bin/python'), '-u',
                str(Path(__file__).with_name('native_worker.py')), key], cwd=ROOT/self.model['source'],
                env=env, stdin=subprocess.PIPE, stdout=self.log, stderr=subprocess.STDOUT,
                pass_fds=(write_fd,), start_new_session=True, text=True, bufsize=1)
        os.close(write_fd)
        self.responses = os.fdopen(read_fd)
        try:
            ready = self._receive(timeout_s=600)
            self.observe_required = ready.get('observe_required', True)
            self.startup_s = time.perf_counter() - started
        except Exception:
            self.close()
            raise

    def _receive(self, *, timeout_s=None):
        ready, _, _ = select.select([self.responses], [], [], timeout_s or self.timeout_s)
        if not ready:
            raise TimeoutError(f'{self.model["name"]}: native model response timed out')
        line = self.responses.readline()
        if not line:
            raise RuntimeError(f'{self.model["name"]}: native process exited ({self.process.poll()}); see native_model.log')
        response = json.loads(line)
        if not response.get('ok'):
            raise RuntimeError(response.get('error', 'native model error'))
        return response

    def request(self, operation, arrays=None, **metadata):
        # The worker advertises this only for the unchanged Backend.observe pass.
        # Backends maintaining frame/history state always retain the real call.
        if operation == 'observe' and self.elide_noop_observe and self.observe_required is False:
            self.elided_observe_count += 1
            return dict(ok=True,result=None)
        started = time.perf_counter()
        self.sequence += 1
        payload = dict(operation=operation, **metadata)
        path = None
        if arrays:
            if self.array_writer is not None:
                payload['arrays'] = self.array_writer.pack(arrays)
            else:
                path = self.directory/f'{self.sequence:08d}.npz'
                np.savez(path, **arrays)
                payload['arrays'] = str(path)
        packed = time.perf_counter()
        try:
            self.process.stdin.write(json.dumps(payload, allow_nan=False)+'\n')
            self.process.stdin.flush()
            response = self._receive()
            if operation in ('reset','act'):
                demand=response.get('needs_observation',True)
                if type(demand) is not bool:raise ValueError('Invalid native observation demand')
                self.needs_observation=demand
            elapsed = time.perf_counter() - started
            record = self.timings.setdefault(operation, dict(count=0, total_s=0., pack_s=0.,
                array_read_s=0., backend_s=0., max_s=0., array_bytes=0,native_decision_count=0))
            record['count'] += 1
            record['native_decision_count']+=int(response.get('native_decision',operation=='act'))
            record['total_s'] += elapsed
            record['pack_s'] += packed - started
            record['array_read_s'] += response.get('timing', {}).get('array_read_s', 0.)
            record['backend_s'] += response.get('timing', {}).get('backend_s', 0.)
            record['max_s'] = max(record['max_s'], elapsed)
            record['array_bytes'] += sum(np.asarray(a).nbytes for a in (arrays or {}).values())
            return response
        finally:
            if path:
                path.unlink(missing_ok=True)

    def begin_episode(self, log_directory):
        """Rebind evidence, not model identity; reset must still precede inference.

        A process owns one method, environment, device and camera profile. Its
        stdout stays in the original file; byte ranges attribute later episodes
        without copying model-loading logs or changing inherited descriptors.
        """
        if self.closed:
            raise RuntimeError('Native model is closed; create a new NativeProcess before beginning an episode')
        directory = Path(log_directory).resolve()
        if self.episode_index:
            self._write_performance()
        directory.mkdir(parents=True, exist_ok=True)
        from .common import write_json
        if self.camera_profile:
            write_json(directory/'model_camera_profile.json', self.camera_profile)
        if directory != self.model_log_path.parent:
            shutil.copy2(self.model_log_path.with_name('native_environment.json'), directory/'native_environment.json')
        self.request('begin_episode', log_directory=str(directory))
        self.log_directory = directory
        self.timing_path = directory/'native_performance.json'
        self.timings = {}
        self.elided_observe_count = 0
        self.needs_observation = True
        self.episode_index += 1
        self.log_start_byte = self.model_log_path.stat().st_size
        self._write_performance()

    def _write_performance(self):
        from .common import write_json
        write_json(self.timing_path, dict(method=self.key, array_transport=self.array_transport,
            observe_required=self.observe_required, elided_observe_count=self.elided_observe_count,
            startup_s=getattr(self, 'startup_s', None) if self.episode_index <= 1 else 0.,
            operations=self.timings,
            timing_scope='host wall time; backend includes device-to-host output conversion; not benchmark Latency'))
        if self.episode_index:
            write_json(self.log_directory/'native_session.json', dict(method=self.key,
                model_pid=self.process.pid, episode_index=self.episode_index,
                model_reused=self.episode_index > 1,
                model_load_s=self.startup_s, model_load_count=1,
                model_process_log=str(self.model_log_path), log_start_byte=self.log_start_byte,
                log_end_byte=self.model_log_path.stat().st_size))

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.process.poll() is None:
            try:
                self.process.stdin.write('{"operation":"close"}\n'); self.process.stdin.flush()
                self.process.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill(); self.process.wait()
        self.responses.close()
        self.log.close()
        if self.array_writer is not None:
            self.array_writer.close()
        self._write_performance()
        shutil.rmtree(self.directory, ignore_errors=True)


class RemotePointGoalPolicy:
    supports_token_usage = False

    @property
    def requires_camera(self):
        return not (self.config.get('demand_driven_cameras') and self.native is not None
                    and not self.native.needs_observation)

    def __init__(self, config=None, checkpoint=None):
        self.config = dict(config or {})
        self.key = self.config['method_key']
        self.modality = registry()[self.key]['modality']
        self.observation_dt_s = float(self.config.get('observation_dt_s', .1))
        self.native = None
        self.last_usage = None
        self.ego_pose = None
        self.output_log = Path('logs/native_outputs.jsonl').resolve()
        self.log_directory = self.output_log.parent

    def bind_episode(self, log_directory):
        self.log_directory = Path(log_directory).resolve()
        self.output_log = self.log_directory/'native_outputs.jsonl'

    def reset(self, observation_spec, action_spec, *, seed):
        if self.native is None:
            self.native = NativeProcess(self.key, self.log_directory, camera_profile=self.config.get('camera_profile'))
        self.native.begin_episode(self.log_directory)
        self.last_usage = self.ego_pose = self.sensor_arrays = None
        spec = asdict(observation_spec)
        if self.config.get('camera_profile'):
            from .camera_profiles import observation_spec as native_spec
            spec = native_spec(self.config['camera_profile'])
        self.native.request('reset', seed=int(seed), observation_spec=spec,
                            action_spec=asdict(action_spec))

    def _arrays(self, observation):
        if self.config.get('camera_profile'):
            if self.requires_camera and not getattr(self, 'sensor_arrays', None):
                raise RuntimeError('No real method-camera observation has been captured')
            arrays = dict(self.sensor_arrays) if self.requires_camera else {}
        else:
            arrays = {'rgb': observation.rgb, 'intrinsic': observation.intrinsic}
        if not self.config.get('camera_profile') and ('Depth' in self.modality or 'RGB-D' in self.modality):
            arrays['depth_m'] = np.where(observation.depth_valid, observation.depth_m, 0.)
        if observation.measured_ego_vw is not None:
            arrays['measured_ego_vw'] = observation.measured_ego_vw
        arrays['goal_forward_left_m'] = observation.goal_forward_left_m
        if self.ego_pose is not None:
            arrays['odometry_pose'] = self.ego_pose
        return arrays

    def observe(self, observation):
        self.native.request('observe', self._arrays(observation), sim_time_s=observation.sim_time_s)

    def act(self, observation):
        from rac_harness.policy_sdk import TrajectoryAction, VelocityAction
        from .trajectory_control import plan_from_output,NativeStopAction
        response = self.native.request('act', self._arrays(observation),
                                       sim_time_s=observation.sim_time_s, public_step=observation.public_step)
        self.last_usage = response.get('usage')
        self.output_log.parent.mkdir(parents=True, exist_ok=True)
        with self.output_log.open('a') as stream:
            stream.write(json.dumps(dict(public_step=observation.public_step, sim_time_s=observation.sim_time_s,
                **response['result']), allow_nan=False)+'\n')
        output = response['result']
        if output['kind']=='stop':return NativeStopAction()
        if output['kind'] == 'velocity':
            return VelocityAction(*output['velocity_mps_rps'])
        if output['kind'] != 'trajectory':
            raise ValueError('PointGoal model returned an unsupported action type')
        plan = plan_from_output(output)
        return TrajectoryAction(plan)

    def close(self):
        if self.native:
            self.native.close(); self.native = None


def create_policy(config=None, checkpoint=None):
    return RemotePointGoalPolicy(config=config, checkpoint=checkpoint)
