"""Private v3.1 runtime for indoor crowd development, safe beside other slots."""
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
from pathlib import Path
import errno
import fcntl
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import xml.etree.ElementTree as ET
import zipfile

import psutil


def prewarm_navmesh_map_id(navmesh, map_id):
    """Resolve the native map from the released directory without loading its arrays."""
    path = Path(navmesh)
    if path.is_file():
        return map_id  # Preserve callers using a single navigation input file.
    if not path.is_dir():
        return None
    try:
        manifest = json.loads((path/'manifest.json').read_text())
        native_map = manifest.get('config', manifest)['map_id']
        if not isinstance(native_map, str) or not native_map.strip():
            return None
        # Evaluation samples the surface directly. No graph traversal is needed.
        required = {'actor_xyz_cm.npy', 'ground_xyz_cm.npy', 'component_ids.npy'}
        with zipfile.ZipFile(path/'surface.npz') as archive:
            if not required.issubset(archive.namelist()):
                return None
        return native_map
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile):
        return None


class OwnedNativeSession:
    """Keep this process's private runtime context across independent claims.

    No socket or PID supplied by another process is accepted. The context keeps
    both runtime locks until close; each world gets a fresh scene/clock/rig.
    A claim guard may reject work after the worker's independent lease renewal
    fails. The parent must still cancel this child on lease loss or shutdown.
    """
    def __init__(self, session_root, *, claim_guard=None):
        self.root = Path(session_root)
        self.claim_guard = claim_guard
        self._owner_pid = os.getpid()
        self._context = self.client = self.identity = None
        self._claim = self._resource = self._key = self._map = None
        self._slot = self._gpu_mode = None
        self._busy = False
        self._tokens = set()
        self._destroyed_registry_names = set()
        self.session_output = None
        self.boot_id = Path('/proc/sys/kernel/random/boot_id').read_text().strip()

    def bind_claim(self, job):
        if self._busy:
            raise RuntimeError('owned native session already has an active world')
        fields = ('worker_id', 'node_id', 'node_generation', 'gpu_uuid',
                  'gpu_generation', 'slot_id', 'claim_token')
        if any(job.get(key) is None for key in fields):
            raise ValueError('persistent native claim lacks its complete resource identity')
        if job['claim_token'] in self._tokens:
            raise RuntimeError('persistent native claim token was already executed')
        key = tuple(job[key] for key in fields[:-1])
        if self._key is not None and key != self._key:
            self.close()
        self._key = key
        self._resource = {key: job[key] for key in fields[:-1]}
        self._claim = {key: job[key] for key in fields}
        self.assert_claim()

    def assert_resource(self):
        if os.getpid() != self._owner_pid:
            raise RuntimeError('owned native session belongs to another process')
        if self._resource is None:
            raise RuntimeError('owned native session has no bound resource')
        if Path('/proc/sys/kernel/random/boot_id').read_text().strip() != self.boot_id:
            raise RuntimeError('owned native session node boot changed')
        if self.claim_guard is not None and self.claim_guard(dict(self._claim or self._resource)) is False:
            raise RuntimeError('owned native session claim lease was revoked')

    def assert_claim(self):
        self.assert_resource()
        if self._claim is None:
            raise RuntimeError('owned native session has no bound claim')

    def _start_runtime(self, map_id, slot, gpu_mode):
        self.session_output = self.root/uuid.uuid4().hex
        self._context = runtime(map_id, self.session_output, slot=slot, gpu_mode=gpu_mode,
            fixed_fps=30, texture_streaming=False,
            runtime_metadata=dict(task='normal_collection_persistent_native_session',
                                  node_id=self._resource['node_id']))
        self.client = self._context.__enter__()
        self.identity = json.loads((self.session_output/'runtime_identity.json').read_text())
        self._map = map_id
        self._slot, self._gpu_mode = slot, gpu_mode

    def prime(self, resource, map_id, navmesh, slot, *, gpu_mode='shared'):
        """Start a private resource without a claim or world output."""
        if self._busy:
            raise RuntimeError('owned native session cannot prewarm an active world')
        fields = ('worker_id', 'node_id', 'node_generation', 'gpu_uuid',
                  'gpu_generation', 'slot_id')
        if any(resource.get(key) is None for key in fields) or resource.get('claim_token'):
            raise ValueError('prewarm needs a complete idle resource identity')
        native_map = prewarm_navmesh_map_id(navmesh, map_id)
        if slot.slot_id != resource['slot_id'] or native_map is None:
            raise ValueError('prewarm slot or navigation map is unavailable')
        map_id = native_map
        key = tuple(resource[key] for key in fields)
        if self._key != key or (self.client is not None and
                (self._slot != slot or self._map != map_id or self._gpu_mode != gpu_mode)):
            self.close()
        self._key, self._resource = key, {key: resource[key] for key in fields}
        self._claim = None
        try:
            self.assert_resource()
            reused = self.client is not None
            if reused:
                evidence = self._verify_idle_identity(slot)
                # The startup GPU observation remains historical. Do not
                # publish it as a fresh renderer query on this idle poll.
                identity = {key: value for key, value in self.identity.items()
                            if not key.startswith('renderer_') and key != 'nvidia_verified'}
            else:
                self._start_runtime(map_id, slot, gpu_mode)
                evidence = self._verify_identity(slot)
                identity = self.identity
            return dict(identity, **evidence, prewarmed=True,
                        idle_health_check_only=reused, renderer_identity_queried=not reused,
                        resource_identity=dict(self._resource), session_output=str(self.session_output))
        except BaseException:
            self.close()
            raise

    def healthy(self):
        if self.identity is None:
            return False
        try:
            process = psutil.Process(self.identity['ue_pid'])
            return (process.create_time() == self.identity['ue_process_start']
                    and process.status() != psutil.STATUS_ZOMBIE
                    and process.uids().real == os.getuid()
                    and process.cmdline()[0] == self.identity['binary_path'])
        except (psutil.NoSuchProcess, psutil.AccessDenied, IndexError):
            return False

    def _verify_identity(self, slot):
        self.assert_resource()
        if not self.healthy():
            raise RuntimeError('owned native session process identity changed')
        if self.identity['gpu_uuid'] != self._resource['gpu_uuid']:
            raise RuntimeError('UE graphics GPU identity mismatch: session claim differs')
        renderer = renderer_gpu_identity(fresh_nvidia_xml(), self.identity['ue_pid'],
                                        self._resource['gpu_uuid'])
        listeners = {c.laddr.port for c in psutil.Process(self.identity['ue_pid']).net_connections(kind='tcp')
                     if c.status == 'LISTEN'}
        listener = validate_listener_identity(listeners, slot)
        log = self.session_output/'ue.log'
        verify_texture_streaming_disabled(self.client, log)
        return dict(renderer, **listener, texture_streaming_verified=True)

    def _verify_idle_identity(self, slot):
        """Check the owned idle process and listeners without another driver query."""
        self.assert_resource()
        if not self.healthy():
            raise RuntimeError('owned native session process identity changed')
        if getattr(self.client, '_native_transport_failed', False):
            raise RuntimeError('owned native session transport failed')
        if self.identity['gpu_uuid'] != self._resource['gpu_uuid']:
            raise RuntimeError('UE graphics GPU identity mismatch: session claim differs')
        listeners = {c.laddr.port for c in psutil.Process(self.identity['ue_pid']).net_connections(kind='tcp')
                     if c.status == 'LISTEN'}
        return validate_listener_identity(listeners, slot)

    @staticmethod
    def _inventory(client):
        reply = client.request('vget /objects', timeout=120)
        if reply is None or str(reply).lower().startswith('error'):
            raise RuntimeError('persistent native reset inventory is unavailable')
        actors = set(str(reply).split())
        cameras = json.loads(client.request('vget /cameras/ids', timeout=30))
        if not actors or not isinstance(cameras, list):
            raise RuntimeError('persistent native reset inventory is unavailable')
        return actors, cameras

    def _actor_validity(self, name, *, responses=None):
        command = 'vreflect class:KismetSystemLibrary CALL_JSON IsValid ' + json.dumps(
            {'Object': name}, separators=(',', ':'))
        reply = self.client.request(command, timeout=30)
        if responses is not None:
            responses[name] = dict(command=command, response=reply)
        try:
            value = json.loads(reply)['ReturnValue']
        except (TypeError, ValueError, KeyError) as error:
            raise RuntimeError('persistent native actor validity is unavailable: '+name) from error
        if type(value) is not bool:
            raise RuntimeError('persistent native actor validity is unavailable: '+name)
        return value

    def _active_actor_inventory(self, witness):
        command = 'vreflect class:GameplayStatics CALL_JSON GetAllActorsOfClass ' + json.dumps(
            {'WorldContextObject': witness, 'ActorClass': '/Script/Engine.Actor'}, separators=(',', ':'))
        reply = self.client.request(command, timeout=120)
        try:
            actors = json.loads(reply)['OutActors']
            if not isinstance(actors, list) or not actors or any(
                    not isinstance(actor, dict) or not actor.get('name') for actor in actors):
                raise ValueError('invalid active actor inventory')
            live = {actor['name'] for actor in actors}
        except (TypeError, ValueError, KeyError) as error:
            raise RuntimeError('persistent native active actor inventory is unavailable') from error
        if witness not in live:
            raise RuntimeError('persistent native active actor inventory lacks its live witness')
        return live

    def _revalidate_destroyed_registry(self, raw_names, witness, *, live=None):
        """A reused name must not inherit an earlier UObject's invalid status."""
        cached = raw_names & self._destroyed_registry_names
        if not cached:
            return []
        if live is None:
            live = self._active_actor_inventory(witness)
        resurrected = sorted(cached & live)
        if resurrected:
            raise RuntimeError('persistent native cleanup found a reused live actor name: '+repr(resurrected))
        return sorted(cached)

    @contextmanager
    def world(self, map_id, output, navmesh, slot, *, gpu_mode='shared'):
        """Prepare one world, then prove all its actors/cameras were removed."""
        from rac_navbench.scripts.prepare_dynamic_miniset_scene import prepare_scene
        if self._busy:
            raise RuntimeError('owned native session cannot record overlapping worlds')
        self.assert_claim()
        output = Path(output)
        if output.exists():
            raise FileExistsError('native attempt must use a new output directory')
        if slot.slot_id != self._claim['slot_id']:
            raise RuntimeError('owned native session slot differs from the claim')
        if self.client is not None and self._slot != slot:
            raise RuntimeError('owned native session slot configuration changed')
        reused = self.client is not None and self._map == map_id and self._gpu_mode == gpu_mode
        if self.client is not None and not reused:
            self.close()
        self._busy = True
        started = time.monotonic()
        try:
            if self.client is None:
                self._start_runtime(map_id, slot, gpu_mode)
            evidence = self._verify_identity(slot)
            startup_s = time.monotonic()-started
            output.mkdir(parents=True, exist_ok=False)
            identity = dict(self.identity, **evidence, status='running', session_reused=reused,
                            session_output=str(self.session_output), output_dir=str(output),
                            claim_identity=dict(self._claim))
            write(output/'runtime_identity.json', identity)
            # Reapply and read back the released door/collision policy for every
            # world. Never inherit a previous world's scene report.
            scene_started = time.monotonic()
            from rac_navbench.scripts.social_activity_conditions import ActivityConditions
            from rac_navbench.scripts.collection_rendering import fix_city_noon
            from gym_unrealcv.envs.agent.character import Character_API
            fix_city_noon(ActivityConditions(self.client), map_id)
            transport = Character_API.__new__(Character_API)
            transport.client = self.client
            transport.explicit_vbatch_count = 0
            transport.explicit_vbatch_command_count = 0
            scene = prepare_scene(self.client, map_id, Path(navmesh), output,
                batch_request=transport.request_explicit_vbatch,
                defer_door_actions=True)
            raw_before, cameras_before = self._inventory(self.client)
            # IsValid must resolve a known live actor before its False replies
            # can establish that stale registry entries were destroyed.
            witness = next((c.get('actor_name') for c in cameras_before
                            if isinstance(c, dict) and c.get('actor_name')), None)
            witness_reply = {}
            if witness is None or not self._actor_validity(witness, responses=witness_reply):
                raise RuntimeError('persistent native actor validity witness is unavailable')
            live_before = self._active_actor_inventory(witness)
            revalidated_before = self._revalidate_destroyed_registry(raw_before, witness, live=live_before)
            # The first world can already contain destroyed startup actors in
            # UnrealCV's registry. Prove their invalidity before recording,
            # rather than treating a later garbage collection as world damage.
            baseline_validity_readbacks = {}
            baseline_validity = {
                name: self._actor_validity(name, responses=baseline_validity_readbacks)
                for name in sorted(raw_before-live_before-self._destroyed_registry_names)}
            if any(valid is not False for valid in baseline_validity.values()):
                raise RuntimeError('persistent native baseline actor inventory differs from live actors')
            self._destroyed_registry_names.update(baseline_validity)
            baseline = raw_before - self._destroyed_registry_names
            write(output/'reset_inventory_before.json', dict(
                registry_actors=sorted(raw_before), live_comparison_actors=sorted(baseline),
                cameras=cameras_before, validity_witness=witness, validity_witness_readback=witness_reply,
                baseline_actor_validity=baseline_validity,
                baseline_actor_validity_readbacks=baseline_validity_readbacks,
                revalidated_destroyed_registry_names=revalidated_before))
            handle = dict(client=self.client, scene=scene,
                actor_suffix='_S'+uuid.uuid4().hex, claim_guard=self.assert_claim,
                owner=self, identity=identity, session_reused=reused,
                cold_startup_s=0. if reused else startup_s,
                warm_identity_check_s=startup_s if reused else 0.,
                scene_reset_s=time.monotonic()-scene_started)
            self._tokens.add(self._claim['claim_token'])
            yield handle
            self.assert_claim()
            if getattr(self.client, '_native_transport_failed', False):
                raise RuntimeError('persistent native transport failed; reset is unverified')
            raw_after, cameras_after = self._inventory(self.client)
            additions = raw_after - baseline - self._destroyed_registry_names
            revalidated_after = self._revalidate_destroyed_registry(raw_after, witness)
            validity_readbacks = {}
            validity = {name: self._actor_validity(name, responses=validity_readbacks) for name in sorted(additions)}
            # UnrealCV /objects retains invalid UObject names after destruction.
            # Exclude only names proved invalid by the current native instance.
            self._destroyed_registry_names.update(name for name, valid in validity.items() if valid is False)
            after = raw_after - self._destroyed_registry_names
            write(output/'reset_inventory_after.json', dict(
                registry_actors=sorted(raw_after), live_comparison_actors=sorted(after),
                cameras=cameras_after, added_registry_names=sorted(raw_after-raw_before),
                removed_registry_names=sorted(raw_before-raw_after),
                added_actor_validity=validity, added_actor_validity_readbacks=validity_readbacks,
                revalidated_destroyed_registry_names=revalidated_after,
                remaining_actors=sorted(after-baseline),
                missing_baseline_actors=sorted(baseline-after)))
            if baseline != after or cameras_before != cameras_after:
                raise RuntimeError('persistent native world cleanup left actors or cameras')
            self._verify_identity(slot)
            identity.update(status='world_finished_session_retained',
                            world_cleanup_verified=True, session_process_retained=True)
            write(output/'runtime_identity.json', identity)
            write(output/'session_lifecycle.json', dict(
                session_reused=reused, cold_startup_s=handle['cold_startup_s'],
                warm_identity_check_s=handle['warm_identity_check_s'],
                scene_reset_s=handle['scene_reset_s'], world_cleanup_verified=True,
                raw_UE_clock_reset=False, per_world_clock_origin_reset=True,
                runtime_identity=str(output/'runtime_identity.json'),
                claim_identity=self._claim))
        except BaseException as error:
            try:
                self.close()
            except BaseException as cleanup_error:
                if hasattr(error, 'add_note'):
                    error.add_note('owned native session cleanup failed: '+repr(cleanup_error))
            raise
        finally:
            self._busy = False

    def close(self):
        if os.getpid() != self._owner_pid:
            raise RuntimeError('refusing to close another process native session')
        context, self._context = self._context, None
        self.client = self.identity = None
        self._map = None
        self._slot = self._gpu_mode = None
        self._destroyed_registry_names.clear()
        if context is not None:
            context.__exit__(None, None, None)


def verify_texture_streaming_disabled(client, log_path, timeout_s=5.):
    """Wait for a fresh console readback to reach the asynchronous UE log."""
    log_path = Path(log_path)
    offset = log_path.stat().st_size
    deadline = time.monotonic() + timeout_s
    next_query = 0.
    while True:
        now = time.monotonic()
        if now >= next_query:
            client.request('vrun r.TextureStreaming')
            next_query = now + .5
        with log_path.open('rb') as stream:
            stream.seek(offset)
            fresh = stream.read().decode(errors='replace')
        # The setter also prints a value. Require the console query's readback
        # marker, and never accept an earlier zero from another query.
        values = re.findall(r'r\.TextureStreaming\s*=\s*"([01])"[^\n]*LastSetBy:', fresh)
        if values and values[-1] == '0':
            return
        if time.monotonic() >= deadline:
            raise RuntimeError('collection texture streaming setting was not applied')
        time.sleep(.1)


def workspace_root():
    override = os.environ.get('SOCIALNAV_WORKSPACE_ROOT')
    if override is None:
        return Path(__file__).resolve().parents[3]
    path = Path(override)
    if not path.is_absolute():
        raise ValueError('SOCIALNAV_WORKSPACE_ROOT must be absolute')
    return path.resolve()


ROOT = workspace_root()
SOURCE = ROOT/'UnrealZoo_UE5_7_Linux_v3.1.1'
SLOT_ID = 'uz-v311-linux-s004'
SLOT = ROOT/'UnrealZoo_UE5_7_Linux_v3.1.1-s004'
RELATIVE_BINARY = Path('Linux/UnrealZoo_UE5_7/Binaries/Linux/UnrealZoo_UE5_7')
PORT = 9024
MCP_PORT = 29994


@dataclass(frozen=True)
class RuntimeSlot:
    slot_id: str
    path: Path
    unrealcv_port: int
    mcp_port: int
    gpu_adapter: int = 1
    nvidia_gpu_index: int = 0
    source: Path = SOURCE
    trace_port: int = 1985

    def __post_init__(self):
        object.__setattr__(self, 'path', Path(self.path).resolve())
        object.__setattr__(self, 'source', Path(self.source).resolve())
        if not self.slot_id or '/' in self.slot_id:
            raise ValueError('slot_id must be a non-empty path-free identity')
        ports = (int(self.unrealcv_port), int(self.mcp_port), int(self.trace_port))
        if any(port <= 0 or port > 65535 for port in ports) or len(set(ports)) != len(ports):
            raise ValueError(f'invalid or duplicate runtime ports: {ports}')
        if int(self.gpu_adapter) < 0:
            raise ValueError('gpu_adapter must be non-negative')
        if int(self.nvidia_gpu_index) < 0:
            raise ValueError('nvidia_gpu_index must be non-negative')


DEFAULT_SLOT = RuntimeSlot(
    SLOT_ID, SLOT, PORT, MCP_PORT, gpu_adapter=1, nvidia_gpu_index=0
)


def runtime_slot_from_env():
    """Resolve one complete slot identity; partial environment overrides fail closed."""
    keys = {
        'slot_id': 'SOCIALNAV_UE_SLOT_ID',
        'path': 'SOCIALNAV_UE_SLOT_PATH',
        'unrealcv_port': 'SOCIALNAV_UNREALCV_PORT',
        'mcp_port': 'SOCIALNAV_MCP_PORT',
        'gpu_adapter': 'SOCIALNAV_GPU_ADAPTER',
    }
    present = {field: os.environ.get(key) for field, key in keys.items()
               if os.environ.get(key) is not None}
    trace_port = os.environ.get('SOCIALNAV_TRACE_PORT')
    nvidia_gpu_index = os.environ.get('SOCIALNAV_NVIDIA_GPU_INDEX')
    source_path = os.environ.get('SOCIALNAV_UE_SOURCE_PATH')
    if not present and trace_port is None and nvidia_gpu_index is None and source_path is None:
        return DEFAULT_SLOT
    if set(present) != set(keys):
        missing = sorted(keys[field] for field in set(keys) - set(present))
        raise ValueError(f'partial runtime slot environment; missing {missing}')
    return RuntimeSlot(
        slot_id=present['slot_id'], path=Path(present['path']),
        unrealcv_port=int(present['unrealcv_port']), mcp_port=int(present['mcp_port']),
        gpu_adapter=int(present['gpu_adapter']),
        nvidia_gpu_index=(
            int(present['gpu_adapter'])
            if nvidia_gpu_index is None else int(nvidia_gpu_index)
        ),
        source=SOURCE if source_path is None else Path(source_path),
        trace_port=1985 if trace_port is None else int(trace_port),
    )


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2)+'\n')


def set_gpu_memory_stage(output, stage):
    """Expose a stage marker to the host-wide VRAM sampler."""
    path = Path(output)/'gpu_memory_stage.json'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(dict(stage=str(stage), unix_s=time.time()))+'\n')
    temporary.replace(path)


def terminate_owned_unreal(process, started, owner):
    """Bounded cleanup, recording a slow reap without skipping owner reports."""
    if process.poll() is not None:
        return True
    try:
        if psutil.Process(process.pid).create_time() != started:
            raise RuntimeError('UE PID was reused; refusing to signal a different process')
        os.killpg(process.pid, signal.SIGTERM)
    except (psutil.NoSuchProcess, ProcessLookupError):
        process.poll()
        return process.returncode is not None
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        owner.setdefault('cleanup_wait_timeouts', []).append('SIGTERM_15_seconds')
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            # The shared filesystem can delay process teardown after SIGKILL.
            process.wait(timeout=40)
        except subprocess.TimeoutExpired:
            owner['cleanup_wait_timeouts'].append('SIGKILL_40_seconds')
    return process.poll() is not None


def nvidia_query_lock_path():
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    return Path('/tmp') / f'socialnav-nvidia-query-{os.getuid()}-{boot}.lock'


def _nvml_renderer_xml(library=None):
    """Read current physical UUIDs and process contexts through stable NVML APIs.

    Called in a disposable subprocess: a stuck driver cannot block the runtime
    past its query timeout. No device, process list or identity is cached.
    """
    import ctypes

    class ProcessInfo(ctypes.Structure):
        # nvmlProcessInfo_v2_t; both *_v2 and *_v3 APIs use this layout.
        _fields_ = [('pid', ctypes.c_uint), ('usedGpuMemory', ctypes.c_ulonglong),
                    ('gpuInstanceId', ctypes.c_uint), ('computeInstanceId', ctypes.c_uint)]

    lib = library if library is not None else ctypes.CDLL('libnvidia-ml.so.1')
    def checked(status):
        if status != 0:
            raise RuntimeError(f'Live NVML renderer query failed: {status}')
    def processes(handle, kind):
        name = f'nvmlDeviceGet{kind}RunningProcesses'
        query = getattr(lib, name+'_v3', None) or getattr(lib, name+'_v2')
        # Most cards need fewer than 64 contexts. Avoid a separate driver call
        # just to discover the count, while retaining complete-list retries.
        count = ctypes.c_uint(64)
        for _ in range(4):
            capacity = count.value
            records = (ProcessInfo*capacity)()
            count.value = capacity
            status = query(handle, ctypes.byref(count), records)
            if status == 7:  # NVML_ERROR_INSUFFICIENT_SIZE
                count.value = max(capacity*2, count.value+8)
                continue  # Process set grew; never use a truncated successful-looking list.
            checked(status)
            if count.value > capacity:
                raise RuntimeError('Live NVML renderer process count exceeds buffer')
            return [(int(row.pid), int(row.usedGpuMemory)) for row in records[:count.value]]
        raise RuntimeError('Live NVML renderer process list kept growing')

    checked(lib.nvmlInit_v2())
    try:
        count = ctypes.c_uint()
        checked(lib.nvmlDeviceGetCount_v2(ctypes.byref(count)))
        if count.value == 0:
            raise RuntimeError('Live NVML renderer query found no GPUs')
        root = ET.Element('nvidia_smi_log')
        for index in range(count.value):
            handle, device_uuid = ctypes.c_void_p(), ctypes.create_string_buffer(96)
            checked(lib.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(handle)))
            checked(lib.nvmlDeviceGetUUID(handle, device_uuid, len(device_uuid)))
            gpu = ET.SubElement(root, 'gpu')
            ET.SubElement(gpu, 'uuid').text = device_uuid.value.decode('ascii')
            entries = {}
            for kind, label in [('Compute', 'C'), ('Graphics', 'G')]:
                for pid, memory in processes(handle, kind):
                    entry = entries.setdefault(pid, dict(types=set(), memories=[]))
                    entry['types'].add(label)
                    entry['memories'].append(memory)
            container = ET.SubElement(gpu, 'processes')
            for pid, entry in entries.items():
                process = ET.SubElement(container, 'process_info')
                ET.SubElement(process, 'pid').text = str(pid)
                ET.SubElement(process, 'type').text = '+'.join(sorted(entry['types']))
                memory = max(entry['memories'])
                ET.SubElement(process, 'used_memory').text = (
                    'N/A' if memory == 2**64-1 else f'{memory/(1024**2):.6f} MiB')
        return ET.tostring(root, encoding='unicode')
    finally:
        checked(lib.nvmlShutdown())


def fresh_nvidia_xml():
    """Serialize live driver queries locally; never substitute cached identities."""
    command = [sys.executable, '-c',
        'from rac_navbench.scripts.indoor_crowd_runtime import _nvml_renderer_xml; print(_nvml_renderer_xml())']
    fallback = ['nvidia-smi', '-q', '-x']
    deadline = time.monotonic() + 120
    # /tmp is node-local even when runtime/output storage is shared. Other
    # slots may record concurrently; only their short driver queries serialize.
    lock_path = nvidia_query_lock_path()
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, 'a') as lock:
        if os.fstat(lock.fileno()).st_uid != os.getuid():
            raise RuntimeError('NVIDIA query lock belongs to another user')
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired(fallback, 120)
                time.sleep(.1)
        for attempt in range(3):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(fallback, 120)
            try:
                try:
                    return subprocess.check_output(command, text=True, timeout=min(30, remaining))
                except (subprocess.CalledProcessError, OSError):
                    remaining = deadline-time.monotonic()
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(fallback, 120)
                    return subprocess.check_output(fallback, text=True, timeout=min(30, remaining))
            except subprocess.TimeoutExpired as exc:
                if attempt == 2 or time.monotonic() >= deadline:
                    # Keep the existing queue failure classification for the
                    # same live NVIDIA identity operation, including NVML hangs.
                    raise subprocess.TimeoutExpired(fallback, exc.timeout,
                        output=exc.output, stderr=exc.stderr) from exc


def validate_slot_identity(saved, slot):
    expected = {
        'slot_id': slot.slot_id,
        'source_package': str(slot.source),
        'binary_path': str(slot.path / RELATIVE_BINARY),
        'unrealcv_port': slot.unrealcv_port,
        'mcp_port': slot.mcp_port,
        'trace_port': slot.trace_port,
        'nvidia_gpu_index': slot.nvidia_gpu_index,
        'gpu_adapter': slot.gpu_adapter,
        'private_config': str((slot.path / RELATIVE_BINARY.parent / 'unrealcv.ini').resolve()),
        'private_saved': str((slot.path / 'Linux/UnrealZoo_UE5_7/Saved').resolve()),
    }
    # Older slots can lack launch-only identity fields. Keep those identities
    # usable, while newly written identities are checked once each field exists.
    optional_legacy_keys = {
        key for key in ('trace_port', 'nvidia_gpu_index', 'gpu_adapter') if key not in saved
    }
    compared = {
        key: value for key, value in expected.items() if key not in optional_legacy_keys
    }
    mismatches = {key: {'expected': value, 'saved': saved.get(key)}
                  for key, value in compared.items() if saved.get(key) != value}
    if mismatches:
        raise ValueError(f'unexpected existing runtime slot identity: {mismatches}')
    binary_path = Path(saved['binary_path']).absolute()
    if slot.path not in binary_path.parents:
        raise ValueError(f'binary_path escapes requested runtime slot: {binary_path}')
    binary_target = binary_path.resolve()
    if slot.path not in binary_target.parents and slot.source not in binary_target.parents:
        raise ValueError(f'binary_path targets an unexpected package: {binary_target}')
    for key in ('private_config', 'private_saved'):
        path = Path(saved[key]).resolve()
        if slot.path not in path.parents:
            raise ValueError(f'{key} escapes requested runtime slot: {path}')
    config = Path(saved['private_config'])
    configured_ports = [line.partition('=')[2].strip()
                        for line in config.read_text().splitlines()
                        if line.strip().startswith('Port=')]
    if configured_ports != [str(slot.unrealcv_port)]:
        raise ValueError(
            f'private UnrealCV config port {configured_ports!r} does not match '
            f'slot identity port {slot.unrealcv_port}'
        )
    return {
        **saved,
        'trace_port': slot.trace_port,
        'nvidia_gpu_index': slot.nvidia_gpu_index,
    }


def prepare_slot(slot=None):
    slot = slot or runtime_slot_from_env()
    identity = slot.path/'runtime_slot.json'
    if identity.exists():
        saved = json.loads(identity.read_text())
        return validate_slot_identity(saved, slot)
    slot.path.mkdir(exist_ok=False)
    # Assets/binaries are immutable hard links. All configs and writable trees
    # remain private, including configuration files outside Saved.
    for directory, folders, files in os.walk(slot.source):
        folders[:] = [f for f in folders if f not in {'Saved', 'Intermediate', 'DerivedDataCache', '.git'}]
        destination = slot.path/Path(directory).relative_to(slot.source)
        destination.mkdir(parents=True, exist_ok=True)
        for name in files:
            src, dst = Path(directory)/name, destination/name
            if src.is_symlink():
                raise ValueError(f'package symlink requires explicit isolation: {src}')
            if src.suffix.lower() in {'.ini', '.json', '.xml', '.cfg', '.log'}:
                shutil.copy2(src, dst)
            else:
                try:
                    os.link(src, dst)
                except OSError as error:
                    if error.errno not in {errno.EPERM, errno.EXDEV, errno.EOPNOTSUPP}:
                        raise
                    # UE resolves the executable before locating its port configuration.
                    if src == slot.source/RELATIVE_BINARY:
                        shutil.copy2(src, dst)
                    else:
                        os.symlink(src, dst)
    config = slot.path/RELATIVE_BINARY.parent/'unrealcv.ini'
    config.write_text(f'[UnrealCV.Core]\nPort={slot.unrealcv_port}\nWidth=640\nHeight=360\nFOV=90\nEnableInput=True\nUseFastCapture=True\nbLitUseBGRA8=True\n')
    saved_dir = slot.path/'Linux/UnrealZoo_UE5_7/Saved'
    saved_dir.mkdir(parents=True, exist_ok=True)
    result = dict(slot_id=slot.slot_id, package_id=slot.source.name, source_package=str(slot.source),
                  binary_path=str(slot.path/RELATIVE_BINARY), unrealcv_port=slot.unrealcv_port,
                  mcp_port=slot.mcp_port, trace_port=slot.trace_port,
                  gpu_adapter=slot.gpu_adapter,
                  nvidia_gpu_index=slot.nvidia_gpu_index,
                  private_config=str(config), private_saved=str(saved_dir))
    write(identity, result)
    return result


def free_port(port):
    with socket.socket() as sock:
        # A finished private UE can leave TIME_WAIT sockets, not a live owner.
        # This still fails if another process has an active listener.
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(('127.0.0.1', port))


def selected_vulkan_device(log_content, gpu_adapter):
    lines = log_content.splitlines()
    selection = f'Using device at index {int(gpu_adapter)} of '
    selected_index = next((index for index, line in enumerate(lines) if selection in line), None)
    created_index = next((index for index, line in enumerate(lines)
                          if 'Creating Vulkan Device using' in line
                          and (selected_index is None or index >= selected_index)), None)
    if selected_index is None or created_index is None:
        raise RuntimeError('Vulkan log did not confirm the requested adapter selection')
    device = next((line.split('DeviceName:', 1)[1].strip() for line in lines[created_index:created_index+12]
                   if 'DeviceName:' in line), None)
    rhi = next((line.split('Name:', 1)[1].strip() for line in lines[created_index:created_index+20]
                if 'Name:' in line and 'DeviceName:' not in line), None)
    if not device or not rhi or device != rhi:
        raise RuntimeError(f'Vulkan created-device and RHI identity mismatch: {device!r}, {rhi!r}')
    return device


def renderer_gpu_identity(xml_text, pid, expected_uuid):
    """Check the actual graphics process, independently of Vulkan/index order."""
    observed_pid = pid
    from rac_navbench.scripts.gpu_process_namespace import resolve_renderer_pid
    observed_pid = resolve_renderer_pid(xml_text, pid, expected_uuid)
    devices = []
    for gpu in ET.fromstring(xml_text).findall('gpu'):
        processes = [p for p in gpu.findall('processes/process_info')
                     if p.findtext('pid') == str(observed_pid) and 'G' in (p.findtext('type') or '')]
        if processes:
            memory = [p.findtext('used_memory') for p in processes]
            parsed = [float(re.match(r'^(\d+(?:\.\d+)?) MiB$',m).group(1))
                      if m and re.match(r'^(\d+(?:\.\d+)?) MiB$',m) else None for m in memory]
            devices.append(dict(uuid=gpu.findtext('uuid'), process_types=[p.findtext('type') for p in processes],
                                memory_mib=max(parsed) if all(m is not None for m in parsed) else None))
    primary = devices[0] if len(devices)==1 else None
    if len(devices)>1 and all(d['memory_mib'] is not None for d in devices):
        ranked = sorted(devices,key=lambda d:d['memory_mib'],reverse=True)
        # UE creates a small auxiliary graphics context on the default device.
        # Accept only a clear primary, preserving every auxiliary observation.
        if ranked[0]['memory_mib']>=256 and all(d['memory_mib']<=64 and
                d['memory_mib']*16<ranked[0]['memory_mib'] for d in ranked[1:]):
            primary=ranked[0]
    if primary is None or primary['uuid'] != expected_uuid:
        raise RuntimeError(f'UE graphics GPU identity mismatch: expected {expected_uuid}, observed {devices}')
    return dict(renderer_gpu_uuid=primary['uuid'], renderer_pid=int(pid),
                **({'renderer_nvml_pid': observed_pid, 'renderer_pid_binding': 'serialized_graphics_context_birth_v1'} if observed_pid != pid else {}),
                renderer_process_types=primary['process_types'], renderer_graphics_contexts=devices,
                renderer_uuid_verified=True)


def available_vram_mb(query_output, gpu_adapter):
    """Return free VRAM for one physical adapter from indexed nvidia-smi rows."""
    rows = {}
    for line in str(query_output).splitlines():
        fields = [field.strip() for field in line.split(',')]
        if len(fields) != 2:
            raise ValueError(f'invalid indexed VRAM row: {line!r}')
        rows[int(fields[0])] = int(fields[1])
    adapter = int(gpu_adapter)
    if adapter not in rows:
        raise ValueError(f'GPU adapter {adapter} absent from indexed VRAM query: {sorted(rows)}')
    return rows[adapter]


def validate_listener_identity(listeners, slot):
    """Require controllable services and reject unredirected default listeners."""
    listeners = {int(port) for port in listeners}
    required = {slot.unrealcv_port, slot.mcp_port}
    stale_defaults = ((slot.mcp_port != 29998 and 29998 in listeners)
                      or (slot.trace_port != 1985 and 1985 in listeners))
    if not required <= listeners or stale_defaults:
        raise RuntimeError(f'private listener identity mismatch: {listeners}')
    return {
        'listeners': sorted(listeners),
        # Some cooked maps do not start Unreal Trace Server. LD_PRELOAD still
        # redirects a later bind, and the unredirected default is forbidden.
        'trace_listener_active_at_validation': slot.trace_port in listeners,
    }


def map_startup_complete(log_content):
    # UnrealCV can listen before LoadMap has created the world. Sending scene
    # commands in that interval can assert CurrentWorld inside the UE plugin.
    if not ('seconds to LoadMap(/Game/' in log_content
            and 'Engine is initialized. Leaving FEngineLoop::Init()' in log_content):
        return False
    # This build accepts RPCs before its first world tick. Startup automation
    # can still spawn a map camera after the caller has frozen the scene's
    # baseline. Require acknowledgements for its queued commands first.
    queued = re.findall(r'AutomationBPLib: Command queued: ([^\r\n]+)', log_content)
    if queued:
        from collections import Counter
        executed = re.findall(r'AutomationBPLib: Executing command: ([^\r\n]+)', log_content)
        acknowledgements = log_content.count('AutomationBPLib: Command executed')
        if (Counter(queued) - Counter(executed)) or acknowledgements < len(queued):
            return False
    return True


def connect_unrealcv_with_deadline(client, timeout_s=30., *, start_receive_thread=True):
    """Bound only this runtime's TCP connect and confirmation handshake.

    UnrealCV's connect(timeout=...) does not apply that timeout to its socket.
    A watchdog closes our socket even when repeated partial reads keep resetting
    the socket timeout. Restore its original state before starting SDK readers.
    """
    import unrealcv
    if client.isconnected():
        return True
    if not 0. < timeout_s < float('inf'):
        raise ValueError('handshake timeout must be finite and positive')
    family = {'inet': socket.AF_INET, 'unix': socket.AF_UNIX}.get(client.type)
    if family is None:
        raise ValueError(f'unsupported UnrealCV socket type: {client.type}')
    sock = socket.socket(family, socket.SOCK_STREAM)
    previous_timeout = sock.gettimeout()
    client.sock = sock
    deadline = time.monotonic()+timeout_s
    expired = threading.Event()
    guard = threading.Lock()
    completed = False

    def expire():
        nonlocal completed
        with guard:
            if completed:
                return
            expired.set()
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            sock.close()

    timer = threading.Timer(timeout_s, expire)
    timer.daemon = True
    timer.start()
    try:
        sock.settimeout(timeout_s if previous_timeout is None else
                        min(timeout_s, previous_timeout))
        if family == socket.AF_INET:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.connect(client.endpoint)
        message = unrealcv.SocketMessage.ReceivePayload(sock)
        with guard:
            if expired.is_set() or time.monotonic() >= deadline:
                raise TimeoutError(f'private UnrealCV handshake exceeded {timeout_s:g}s')
            if message is None or not message.startswith(b'connected'):
                raise RuntimeError('private UnrealCV handshake failed')
            sock.settimeout(previous_timeout)
            completed = True
    except BaseException as error:
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        sock.close()
        client.sock = None
        if expired.is_set() or isinstance(error, socket.timeout):
            raise TimeoutError(f'private UnrealCV handshake exceeded {timeout_s:g}s') from error
        raise
    finally:
        timer.cancel()
    if start_receive_thread:
        if getattr(client, 't', None) is None or not client.t.is_alive():
            client.t = threading.Thread(target=client.receive_loop_queue, daemon=True)
            client.t.start()
        if not client._command_capabilities_checked:
            client._load_command_capabilities()
    return True


@contextmanager
def runtime(map_id, output, *, gpu_mode='exclusive', slot=None, runtime_metadata=None, render_size=None,
            fixed_fps=None, texture_streaming=True):
    import unrealcv
    if not getattr(unrealcv.Client.request, '_racnav_bounded', False):
        from rac_harness.simulation.envs.unrealcv_client import install_unrealcv_timeout
        install_unrealcv_timeout(30.)
    slot = slot or runtime_slot_from_env()
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    locks = ROOT/'recordings/.locks'
    with ExitStack() as stack:
        if gpu_mode not in {'exclusive', 'shared'}:
            raise ValueError(f'unsupported gpu_mode: {gpu_mode}')
        gpu_lock_mode = fcntl.LOCK_EX if gpu_mode == 'exclusive' else fcntl.LOCK_SH
        gpu_lock_name = f'gpu{slot.nvidia_gpu_index}.lock'
        # An explicitly verified node identity scopes physical device locks on
        # shared storage. Legacy local callers keep their existing lock names.
        gpu_lock_node = os.environ.get('SOCIALNAV_GPU_LOCK_NODE')
        if gpu_lock_node is not None:
            if not re.fullmatch(r'[A-Za-z0-9_.-]+', gpu_lock_node):
                raise ValueError('invalid node identity for the physical GPU lock')
            gpu_lock_name = f'{gpu_lock_node}_gpu{slot.nvidia_gpu_index}.lock'
        lease_fd = os.environ.get('SOCIALNAV_GPU_LEASE_FD')
        if lease_fd is not None:
            from rac_navbench.scripts.gpu_task_lease import validate_lease, export_lease
            validate_lease(int(lease_fd), locks/gpu_lock_name)
            stack.enter_context(export_lease(int(lease_fd), os.environ['SOCIALNAV_GPU_LEASE_SOCKET'],
                                             os.environ['SOCIALNAV_GPU_LEASE_TOKEN']))
        resources = [('ue_slot_'+slot.slot_id+'.lock', fcntl.LOCK_EX)]
        if lease_fd is None:
            resources.insert(0, (gpu_lock_name, gpu_lock_mode))
        for name, mode in resources:
            lock = stack.enter_context((locks/name).open('a'))
            fcntl.flock(lock, mode | fcntl.LOCK_NB)
        identity = prepare_slot(slot)
        config = Path(identity['private_config'])
        if config.is_symlink() or config.stat().st_nlink != 1 or Path(identity['private_saved']).is_symlink():
            raise ValueError('runtime writable state is not private')
        identity['texture_streaming'] = bool(texture_streaming)
        identity['gpu_uuid'] = subprocess.check_output(['nvidia-smi', '-i', str(slot.nvidia_gpu_index),
            '--query-gpu=uuid', '--format=csv,noheader'], text=True).strip()
        expected_gpu_uuid = os.environ.get('SOCIALNAV_EXPECTED_GPU_UUID')
        if expected_gpu_uuid is not None and identity['gpu_uuid'] != expected_gpu_uuid:
            raise RuntimeError('registered GPU UUID changed before native launch')
        for port in [slot.unrealcv_port, slot.mcp_port, slot.trace_port]:
            free_port(port)
        free_mb = available_vram_mb(subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,memory.free',
             '--format=csv,noheader,nounits'], text=True), slot.nvidia_gpu_index)
        required_mb = float(os.environ.get('SOCIALNAV_UE_REQUIRED_VRAM_MB', '5500'))
        reserve_mb = float(os.environ.get('SOCIALNAV_GPU_RESERVE_MB', '0'))
        if free_mb < required_mb + reserve_mb:
            raise RuntimeError(f'insufficient available VRAM: {free_mb} MiB')
        if runtime_metadata is not None and not isinstance(runtime_metadata, dict):
            raise TypeError('runtime_metadata must be a dict')
        owner = {**identity, 'task': 'indoor_social_crowds', 'owner_pid': os.getpid(),
                 'gpu_mode': 'exclusive_task_shared_instances' if lease_fd is not None else gpu_mode, 'gpu_lock': gpu_lock_name, 'gpu_adapter': slot.gpu_adapter,
                 'nvidia_gpu_index': slot.nvidia_gpu_index,
                 'output_dir': str(output), 'status': 'starting'}
        owner.update(runtime_metadata or {})
        owner_path = locks/('ue_slot_'+slot.slot_id+'.owner.json')
        write(owner_path, owner)
        scratch_root = os.environ.get('SOCIALNAV_UE_LOG_SCRATCH')
        engine_log = None
        live_log = output/'ue.log'
        if scratch_root:
            scratch = Path(stack.enter_context(tempfile.TemporaryDirectory(
                prefix='socialnav-ue-', dir=scratch_root)))
            live_log = scratch/'ue.log'
            engine_log = scratch/'ue_engine.log'

            def persist_logs():
                shutil.copy2(live_log, output/'ue.log')
                if engine_log.is_file():
                    shutil.copy2(engine_log, output/'ue_engine.log')

            stack.callback(persist_logs)
            owner['ue_log_transport'] = 'local_scratch_then_copy'
        log = stack.enter_context(live_log.open('wb'))
        shim = slot.path/'indoor_runtime_mcp_port.so'
        subprocess.run(['gcc', '-shared', '-fPIC', '-O2', '-Wall', '-Wextra',
                        str(Path(__file__).with_name('indoor_runtime_mcp_port.c')), '-o', str(shim), '-ldl'], check=True)
        environment = os.environ.copy()
        environment['LD_PRELOAD'] = str(shim)
        environment['SOCIALNAV_MCP_REDIRECT_PORT'] = str(slot.mcp_port)
        environment['SOCIALNAV_TRACE_REDIRECT_PORT'] = str(slot.trace_port)
        roof_fix_dir = None
        if map_id == 'Demo_Roof':
            # Select the existing build-checked, process-only fix for this package.
            # The packaged executable and map geometry remain immutable.
            roof_fix_dir = output/'navlink_fix'
            roof_fix_dir.mkdir()
            roof_library = roof_fix_dir/'demo_roof_navlink_fix.so'
            roof_source = Path(__file__).resolve().parents[1]/'dynamic_flow_v2_3_1/demo_roof_navlink_fix.c'
            roof_flags = ['-DSOCIALNAV_ROOF_V311'] if slot.source.name == 'UnrealZoo_UE5_7_Linux_v3.1.1' else []
            subprocess.run(['gcc', '-shared', '-fPIC', '-O2', '-Wall', '-Wextra',
                            *roof_flags, str(roof_source), '-ldl', '-o', str(roof_library)], check=True)
            environment['LD_PRELOAD'] += ':'+str(roof_library)
            environment['SOCIALNAV_ROOF_EXPECTED_BINARY'] = identity['binary_path']
            environment['OUTDOOR_ROOF_FIX_REPORT_DIR'] = str(roof_fix_dir)
        command = [identity['binary_path'], map_id, '-RenderOffScreen',
                   f'-graphicsadapter={slot.gpu_adapter}']
        if engine_log is not None:
            command.append(f'ABSLOG={engine_log}')
        if fixed_fps is not None:
            if fixed_fps <= 0:
                raise ValueError('fixed_fps must be positive')
            command.extend(['-UseFixedTimeStep', f'-FPS={fixed_fps:g}'])
        if render_size is not None:
            width, height = map(int, render_size)
            if width <= 0 or height <= 0:
                raise ValueError('render_size must contain positive pixel dimensions')
            command.extend([f'-ResX={width}', f'-ResY={height}'])
        set_gpu_memory_stage(output, 'cold_start')
        birth = None
        from rac_navbench.scripts.gpu_process_namespace import enabled, RendererBirth
        if enabled():
            birth = RendererBirth(fresh_nvidia_xml, output)
            stack.callback(birth.close)
        process = subprocess.Popen(command, cwd=str(Path(identity['binary_path']).parent),
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=environment)
        started = psutil.Process(process.pid).create_time()
        owner.update(ue_pid=process.pid, ue_process_start=started, command=command)
        write(owner_path, owner)
        client = None
        try:
            if birth is not None:
                birth.attach(process.pid, identity['gpu_uuid'], identity['binary_path'])
            ready_since = None
            deadline = time.monotonic()+180
            if birth is not None:
                bound = birth.bind_when_visible(fresh_nvidia_xml, process.pid, identity['gpu_uuid'],
                                               deadline=deadline)
                if bound is not None:
                    birth.close()
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f'UE exited: {process.returncode}')
                content = live_log.read_text(errors='replace')
                if 'LoadMap:' in content or 'Browse:' in content:
                    set_gpu_memory_stage(output, 'map_load')
                if f'Start listening on {slot.unrealcv_port}' in content:
                    ready_since = ready_since or time.monotonic()
                    if time.monotonic()-ready_since >= 12 and map_startup_complete(content):
                        break
                time.sleep(.5)
            else:
                raise TimeoutError('private UnrealCV listener and loaded map did not become ready')
            content = live_log.read_text(errors='replace')
            if roof_fix_dir is not None:
                repair = json.loads((roof_fix_dir/f'{process.pid}.json').read_text())
                if not repair.get('installed') or repair.get('pid') != process.pid:
                    raise RuntimeError('Demo_Roof navlink repair was not verified for this UE process')
                owner['navlink_repair'] = repair
            device_name = selected_vulkan_device(content, slot.gpu_adapter)
            if not device_name.startswith('NVIDIA '):
                raise RuntimeError(f'Vulkan selected unexpected renderer: {device_name}')
            renderer = renderer_gpu_identity(fresh_nvidia_xml(), process.pid, identity['gpu_uuid'])
            if birth is not None:
                birth.close()
            listeners = {c.laddr.port for c in psutil.Process(process.pid).net_connections(kind='tcp') if c.status == 'LISTEN'}
            listener_identity = validate_listener_identity(listeners, slot)
            client = unrealcv.Client(('127.0.0.1', slot.unrealcv_port))
            if not connect_unrealcv_with_deadline(client):
                raise RuntimeError('private UnrealCV handshake failed')
            commands = ['vrun sg.ShadowQuality 0', 'vrun sg.EffectsQuality 0', 'vrun sg.PostProcessQuality 0',
                        'vrun r.DynamicGlobalIlluminationMethod 0', 'vrun r.ReflectionMethod 0', 'vrun t.MaxFPS 60']
            if not texture_streaming:
                commands.extend(['vrun sg.TextureQuality 3', 'vrun r.TextureStreaming 0'])
            responses = client.request(commands)
            if not texture_streaming:
                verify_texture_streaming_disabled(client, live_log)
                owner['texture_streaming_verified'] = True
                owner['texture_streaming_actual'] = False
            owner.update(status='running', nvidia_verified=True, vulkan_device=device_name,
                         **listener_identity, **renderer, quality_responses=responses)
            write(owner_path, owner)
            write(output/'runtime_identity.json', owner)
            set_gpu_memory_stage(output, 'map_ready')
            yield client
        finally:
            if client is not None:
                client.disconnect()
            exited = terminate_owned_unreal(process, started, owner)
            # FPS chart export can fork a helper that retains the UE sockets.
            # The parent may exit before that helper responds to SIGTERM.
            # Reap only members of this owned process group and binary identity.
            leftovers = []
            for child in psutil.process_iter(['pid', 'create_time', 'cmdline']):
                try:
                    if (child.pid != process.pid and child.info['create_time'] >= started
                            and child.info['cmdline'] and child.info['cmdline'][0] == command[0]
                            and os.getpgid(child.pid) == process.pid):
                        child.kill()
                        leftovers.append(child)
                except (psutil.NoSuchProcess, ProcessLookupError):
                    continue
            if leftovers:
                psutil.wait_procs(leftovers, timeout=5)
                owner['reaped_owned_helpers'] = [child.pid for child in leftovers]
            owner.update(status='finished' if exited else 'cleanup_failed', ue_exit_code=process.returncode)
            write(owner_path, owner)
            write(output/'runtime_identity.json', owner)
            if not exited:
                raise RuntimeError('Owned UE did not exit after bounded SIGKILL cleanup')
