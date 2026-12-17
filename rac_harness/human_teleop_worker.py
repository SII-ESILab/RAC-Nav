"""Run one private UE episode for the teleoperation service."""
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from .agent_adapter import HUMAN_FRONT, HUMAN_HARNESS
from .human_teleop import METHOD, read_json, write_json


def own_engine_processes(directory):
    marker = os.fsencode('-Abslog='+str(directory/'ue_engine.log'))
    for proc in Path('/proc').iterdir():
        if proc.name.isdecimal():
            try:
                args = (proc/'cmdline').read_bytes().split(b'\0')
                if marker in args and Path(os.fsdecode(args[0])).name in ('UnrealZoo_UE5_7', 'UnrealZoo_UE5_7-Linux-Shipping'):
                    yield int(proc.name)
            except (FileNotFoundError, PermissionError, ProcessLookupError):
                continue


def terminate_engine(directory):
    for pid in own_engine_processes(directory):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def main():
    from rac_navbench.scripts.indoor_crowd_runtime import RuntimeSlot, free_port, prepare_slot

    output, workspace, benchmark, node, gpu, expected_uuid, adapter, port = sys.argv[1:]
    output, workspace, benchmark = map(Path, (output, workspace, benchmark))
    gpu, adapter, port = map(int, (gpu, adapter, port))
    task = read_json(output/'attempt.json')['task']
    locks = workspace/'recordings/.locks'
    with ExitStack() as stack:
        gpu_lock = stack.enter_context((locks/f'{node}_gpu{gpu}.lock').open('a'))
        fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        uuid = subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-gpu=uuid',
                                         '--format=csv,noheader'], text=True).strip()
        if uuid != expected_uuid:
            raise RuntimeError('selected NVIDIA GPU UUID differs')
        icd = '/etc/vulkan/icd.d/nvidia_icd.json'
        info = subprocess.check_output(['vulkaninfo', '--summary'], text=True, stderr=subprocess.DEVNULL,
                                       env=dict(os.environ, VK_ICD_FILENAMES=icd))
        devices = info.split('Devices:', 1)[1].split('\nGPU')[1:]
        if uuid.removeprefix('GPU-').lower() not in devices[adapter].lower():
            raise RuntimeError('selected Vulkan adapter is not the requested NVIDIA GPU')
        # UE's UnrealCV socket can stay in TIME_WAIT after reset. Use a second private slot while it clears.
        deadline = time.monotonic()+65
        while True:
            start = None
            for candidate in (port+1, port+4):
                try:
                    for number in range(candidate, candidate+3):
                        free_port(number)
                except OSError:
                    continue
                start = candidate
                break
            if start is not None:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError('both private UE port ranges are still occupied')
            time.sleep(.5)
        slot_id = f'human_teleop_{node}_{start}'
        slot_lock = stack.enter_context((locks/f'ue_slot_{slot_id}.lock').open('a'))
        fcntl.flock(slot_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        slot = RuntimeSlot(slot_id, workspace/'runtime/ue_slots'/slot_id, start, start+1,
                           gpu_adapter=adapter, nvidia_gpu_index=gpu, trace_port=start+2,
                           source=Path(os.environ["RAC_UNREALZOO_PACKAGE"]))
        identity = prepare_slot(slot)
        binary = Path(identity['binary_path'])
        if binary.is_symlink():
            temporary = binary.with_suffix('.private')
            shutil.copy2(binary.resolve(), temporary)
            temporary.replace(binary)
        xdg = slot.path/'xdg'
        xdg.mkdir(exist_ok=True, mode=0o700)
        source = Path(__file__).resolve().parents[1]
        shim = output/'runtime_mcp_port.so'
        subprocess.run(['gcc', '-shared', '-fPIC', '-O2',
                        str(Path(__file__).with_name('simulation')/'runtime_ports.c'), '-o', str(shim), '-ldl'], check=True)
        os.environ.update(SOCIALNAV_WORKSPACE_ROOT=str(workspace), RAC_BASELINE_ADAPTER_ROOT=str(source),
                          GYM_UNREALCV_BINARY_OVERRIDE=str(binary), UnrealEnv=str(slot.path.parent),
                          UNREALCV_RUNTIME_MCP_PORT=str(slot.mcp_port), CUDA_VISIBLE_DEVICES=str(gpu),
                          VK_ICD_FILENAMES=icd, XDG_RUNTIME_DIR=str(xdg),
                          LD_PRELOAD=':'.join(filter(None, (str(shim), os.getenv('LD_PRELOAD')))),
                          SOCIALNAV_MCP_REDIRECT_PORT=str(slot.mcp_port),
                          SOCIALNAV_TRACE_REDIRECT_PORT=str(slot.trace_port))

        from gym_unrealcv.envs.utils.launcher import RunUnreal
        original_options = RunUnreal.set_ue_options

        def ue_options(self, *args, **kwargs):
            options = original_options(self, *args, **kwargs)
            if self.read_port() != slot.unrealcv_port:
                raise RuntimeError('private UnrealCV port was changed by the launcher')
            options.extend(('-RenderOffScreen', f'-graphicsadapter={adapter}', '-unattended', '-nosound',
                            f'-traceport={slot.trace_port}', '-Abslog='+str(output/'ue_engine.log')))
            options.append('-norhithread' if task['map_id'] == 'SwimmingPool' else
                           '-ini:Engine:[ConsoleVariables]:AllowAsyncRenderThreadUpdates=0')
            return options

        RunUnreal.set_ue_options = ue_options
        write_json(output/'runtime.json', dict(slot=identity, gpu_uuid=uuid, source=str(source)))
        agent_config = output/'agent.json'
        realtime = os.environ.get('SOCIALNAV_TELEOP_REALTIME') == '1'
        write_json(agent_config, dict(task_type=task['task_type'], model='human', harness=HUMAN_HARNESS,
                   execution='realtime_continuous' if realtime else 'paired_direct', command=[], timeout_s=60,
                   supports_token_usage=False,
                   sensors=dict(observation_dt_s=.1, views=[HUMAN_FRONT])))
        root = Path(task['source'])
        if realtime:
            # Segmentation colors of every world actor are unused by RGB, depth and scoring;
            # indexing them one by one dominates map start-up.
            from . import unrealzoo_baseline_runner as runner
            load_scene_runtime = runner.load_scene_runtime

            def scene_runtime(source_root):
                settings, digest = load_scene_runtime(source_root)
                merged = dict(settings)
                merged[task['map_id']] = dict(settings.get(task['map_id'], {}), skip_world_object_color_index=True)
                return merged, digest
            runner.load_scene_runtime = scene_runtime
        from .baseline_eval import main as evaluate
        sys.argv = ['baseline_eval', '--agent-config', str(agent_config), '--method', METHOD,
                    '--map-id', task['map_id'], '--difficulty', task['difficulty'],
                    '--episode-index', str(task['episode_index']), '--source-root', str(root),
                    '--social-navmesh-root', str(root/read_json(root/'manifest.json')['social_navmesh_root']),
                    '--robot-type', 'unitree_go2', '--output-dir', str(output/'evaluation'),
                    '--trajectory-controller', 'official', '--unrealcv-batch-mode', 'explicit_vbatch',
                    '--motion-window-step-mode', 'single_timer_pause_v1', '--unpaced-fixed-tick',
                    '--runtime-error-retries', '0', '--no-video']
        os.chdir(output)
        try:
            return evaluate()
        finally:
            terminate_engine(output)


if __name__ == '__main__':
    raise SystemExit(main())
