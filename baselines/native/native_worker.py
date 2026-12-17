"""Private model process: only sanitized observations cross this boundary."""
from __future__ import annotations

import json
import hashlib
import os
import pickle
from pathlib import Path
import sys
import traceback
import time

ROOT = Path(os.environ.get('RAC_MODELS', Path(__file__).resolve().parents[2]))

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch
from baselines.native.native_backends import Backend, load_backend
from baselines.native.array_transport import ArrayReader


def rng_digest():
    """Diagnostic only: compare RNG states without consuming any random values."""
    import random
    digest = lambda value: hashlib.sha256(value).hexdigest()
    return dict(python=digest(pickle.dumps(random.getstate(), protocol=4)),
        numpy=digest(pickle.dumps(np.random.get_state(), protocol=4)),
        torch_cpu=digest(torch.get_rng_state().numpy().tobytes()),
        torch_cuda=([digest(state.cpu().numpy().tobytes()) for state in torch.cuda.get_rng_state_all()]
                    if torch.cuda.is_initialized() else []))


def main():
    response = os.fdopen(int(os.environ['SOCIALNAV_RESPONSE_FD']), 'w', buffering=1)
    try:
        backend = load_backend(sys.argv[1])
        response.write(json.dumps({'ok': True, 'event': 'ready',
            'observe_required': type(backend).observe is not Backend.observe})+'\n')
    except Exception as exc:
        traceback.print_exc()
        response.write(json.dumps({'ok': False, 'error': type(exc).__name__+': '+str(exc)})+'\n')
        return 1
    reader = ArrayReader()
    episode_ready = False
    for line in sys.stdin:
        try:
            request = json.loads(line)
            operation = request['operation']
            if operation == 'close':
                break
            if operation in ('observe', 'act') and not episode_ready:
                raise ValueError('Model episode is not ready; call reset successfully before observe/act')
            arrays = {}
            started = time.perf_counter()
            if request.get('arrays'):
                arrays = reader.unpack(request['arrays'])
            array_read_s = time.perf_counter() - started
            camera_profile=os.environ.get('SOCIALNAV_NATIVE_CAMERA_PROFILE')
            if camera_profile and arrays and not getattr(backend,'_camera_input_recorded',False):
                from baselines.native.common import write_json
                write_json(Path(os.environ.get('SOCIALNAV_MODEL_LOG_DIRECTORY',
                    str(Path(camera_profile).parent)))/'native_camera_input.json',dict(
                    method_key=sys.argv[1],operation=operation,
                    sim_time_s=request.get('sim_time_s'),profile_id=backend.camera_profile['profile_id'],
                    shapes={k:list(v.shape) for k,v in arrays.items()},
                    dtypes={k:str(v.dtype) for k,v in arrays.items()},
                    intrinsics={k:v.tolist() for k,v in arrays.items() if 'intrinsic' in k},
                    depth_unit='meters'))
                backend._camera_input_recorded=True
            started = time.perf_counter()
            if operation == 'begin_episode':
                # History/RNG reset remains the backend's responsibility. Only
                # transport, evidence and measurement state are reset here.
                reader.close()
                episode_ready = False
                os.environ['SOCIALNAV_MODEL_LOG_DIRECTORY'] = request['log_directory']
                backend._camera_input_recorded = False
                if torch.cuda.is_initialized():
                    torch.cuda.reset_peak_memory_stats()
                result = None
            elif operation == 'stats':
                result = dict(cuda_available=torch.cuda.is_available())
                if result['cuda_available']:
                    result.update(max_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,
                        max_reserved_mib=torch.cuda.max_memory_reserved()/1024**2)
                if request.get('include_rng'):
                    result['rng_digest'] = rng_digest()
            elif operation == 'reset':
                episode_ready = False
                backend.reset(request)
                episode_ready = True
                result = None
            elif operation == 'observe':
                backend.observe(arrays, request)
                result = None
            elif operation == 'act':
                result = backend.act(arrays, request)
            else:
                raise ValueError('Unknown model operation')
            response.write(json.dumps({'ok': True, 'result': result,
                'native_decision': operation=='act' and not bool((result or {}).get('raw',{}).get('primitive_continuation')),
                'needs_observation': bool(backend.needs_observation()),
                'timing': dict(array_read_s=array_read_s, backend_s=time.perf_counter()-started)},
                default=lambda x:x.tolist(), allow_nan=False)+'\n')
        except Exception as exc:
            traceback.print_exc()
            response.write(json.dumps({'ok': False, 'error': type(exc).__name__+': '+str(exc)})+'\n')
    reader.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
