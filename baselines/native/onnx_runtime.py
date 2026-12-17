"""Keep CPU inference inside its worker's CPU allocation, including idle time."""
import os


def cpu_session(path, device):
    if device != 'cpu':
        raise ValueError('This binding requires the verified CPUExecutionProvider; do not silently change providers')
    raw = os.environ.get('SOCIALNAV_ONNX_MAX_THREADS', '8')
    if raw not in {str(value) for value in range(1, 65)}:
        raise ValueError('SOCIALNAV_ONNX_MAX_THREADS must be 1..64; set runtime_optimizations.onnx_max_threads')
    import onnxruntime as ort
    from .common import write_json
    from pathlib import Path

    cpus = sorted(os.sched_getaffinity(0))
    count = min(int(raw), len(cpus))
    options = ort.SessionOptions()
    options.intra_op_num_threads = count
    options.inter_op_num_threads = 1
    options.add_session_config_entry('session.intra_op.allow_spinning', '0')
    options.add_session_config_entry('session.inter_op.allow_spinning', '0')
    session = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
    # Explicit thread count disables ORT's automatic physical-core affinity.
    # New pool threads inherit the worker's allocation; they sleep between calls.
    log_directory = os.environ.get('SOCIALNAV_MODEL_LOG_DIRECTORY')
    if log_directory:
        write_json(Path(log_directory)/'onnx_cpu_runtime.json', dict(
            provider='CPUExecutionProvider', max_threads=int(raw), intra_op_threads=count,
            inter_op_threads=1, spinning=False, worker_cpus=cpus))
    return session, 'cpu'
