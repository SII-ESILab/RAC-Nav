"""Actual policy-call timings and outputs; reused plans create no new calls."""
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
import json
from pathlib import Path
import threading
import time


def _json(value):
    if hasattr(value, 'to_dict'):
        return value.to_dict()
    if is_dataclass(value):
        return asdict(value)
    if hasattr(value, 'tolist'):
        return value.tolist()
    raise TypeError(f'unsupported policy-output type: {type(value).__name__}')


class PolicyCallLog:
    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.next_id = 0

    @contextmanager
    def call(self, observation_id, *, role='policy', observation_ready_ns=None,
             sim_time_s=None, supports_token_usage=False, is_decision=True, parent_call_id=None):
        ready = observation_ready_ns if observation_ready_ns is not None else time.perf_counter_ns()
        with self.lock:
            ident = f'call_{self.next_id:06d}'
            self.next_id += 1
        start = time.perf_counter_ns()
        row = dict(call_id=ident, decision_id=parent_call_id or ident, parent_call_id=parent_call_id,
            observation_id=observation_id, sim_time_s=sim_time_s, role=role, is_decision=is_decision,
            observation_ready_ns=ready, request_start_ns=start, supports_token_usage=bool(supports_token_usage),
            status='ok', usage=None, raw_output_path=None)
        try:
            yield row
        except Exception as exc:
            row.update(status='timeout' if isinstance(exc, TimeoutError) else 'invalid_output' if isinstance(exc, ValueError) else 'policy_error',
                       error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            end = time.perf_counter_ns()
            row['attempt_wall_s'] = (end-start)/1e9
            row['response_received_ns'] = row.get('response_received_ns', end)
            row['output_ready_ns'] = end if row['status'] == 'ok' else None
            self.path.parent.mkdir(parents=True, exist_ok=True)
            raw = row.pop('raw_output', None)
            if raw is not None:
                output = self.path.parent/'policy_outputs'/(ident+'.json')
                output.parent.mkdir(exist_ok=True)
                try:
                    output.write_text(json.dumps(raw, default=_json, ensure_ascii=False, allow_nan=False)+'\n')
                    row['raw_output_path'] = output.relative_to(self.path.parent).as_posix()
                except (ValueError, TypeError) as exc:
                    row['raw_output_status'] = 'invalid'
                    row['raw_output_error'] = str(exc)
            with self.lock, self.path.open('a', encoding='utf-8') as f:
                f.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
