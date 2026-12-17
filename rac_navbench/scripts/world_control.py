"""UnrealCV commands used during human activity replay."""
from contextlib import contextmanager
import time


def request_explicit_vbatch(client, commands, *, timeout=20):
    """Execute one non-empty UnrealCV command list through explicit vbatch."""
    if not isinstance(commands, list) or not commands:
        raise ValueError('explicit vbatch requires a non-empty command list')
    marker_command = f'vbatch{len(commands)}'
    marker = client.request(marker_command, timeout=timeout)
    if str(marker).strip().lower() != 'ok':
        raise RuntimeError(f'{marker_command} marker was not ok: {marker!r}')
    replies = client.request(commands, timeout=timeout)
    if not isinstance(replies, list) or len(replies) != len(commands):
        count = len(replies) if isinstance(replies, list) else 'invalid'
        raise RuntimeError(
            f'{marker_command} returned {count} responses for {len(commands)} commands'
        )
    errors = [reply for reply in replies
              if reply is None or str(reply).strip().lower().startswith('error')]
    if errors:
        raise RuntimeError(f'{marker_command} returned command errors: {errors!r}')
    return replies


@contextmanager
def paused_world(rig):
    paused = False
    try:
        if str(rig.request('vset /action/game/pause')).strip().lower() != 'ok':
            raise RuntimeError('UE pause command was not acknowledged')
        paused = True
        pause_states = []
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            state = rig.request('vget /action/game/is_paused')
            pause_states.append(state)
            if str(state).strip().lower() == 'true':
                break
            time.sleep(0.02)
        else:
            raise RuntimeError(f'UE did not enter paused state: responses={pause_states!r}')
        yield
    finally:
        if paused:
            resume = rig.request('vset /action/game/resume')
            resume_states = []
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                state = rig.request('vget /action/game/is_paused')
                resume_states.append(state)
                if str(state).strip().lower() == 'false':
                    break
                time.sleep(0.02)
            else:
                raise RuntimeError(
                    f'UE did not resume after paused transaction: '
                    f'resume={resume!r}, states={resume_states!r}'
                )
            if str(resume).strip().lower() != 'ok':
                raise RuntimeError(f'UE resume command was not acknowledged: {resume!r}')
