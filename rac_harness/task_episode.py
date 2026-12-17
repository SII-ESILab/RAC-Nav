"""Resolve a frozen task to its verified episode."""
import hashlib
import json
from pathlib import Path

from .result_integrity import object_sha256


def inside(root, name):
    path = Path(name)
    if path.is_absolute() or '..' in path.parts or not (root / path).resolve().is_relative_to(root.resolve()):
        raise ValueError(f'path must stay inside the package: {name}')
    return root / path


def load_task_episode(root, descriptor):
    """Resolve a task descriptor without reading episodes from other tasks."""
    root = Path(root).resolve()
    row = json.loads(inside(root, descriptor).read_text())
    with inside(root, row['episode_file']).open('rb') as stream:
        stream.seek(row['byte_offset'])
        raw = stream.read(row['byte_length'])
    if hashlib.sha256(raw).hexdigest() != row['line_sha256']:
        raise ValueError('task episode bytes changed')
    episode = json.loads(raw)
    if (episode['episode_id'] != row['source_episode_id']
            or object_sha256(episode) != row['episode_sha256']):
        raise ValueError('task descriptor binds a different episode')
    return episode
