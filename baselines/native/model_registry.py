"""Shared, dependency-free registry loading for the CLI and frozen workers."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re


def projects_root():
    return Path(os.environ.get('RAC_MODELS', Path.home()/"rac-models"))


def registry_path():
    return Path(os.environ.get('SOCIALNAV_MODEL_REGISTRY', Path(__file__).resolve().parents[1] / 'registry.json'))


def evaluation_checkpoint(key, model, root=None):
    """The checkpoint actually bound by the worker, including explicit weightless methods."""
    root = Path(root) if root is not None else projects_root()
    if key == 'flowpilot-dst':
        return root/model['weights_directory']/'flowpilot-dst-small/flowpilot_dst_fastvit_t12.onnx'
    return root/model['weights'] if model.get('weights') else None


def registry():
    path = registry_path()
    try:
        models = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f'Cannot read model registry {path}: {exc}') from exc
    if not isinstance(models, dict) or not models:
        raise ValueError(f'{path}: expected a nonempty model registry')
    for key, model in models.items():
        if not re.fullmatch('[a-z0-9]+(?:-[a-z0-9]+)*', key) or not isinstance(model, dict):
            raise ValueError(f'{path}: invalid method entry {key!r}')
        for field in ('name', 'project', 'source', 'environment', 'modality', 'output'):
            if not isinstance(model.get(field), str) or not model[field].strip():
                raise ValueError(f'{path}: {key} requires a nonempty {field}')
        if model.get('task_type') not in ('pointgoal', 'vln'):
            raise ValueError(f'{path}: {key} requires task_type pointgoal or vln')
        if 'weights' not in model or not (model['weights'] is None or isinstance(model['weights'], str) and model['weights']):
            raise ValueError(f'{path}: {key} requires a weights path or explicit null')
    return models


def lookup(value, models=None):
    normalize = lambda text: text.lower().replace('_', '-').replace(' ', '-')
    wanted = normalize(value)
    wanted = {'socianav': 'socialnav'}.get(wanted, wanted)
    for key, model in (registry() if models is None else models).items():
        if wanted in (normalize(key), normalize(model['name'])):
            return key, model
    raise ValueError(f"Unknown algorithm: {value}; use 'rac-baseline list'")
