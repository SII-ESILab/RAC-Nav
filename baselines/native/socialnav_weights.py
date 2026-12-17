"""Restore SocialNav action-expert tensors that the released loader re-initializes.

The released ``SocialNavModel`` relies on ``from_pretrained`` to load the
action expert. With the bundled transformers fork, 43 action tensors
(``query_action``, the ActionFormer blocks and the flow positional embeddings)
come back randomly initialized, which makes the trajectory independent of the
goal. The maintainers acknowledged this loader bug in AMAP-EAI/SocialNav#10.

This module copies every released action-expert tensor from the checkpoint into
the constructed model and then checks that the complete model state matches the
checkpoint. The checkpoint files are never modified.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import torch

REVISION = 'socialnav_released_action_expert_v1'
ACTION_PREFIXES = ('flow_matching_model.', 'input_wp_encoder.', 'query_')


def _checkpoint_tensors(checkpoint):
    from safetensors import safe_open
    checkpoint = Path(checkpoint)
    index = checkpoint/'model.safetensors.index.json'
    if index.is_file():
        files = {}
        for key, name in json.loads(index.read_text())['weight_map'].items():
            files.setdefault(name, []).append(key)
    else:
        files = {'model.safetensors': None}
    for name, keys in files.items():
        with safe_open(str(checkpoint/name), 'pt') as handle:
            for key in keys if keys is not None else handle.keys():
                yield key, handle.get_tensor(key)


def _model_key(model, key):
    """Apply the model's own checkpoint-key conversion, as from_pretrained does."""
    for pattern, replacement in getattr(model, '_checkpoint_conversion_mapping', {}).items():
        converted, count = re.subn(pattern, replacement, key)
        if count:
            return converted
    return key


@torch.no_grad()
def restore_released_action_expert(model, checkpoint):
    """Copy released action tensors into ``model`` and verify the full state.

    Returns a JSON-serialisable summary. Raises when a released tensor has no
    model counterpart, or when any non-action tensor differs from the release.
    """
    state = model.state_dict()
    restored, checked, missing, backbone_mismatch = [], 0, [], []
    for released_key, released in _checkpoint_tensors(checkpoint):
        key = _model_key(model, released_key)
        if key not in state:
            missing.append(key)
            continue
        target = state[key]
        if torch.equal(target.cpu(), released.to(target.dtype)):
            checked += 1
            continue
        if not key.startswith(ACTION_PREFIXES):
            backbone_mismatch.append(key)
            continue
        target.copy_(released.to(device=target.device, dtype=target.dtype))
        restored.append(key)
        checked += 1
    if missing or backbone_mismatch:
        raise RuntimeError('SocialNav checkpoint/model mismatch: missing=%s backbone=%s'
                           % (missing[:8], backbone_mismatch[:8]))
    # Second pass: every released tensor must now be loaded exactly.
    state = model.state_dict()
    remaining = [key for key, released in ((_model_key(model, k), v) for k, v in _checkpoint_tensors(checkpoint))
                 if not torch.equal(state[key].cpu(), released.to(state[key].dtype))]
    if remaining:
        raise RuntimeError('SocialNav tensors still differ after restoration: %s' % remaining[:8])
    return dict(revision=REVISION, restored_tensors=len(restored), checked_tensors=checked,
                restored_keys=restored)
