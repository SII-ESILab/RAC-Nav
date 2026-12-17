"""Deterministic human-only appearance assignment for UnrealZoo v3.1.0.

IDs 1..19 were resolved to distinct /Game/HumanCharacter meshes in the
UE5.7 v3.1.0 package. IDs 20..34 are robot dogs / animals; 0 aliases 1.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random

HUMAN_APPEARANCE_MESHES = {int(k): v for k, v in json.loads(
    Path(__file__).with_name('human_appearance_v310.json').read_text())['meshes'].items()}
HUMAN_APPEARANCE_IDS = tuple(HUMAN_APPEARANCE_MESHES)
APPEARANCE_POLICY = 'unrealzoo_v310_humans_19_balanced_v1'


def frozen_world_appearances(world):
    """Keep 1.0 action-compatible authored models; legacy worlds use the palette."""
    values = [actor.get('appearance_id') for actor in world['actors']]
    if any(type(value) is not int or value not in HUMAN_APPEARANCE_IDS for value in values):
        raise ValueError('each MiniSet person needs a verified human appearance ID')
    authored_release = world.get('pedestrian_authoring_policy') == 'benchmark_release_single_training_episode'
    if (not authored_release and len(values) <= len(HUMAN_APPEARANCE_IDS)
            and len(set(values)) != len(values)):
        raise ValueError('human appearances repeat before the palette is exhausted')
    return values


def assign_human_appearances(actor_ids, seed):
    """Use each model once before repeating; caller supplies stable actor order."""
    actor_ids = list(actor_ids)
    if len(set(actor_ids)) != len(actor_ids):
        raise ValueError('duplicate human actor identity')
    palette = list(HUMAN_APPEARANCE_IDS)
    integer_seed = int.from_bytes(hashlib.sha256(str(seed).encode()).digest()[:8], 'big')
    random.Random(integer_seed).shuffle(palette)
    return {actor_id: palette[i % len(palette)] for i, actor_id in enumerate(actor_ids)}


def episode_human_appearances(episode):
    """Respect baked IDs; provide diverse deterministic fallback for old candidates."""
    humans = [a for a in episode['dynamic_agents'] if a.get('type') == 'human']
    result = assign_human_appearances(sorted(a['id'] for a in humans),
                                     episode.get('base_episode_id', episode['episode_id']))
    for actor in humans:
        if actor.get('appearance_id') is not None:
            result[actor['id']] = int(actor['appearance_id'])
        if result[actor['id']] not in HUMAN_APPEARANCE_IDS:
            raise ValueError(f"Unsupported human appearance for {actor['id']}: {result[actor['id']]}")
    return result


def pair_human_appearances(moderate, high):
    """Assign common people first, so BOTH nested levels avoid premature repeats."""
    if moderate['base_episode_id'] != high['base_episode_id']:
        raise ValueError('appearance pair has different base episode identities')
    common = {a['id'] for a in moderate['dynamic_agents'] if a.get('type') == 'human'}
    all_ids = {a['id'] for a in high['dynamic_agents'] if a.get('type') == 'human'}
    if not common <= all_ids:
        raise ValueError('Moderate humans must be a subset of High')
    return assign_human_appearances(sorted(common) + sorted(all_ids-common), high['base_episode_id'])
