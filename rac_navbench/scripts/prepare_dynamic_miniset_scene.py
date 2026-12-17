"""Apply the scene state declared by the released MiniSet Social NavMesh."""

from __future__ import annotations

import json
from pathlib import Path
import re
import time


def remove_city_doors(c, *, batch_request=None):
    """Remove leaf blueprint actors only, excluding the MVC door manager."""
    names = sorted(n for n in str(c.request('vget /objects')).split()
                   if re.fullmatch(r'(?:B[A-E]|VB\d+)_Door(?:_Var\d+)?_BP\d*', n))
    if len(names) < 3000:
        raise RuntimeError(f'Incomplete City door inventory: {len(names)}')
    events = []
    for start in range(0, len(names), 128):
        group = names[start:start+128]
        cmds = [cmd for n in group for cmd in (
            f'vbp {n} SetActorHiddenInGame false',
            f'vbp {n} SetActorHiddenInGame true',
            f'vbp {n} SetActorEnableCollision false',
            f'vreflect {n} get bHidden', f'vbp {n} GetActorEnableCollision')]
        replies = (c.request(cmds, timeout=120) if batch_request is None else
                   batch_request(cmds, context='City door removal', timeout=120))
        if not isinstance(replies, (list, tuple)) or len(replies) != len(cmds):
            raise RuntimeError('Door response count mismatch')
        for command, reply in zip(cmds, replies):
            text = reply.decode(errors='replace') if isinstance(reply, bytes) else str(reply)
            if reply is None or isinstance(reply, Exception) or text.strip().lower().startswith('error'):
                raise RuntimeError(f'Door command failed: {command}: {reply!r}')
        for i, n in enumerate(group):
            hidden = json.loads(replies[5*i+3])['value']
            collision = json.loads(replies[5*i+4])['ReturnValue']
            if hidden is not True or collision is not False:
                raise RuntimeError(f'Door state not applied: {n}')
            events.append(dict(actor=n, hidden=True, collision_enabled=False))
    return events


def _wait_city_door_inventory(client, *, timeout_s: float = 240.) -> dict:
    pattern = re.compile(r"(?:B[A-E]|VB\d+)_Door(?:_Var\d+)?_BP\d*")
    started = time.monotonic()
    previous = None
    stable = 0
    while time.monotonic() - started < timeout_s:
        actors = str(client.request("vget /objects", timeout=120)).split()
        names = frozenset(name for name in actors if pattern.fullmatch(name))
        stable = stable + 1 if len(names) >= 3000 and names == previous else 0
        if stable >= 2:
            return {"door_inventory_count": len(names),
                    "wall_wait_s": time.monotonic() - started}
        previous = names
        time.sleep(1.)
    raise TimeoutError("City door inventory did not stabilize before scene preparation")


def prepare_scene(client, map_id: str, navmesh: Path, output: Path, *, batch_request=None,
                  door_catalog=None, binary_sha256=None, robot_name=None, episode=None,
                  defer_door_actions=False, source_root=None) -> dict:
    manifest = json.loads((navmesh / "manifest.json").read_text())
    config = manifest.get("config", manifest)
    if config["map_id"] != map_id:
        raise ValueError("map differs from released Social NavMesh scene policy")
    policy = config.get("scene_policy")
    if map_id == "ModularVictorianCity":
        if policy != "city_all_leaf_blueprints_removed_v1":
            raise ValueError("City release requires all leaf door blueprints removed")
        startup = _wait_city_door_inventory(client)
        doors = (remove_city_doors(client) if batch_request is None else
                 remove_city_doors(client, batch_request=batch_request))
        if len(doors) < 3000:
            raise RuntimeError("City door removal was incomplete")
        record = {"map_id": map_id, "scene_policy": policy,
                  "world_startup": startup, "removed_door_count": len(doors),
                  "all_doors_hidden": all(row["hidden"] for row in doors),
                  "all_door_collision_disabled": all(not row["collision_enabled"] for row in doors)}
        (output / "city_door_policy.json").write_text(json.dumps({
            "summary": record, "doors": doors}, indent=2) + "\n")
        return record
    # A registered route subset (or an unregistered map returning []) cannot
    # establish that this loaded world's complete door inventory was checked.
    # A prepared catalog uses component-only removal, preserving frames and
    # walls. Keep legacy route actions for callers that have not supplied one,
    # but do not label those actions a complete loaded-world verification.
    if door_catalog is not None or source_root is not None:
        if not binary_sha256 or not robot_name:
            raise ValueError('complete door catalog requires UE binary SHA and a live robot name')
        from rac_harness.scene_doors import prepare_scene_doors
        catalog = (json.loads(Path(door_catalog).read_text())
                   if isinstance(door_catalog, (str, Path)) else door_catalog)
        checked = prepare_scene_doors(client, map_id, robot_name=robot_name,
            binary_sha256=binary_sha256, episode=episode, output_dir=output, catalog=catalog,
            **(dict(source_root=source_root) if source_root is not None else {}))
        verified = (checked.get('verified') is True
                    and checked.get('door_open_command_success') is True)
        record = {'map_id': map_id, 'scene_policy': policy,
                  'door_policy': 'fixed_map_passage_doors_v1',
                  'removed_door_count': checked['leaf_count'],
                  'all_doors_hidden': verified,
                  'all_door_collision_disabled': verified,
                  'door_verification': checked}
        (output / 'interactive_door_policy.json').write_text(json.dumps(record, indent=2) + '\n')
        return record
    from rac_navbench.dynamic_flow_v2_3_1.outdoor_scene_state import ensure_miniset_route_doors_removed
    events = [] if defer_door_actions else ensure_miniset_route_doors_removed(client, map_id)
    record = {"map_id": map_id, "scene_policy": policy,
              "door_policy": "complete_door_inventory_required",
              "removed_door_count": sum('actor' in event or 'component' in event for event in events),
              "door_events": events,
              "all_doors_hidden": False, "all_door_collision_disabled": False,
              "reason": "no_complete_build_bound_door_catalog"}
    (output / "interactive_door_policy.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def inspect_loaded_scene(client, map_id, output, *, robot_name, episode=None, policy_path=None):
    """Inspect this loaded world, rejecting meshes without an existing classification."""
    from rac_harness.scene_doors import POLICY_PATH, inspect_scene_doors
    import hashlib
    policy = json.loads(Path(policy_path or POLICY_PATH).read_text())
    if policy_path is not None and map_id not in policy['maps']:
        raise RuntimeError('map missing from the supplied door mesh policy')
    if map_id not in policy['maps']:
        # Exact asset paths retain their reviewed classification across maps.
        leaves = set().union(*(set(row['leaf_meshes']) for row in policy['maps'].values()))
        frames = set().union(*(set(row['excluded_meshes']) for row in policy['maps'].values()))
        if leaves & frames:
            raise RuntimeError('conflicting existing door mesh classifications')
        policy['maps'][map_id] = dict(leaf_meshes=sorted(leaves), excluded_meshes=sorted(frames))
    raw = json.dumps(policy, indent=2) + '\n'
    (output / 'door_mesh_policy.json').write_text(raw)
    checked = inspect_scene_doors(client, map_id, robot_name=robot_name,
        episode=episode, output_dir=output, policy=policy)
    verified = checked.get('verified') is True and checked.get('door_open_command_success') is True
    if not verified:
        raise RuntimeError('loaded-world door inspection did not verify removal')
    aliases = checked.get('actor_aliases', [])
    if aliases:
        from collections import Counter
        from rac_harness.scene_doors import _actors
        # Inspection aliases must not appear as leaked actors to the reusable session.
        for alias in aliases:
            reply = client.request(f"vset /object/{alias['runtime_name']}/name {alias['original_name']}", timeout=120)
            if str(reply).strip().lower() != 'ok':
                raise RuntimeError('scene inspection actor name restoration failed')
        actual = Counter(actor['name'] for actor in _actors(client, robot_name))
        expected = Counter(alias['original_name'] for alias in aliases)
        if (any(actual[name] != count for name, count in expected.items())
                or any(actual[alias['runtime_name']] for alias in aliases)):
            raise RuntimeError('scene inspection actor name restoration readback failed')
        checked['actor_aliases_restored'] = True
    record = dict(map_id=map_id, door_policy='loaded_world_passage_door_leaves_v1',
        all_doors_hidden=True, all_door_collision_disabled=True,
        removed_door_count=checked['leaf_count'], door_verification=checked,
        mesh_policy_sha256=hashlib.sha256(raw.encode()).hexdigest())
    (output / 'interactive_door_policy.json').write_text(json.dumps(record, indent=2) + '\n')
    return record
