"""Apply fixed-map door lists and inspect new maps without removing frames."""
from collections import Counter
from functools import lru_cache
import hashlib
import json
import math
import os
import re
from pathlib import Path

POLICY_PATH = Path(__file__).with_name("scene_door_meshes.json")
POLICY_ID = "loaded_world_passage_door_leaves_v1"
INSTANCES_PATH = Path(__file__).with_name("scene_door_instances.json")


def resolve_door_paths(source_root, instance_path=None, policy_path=None):
    """Use the package's scene state, retaining legacy defaults when undeclared."""
    if bool(instance_path) != bool(policy_path):
        raise ValueError("door instances and mesh policy must be supplied together")
    if source_root is None:
        return instance_path, policy_path
    from .result_integrity import file_sha256
    root = Path(source_root).resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    declared = manifest.get("scene_door_config")
    if declared is None:
        return instance_path, policy_path

    def local_file(name):
        if not isinstance(name, str) or not name or Path(name).is_absolute():
            raise ValueError("scene door paths must be relative to the package")
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError("scene door path escapes the package")
        return path

    config = json.loads(local_file(declared).read_text())
    if config.get("schema_version") != "package_scene_doors_v1":
        raise ValueError("unsupported package scene door configuration")
    paths = [local_file(config.get(key)) for key in ("instance_catalog", "mesh_policy")]
    for key, path, override in zip(("instance_catalog", "mesh_policy"), paths,
                                    (instance_path, policy_path)):
        expected = config.get(key + "_sha256")
        if file_sha256(path) != expected:
            raise ValueError(f"package scene door checksum mismatch: {key}")
        if override is not None and file_sha256(override) != expected:
            raise ValueError(f"explicit door override differs from the package: {key}")
    return tuple(paths)


def _call(target, function, parameters):
    return f"vreflect {target} CALL_JSON {function} " + json.dumps(parameters, separators=(",", ":"))


def _batch(client, commands):
    from types import SimpleNamespace
    from rac_harness.simulation.envs.dynamic_clock import make_explicit_vbatch_request
    request = make_explicit_vbatch_request(SimpleNamespace(client=client))
    replies = []
    for offset in range(0, len(commands), 64):
        chunk = commands[offset:offset+64]
        values = request(chunk, context="scene door inspection", timeout=120)
        if not isinstance(values, list) or len(values) != len(chunk):
            raise RuntimeError("scene door inspection returned an incomplete batch")
        for command, value in zip(chunk, values):
            try:
                replies.append(json.loads(value))
            except (ValueError, TypeError) as error:
                raise RuntimeError(f"scene door inspection rejected {command}: {value}") from error
    return replies


def _one(client, command):
    try:
        return json.loads(client.request(command, timeout=120))
    except (ValueError, TypeError) as error:
        raise RuntimeError(f"scene door inspection failed: {command}") from error


class ComponentReader:
    """Address component paths through one owned, temporary reflection alias.

    UnrealCV addresses reflection targets by short object name. Components with
    repeated names cannot be addressed safely that way. A private camera actor
    supplies an object-property reference to the exact component path. Only this
    actor's reference changes during reads; the foreign component keeps its
    owner, transform, attachments, visibility and physics. Restore the camera's
    own root before rendering, calling actor functions or destroying it.
    """

    def __init__(self, client):
        self.client = client
        self.camera_id = int(client.request("vset /captureactor/spawn_free_cam", timeout=120))
        self.actor = _one(client, f"vget /camera/{self.camera_id}/id")["actor_name"]
        _one(client, _call(self.actor, "SetActorEnableCollision", {"bNewActorEnableCollision": False}))
        if _one(client, _call(self.actor, "GetActorEnableCollision", {}))["ReturnValue"] is not False:
            raise RuntimeError("door inspection camera collision is enabled")
        self.root = _one(client, f"vreflect {self.actor} get RootComponent")["value"]
        if not self.root or not self.root.get("path"):
            raise RuntimeError("door inspection camera has no owned root")

    def restore(self):
        response = _one(self.client, f"vreflect {self.actor} set RootComponent {json.dumps(self.root['path'])}")
        if response.get("value") != self.root:
            raise RuntimeError("door inspection camera root restoration failed")

    def read(self, components, fields):
        commands = []
        for component in components:
            commands.append(f"vreflect {self.actor} set RootComponent {json.dumps(component['path'])}")
            commands.extend(f"vreflect {self.actor} get RootComponent.{field}" for field in fields)
        try:
            replies = _batch(self.client, commands)
            # Consecutive reads only rebind this private alias. Restore once
            # after all reads, including failures; no actor function or render
            # may run while the alias refers to a foreign component.
            stride = len(fields)+1
            result = []
            for index, component in enumerate(components):
                group = replies[index*stride:(index+1)*stride]
                if group[0].get("value", {}).get("path") != component["path"]:
                    raise RuntimeError("door inspection component identity mismatch")
                if component.get("class") and group[0]["value"].get("class") != component["class"]:
                    raise RuntimeError("door inspection component class mismatch")
                result.append({field: value["value"] for field, value in zip(fields, group[1:])})
            return result
        finally:
            self.restore()

    def remove(self, components):
        try:
            for component in components:
                bound = _one(self.client, f"vreflect {self.actor} set RootComponent {json.dumps(component['path'])}")
                # Validate the reference before any foreign-component mutation.
                if bound.get("value", {}).get("path") != component["path"]:
                    raise RuntimeError("door leaf component identity mismatch")
                group = _batch(self.client, [
                    f"vreflect {self.actor} set RootComponent.BodyInstance.CollisionEnabled NoCollision",
                    f"vreflect {self.actor} set RootComponent.bHiddenInGame true"])
                if group[0].get("value") != "NoCollision" or group[1].get("value") is not True:
                    raise RuntimeError("door leaf component removal failed")
                self.restore()
        finally:
            self.restore()

    def capture(self, bounds, path):
        self.restore()
        origin = bounds["Origin"]
        extent = bounds["BoxExtent"]
        axis = min(("X", "Y"), key=lambda key: extent[key])
        location = dict(origin)
        location[axis] += max(200., 2.5*max(extent["X"], extent["Y"]))
        yaw = math.degrees(math.atan2(origin["Y"]-location["Y"], origin["X"]-location["X"]))
        for command in (f"vset /camera/{self.camera_id}/location {location['X']} {location['Y']} {location['Z']}",
                        f"vset /camera/{self.camera_id}/rotation 0 {yaw} 0",
                        f"vset /camera/{self.camera_id}/fov 90"):
            reply = self.client.request(command, timeout=120)
            if str(reply).strip().lower().startswith("error"):
                raise RuntimeError(f"door inspection camera setup failed: {reply}")
        # The first paused-world read can return the preceding render. Flush
        # this inspection camera after a pose/visibility change; policy cameras
        # and the public world clock are not advanced here.
        # Surface-normal views expose geometry even when a new inspection
        # camera has no initialized lit render in a paused world.
        for _ in range(2):
            self.client.request(f"vget /camera/{self.camera_id}/normal png", timeout=120)
        value = self.client.request(f"vget /camera/{self.camera_id}/normal png", timeout=120)
        if not isinstance(value, bytes) or not value.startswith(b"\x89PNG"):
            raise RuntimeError("door inspection did not return a PNG")
        Path(path).write_bytes(value)

    def close(self):
        self.restore()
        reply = self.client.request(f"vset /object/{self.actor}/destroy", timeout=120)
        if str(reply).strip().lower().startswith("error"):
            raise RuntimeError("door inspection camera cleanup failed")


def _actors(client, context):
    result = _one(client, _call("class:GameplayStatics", "GetAllActorsOfClass", {
        "WorldContextObject": context, "ActorClass": "/Script/Engine.Actor"}))
    actors = result.get("OutActors")
    if not isinstance(actors, list) or not actors:
        raise RuntimeError("loaded scene actor inventory is empty")
    return actors


def _components(client, actors, *, context):
    # Query every loaded Actor, including native subclasses and child Actors.
    selected = list(actors)
    duplicates = Counter(actor["name"] for actor in selected)
    aliases = []
    used = {actor["name"] for actor in actors}
    for name, count in sorted(duplicates.items()):
        if count < 2:
            continue
        for index in range(count):
            alias = f"SBXSceneInspection_{len(aliases):06d}"
            while alias in used:
                alias += "_"
            reply = client.request(f"vset /object/{name}/name {alias}", timeout=120)
            if str(reply).strip().lower() != "ok":
                raise RuntimeError("scene door inspection could not disambiguate actor instances")
            used.add(alias)
            aliases.append({"original_name": name, "runtime_name": alias})
    if aliases:
        actors = _actors(client, context)
        selected = list(actors)
    ascii_actors = [actor for actor in selected if actor['name'].isascii()]
    replies = _batch(client, [_call(actor["name"], "K2_GetComponentsByClass", {
        "ComponentClass": "/Script/Engine.StaticMeshComponent"}) for actor in ascii_actors])
    by_path = {actor['path']: reply for actor, reply in zip(ascii_actors, replies)}
    unicode_actors = [actor for actor in selected if not actor['name'].isascii()]
    if unicode_actors:
        reader = ComponentReader(client)
        try:
            for actor in unicode_actors:
                # The command target decoder corrupts UTF-8; JSON object references do not.
                if actor.get('class') != 'StaticMeshActor':
                    raise RuntimeError('non-ASCII scene actor requires a supported component inventory')
                bound = _one(client, f"vreflect {reader.actor} set Owner {json.dumps(actor['path'])}")
                if bound.get('value', {}).get('path') != actor['path']:
                    raise RuntimeError('scene actor reference binding failed')
                fields = {field: _one(client, f'vreflect {reader.actor} get Owner.{field}')['value']
                          for field in ('StaticMeshComponent', 'RootComponent',
                                        'InstanceComponents', 'BlueprintCreatedComponents')}
                root = fields['StaticMeshComponent']
                if (not root or root.get('class') != 'StaticMeshComponent'
                        or root != fields['RootComponent'] or fields['InstanceComponents'] != []
                        or fields['BlueprintCreatedComponents'] != []):
                    raise RuntimeError('non-ASCII StaticMeshActor has an unverified component layout')
                by_path[actor['path']] = dict(ReturnValue=[root])
        finally:
            reader.close()
    components = []
    seen = set()
    for actor in selected:
        reply = by_path[actor['path']]
        values = reply.get("ReturnValue")
        if not isinstance(values, list):
            raise RuntimeError("loaded scene static component inventory is incomplete")
        for component in values:
            if not component.get("path", "").startswith(actor["path"]+"."):
                raise RuntimeError("scene component belongs to a different actor instance")
            if component["path"] in seen:
                raise RuntimeError("duplicate scene component identity")
            seen.add(component["path"])
            components.append({**component, "owner": actor})
    return actors, components, aliases


def _sweep_command(context, start, end, radius, half_height):
    return _call("class:KismetSystemLibrary", "CapsuleTraceSingleByProfile", {
        "WorldContextObject": context, "Start": start, "End": end,
        "Radius": radius, "HalfHeight": half_height, "ProfileName": "Pawn",
        "bTraceComplex": False, "ActorsToIgnore": [context], "bIgnoreSelf": True,
        "DrawDebugType": "None", "TraceColor": dict(R=0,G=0,B=0,A=0),
        "TraceHitColor": dict(R=0,G=0,B=0,A=0), "DrawTime": 0})


@lru_cache(maxsize=16)
def _binary_digest(path, identity):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024*1024), b""):
            digest.update(part)
    return digest.hexdigest()


def ue_binary_sha256(sim):
    """Bind the catalog to the owned, running executable; hash once per file."""
    import psutil
    launcher = sim.base_env.ue_binary
    parent = psutil.Process(launcher.env.pid)
    configured = Path(launcher.path2binary).resolve()
    matches = []
    for process in [parent, *parent.children(recursive=True)]:
        try:
            executable = Path(process.exe()).resolve()
            if executable == configured:
                matches.append(executable)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    if len(matches) != 1:
        raise RuntimeError("cannot bind fixed doors to the owned UE executable")
    stat = matches[0].stat()
    return _binary_digest(str(matches[0]), (stat.st_dev, stat.st_ino, stat.st_size,
                                          stat.st_mtime_ns, stat.st_ctime_ns))


def _original_path(path, aliases):
    names = {row["runtime_name"]: row["original_name"] for row in aliases}
    return "".join(names.get(part, part) for part in re.split(r"([.:])", path))


def _catalog_actors(client, robot_name, actors, wanted):
    """Resolve exact owners, renaming only ambiguous target names in this world."""
    aliases = list(getattr(client, "_fixed_door_aliases", []))
    resolved = {_original_path(actor["path"], aliases): actor for actor in actors}
    for row in wanted:
        actor = resolved.get(row["path"])
        if actor is None or actor.get("class") != row["class"]:
            raise RuntimeError(f"fixed door owner missing or changed: {row['path']}")
    counts = Counter(actor["name"] for actor in actors)
    ambiguous = sorted({resolved[row["path"]]["name"] for row in wanted
                        if counts[resolved[row["path"]]["name"]] > 1})
    used = {actor["name"] for actor in actors}
    for name in ambiguous:
        for _ in range(counts[name]):
            alias = f"SBXFixedDoor_{len(aliases):06d}"
            while alias in used:
                alias += "_"
            if str(client.request(f"vset /object/{name}/name {alias}", timeout=120)).strip().lower() != "ok":
                raise RuntimeError("fixed door owner disambiguation failed")
            used.add(alias)
            aliases.append({"original_name": name, "runtime_name": alias})
            client._fixed_door_aliases = aliases
    if ambiguous:
        actors = _actors(client, robot_name)
        resolved = {_original_path(actor["path"], aliases): actor for actor in actors}
    result = {}
    for row in wanted:
        actor = resolved.get(row["path"])
        if actor is None or actor.get("class") != row["class"] or sum(
                candidate["name"] == actor["name"] for candidate in actors) != 1:
            raise RuntimeError(f"fixed door owner identity is ambiguous: {row['path']}")
        result[row["path"]] = actor
    return result


def _load_instance_catalog(instances_path=None, policy_path=None):
    catalog = json.loads(Path(instances_path or INSTANCES_PATH).read_text())
    policy = json.loads(Path(policy_path or POLICY_PATH).read_text())
    required = catalog.get("mesh_policy_map_sha256", policy["maps"])
    if catalog.get("schema_version") != "fixed_map_passage_doors_v1" or set(
            catalog.get("maps", {})) != set(required) or not set(required) <= set(policy["maps"]):
        raise RuntimeError("fixed door catalog must cover every declared test map")
    for map_id, entry in catalog["maps"].items():
        _validate_catalog_policy(catalog, policy, map_id, policy_path)
        allowed = set(policy["maps"][map_id]["leaf_meshes"])
        paths = set()
        for leaf in entry["door_leaves"]:
            if (leaf["path"] in paths or not leaf["path"].startswith(leaf["owner"]["path"]+".")
                    or leaf["static_mesh"]["path"] not in allowed):
                raise RuntimeError(f"fixed door catalog contains an invalid leaf in {map_id}")
            paths.add(leaf["path"])
        if entry.get("registered_actors") or not entry["world_path"]:
            raise RuntimeError(f"fixed door catalog contains invalid owners in {map_id}")
    return catalog


def _validate_catalog_policy(catalog, policy, map_id, policy_path=None):
    # New training-map policies must not invalidate unchanged fixed test maps.
    hashes = catalog.get("mesh_policy_map_sha256")
    actual = (hashlib.sha256(json.dumps(policy["maps"].get(map_id), sort_keys=True).encode()).hexdigest()
              if hashes is not None else hashlib.sha256(Path(policy_path or POLICY_PATH).read_bytes()).hexdigest())
    expected = hashes.get(map_id) if hashes is not None else catalog.get("mesh_policy_sha256")
    if actual != expected:
        raise RuntimeError("fixed door catalog mesh policy differs; prepare a new catalog")


def prepare_scene_doors(client, map_id, *, robot_name, binary_sha256,
                        episode=None, output_dir=None, catalog=None, policy_path=None,
                        scene_navmesh=None, source_root=None):
    """Apply a prepared fixed-map list without rediscovering meshes or routes.

    Full images, component discovery and capsule sweeps belong to catalog
    preparation (inspect_scene_doors). Each loaded world only resolves known
    owners, validates their leaf meshes, applies state and confirms readback.
    """
    if map_id == 'ModularVictorianCity':
        # Training-scene validation must preserve the scene state under which
        # its geometry was measured, using the existing leaf-only operation.
        if scene_navmesh is None or output_dir is None:
            raise RuntimeError('City requires its declared navigation geometry and output directory')
        from rac_navbench.scripts.prepare_dynamic_miniset_scene import prepare_scene
        from rac_harness.simulation.envs.dynamic_clock import make_explicit_vbatch_request
        from types import SimpleNamespace
        result = prepare_scene(client, map_id, Path(scene_navmesh), Path(output_dir),
            batch_request=make_explicit_vbatch_request(SimpleNamespace(client=client)))
        if not result.get('all_doors_hidden') or not result.get('all_door_collision_disabled'):
            raise RuntimeError('City leaf visibility/collision verification failed')
        return dict(result, verified=True, door_open_command_success=True)
    if catalog is None:
        scene_source = source_root if source_root is not None else os.environ.get("SOCIALNAV_SCENE_SOURCE_ROOT")
        instances, declared_policy = resolve_door_paths(scene_source)
        if declared_policy is not None:
            if policy_path is not None and Path(policy_path).read_bytes() != declared_policy.read_bytes():
                raise ValueError("explicit mesh policy differs from the package")
            policy_path = declared_policy
        catalog = _load_instance_catalog(instances, policy_path)
    if catalog.get("ue_binary_sha256") != binary_sha256:
        raise RuntimeError("fixed door catalog UE binary differs; prepare a new catalog")
    _validate_catalog_policy(catalog, json.loads(Path(policy_path or POLICY_PATH).read_text()), map_id, policy_path)
    entry = catalog.get("maps", {}).get(map_id)
    if entry is None:
        raise RuntimeError(f"no fixed door catalog for loaded map {map_id}")
    if entry.get("registered_actors"):
        raise RuntimeError("fixed door catalog may not remove whole actors or door frames")
    directory = Path(output_dir)/"scene_doors" if output_dir is not None else None
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=False)
    status = dict(policy="fixed_map_passage_doors_v1", map_id=map_id, verified=False,
                  door_open_command_success=False, leaf_count=len(entry["door_leaves"]),
                  inspection_camera_sent_to_policy=False, mode="fixed_instances",
                  capsule_sweeps=0, inspection_images=False)
    paused = str(client.request("vget /action/game/is_paused", timeout=120)).strip().lower()
    if paused not in ("true", "false"):
        raise RuntimeError("cannot read world pause before fixed door setup")
    reader = None
    try:
        if str(client.request("vset /action/game/pause", timeout=120)).strip().lower() != "ok" or str(
                client.request("vget /action/game/is_paused", timeout=120)).strip().lower() != "true":
            raise RuntimeError("fixed door setup requires a paused world")
        actors = _actors(client, robot_name)
        robot = [actor for actor in actors if actor["name"] == robot_name]
        if len(robot) != 1 or robot[0]["path"].split(":", 1)[0] != entry["world_path"]:
            raise RuntimeError("fixed door catalog loaded-world identity differs")
        leaves = entry["door_leaves"]
        frames = entry.get("preserved_components", [])
        owners = {row["owner"]["path"]: row["owner"] for row in leaves+frames}
        resolved = _catalog_actors(client, robot_name, actors, list(owners.values()))
        def runtime_component(row):
            original = row["owner"]["path"]
            if not row["path"].startswith(original+"."):
                raise RuntimeError("fixed door catalog component owner differs")
            return {**row, "owner": resolved[original],
                    "path": resolved[original]["path"]+row["path"][len(original):]}
        leaves = [runtime_component(row) for row in leaves]
        frames = [runtime_component(row) for row in frames]
        if leaves or frames:
            reader = ComponentReader(client)
            fields = ["StaticMesh", "BodyInstance.CollisionEnabled", "bHiddenInGame", "bVisible"]
            before = reader.read(leaves, fields)
            if any(row["StaticMesh"] != leaf["static_mesh"] for leaf, row in zip(leaves, before)):
                raise RuntimeError("fixed door leaf mesh differs; prepare a new catalog")
            frames_before = reader.read(frames, fields)
        else:
            before, frames_before = [], []
        refresh_owners = sorted({leaf["owner"]["name"] for leaf in leaves})
        owner_commands = [f"vreflect {owner} get {field}" for owner in refresh_owners
                          for field in ("bHidden", "bActorEnableCollision")]
        owner_before = _batch(client, owner_commands)
        if reader is not None:
            reader.remove(leaves)
        refresh = []
        for index, owner in enumerate(refresh_owners):
            hidden, collision = (owner_before[2*index+j]["value"] for j in (0, 1))
            refresh.extend((_call(owner, "SetActorEnableCollision", {"bNewActorEnableCollision": False}),
                            _call(owner, "SetActorEnableCollision", {"bNewActorEnableCollision": collision}),
                            _call(owner, "SetActorHiddenInGame", {"bNewHidden": not hidden}),
                            _call(owner, "SetActorHiddenInGame", {"bNewHidden": hidden})))
        _batch(client, refresh)
        if reader is not None:
            after = reader.read(leaves, fields)
            if any(row["BodyInstance.CollisionEnabled"] != "NoCollision" or row["bHiddenInGame"] is not True
                   or row["StaticMesh"] != leaf["static_mesh"] for leaf, row in zip(leaves, after)):
                raise RuntimeError("fixed door leaf visibility/collision readback failed")
            if reader.read(frames, fields) != frames_before:
                raise RuntimeError("fixed door setup changed a preserved component")
        if _batch(client, owner_commands) != owner_before:
            raise RuntimeError("fixed door setup changed preserved owner flags")
        status.update(verified=True, door_open_command_success=True,
                      status="fixed_scene_doors_removed", registered_actor_count=0,
                      preserved_component_count=len(frames),
                      catalog_sha256=hashlib.sha256(json.dumps(catalog, sort_keys=True).encode()).hexdigest())
        return status
    except BaseException as error:
        status["error"] = str(error)
        raise
    finally:
        try:
            if reader is not None:
                reader.close()
            if paused == "false":
                if str(client.request("vset /action/game/resume", timeout=120)).strip().lower() != "ok" or str(
                        client.request("vget /action/game/is_paused", timeout=120)).strip().lower() != "false":
                    raise RuntimeError("fixed door setup could not restore the running world")
        except BaseException as error:
            status.update(verified=False, door_open_command_success=False, cleanup_error=str(error))
            raise
        finally:
            if directory is not None:
                (directory/"inspection.json").write_text(json.dumps(status, indent=2)+"\n")


def inspect_scene_doors(client, map_id, *, robot_name, episode=None, output_dir=None, policy=None):
    """Fail on incomplete inspection or an effective door collision after removal."""
    policy = json.loads(POLICY_PATH.read_text()) if policy is None else policy
    if map_id not in policy["maps"]:
        raise RuntimeError(f"no passage-door mesh policy for loaded map {map_id}")
    allowed = set(policy["maps"][map_id]["leaf_meshes"])
    rejected = set(policy["maps"][map_id]["excluded_meshes"])
    directory = Path(output_dir)/"scene_doors" if output_dir is not None else None
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=False)
    status = dict(policy=POLICY_ID, map_id=map_id, verified=False, door_open_command_success=False,
                  inspection_view="surface_normals", inspection_camera_sent_to_policy=False)
    paused = str(client.request("vget /action/game/is_paused", timeout=120)).strip().lower()
    if paused not in ("true", "false"):
        raise RuntimeError("cannot read world pause before door inspection")
    client.request("vset /action/game/pause", timeout=120)
    if str(client.request("vget /action/game/is_paused", timeout=120)).strip().lower() != "true":
        raise RuntimeError("door inspection requires a paused world")
    reader = None
    try:
        initial = _actors(client, robot_name)
        # Whole-Actor legacy removal can also hide garage/house door frames.
        # Classify and remove leaf components only, preserving original owners.
        registered = []
        actors, components, aliases = _components(client, _actors(client, robot_name), context=robot_name)
        reader = ComponentReader(client)
        meshes = reader.read(components, ["StaticMesh"])
        inventory = [{**component, "static_mesh": row["StaticMesh"]} for component, row in zip(components, meshes)]
        status.update(actor_count_before=len(initial), actor_count=len(actors), component_count=len(components),
                      actor_aliases=aliases, registered_removals=registered, component_inventory=inventory)
        # Indoor/outdoor labels alone do not identify passage-door components.
        unknown = [row for row in inventory if row["static_mesh"]
                   and "door" in re.sub(r"(?<![a-z])(?:in|out)door", "", row["static_mesh"]["name"].lower())
                   and row["static_mesh"]["path"] not in allowed|rejected]
        if unknown:
            status["unclassified_door_components"] = unknown
            raise RuntimeError(f"unclassified door mesh in {map_id}: {unknown[0]['static_mesh']['path']}")
        leaves = [row for row in inventory if row["static_mesh"] and row["static_mesh"]["path"] in allowed]
        owners = {leaf["owner"]["name"] for leaf in leaves}
        leaf_paths = {leaf["path"] for leaf in leaves}
        frames = [row for row in inventory if row["path"] not in leaf_paths and (
            row["owner"]["name"] in owners or (row["static_mesh"] and row["static_mesh"]["path"] in rejected))]
        status.update(leaf_count=len(leaves), preserved_component_count=len(frames))
        fields = ["BodyInstance.CollisionEnabled", "bHiddenInGame", "bVisible"]
        before = reader.read(leaves, fields)
        frames_before = reader.read(frames, fields)
        owner_commands = [f"vreflect {owner} get {field}" for owner in sorted(owners) for field in ("bHidden", "bActorEnableCollision")]
        owner_before = _batch(client, owner_commands)
        bounds = _batch(client, [_call("class:KismetSystemLibrary", "GetComponentBounds", {"Component": leaf["path"]}) for leaf in leaves])
        if leaves and directory is not None:
            reader.capture(bounds[0], directory/"before.png")
        reader.remove(leaves)
        # Refresh physics/render state while preserving each owner's flags.
        refresh = []
        for index, owner in enumerate(sorted(owners)):
            hidden = bool(owner_before[2*index]["value"])
            collision = bool(owner_before[2*index+1]["value"])
            refresh.extend((_call(owner, "SetActorEnableCollision", {"bNewActorEnableCollision": False}),
                _call(owner, "SetActorEnableCollision", {"bNewActorEnableCollision": collision}),
                _call(owner, "SetActorHiddenInGame", {"bNewHidden": not hidden}),
                _call(owner, "SetActorHiddenInGame", {"bNewHidden": hidden})))
        _batch(client, refresh)
        after = reader.read(leaves, fields)
        if any(row["BodyInstance.CollisionEnabled"] != "NoCollision" or row["bHiddenInGame"] is not True for row in after):
            raise RuntimeError("passage-door leaf visibility/collision readback failed")
        if reader.read(frames, fields) != frames_before or _batch(client, owner_commands) != owner_before:
            raise RuntimeError("door preparation changed an owner's flags or a preserved component")
        radius = float(_one(client, f"vreflect {robot_name} get CapsuleComponent.CapsuleRadius")["value"])
        half = float(_one(client, f"vreflect {robot_name} get CapsuleComponent.CapsuleHalfHeight")["value"])
        traces = []
        for box in bounds:
            origin, extent = box["Origin"], box["BoxExtent"]
            axis = min(("X", "Y"), key=lambda key: extent[key])
            start, end = dict(origin), dict(origin)
            start[axis] -= extent[axis]+radius+10.
            end[axis] += extent[axis]+radius+10.
            start["Z"] = end["Z"] = origin["Z"]-extent["Z"]+half+5.
            traces.append(_sweep_command(robot_name, start, end, radius, half))
        points = (episode or {}).get("reference_path", {}).get("points", [])
        traces.extend(_sweep_command(robot_name, dict(zip("XYZ", start)), dict(zip("XYZ", end)), radius, half)
                      for start, end in zip(points, points[1:]))
        hits = _batch(client, traces)
        paths = {leaf["path"] for leaf in leaves}
        door_hits = [hit for hit in hits if hit.get("ReturnValue") and
                     (hit.get("OutHit", {}).get("Component") or {}).get("path") in paths]
        if door_hits:
            raise RuntimeError("door collision remained in a native capsule sweep")
        if leaves and directory is not None:
            reader.capture(bounds[0], directory/"after.png")
        status.update(verified=True, door_open_command_success=True, status="loaded_scene_door_leaves_removed",
            door_removal=[dict(component=leaf["path"], owner=leaf["owner"], static_mesh=leaf["static_mesh"],
                               bounds_cm=box, before=a, after=b)
                          for leaf, box, a, b in zip(leaves, bounds, before, after)],
            capsule_sweeps=len(hits), door_collision_hits=0,
            sweep_scope="door crossings and frozen robot reference segments; other geometry hits retained",
            other_geometry_hit_count=sum(bool(hit.get("ReturnValue")) for hit in hits),
            robot_capsule_radius_cm=radius, robot_capsule_half_height_cm=half)
        return {key: value for key, value in status.items() if key != "component_inventory"}
    except BaseException as error:
        status["error"] = str(error)
        raise
    finally:
        try:
            if reader is not None:
                reader.close()
            if paused == "false":
                response = client.request("vset /action/game/resume", timeout=120)
                if str(response).strip().lower() != "ok" or str(client.request(
                        "vget /action/game/is_paused", timeout=120)).strip().lower() != "false":
                    raise RuntimeError("door inspection could not restore the running world")
        except BaseException as error:
            status.update(verified=False, door_open_command_success=False, cleanup_error=str(error))
            raise
        finally:
            if directory is not None:
                (directory/"inspection.json").write_text(json.dumps(status, indent=2)+"\n")
