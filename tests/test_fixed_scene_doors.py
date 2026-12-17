import hashlib
import json

import pytest

from rac_harness import scene_doors as doors
from tests.test_scene_doors import Client, explicit_batch


def test_city_requires_declared_geometry_and_reuses_existing_leaf_policy(tmp_path, monkeypatch):
    from rac_navbench.scripts import prepare_dynamic_miniset_scene as scene
    calls=[]
    def prepare(client,map_id,navmesh,output,**kwargs):
        calls.append((client,map_id,navmesh,output))
        return dict(all_doors_hidden=True,all_door_collision_disabled=True,removed_door_count=3270)
    monkeypatch.setattr(scene,'prepare_scene',prepare)
    monkeypatch.setattr('rac_harness.simulation.envs.dynamic_clock.make_explicit_vbatch_request',lambda api:lambda *a,**k:None)
    client=Client()
    with pytest.raises(RuntimeError,match='declared navigation geometry'):
        doors.prepare_scene_doors(client,'ModularVictorianCity',robot_name='robot',binary_sha256='build')
    result=doors.prepare_scene_doors(client,'ModularVictorianCity',robot_name='robot',binary_sha256='build',
                                   scene_navmesh=tmp_path/'navmesh',output_dir=tmp_path)
    assert calls==[(client,'ModularVictorianCity',tmp_path/'navmesh',tmp_path)]
    assert result['verified'] and result['door_open_command_success']


def test_prepared_catalog_covers_fixed_maps_and_only_declared_leaves():
    record = doors._load_instance_catalog()
    assert set(record["mesh_policy_map_sha256"]) == set(record["maps"])
    assert len(record["ue_binary_sha256"]) == 64
    assert record["maps"]["EnglishCollege"]["door_leaves"] == []
    for entry in record["maps"].values():
        assert not entry.get("registered_actors")
        for leaf in entry["door_leaves"]:
            assert leaf["class"] == "StaticMeshComponent"
            assert leaf["static_mesh"]["class"] == "StaticMesh"
            assert leaf["owner"]["path"]


def test_training_policy_addition_preserves_fixed_catalog_but_changed_test_policy_fails(tmp_path):
    policy = json.loads(doors.POLICY_PATH.read_text())
    policy['maps']['ExtraTrainingMap'] = dict(leaf_meshes=[], excluded_meshes=[])
    path = tmp_path/'policy.json'
    path.write_text(json.dumps(policy))
    record = doors._load_instance_catalog(policy_path=path)
    assert len(record['maps']) == 32
    policy['maps']['EnglishCollege']['leaf_meshes'].append('/Game/NewDoor.NewDoor')
    path.write_text(json.dumps(policy))
    with pytest.raises(RuntimeError, match='mesh policy differs'):
        doors._load_instance_catalog(policy_path=path)
    policy['maps'].pop('EnglishCollege')
    path.write_text(json.dumps(policy))
    with pytest.raises(RuntimeError, match='every declared test map'):
        doors._load_instance_catalog(policy_path=path)


def catalog(client, *, empty=False, registered=False):
    owner = client.actors["House"].copy()
    components = [dict(path=path, name=path.rsplit(".", 1)[1],
                       **{"class": "StaticMeshComponent"}, owner=owner,
                       static_mesh=row["StaticMesh"].copy())
                  for path, row in client.meshes.items()]
    return dict(ue_binary_sha256="fixture",
                mesh_policy_sha256=hashlib.sha256(doors.POLICY_PATH.read_bytes()).hexdigest(),
                maps={"Demo": dict(world_path="/World.player_EP0_0",
                                   door_leaves=[] if empty else components[:1],
                                   preserved_components=[] if empty else components[1:],
                                   registered_actors=[owner] if registered else [])})


def apply(client, record, **kwargs):
    return doors.prepare_scene_doors(client, "Demo", robot_name="player_EP0_0",
                                     binary_sha256="fixture", catalog=record, **kwargs)


def test_fixed_list_skips_full_discovery_images_and_sweeps_and_preserves_frame(tmp_path):
    client = Client()
    record = catalog(client)
    original = dict(client.meshes["/World.House.Frame"])
    result = apply(client, record, output_dir=tmp_path)
    assert result["verified"] and result["leaf_count"] == 1
    assert result["capsule_sweeps"] == 0 and result["inspection_images"] is False
    assert client.meshes["/World.House.Frame"] == original
    assert client.meshes["/World.House.Door"]["BodyInstance.CollisionEnabled"] == "NoCollision"
    assert client.meshes["/World.House.Door"]["bHiddenInGame"] is True
    assert client.actor_flags["House"] == dict(bHidden=False, bActorEnableCollision=True)
    assert client.root == client.own_root and client.closed and not client.paused
    assert not any("K2_GetComponentsByClass" in command or "CapsuleTrace" in command
                   or "normal png" in command for command in client.commands)
    assert not list(tmp_path.rglob("*.png"))
    assert json.loads((tmp_path/"scene_doors/inspection.json").read_text())["verified"]


def test_empty_fixed_map_has_no_camera_or_mesh_queries():
    client = Client()
    result = apply(client, catalog(client, empty=True))
    assert result["verified"] and result["leaf_count"] == 0
    assert not any("spawn_free_cam" in command or "RootComponent" in command for command in client.commands)
    assert not client.paused


def test_default_catalog_refuses_partial_map_coverage(tmp_path, monkeypatch):
    client = Client()
    partial = catalog(client)
    partial["schema_version"] = "fixed_map_passage_doors_v1"
    path = tmp_path/"partial.json"
    path.write_text(json.dumps(partial))
    monkeypatch.setattr(doors, "INSTANCES_PATH", path)
    with pytest.raises(RuntimeError, match="every declared test map"):
        doors.prepare_scene_doors(client, "Demo", robot_name="player_EP0_0", binary_sha256="fixture")
    assert not client.commands


def test_explicit_diagnostic_catalog_requires_matching_policy_and_build(tmp_path):
    client = Client()
    record = catalog(client)
    record['schema_version'] = 'fixed_map_passage_doors_v1'
    policy = {'maps': {'Demo': {'leaf_meshes': [record['maps']['Demo']['door_leaves'][0]['static_mesh']['path']],
                               'excluded_meshes': []}}}
    policy_path, catalog_path = tmp_path/'policy.json',tmp_path/'instances.json'
    policy_path.write_text(json.dumps(policy))
    record['mesh_policy_sha256'] = hashlib.sha256(policy_path.read_bytes()).hexdigest()
    catalog_path.write_text(json.dumps(record))
    loaded = doors._load_instance_catalog(catalog_path,policy_path)
    result = apply(client,loaded,policy_path=policy_path)
    assert result['verified'] and result['leaf_count'] == 1
    policy_path.write_text(json.dumps({'maps':{}}))
    with pytest.raises(RuntimeError,match='mesh policy differs'):
        apply(client,loaded,policy_path=policy_path)


@pytest.mark.parametrize("kind", ["binary", "policy", "map"])
def test_catalog_binding_rejected_before_touching_world(kind):
    client = Client()
    record = catalog(client)
    if kind == "binary":
        record["ue_binary_sha256"] = "different"
    elif kind == "policy":
        record["mesh_policy_sha256"] = "different"
    else:
        record["maps"] = {}
    with pytest.raises(RuntimeError, match="catalog"):
        apply(client, record)
    assert not client.commands


@pytest.mark.parametrize("kind", ["world", "owner", "class", "mesh"])
def test_changed_map_or_target_is_rejected_before_door_mutation(kind):
    client = Client()
    record = catalog(client)
    if kind == "world":
        record["maps"]["Demo"]["world_path"] = "/OtherWorld"
    elif kind == "owner":
        client.actors["House"]["path"] = "/World.OtherHouse"
    elif kind == "class":
        client.actors["House"]["class"] = "DifferentClass"
    else:
        client.meshes["/World.House.Door"]["StaticMesh"]["path"] = "/Game/Wall.Wall"
    with pytest.raises(RuntimeError):
        apply(client, record)
    assert client.meshes["/World.House.Door"]["BodyInstance.CollisionEnabled"] == "QueryAndPhysics"
    assert client.root == client.own_root and not client.paused


def test_fixed_list_applies_again_after_reset_and_restores_pause():
    client = Client()
    record = catalog(client)
    client.paused = True
    apply(client, record)
    assert client.paused
    client.meshes["/World.House.Door"].update({"BodyInstance.CollisionEnabled": "QueryAndPhysics", "bHiddenInGame": False})
    apply(client, record)
    assert client.meshes["/World.House.Door"]["BodyInstance.CollisionEnabled"] == "NoCollision"
    assert client.paused


def test_whole_actor_removal_is_rejected_to_preserve_garage_frames():
    client = Client()
    with pytest.raises(RuntimeError, match="whole actors or door frames"):
        apply(client, catalog(client, registered=True))
    assert client.actor_flags["House"] == dict(bHidden=False, bActorEnableCollision=True)
    assert not client.commands


def test_alias_path_restoration_uses_whole_segments_including_nested_parent():
    aliases = [dict(original_name="House", runtime_name="Alias1"),
               dict(original_name="Door", runtime_name="Alias2")]
    assert doors._original_path("/Game/Map.Map:PersistentLevel.Alias1.Child.Alias2.Mesh", aliases) == (
        "/Game/Map.Map:PersistentLevel.House.Child.Door.Mesh")
    assert doors._original_path("/Game/Alias10.Alias10:PersistentLevel.Alias10.Mesh", aliases) == (
        "/Game/Alias10.Alias10:PersistentLevel.Alias10.Mesh")


def test_duplicate_owner_names_are_bound_by_exact_path_and_reusable_after_reset():
    class DuplicateClient(Client):
        def __init__(self):
            super().__init__()
            self.actors["Other"] = dict(self.actors["House"], path="/World.Sublevel.House")
            self.actor_flags["Other"] = dict(bHidden=False, bActorEnableCollision=True)
            for path, row in list(self.meshes.items()):
                self.meshes[path.replace("/World.House", "/World.Sublevel.House")] = dict(row)

        def request(self, command, timeout=120):
            if isinstance(command, str) and command.startswith("vset /object/House/name "):
                self.commands.append(command)
                alias = command.rsplit(" ", 1)[-1]
                key, actor = next((key, value) for key, value in self.actors.items() if value["name"] == "House")
                original_path = actor["path"]
                actor = dict(actor, name=alias, path=original_path.rsplit(".", 1)[0]+"."+alias)
                self.actors.pop(key)
                self.actors[alias] = actor
                self.actor_flags[alias] = self.actor_flags.pop(key)
                for path, row in list(self.meshes.items()):
                    if path.startswith(original_path+"."):
                        self.meshes[actor["path"]+path[len(original_path):]] = self.meshes.pop(path)
                return "ok"
            return super().request(command, timeout=timeout)

    client = DuplicateClient()
    record = catalog(Client())
    leaf = dict(record["maps"]["Demo"]["door_leaves"][0])
    leaf["owner"] = dict(leaf["owner"], path="/World.Sublevel.House")
    leaf["path"] = "/World.Sublevel.House.Door"
    record["maps"]["Demo"]["door_leaves"].append(leaf)
    assert apply(client, record)["verified"]
    assert len(client._fixed_door_aliases) == 2
    for path, mesh in client.meshes.items():
        assert mesh["BodyInstance.CollisionEnabled"] == ("NoCollision" if path.endswith(".Door") else "QueryAndPhysics")
    assert apply(client, record)["verified"]
    assert len(client._fixed_door_aliases) == 2
    assert all("K2_GetComponentsByClass" not in command for command in client.commands)


def test_binary_hash_cache_changes_when_file_identity_changes(tmp_path):
    path = tmp_path/"ue"
    path.write_bytes(b"first")
    first = doors._binary_digest(str(path), (1,))
    path.write_bytes(b"second")
    second = doors._binary_digest(str(path), (2,))
    assert first != second
