import json
import pytest

from rac_harness import scene_doors as doors


@pytest.fixture(autouse=True)
def explicit_batch(monkeypatch):
    monkeypatch.setattr('rac_harness.simulation.envs.dynamic_clock.make_explicit_vbatch_request',
        lambda api: lambda commands, **kwargs: api.client.request(commands, timeout=kwargs['timeout']))


class Client:
    def __init__(self, *, stubborn=False, wrong_reference=False):
        self.paused = False
        self.stubborn = stubborn
        self.wrong_reference = wrong_reference
        self.commands = []
        self.actors = {
            "player_EP0_0": dict(name="player_EP0_0", path="/World.player_EP0_0", **{"class": "BP_Character_C"}),
            "House": dict(name="House", path="/World.House", **{"class": "BP_House_C"}),
        }
        self.actor_flags = {name: {"bHidden": False, "bActorEnableCollision": True} for name in self.actors}
        self.meshes = {
            "/World.House.Door": {"StaticMesh": {"name": "Door", "path": "/Game/Door.Door", "class": "StaticMesh"},
                "BodyInstance.CollisionEnabled": "QueryAndPhysics", "bHiddenInGame": False, "bVisible": True},
            "/World.House.Frame": {"StaticMesh": {"name": "DoorFrame", "path": "/Game/DoorFrame.DoorFrame", "class": "StaticMesh"},
                "BodyInstance.CollisionEnabled": "QueryAndPhysics", "bHiddenInGame": False, "bVisible": True},
        }
        self.own_root = dict(name="Sensor", path="/World.Inspection.Sensor", **{"class": "FusionCamSensor"})
        self.root = self.own_root.copy()
        self.closed = False

    def request(self, command, timeout=120):
        if isinstance(command, list):
            return [self.request(item, timeout=timeout) for item in command]
        self.commands.append(command)
        if command.startswith("vbatch"):
            return "ok"
        if command == "vget /action/game/is_paused":
            return str(self.paused).lower()
        if command.startswith("vset /action/game/"):
            self.paused = command.endswith("pause")
            return "ok"
        if command == "vset /captureactor/spawn_free_cam":
            self.actor_flags["Inspection"] = {"bHidden": False, "bActorEnableCollision": True}
            return "7"
        if command == "vget /camera/7/id":
            return json.dumps({"actor_name": "Inspection"})
        if command.startswith("vset /camera/7/"):
            assert self.root == self.own_root
            return "ok"
        if command == "vget /camera/7/normal png":
            assert self.root == self.own_root
            return b"\x89PNG\r\n\x1a\nfixture"
        if command == "vset /object/Inspection/destroy":
            assert self.root == self.own_root
            self.closed = True
            return "ok"
        parts = command.split(maxsplit=4)
        assert parts[0] == "vreflect", command
        actor, operation, field = parts[1:4]
        if operation == "CALL_JSON":
            arguments = json.loads(parts[4])
            if field == "GetAllActorsOfClass":
                return json.dumps({"OutActors": list(self.actors.values())})
            if field == "K2_GetComponentsByClass":
                values = [dict(name=path.rsplit(".", 1)[1], path=path, **{"class": "StaticMeshComponent"})
                          for path in self.meshes if path.startswith(self.actors[actor]["path"]+".")]
                return json.dumps({"ReturnValue": values})
            if field == "GetComponentBounds":
                return json.dumps({"Origin": dict(X=0,Y=0,Z=110), "BoxExtent": dict(X=5,Y=55,Z=110)})
            if field == "CapsuleTraceSingleByProfile":
                blocked = self.stubborn or self.meshes["/World.House.Door"]["BodyInstance.CollisionEnabled"] != "NoCollision"
                return json.dumps({"ReturnValue": blocked, "OutHit": {"Component": {"path": "/World.House.Door"}}})
            if field == "SetActorEnableCollision":
                self.actor_flags[actor]["bActorEnableCollision"] = arguments["bNewActorEnableCollision"]
                return "{}"
            if field == "SetActorHiddenInGame":
                self.actor_flags[actor]["bHidden"] = arguments["bNewHidden"]
                return "{}"
            if field == "GetActorEnableCollision":
                return json.dumps({"ReturnValue": self.actor_flags[actor]["bActorEnableCollision"]})
            raise AssertionError(command)
        if actor == "Inspection":
            if field == "RootComponent":
                if operation == "set":
                    path = json.loads(parts[4]) if parts[4].startswith('"') else parts[4]
                    self.root = self.own_root.copy() if path == self.own_root["path"] else dict(
                        name=path.rsplit(".", 1)[1], path=path, **{"class": "StaticMeshComponent"})
                    if self.wrong_reference and path in self.meshes:
                        self.root["path"] = "/WrongComponent"
                return json.dumps({"value": self.root})
            assert field.startswith("RootComponent.")
            property_name = field[len("RootComponent."):]
            row = self.meshes[self.root["path"]]
            if operation == "set":
                row[property_name] = parts[4] == "true" if parts[4] in ("true", "false") else parts[4]
            return json.dumps({"value": row[property_name]})
        if field == "CapsuleComponent.CapsuleRadius":
            return json.dumps({"value": 18.})
        if field == "CapsuleComponent.CapsuleHalfHeight":
            return json.dumps({"value": 38.})
        return json.dumps({"value": self.actor_flags[actor][field]})


def policy():
    return {"maps": {"Demo": {"leaf_meshes": ["/Game/Door.Door"], "excluded_meshes": ["/Game/DoorFrame.DoorFrame"]}}}


def test_component_door_removal_preserves_house_and_frame_and_cleans_camera(tmp_path, monkeypatch):
    client = Client()
    original = client.meshes["/World.House.Frame"].copy()
    result = doors.inspect_scene_doors(client, "Demo", robot_name="player_EP0_0", output_dir=tmp_path,
        policy=policy(), episode={"reference_path": {"points": [[-100,0,38],[100,0,38]]}})
    assert result["verified"] and result["leaf_count"] == 1 and result["capsule_sweeps"] == 2
    assert result["door_removal"][0]["bounds_cm"] == dict(
        Origin=dict(X=0, Y=0, Z=110), BoxExtent=dict(X=5, Y=55, Z=110))
    assert client.meshes["/World.House.Door"]["bHiddenInGame"] is True
    assert client.meshes["/World.House.Door"]["BodyInstance.CollisionEnabled"] == "NoCollision"
    assert client.meshes["/World.House.Frame"] == original
    assert client.actor_flags["House"] == {"bHidden": False, "bActorEnableCollision": True}
    assert client.root == client.own_root and client.closed and not client.paused
    assert (tmp_path/"scene_doors/before.png").is_file() and (tmp_path/"scene_doors/after.png").is_file()


def test_native_sweep_failure_is_retained_as_unverified(tmp_path, monkeypatch):
    client = Client(stubborn=True)
    with pytest.raises(RuntimeError, match="collision remained"):
        doors.inspect_scene_doors(client, "Demo", robot_name="player_EP0_0", policy=policy(), output_dir=tmp_path)
    record = json.loads((tmp_path/"scene_doors/inspection.json").read_text())
    assert record["verified"] is False and record["door_open_command_success"] is False
    assert client.closed and not client.paused


def test_native_actor_subclass_is_inspected_and_non_door_components_preserved(monkeypatch):
    client = Client()
    client.actors["House"]["class"] = "NativePassageActor"
    wall = {"StaticMesh": {"name": "StoneWall", "path": "/Game/StoneWall.StoneWall", "class": "StaticMesh"},
            "BodyInstance.CollisionEnabled": "QueryAndPhysics", "bHiddenInGame": False, "bVisible": True}
    client.meshes["/World.House.Wall"] = wall.copy()
    result = doors.inspect_scene_doors(client, "Demo", robot_name="player_EP0_0", policy=policy())
    assert result["verified"] and result["leaf_count"] == 1
    assert client.meshes["/World.House.Wall"] == wall


def test_unknown_door_mesh_aborts_before_changing_geometry(monkeypatch):
    client = Client()
    client.meshes["/World.House.Door"]["StaticMesh"]["path"] = "/Game/UnknownDoor.UnknownDoor"
    with pytest.raises(RuntimeError, match="unclassified door"):
        doors.inspect_scene_doors(client, "Demo", robot_name="player_EP0_0", policy=policy())
    assert client.meshes["/World.House.Door"]["BodyInstance.CollisionEnabled"] == "QueryAndPhysics"
    assert client.closed and client.root == client.own_root


@pytest.mark.parametrize('name', ['SM_IndoorWallFence_Merged', 'SM_LivingModule_1_Indoor_Merged',
                                 'SM_OutdoorLandscape'])
def test_indoor_outdoor_labels_preserve_unclassified_building_meshes(name):
    client = Client()
    wall = dict(client.meshes['/World.House.Frame'])
    wall['StaticMesh'] = dict(name=name, path='/Game/Building.'+name, **{'class': 'StaticMesh'})
    client.meshes['/World.House.Wall'] = wall.copy()
    result = doors.inspect_scene_doors(client, 'Demo', robot_name='player_EP0_0', policy=policy())
    assert result['verified']
    assert client.meshes['/World.House.Wall'] == wall


@pytest.mark.parametrize('name', ['SM_IndoorDoor_01', 'SM_Outdoor_Door', 'SM_Steeldoor',
                                 'SM_SkinDoor', 'SM_DoorFrame_1_Merged'])
def test_real_door_names_still_require_explicit_classification(name):
    client = Client()
    client.meshes['/World.House.Door']['StaticMesh'] = dict(
        name=name, path='/Game/Unknown.'+name, **{'class': 'StaticMesh'})
    with pytest.raises(RuntimeError, match='unclassified door'):
        doors.inspect_scene_doors(client, 'Demo', robot_name='player_EP0_0', policy=policy())
    assert client.meshes['/World.House.Door']['BodyInstance.CollisionEnabled'] == 'QueryAndPhysics'


def test_component_identity_mismatch_restores_owned_root(monkeypatch):
    client = Client(wrong_reference=True)
    reader = doors.ComponentReader(client)
    # The fake rejects dereferencing the substituted target; restore still runs.
    with pytest.raises(KeyError):
        reader.read([dict(path="/World.House.Door")], ["StaticMesh"])
    assert client.root == client.own_root
    reader.close()
    assert client.closed


def test_wrong_reference_is_rejected_before_foreign_component_mutation():
    client = Client(wrong_reference=True)
    reader = doors.ComponentReader(client)
    with pytest.raises(RuntimeError, match="identity mismatch"):
        reader.remove([dict(path="/World.House.Door")])
    assert all(mesh["BodyInstance.CollisionEnabled"] == "QueryAndPhysics" for mesh in client.meshes.values())
    assert all(mesh["bHiddenInGame"] is False for mesh in client.meshes.values())
    assert client.root == client.own_root
    reader.close()


def test_component_reads_keep_exact_identity_across_batch_boundaries():
    client = Client()
    components = []
    for index in range(40):
        path = f"/World.House{index}.Door"
        client.meshes[path] = {"bHiddenInGame": index % 2 == 0, "bVisible": True}
        components.append(dict(path=path))
    original = {path: dict(row) for path, row in client.meshes.items()}
    reader = doors.ComponentReader(client)
    result = reader.read(components, ["bHiddenInGame", "bVisible"])
    assert result == [dict(bHiddenInGame=index % 2 == 0, bVisible=True) for index in range(40)]
    assert client.meshes == original and client.root == client.own_root
    reader.close()


def test_incomplete_component_read_restores_owned_root():
    class IncompleteClient(Client):
        def request(self, command, timeout=120):
            result = super().request(command, timeout=timeout)
            return result[:-1] if isinstance(command, list) else result

    client = IncompleteClient()
    reader = doors.ComponentReader(client)
    with pytest.raises(RuntimeError, match="incomplete batch"):
        reader.read([dict(path="/World.House.Door")], ["StaticMesh"])
    assert client.root == client.own_root
    reader.close()


def test_substituted_existing_component_is_rejected_after_read():
    class SubstitutingClient(Client):
        def request(self, command, timeout=120):
            if command == 'vreflect Inspection set RootComponent "/World.House.Door"':
                command = 'vreflect Inspection set RootComponent "/World.House.Frame"'
            return super().request(command, timeout=timeout)

    client = SubstitutingClient()
    original = {path: dict(row) for path, row in client.meshes.items()}
    reader = doors.ComponentReader(client)
    with pytest.raises(RuntimeError, match="identity mismatch"):
        reader.read([dict(path="/World.House.Door")], ["StaticMesh"])
    assert client.root == client.own_root and client.meshes == original
    reader.close()


def test_component_path_with_spaces_is_json_quoted_and_restores_camera():
    client = Client()
    path = '/World.House.Sky Sphere mesh'
    client.meshes[path] = client.meshes.pop('/World.House.Door')
    reader = doors.ComponentReader(client)
    result = reader.read([dict(path=path)],['StaticMesh'])
    assert result[0]['StaticMesh'] == client.meshes[path]['StaticMesh']
    assert 'vreflect Inspection set RootComponent '+json.dumps(path) in client.commands
    assert client.root == client.own_root
    reader.close()


def test_duplicate_actor_inventory_uses_current_robot_context():
    from unittest.mock import Mock, patch
    client = Mock(); client.request.return_value = 'ok'
    actors = [dict(name='House', path='/World.House1'),
              dict(name='House', path='/World.House2'),
              dict(name='MiniSetCanonicalRobot_S1', path='/World.Robot')]
    with patch.object(doors, '_actors', return_value=actors) as inventory, \
         patch.object(doors, '_batch', return_value=[dict(ReturnValue=[])] * 3):
        _, components, aliases = doors._components(client, actors, context='MiniSetCanonicalRobot_S1')
    inventory.assert_called_once_with(client, 'MiniSetCanonicalRobot_S1')
    assert not components and len(aliases) == 2


@pytest.mark.parametrize('extra_components', [False, True])
def test_unicode_native_static_mesh_inventory_uses_json_reference(extra_components):
    from unittest.mock import Mock, patch
    actor = dict(name='Wall_6х2', path='/World.Wall_6х2', **{'class':'StaticMeshActor'})
    root = dict(name='StaticMeshComponent0', path=actor['path']+'.StaticMeshComponent0',
                **{'class':'StaticMeshComponent'})
    reader = Mock(); reader.actor = 'Inspection'
    def response(client, command):
        assert command.isascii()
        if ' set Owner ' in command:
            return dict(value=actor)
        field = command.split('Owner.')[-1]
        return dict(value=(root if field in ('StaticMeshComponent','RootComponent') else
                           [root] if extra_components and field == 'InstanceComponents' else []))
    with patch.object(doors, 'ComponentReader', return_value=reader), \
         patch.object(doors, '_one', side_effect=response), patch.object(doors, '_batch', return_value=[]):
        if extra_components:
            with pytest.raises(RuntimeError, match='unverified component layout'):
                doors._components(Mock(), [actor], context='Robot')
        else:
            _, components, _ = doors._components(Mock(), [actor], context='Robot')
            assert components == [{**root, 'owner': actor}]
    reader.close.assert_called_once()


def test_scene_batches_use_explicit_transport_and_reject_missing_replies(monkeypatch):
    calls = []
    def request(commands, **kwargs):
        calls.append((commands, kwargs))
        return ['{}'] * len(commands)
    monkeypatch.setattr('rac_harness.simulation.envs.dynamic_clock.make_explicit_vbatch_request', lambda api: request)
    assert doors._batch(object(), ['one'] * 65) == [{}] * 65
    assert [len(commands) for commands, _ in calls] == [64, 1]
    assert all(options == dict(context='scene door inspection', timeout=120) for _, options in calls)
    monkeypatch.setattr('rac_harness.simulation.envs.dynamic_clock.make_explicit_vbatch_request', lambda api: lambda *a, **k: [])
    with pytest.raises(RuntimeError, match='incomplete batch'):
        doors._batch(object(), ['one'])
