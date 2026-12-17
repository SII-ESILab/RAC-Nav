import json
from types import SimpleNamespace
import pytest
from rac_harness.runtime_setup import (
    pause_for_setup, isolate_auxiliary_pawns, configure_peer_movement,
    require_persistent_pedestrians,
    setup_world_time, spawn_presentation_camera,
)


class Client:
    def __init__(self):
        self.commands = []
        self.fields = {"robot": {"bActorEnableCollision": True,
            "CapsuleComponent.BodyInstance.CollisionEnabled": "QueryAndPhysics",
            "CapsuleComponent.BodyInstance.CollisionResponses": {"Pawn": "Block"},
            "CapsuleComponent.MoveIgnoreActors": []},
            "aux": {"bActorEnableCollision": True, "CharacterMovement.GravityScale": 1}}
    def request(self, command, timeout=20):
        self.commands.append(command)
        if command.endswith("/pause"):
            return "ok"
        if command.endswith("/is_paused"):
            return "true"
        parts = command.split()
        actor = parts[1]
        if parts[0] == "vbp":
            self.fields[actor]["bActorEnableCollision"] = False
            return "ok"
        if parts[2] == "set":
            if parts[3] == "CharacterMovement.GravityScale":
                self.fields[actor][parts[3]] = 0
            return json.dumps({"value": True})
        return json.dumps({"value": self.fields[actor][parts[3]]})


def test_aux_isolation_preserves_robot():
    client = Client()
    sim = SimpleNamespace(api=SimpleNamespace(client=client), robot_name="robot",
                          base_env=SimpleNamespace(player_list=["robot", "aux"]))
    record = isolate_auxiliary_pawns(sim)
    assert record["robot_collision"]["bActorEnableCollision"] is True
    assert not any("robot set" in command or "vbp robot" in command for command in client.commands)
    assert client.fields["aux"]["bActorEnableCollision"] is False


def test_robot_collision_disabled_rejected():
    client = Client()
    client.fields["robot"]["bActorEnableCollision"] = False
    sim = SimpleNamespace(api=SimpleNamespace(client=client), robot_name="robot",
                          base_env=SimpleNamespace(player_list=["robot", "aux"]))
    with pytest.raises(RuntimeError, match="robot collision"):
        isolate_auxiliary_pawns(sim)


def test_peer_filter_never_accepts_robot():
    sim = SimpleNamespace(robot_name="robot", base_env=SimpleNamespace(player_list=["robot", "aux"]))
    with pytest.raises(ValueError):
        configure_peer_movement(sim, [{"name": "robot"}])


def test_presence_coverage_and_static():
    episode = {"max_steps": 100, "dynamic_agents": [{"id": "p", "activity": {"protocol_version": 2,
               "phases": [{"kind": "passage", "end_time_s": 40}]},
               "motion": {"time_s": [0, 40]}, "end_time_s": 39}]}
    with pytest.raises(ValueError, match="presence"):
        require_persistent_pedestrians(episode)
    episode["dynamic_agents"][0]["end_time_s"] = 40
    require_persistent_pedestrians(episode)
    require_persistent_pedestrians({"max_steps": 100, "dynamic_agents": []})
    episode['dynamic_agents'][0]['end_time_s'] = 38
    require_persistent_pedestrians(episode, max_steps=80)
    with pytest.raises(ValueError, match='presence'):
        require_persistent_pedestrians(episode)
    episode['dynamic_agents'][0]['end_time_s'] = 40
    episode["dynamic_agents"][0]["motion"]["time_s"][-1] = 39
    with pytest.raises(ValueError, match="motion/phases"):
        require_persistent_pedestrians(episode)


def test_pause_readback():
    pause_for_setup(Client())
    with pytest.raises(RuntimeError):
        pause_for_setup(SimpleNamespace(request=lambda *args, **kwargs: "error"))


@pytest.mark.parametrize('native_helper',[True,False])
def test_call_json_arguments_are_one_native_token(native_helper):
    class NativeTokenClient:
        spawned = False
        def request(self, command, timeout=20):
            if command == 'vset /captureactor/spawn_free_cam':
                self.spawned=True
                return '4'
            parts = command.split()
            if "CALL_JSON" in parts:
                if len(parts) != 5:
                    return "error call_json expects a JSON object for arguments"
                json.loads(parts[4])
            if "GetTimeSeconds" in parts:
                return '{"ReturnValue":3.25}'
            if "GetAllActorsOfClass" in parts:
                rows = [{"path":"/camera", "name":"camera", "class":"FusionCameraActor"}] if self.spawned else []
                return json.dumps({"OutActors":rows})
            return '{"ReturnValue":false}'
    client = NativeTokenClient()
    sim = SimpleNamespace(robot_name="robot", api=SimpleNamespace(client=client))
    assert setup_world_time(sim) == 3.25
    def spawn():
        client.spawned = True
        return 4
    assert spawn_presentation_camera(sim, spawn if native_helper else None)[0] == 4
    assert client.request('vreflect class:GameplayStatics CALL_JSON GetTimeSeconds {"WorldContextObject": "robot"}').startswith('error')
