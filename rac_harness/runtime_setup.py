"""Checked setup for robot evaluation; never disable the evaluated robot."""
import json
import math
from contextlib import contextmanager

from rac_navbench.data.pedestrian_lifecycle import is_resident, validate_lifecycle
from rac_navbench.dynamic_flow_v2_3_1.pedestrian_nonblocking import configure_pedestrian_nonblocking


def _json_response(client, command):
    response = client.request(command, timeout=20)
    try:
        return json.loads(response)
    except (ValueError, TypeError) as error:
        raise RuntimeError(f"invalid native JSON for {command!r}: response={response!r}") from error


def require_persistent_pedestrians(episode, *, max_steps=None):
    if max_steps is not None and (type(max_steps) is not int or max_steps <= 0):
        raise ValueError('debug step cap must be a positive integer')
    for actor in episode.get("dynamic_agents", []):
        if actor.get("activity", {}).get("protocol_version") == 2:
            horizon = episode.get("task_horizon_s")
            if horizon is None:
                horizon = float(episode["max_steps"]) * .1
            horizon = float(horizon)
            if max_steps is not None:
                horizon = min(horizon, max_steps*.1)
            horizon += 30.
            if not math.isfinite(horizon) or horizon <= 30.:
                raise ValueError("invalid pedestrian presence horizon")
            if is_resident(actor):
                validate_lifecycle(actor)
            elif float(actor["end_time_s"]) < horizon:
                raise ValueError(f"{actor['id']}: pedestrian presence does not cover task plus 30 seconds")
            if not is_resident(actor):
                motion_end = float(actor["motion"]["time_s"][-1])
                phase_end = float(actor["activity"]["phases"][-1]["end_time_s"])
                if not math.isfinite(motion_end) or not math.isfinite(phase_end) or min(motion_end, phase_end) < horizon:
                    raise ValueError(f"{actor['id']}: motion/phases do not cover task plus 30 seconds")


def pause_for_setup(client):
    if str(client.request("vset /action/game/pause", timeout=20)).strip().lower() != "ok":
        raise RuntimeError("evaluation setup pause was not acknowledged")
    if str(client.request("vget /action/game/is_paused", timeout=20)).strip().lower() != "true":
        raise RuntimeError("evaluation setup is not paused")


def setup_world_time_command(sim):
    return "vreflect class:GameplayStatics CALL_JSON GetTimeSeconds " + json.dumps(
        {"WorldContextObject": sim.robot_name}, separators=(",", ":"))


def setup_world_time(sim, *, response=None):
    data = (_json_response(sim.api.client, setup_world_time_command(sim))
            if response is None else json.loads(response))
    value = float(data["ReturnValue"])
    if not math.isfinite(value):
        raise RuntimeError("invalid native setup world time")
    return value


def isolate_auxiliary_pawns(sim):
    """Disable only Track's unused pawns, verifying the robot is untouched."""
    client = sim.api.client
    robot = sim.robot_name
    fields = ("bActorEnableCollision", "CapsuleComponent.BodyInstance.CollisionEnabled",
              "CapsuleComponent.BodyInstance.CollisionResponses", "CapsuleComponent.MoveIgnoreActors")

    def read(actor, field):
        return _json_response(client, f"vreflect {actor} get {field}")["value"]

    before = {field: read(robot, field) for field in fields}
    if before["bActorEnableCollision"] is not True or str(before[fields[1]]).lower() in {"nocollision", "0"}:
        raise RuntimeError("evaluated robot collision is disabled")
    records = []
    for actor in sim.base_env.player_list:
        if actor == robot:
            continue
        commands = [f"vbp {actor} SetActorEnableCollision false",
                    f"vreflect {actor} set CharacterMovement.GravityScale 0",
                    f"vreflect {actor} set CharacterMovement.Velocity (X=0,Y=0,Z=0)"]
        replies = [client.request(command, timeout=20) for command in commands]
        if read(actor, "bActorEnableCollision") is not False or float(read(actor, "CharacterMovement.GravityScale")) != 0:
            raise RuntimeError(f"auxiliary pawn isolation failed: {actor}")
        records.append({"actor": actor, "commands": commands, "responses": replies})
    after = {field: read(robot, field) for field in fields}
    if before != after:
        raise RuntimeError("auxiliary setup changed robot collision")
    return {"robot": robot, "robot_collision": after, "auxiliary_pawns": records}


def configure_peer_movement(sim, actors):
    """Ignore pedestrian peers only, retaining human/robot response channels."""
    names = [actor["name"] for actor in actors]
    if sim.robot_name in names or set(names) & set(sim.base_env.player_list):
        raise ValueError("pedestrian identity overlaps a Track/robot pawn")
    return configure_pedestrian_nonblocking(sim.api.client, names)


def spawn_presentation_camera(sim, spawn):
    """Identify only the newly created camera actor and disable its collision."""
    client = sim.api.client
    command = ('vreflect class:GameplayStatics CALL_JSON GetAllActorsOfClass ' +
               json.dumps({"WorldContextObject": sim.robot_name, "ActorClass": "/Script/Engine.Actor"}, separators=(",", ":")))
    before = {row["path"] for row in _json_response(client, command)["OutActors"]}
    camera_id = int(spawn() if callable(spawn) else client.request("vset /captureactor/spawn_free_cam"))
    rows = _json_response(client, command)["OutActors"]
    created = [row for row in rows if row["path"] not in before]
    if len(created) != 1 or created[0]["class"] != "FusionCameraActor":
        raise RuntimeError("presentation camera ownership is ambiguous")
    actor = created[0]["name"]
    client.request(f'vreflect {actor} CALL_JSON SetActorEnableCollision {{"bNewActorEnableCollision":false}}', timeout=20)
    state = _json_response(client, f"vreflect {actor} CALL_JSON GetActorEnableCollision {{}}")["ReturnValue"]
    if state is not False:
        raise RuntimeError("presentation camera collision disable failed")
    return camera_id, {"actor": created[0], "collision_enabled": state}


@contextmanager
def running_world_for_pedestrian_spawn(client, record=None):
    """Resume only native actor creation, restoring setup pause on every exit.

    Navigation owns its subsequent clock origin; this context never resets or
    advances the relative navigation clock, actor routes, or collision policy.
    """
    events = [] if record is None else record.setdefault("events", [])
    def checked(command, expected):
        response = client.request(command, timeout=20)
        events.append({"command": command, "response": response})
        if str(response).strip().lower() != expected:
            raise RuntimeError(f"pedestrian spawn setup rejected {command!r}: {response!r}")
    try:
        checked("vset /action/game/resume", "ok")
        checked("vget /action/game/is_paused", "false")
        yield
    finally:
        checked("vset /action/game/pause", "ok")
        checked("vget /action/game/is_paused", "true")


def restore_spawned_actor_initial_poses(spawner, actors, record=None):
    """Restore authored initial transforms once, while paused, before clock t=0.

    This does not change presence, physics, collision, or any subsequent motion.
    """
    from rac_navbench.data.social_activity_protocol import planned_position_at
    client = spawner.api.client
    if str(client.request("vget /action/game/is_paused", timeout=20)).strip().lower() != "true":
        raise RuntimeError("initial actor pose restoration requires paused world")
    rows = [] if record is None else record.setdefault("actors", [])
    fields = ("bHidden", "CharacterMovement.GravityScale", "bActorEnableCollision")
    for actor in actors:
        name, spec = actor["name"], actor["episode_spec"]
        if spec.get("activity", {}).get("protocol_version") == 2:
            location = [float(v) for v in planned_position_at(spec, 0.)]
            yaw = float(spawner.itinerary_yaw_at(spec, 0.))
        else:
            location = [float(v) for v in actor["spawn_location"]]
            yaw = float(actor["spawn_yaw"])
        if not all(math.isfinite(v) for v in [*location, yaw]):
            raise RuntimeError(f"{name}: nonfinite authored initial pose")
        before = {field: _json_response(client, f"vreflect {name} get {field}")["value"] for field in fields}
        entry = {"actor": name, "planned_xyz_cm": location, "planned_yaw_deg": yaw, "physical_state_before": before}
        rows.append(entry)
        for command in (f"vset /object/{name}/location " + " ".join(str(v) for v in location),
                        f"vset /object/{name}/rotation 0 {yaw} 0"):
            response = client.request(command, timeout=20)
            if str(response).strip().lower() != "ok":
                raise RuntimeError(f"initial actor pose command rejected: {command}: {response!r}")
        actual = [float(v) for v in spawner.api.get_obj_pose(name)]
        after = {field: _json_response(client, f"vreflect {name} get {field}")["value"] for field in fields}
        entry.update(actual_pose=actual, physical_state_after=after)
        if len(actual) != 6 or not all(math.isfinite(v) for v in actual):
            raise RuntimeError(f"{name}: invalid initial pose readback")
        if math.dist(actual[:3], location) > .01 or abs((actual[4]-yaw+180)%360-180) > .01 or abs(actual[3]) > .01 or abs(actual[5]) > .01:
            raise RuntimeError(f"{name}: initial pose readback differs from authored pose")
        if before != after:
            raise RuntimeError(f"{name}: restoration changed presence/physics/collision")
