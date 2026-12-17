"""Rigid first-person sensor mounting on the controlled collision body."""
from dataclasses import dataclass
import json
import math


def _json_request(api, command):
    response = api.client.request(command)
    try:
        return json.loads(response)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"policy camera command failed: {command}: {response}") from exc


def _call(api, actor, function, arguments):
    # The pinned UE 3.1 binary's lowercase call_json-specific route drops the
    # subcommand argument. Uppercase uses its working generic reflection route.
    return _json_request(api, f"vreflect {actor} CALL_JSON {function} "
                         + json.dumps(arguments, separators=(",", ":")))


@dataclass
class RigidPolicyCamera:
    api: object
    camera_id: int
    camera_actor: str
    controlled_actor: str
    parent_component: str

    @property
    def metadata(self):
        return {"mount": "controlled_actor_root_component_v1",
                "camera_actor": self.camera_actor,
                "parent_component": self.parent_component}

    def set_pose(self, location, rotation):
        """Set actor-local XYZ and [roll, pitch, yaw] in degrees."""
        roll, pitch, yaw = map(float, rotation)
        _call(self.api, self.camera_actor, "K2_SetActorRelativeLocation", {
            "NewRelativeLocation": dict(zip(("X", "Y", "Z"), map(float, location))),
            "bSweep": False, "bTeleport": True})
        _call(self.api, self.camera_actor, "K2_SetActorRelativeRotation", {
            "NewRelativeRotation": {"Pitch": pitch, "Yaw": yaw, "Roll": roll},
            "bSweep": False, "bTeleport": True})


def mount_policy_camera(base, actor_name):
    """Reuse one sensor per controlled actor; the environment owns its lifetime.

    The Blueprint FPS camera is attached to Head through a collision spring arm.
    A sensor actor attached to the collision root preserves the policy extrinsics
    during animation, turning and spring-arm collisions without per-frame moves.
    """
    api = base.unrealcv
    mount = getattr(base, "_rac_policy_camera_mount", None)
    if mount is not None and mount.controlled_actor != actor_name:
        api.destroy_obj(mount.camera_actor)
        api.cam.pop(mount.camera_id, None)
        mount = None
    if mount is None:
        parent = _json_request(api, f"vreflect {actor_name} get RootComponent")["value"]["path"]
        camera_id = int(api.client.request("vset /captureactor/spawn_free_cam"))
        identity = _json_request(api, f"vget /camera/{camera_id}/id")
        camera_actor = identity["actor_name"]
        try:
            result = _call(api, camera_actor, "K2_AttachToComponent", {
                "Parent": parent, "SocketName": "None",
                "LocationRule": "SnapToTarget", "RotationRule": "SnapToTarget",
                "ScaleRule": "KeepWorld", "bWeldSimulatedBodies": False})
            if result.get("ReturnValue") is not True:
                raise RuntimeError("policy camera could not attach to the controlled root")
            actual = _json_request(api, f"vreflect {camera_actor} get RootComponent.AttachParent")
            if actual["value"]["path"] != parent:
                raise RuntimeError("policy camera attachment readback differs from the controlled root")
            api.register_camera(camera_id)
        except Exception:
            api.destroy_obj(camera_actor)
            raise
        mount = RigidPolicyCamera(api, camera_id, camera_actor, actor_name, parent)
        base._rac_policy_camera_mount = mount
    base.cam_list[base.protagonist_id] = mount.camera_id
    base.agents[actor_name]["cam_id"] = mount.camera_id
    return mount


def refresh_policy_camera(base):
    """Resolve the mounted sensor after actors change UnrealCV's numeric registry.

    Numeric camera indices are not stable across actor spawning. The camera
    actor and its attachment are the identity; a missing or ambiguous identity
    must fail before a policy consumes images from another actor.
    """
    api = base.unrealcv
    mount = getattr(base, "_rac_policy_camera_mount", None)
    if mount is None or mount.api is not api:
        raise RuntimeError("controlled actor has no policy camera mount")
    actor_name = base.player_list[base.protagonist_id]
    if mount.controlled_actor != actor_name:
        raise RuntimeError("policy camera belongs to a different controlled actor")

    def registry():
        response = api.client.request("vget /cameras")
        if not isinstance(response, str) or response.startswith("error"):
            raise RuntimeError(f"policy camera registry failed: {response!r}")
        return response.split()

    names = registry()
    matches = []
    for camera_id in range(len(names)):
        identity = _json_request(api, f"vget /camera/{camera_id}/id")
        if not isinstance(identity, dict):
            raise RuntimeError("policy camera identity is not an object")
        if identity.get("actor_name") == mount.camera_actor:
            matches.append((camera_id, identity))
    if len(matches) != 1:
        raise RuntimeError(
            f"policy camera actor {mount.camera_actor!r} has {len(matches)} registry matches"
        )
    camera_id, identity = matches[0]
    parent = _json_request(
        api, f"vreflect {mount.camera_actor} get RootComponent.AttachParent"
    )["value"]["path"]
    controlled_root = _json_request(
        api, f"vreflect {actor_name} get RootComponent"
    )["value"]["path"]
    if parent != mount.parent_component or controlled_root != mount.parent_component:
        raise RuntimeError("policy camera attachment differs from the controlled root")
    location = list(api.get_cam_location(camera_id, syns=False))
    rotation = list(api.get_cam_rotation(camera_id, syns=False))
    fov = float(api.get_cam_fov(camera_id))
    if len(location) != 3 or len(rotation) != 3 or not all(
        math.isfinite(float(value)) for value in location + rotation + [fov]
    ):
        raise RuntimeError("policy camera readback contains an invalid pose or FOV")
    if registry() != names or _json_request(
        api, f"vget /camera/{camera_id}/id"
    ) != identity:
        raise RuntimeError("policy camera registry changed during identity verification")

    old_camera_id = mount.camera_id
    api.register_camera(camera_id, obj_name=mount.camera_actor)
    if old_camera_id != camera_id:
        api.cam.pop(old_camera_id, None)
    mount.camera_id = camera_id
    base.cam_list[base.protagonist_id] = camera_id
    base.agents[actor_name]["cam_id"] = camera_id
    return {
        "old_camera_id": old_camera_id,
        "camera_id": camera_id,
        "camera_actor": mount.camera_actor,
        "controlled_actor": actor_name,
        "parent_component": parent,
        "camera_identity": identity,
        "camera_world_pose_cm": location + rotation,
        "horizontal_fov_deg": fov,
        "registry_camera_names": names,
    }
