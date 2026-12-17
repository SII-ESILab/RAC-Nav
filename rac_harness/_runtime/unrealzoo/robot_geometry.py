"""Measured Go2 presentation alignment for the Track Character proxy.

This remains a vertical Character capsule, not an articulated quadruped body.
The camera is inset; the capsule is not a hull of the elongated visual mesh.
"""
import json
import math


# A narrow Character capsule stalls on low cable surfaces that the original
# pedestrian capsule traverses. This measured envelope preserves the native
# step/slope settings; it is a navigation proxy, not a visual-mesh hull.
G1_ACTOR_UNIFORM_SCALE = 1.32 / 1.8579368
GO2_POLICY_CAMERA_CM = (20., 0., 23.)
GO2_COMPACT_CAPSULE_MODEL = "go2_character_capsule_48_v1"
GO2_COMPACT_CAPSULE = dict(radius_cm=24., half_height_cm=27., camera_offset_cm=(15., 0., 16.))
G1_CAPSULE_RADIUS_CM = 25.0
G1_CAPSULE_HALF_HEIGHT_CM = 70.0


def configure_go2_collision(sim, *, radius_cm=32.0, half_height_cm=32.0,
                            skin_scale=1.4, camera_offset_cm=GO2_POLICY_CAMERA_CM):
    return _configure_character_collision(
        sim, radius_cm=radius_cm, half_height_cm=half_height_cm,
        skin_scale=skin_scale, label="Go2",
        contract="go2_inset_camera_character_capsule_candidate_v1",
        camera_offset_cm=list(camera_offset_cm))


def configure_g1_collision(sim):
    """Keep the calibrated mount proportional to the 132 cm G1 presentation.

    A 132 cm high, 50 cm wide rounded capsule does not contain that mount.
    The 140 cm envelope retains the scaled camera with at least 1 cm inset.
    Actor scale normalizes the skin; physical capsule dimensions are independent.
    """
    return _configure_character_collision(
        sim, radius_cm=G1_CAPSULE_RADIUS_CM,
        half_height_cm=G1_CAPSULE_HALF_HEIGHT_CM, skin_scale=1.0,
        label="G1", contract="g1_scaled_calibrated_camera_character_capsule_v1",
        actor_scale=G1_ACTOR_UNIFORM_SCALE,
        camera_offset_cm=[v * G1_ACTOR_UNIFORM_SCALE for v in (20.0, 0.0, 90.0)])


def prepare_geometry_endpoint(sim):
    """Configure a worker-local address for actor-qualified calls on packaged UE."""
    import socket

    sim.build()
    launcher = sim.env.unwrapped.ue_binary
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sim.geometry_http_port = sock.getsockname()[1]
    section = "-ini:RemoteControl:[/Script/RemoteControlCommon.RemoteControlSettings]:"
    flags = ["-RCWebControlEnable", section + f"RemoteControlHttpServerPort={sim.geometry_http_port}",
             section + "bAutoStartWebServer=False", section + "bAutoStartWebSocketServer=False",
             "-ini:Engine:[HTTPServer.Listeners]:DefaultBindAddress=127.0.0.1"]
    original = launcher.set_ue_options

    def with_geometry_endpoint(*args, **kwargs):
        options = original(*args, **kwargs)
        options.extend(flags)
        commands = args[0] if args else kwargs.get("cmd_exe")
        if isinstance(commands, list) and commands is not options:
            commands.extend(flags)
        return options

    launcher.set_ue_options = with_geometry_endpoint


def _owned_component_caller(sim):
    """Call UFunctions on the exact component path in this worker's UE."""
    import http.client
    import psutil

    port = sim.geometry_http_port
    pid = sim.base_env.ue_binary.ue_pid
    if str(sim.api.client.request("vrun WebControl.StartServer", timeout=20)).strip().lower() != "ok":
        raise RuntimeError("could not start the component control endpoint")
    listeners = psutil.Process(pid).net_connections(kind="inet")
    if not any(c.status == "LISTEN" and c.laddr == ("127.0.0.1", port) for c in listeners):
        raise RuntimeError(f"UE process {pid} does not own the loopback component endpoint {port}")

    def call(path, function, arguments=None):
        client = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
        try:
            body = json.dumps(dict(objectPath=path, functionName=function, parameters=arguments or {}))
            client.request("PUT", "/remote/object/call", body, {"Content-Type": "application/json"})
            response = client.getresponse()
            payload = response.read()
            if response.status != 200:
                raise RuntimeError(f"component call {function} failed ({response.status}): {payload[:240]!r}")
            return json.loads(payload)
        finally:
            client.close()

    return call


def character_component_targets(sim, call, capsule, mesh):
    """Resolve both built-in components before mutating either one."""
    owner = capsule["path"].rsplit(".", 1)[0]
    if owner.rsplit(".", 1)[-1] != sim.robot_name or mesh["path"].rsplit(".", 1)[0] != owner:
        raise RuntimeError("unexpected robot component path")
    if all(call(c["name"], "GetOwner")["ReturnValue"]["path"] == owner for c in (capsule, mesh)):
        return call, capsule["name"], mesh["name"]
    if not getattr(sim, "geometry_http_port", None):
        raise RuntimeError("robot component name resolves to another actor")
    exact = _owned_component_caller(sim)
    for c in (capsule, mesh):
        if exact(c["path"], "GetOwner")["ReturnValue"] != owner:
            raise RuntimeError("robot component path resolves to another actor")
    return exact, capsule["path"], mesh["path"]


def _configure_character_collision(sim, *, radius_cm, half_height_cm,
                                   skin_scale, label, contract, camera_offset_cm,
                                   actor_scale=None):
    api, actor = sim.api, sim.robot_name

    def request(command):
        raw = api.client.request(command, timeout=20)
        try:
            value = json.loads(raw)
        except (TypeError, ValueError) as error:
            raise RuntimeError(f"{label} geometry command rejected: {command}: {raw}") from error
        return value

    def call(target, function, arguments=None):
        return request(f"vreflect {target} CALL_JSON {function} "
                       + json.dumps(arguments or {}, separators=(",", ":")))

    def prop(field):
        return request(f"vreflect {actor} get {field}")["value"]

    if not (math.isfinite(radius_cm) and math.isfinite(half_height_cm)
            and 0 < radius_cm <= half_height_cm):
        raise ValueError(f"invalid physical {label} capsule dimensions")
    if not math.isfinite(skin_scale) or skin_scale <= 0:
        raise ValueError(f"invalid {label} presentation scale")
    paused = str(api.client.request("vget /action/game/is_paused", timeout=20)).strip().lower()
    if paused not in ("true", "false"):
        raise RuntimeError(f"{label} geometry needs a verified world pause state")
    if paused == "false":
        if str(api.client.request("vset /action/game/pause", timeout=20)).strip().lower() != "ok":
            raise RuntimeError(f"{label} geometry could not pause the world")
    if str(api.client.request("vget /action/game/is_paused", timeout=20)).strip().lower() != "true":
        raise RuntimeError(f"{label} geometry world pause was not acknowledged")
    try:
        scale = call(actor, "GetActorScale3D")["ReturnValue"]
        scales = [float(scale[key]) for key in "XYZ"]
        if min(scales) <= 0 or max(scales) - min(scales) > 1e-5:
            raise RuntimeError(f"{label} capsule requires uniform positive actor scale")
        capsule, mesh, root = prop("CapsuleComponent"), prop("Mesh"), prop("RootComponent")
        if capsule["path"] != root["path"]:
            raise RuntimeError(f"{label} collision capsule must be the movement root")
        component_call, capsule_target, mesh_target = character_component_targets(sim, call, capsule, mesh)
        position = call(actor, "K2_GetActorLocation")["ReturnValue"]
        old_half = float(component_call(capsule_target, "GetScaledCapsuleHalfHeight")["ReturnValue"])
        if actor_scale is not None:
            call(actor, "SetActorScale3D", {
                "NewScale3D": dict(X=actor_scale, Y=actor_scale, Z=actor_scale)})
            scale = call(actor, "GetActorScale3D")["ReturnValue"]
            scales = [float(scale[key]) for key in "XYZ"]
            if any(abs(value - actor_scale) > 1e-5 for value in scales):
                raise RuntimeError(f"{label} actor scale readback failed")
        movement_before = {field: prop("CharacterMovement." + field) for field in
                           ("MaxStepHeight", "WalkableFloorAngle", "bUseFlatBaseForFloorChecks")}
        component_call(capsule_target, "SetCapsuleSize", {
            "InRadius": radius_cm / scales[0],
            "InHalfHeight": half_height_cm / scales[0], "bUpdateOverlaps": True})
        # Changing capsule height changes the root's floor-relative height.
        # Preserve the old capsule bottom without moving the floor or input.
        position["Z"] = float(position["Z"]) - old_half + half_height_cm
        call(actor, "K2_SetActorLocation", {"NewLocation": position,
            "bSweep": False, "bTeleport": True})
        # Scale the presentation component independently of movement collision
        # and camera attachments. Use an absolute scale to avoid reset drift.
        component_call(mesh_target, "SetRelativeScale3D", {
            "NewScale3D": dict(X=skin_scale, Y=skin_scale, Z=skin_scale)})
        bounds = call("class:KismetSystemLibrary", "GetComponentBounds", {"Component": mesh["path"]})
        bottom = float(bounds["Origin"]["Z"]) - float(bounds["BoxExtent"]["Z"])
        relative = prop("Mesh.RelativeLocation")
        relative["Z"] = float(relative["Z"]) + (
            float(position["Z"]) - half_height_cm - bottom) / scales[0]
        component_call(mesh_target, "K2_SetRelativeLocation", {"NewLocation": relative,
            "bSweep": False, "bTeleport": True})
        actual_radius = float(component_call(capsule_target, "GetScaledCapsuleRadius")["ReturnValue"])
        actual_half = float(component_call(capsule_target, "GetScaledCapsuleHalfHeight")["ReturnValue"])
        measured_bounds = call("class:KismetSystemLibrary", "GetComponentBounds", {"Component": mesh["path"]})
        floor_error = (float(measured_bounds["Origin"]["Z"])
                       - float(measured_bounds["BoxExtent"]["Z"])
                       - (float(position["Z"]) - actual_half))
        movement_after = {field: prop("CharacterMovement." + field) for field in movement_before}
        actual_skin_scale = prop("Mesh.RelativeScale3D")
        if (abs(actual_radius - radius_cm) > .01 or abs(actual_half - half_height_cm) > .01
                or abs(floor_error) > .1 or movement_after != movement_before
                or any(abs(float(actual_skin_scale[key]) - skin_scale) > 1e-5 for key in "XYZ")):
            raise RuntimeError(f"{label} collision/mesh alignment readback failed")
        # The optical center alone is insufficient: the default near plane can
        # lie beyond a nearby wall. At FOV 90, a 0.1 cm plane fits comfortably
        # inside the verified 1 cm capsule inset. Each evaluator owns its UE.
        if str(api.client.request("vrun r.SetNearClipPlane 0.1", timeout=20)).strip().lower() != "ok":
            raise RuntimeError(f"{label} first-person near clipping configuration failed")
        return {"contract": contract,
                "radius_cm": actual_radius, "half_height_cm": actual_half,
                "skin_world_bounds": measured_bounds, "skin_floor_error_cm": floor_error,
                "skin_relative_scale_xyz": actual_skin_scale,
                "movement_settings": movement_after, "camera_offset_scale": scales[0],
                "actor_uniform_scale_xyz": scales,
                "policy_camera_offset_cm": camera_offset_cm,
                "requested_near_clip_cm": 0.1,
                "physical_model": ("vertical_character_capsule_not_quadruped_hull"
                                   if label == "Go2" else "vertical_character_capsule_not_articulated_humanoid")}
    finally:
        if paused == "false":
            if str(api.client.request("vset /action/game/resume", timeout=20)).strip().lower() != "ok":
                raise RuntimeError(f"{label} geometry could not restore world motion")


def validate_camera_inside_capsule(offset_cm, radius_cm, half_height_cm, margin_cm=1.0):
    x, y, z = map(float, offset_cm)
    if not all(math.isfinite(value) for value in (x, y, z, radius_cm, half_height_cm)):
        raise ValueError("camera and capsule must be finite")
    straight_half = half_height_cm - radius_cm
    distance = math.sqrt(x*x + y*y + max(0., abs(z) - straight_half)**2)
    clearance = radius_cm - distance
    if clearance < margin_cm:
        raise RuntimeError(f"policy camera is outside protected capsule inset: {clearance:.3f} cm")
    return clearance


def exclude_self_from_policy_camera(api, camera_actor, controlled_actor):
    """Exclude only the controlled body from its RGB-D scene captures.

    The physical camera stays inside the collision envelope. Presentation
    cameras retain the body, and no world or collision visibility is changed.
    """
    def request(command):
        raw = api.client.request(command, timeout=20)
        try:
            return json.loads(raw)
        except (TypeError, ValueError) as error:
            raise RuntimeError(f"policy self-visibility command failed: {raw}") from error

    root = request(f"vreflect {controlled_actor} get RootComponent")["value"]["path"]
    actor_path = root.rsplit(".", 1)[0]
    result = {}
    for sensor in ("LitCamSensor", "DepthCamSensor"):
        field = f"FusionCamSensor.{sensor}.HiddenActors"
        previous = request(f"vreflect {camera_actor} get {field}")["value"]
        paths = [item["path"] for item in previous]
        if actor_path not in paths:
            paths.append(actor_path)
        value = "(" + ",".join(json.dumps(path) for path in paths) + ")"
        measured = request(f"vreflect {camera_actor} set {field} {value}")["value"]
        if {item["path"] for item in measured} != set(paths):
            raise RuntimeError("policy RGB-D self-exclusion readback failed")
        result[sensor] = {"excluded_actor": controlled_actor, "actor_path": actor_path}
    return result
