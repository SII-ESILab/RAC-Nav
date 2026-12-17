import functools
import hashlib
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from rac_harness.simulation.utils.config_loader import PROJECT_ROOT, ensure_default_unreal_env


UNREALZOO_GYM = PROJECT_ROOT / "unrealzoo-gym"
UNREALCV_PORT_READY_TIMEOUT_S = 180.0
UNREALCV_PORT_READY_POLL_INTERVAL_S = 0.25
UNREALCV_RECONNECT_TIMEOUT_S = 30.0
UNREALCV_RECONNECT_ENDPOINT_WAIT_S = 2.0
UNREALCV_LAUNCH_LOCK_HELD_ENV = "X_NAVDP_UNREAL_LAUNCH_LOCK_HELD"
def unrealzoo_package_root():
    ensure_default_unreal_env()
    if UNREALZOO_GYM.is_dir() and str(UNREALZOO_GYM) not in sys.path:
        sys.path.insert(0, str(UNREALZOO_GYM))
    try:
        import gym_unrealcv
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install the UnrealZoo simulation dependencies in docs/UNREALZOO_SETUP.md") from exc
    return Path(gym_unrealcv.__file__).resolve().parent


def pin_pointgoal_bootstrap(base, specification):
    """Keep legacy Track reset inside the already declared PointNav start.

    Track otherwise samples unrelated poses and moves the tracker relative to
    its auxiliary target before project setup. Those poses can be unsupported
    and destroy a pawn before the frozen episode start is installed.
    """
    start = np.asarray(specification["start_cm"], dtype=float)
    yaw = float(specification["yaw_deg"])
    if start.shape != (3,) or not np.isfinite(start).all() or not np.isfinite(yaw):
        raise ValueError("invalid PointNav bootstrap start")
    sample_original = base.sample_init_pose
    tracker_point_original = base.get_tracker_init_point
    base.pointgoal_bootstrap_state = {"start_cm": start.tolist(), "yaw_deg": yaw, "auxiliary": []}

    def sample_track_appearance():
        # PointNav installs its declared robot later; transient Track meshes can
        # crash UE's skeletal proxy update. Preserve random_app's RNG draws.
        choices = {"player": range(1, 19), "animal": range(0, 28), "drone": range(0, 1)}
        for name in base.player_list:
            category = base.agents[name]["agent_type"]
            if category in choices:
                np.random.choice(choices[category])

    base.randomize_appearance = False

    def sample(*args, **kwargs):
        # Consume the old sample's RNG draws, retaining the declared seed stream.
        poses = np.asarray(sample_original(*args, **kwargs), dtype=float).copy()
        tracker = int(base.tracker_id)
        if len(poses) != len(base.player_list) or tracker >= len(poses):
            raise RuntimeError("PointNav bootstrap population does not match Track")
        poses[tracker] = start
        events = []
        for index, name in enumerate(base.player_list):
            if index == tracker:
                continue
            client = base.unrealcv.client
            # These actors are already excluded from benchmark observations and
            # physical contacts. Isolate them before Track's running reset.
            for command in (f"vreflect {name} set CharacterMovement.GravityScale 0",
                            f"vreflect {name} set CharacterMovement.Velocity (X=0,Y=0,Z=0)",
                            f"vbp {name} SetActorHiddenInGame true",
                            f"vbp {name} SetActorEnableCollision false"):
                reply = client.request(command, timeout=30)
                if str(reply).strip().lower().startswith("error"):
                    raise RuntimeError(f"PointNav auxiliary bootstrap rejected {command}")
            location = np.asarray(base.unrealcv.get_obj_location(name), dtype=float)
            if location.shape != (3,) or not np.isfinite(location).all():
                raise RuntimeError("PointNav auxiliary bootstrap pose is invalid")
            poses[index] = location
            hidden = json.loads(client.request(f"vreflect {name} get bHidden", timeout=30))["value"]
            collision = json.loads(client.request(f"vbp {name} GetActorEnableCollision", timeout=30))["ReturnValue"]
            gravity = json.loads(client.request(f"vreflect {name} get CharacterMovement.GravityScale", timeout=30))["value"]
            if hidden is not True or collision is not False or float(gravity) != 0.:
                raise RuntimeError("PointNav auxiliary bootstrap state was not verified")
            events.append(dict(actor=name, pose_cm=location.tolist(), hidden=True, collision_enabled=False, gravity_scale=0.))
        base.pointgoal_bootstrap_state["auxiliary"] = events
        sample_track_appearance()
        return poses

    base.sample_init_pose = sample

    def tracker_point(*args, **kwargs):
        # This legacy helper only calculates a pose and samples an angle. Keep
        # its RNG consumption without applying that unrelated pose to UE.
        tracker_point_original(*args, **kwargs)
        return start.tolist(), yaw

    base.get_tracker_init_point = tracker_point


def unrealcv_launch_lock_path(binary_path) -> Path:
    """Return one host-wide lock path, independent of the worker's TMPDIR."""
    identity = str(Path(binary_path).expanduser().resolve()).encode("utf-8")
    digest = hashlib.sha1(identity).hexdigest()[:16]
    lock_root = Path(os.environ.get("X_NAVDP_UNREAL_LAUNCH_LOCK_DIR", "/tmp"))
    return lock_root / f"x_navdp_unrealcv_{digest}.lock"


def _launcher_listens_on_port(launcher, port: int) -> bool:
    """Return whether the launched UE process owns the requested listen port."""
    import psutil

    process = getattr(launcher, "env", None)
    pid = getattr(process, "pid", None)
    if pid is None:
        return False
    try:
        processes = [psutil.Process(int(pid))]
        processes.extend(processes[0].children(recursive=True))
        for candidate in processes:
            for connection in candidate.net_connections(kind="tcp"):
                local = connection.laddr
                if (
                    connection.status == psutil.CONN_LISTEN
                    and local
                    and int(local.port) == int(port)
                ):
                    return True
    except (psutil.AccessDenied, psutil.NoSuchProcess, psutil.ZombieProcess):
        return False
    return False


def wait_for_unrealcv_port(
    launcher,
    host: str,
    port: int,
    *,
    timeout_s: float | None = None,
    poll_interval_s: float = UNREALCV_PORT_READY_POLL_INTERVAL_S,
) -> float:
    """Wait until the specific UE child owns its configured UnrealCV port."""
    if timeout_s is None:
        timeout_s = float(os.environ.get(
            "X_NAVDP_UNREAL_PORT_READY_TIMEOUT_S",
            UNREALCV_PORT_READY_TIMEOUT_S,
        ))
    timeout_s = float(timeout_s)
    poll_interval_s = max(0.01, float(poll_interval_s))
    if not np.isfinite(timeout_s) or timeout_s <= 0.0:
        raise ValueError("UnrealCV port-ready timeout must be finite and positive")

    process = getattr(launcher, "env", None)
    pid = getattr(process, "pid", None)
    if process is None or pid is None:
        raise RuntimeError("RunUnreal.start returned without a UE child process")
    started = time.monotonic()
    deadline = started + timeout_s
    while True:
        return_code = process.poll()
        if return_code is not None:
            raise RuntimeError(
                f"UE process pid={pid} exited with code {return_code} before "
                f"UnrealCV listened on {host}:{port}"
            )
        if _launcher_listens_on_port(launcher, port):
            return time.monotonic() - started
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise TimeoutError(
                f"UE process pid={pid} did not listen on {host}:{port} "
                f"within {timeout_s:g}s"
            )
        time.sleep(min(poll_interval_s, remaining))


def _terminate_unready_launcher(launcher) -> None:
    """Reap a UE child whose launcher failed before UnrealCV became ready."""
    process = getattr(launcher, "env", None)
    if process is None or process.poll() is not None:
        return
    process.kill()
    try:
        process.wait(timeout=10.0)
    except Exception:
        pass


@contextmanager
def unrealcv_launch_transaction(binary_path):
    """Hold the shared-INI lock through map load and the first reset."""
    import fcntl

    lock_path = unrealcv_launch_lock_path(binary_path)
    lock_identity = str(lock_path)
    if os.environ.get(UNREALCV_LAUNCH_LOCK_HELD_ENV) == lock_identity:
        yield lock_path
        return
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    previous = os.environ.get(UNREALCV_LAUNCH_LOCK_HELD_ENV)
    with lock_path.open("a+") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        os.environ[UNREALCV_LAUNCH_LOCK_HELD_ENV] = lock_identity
        try:
            yield lock_path
        finally:
            if previous is None:
                os.environ.pop(UNREALCV_LAUNCH_LOCK_HELD_ENV, None)
            else:
                os.environ[UNREALCV_LAUNCH_LOCK_HELD_ENV] = previous
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def defer_background_point_sampler(client, values=None):
    """Defer the unused auto-exporter in the current world and future worlds."""
    if values is None:
        values = {}
        for field in ("SamplerConfig", "WorldFilterConfig", "bApplyWorldFilter"):
            response = client.request(
                f"vreflect cdo:DirectNavPointExporterSubsystem get {field}", timeout=20,
            )
            values[field] = json.loads(response)["value"]
    arguments = {
        "WorldContextObject": "WorldSettings_1", "StartupDelay": 86400.0,
        **values,
    }
    response = client.request(
        "vreflect class:DirectNavPointExporterBlueprintLibrary CALL_JSON "
        "ConfigureFreePointAutoSampling " + json.dumps(arguments, separators=(",", ":")),
        timeout=20,
    )
    if json.loads(response).get("ReturnValue") is not True:
        raise RuntimeError("live background point sampler configuration failed")
    response = client.request(
        "vreflect cdo:DirectNavPointExporterSubsystem set StartupDelay 86400", timeout=20,
    )
    if json.loads(response).get("value") != 86400:
        raise RuntimeError("background point sampler defaults were not deferred")
    response = client.request(
        "vreflect class:DirectNavPointExporterBlueprintLibrary CALL_JSON "
        'GetDirectNavPointExporterSubsystem {"WorldContextObject":"WorldSettings_1"}',
        timeout=20,
    )
    subsystem = json.loads(response).get("ReturnValue") or {}
    if not subsystem.get("name"):
        raise RuntimeError("live background point sampler subsystem was not found")
    response = client.request(
        f"vreflect {subsystem['name']} CALL_JSON ScheduleAutomaticSampling {{}}", timeout=20,
    )
    if not isinstance(json.loads(response), dict):
        raise RuntimeError("background point sampler timer was not rescheduled")
    return arguments


def configure_startup_point_sampler(launcher):
    """Configure the loaded world through MCP before opening its TCP client."""
    import urllib.request
    from types import SimpleNamespace

    port = int(os.environ.get("UNREALCV_RUNTIME_MCP_PORT", "29998"))
    deadline = time.monotonic() + 30.0
    while not _launcher_listens_on_port(launcher, port):
        if time.monotonic() >= deadline:
            raise TimeoutError("launched UE did not own its startup MCP listener")
        time.sleep(0.05)
    session = None
    serial = 0

    def rpc(method, params, timeout=20):
        nonlocal session, serial
        serial += 1
        headers = {"Content-Type": "application/json",
                   "Accept": "application/json, text/event-stream"}
        if session:
            headers["Mcp-Session-Id"] = session
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/mcp", headers=headers,
            data=json.dumps({"jsonrpc": "2.0", "id": serial,
                             "method": method, "params": params}).encode(),
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            session = response.headers.get("Mcp-Session-Id", session)
            body = response.read().decode()
        if body.startswith(("event:", "data:")):
            body = next(line[6:] for line in body.splitlines()
                        if line.startswith("data: "))
        result = json.loads(body)
        if "error" in result:
            raise RuntimeError(f"startup MCP request failed: {result['error']}")
        return result["result"]

    def request(command, timeout=20):
        result = rpc("tools/call", {"name": "unrealcv.exec",
                                   "arguments": {"command": command}}, timeout)
        content = result.get("structuredContent") or {}
        if result.get("isError") or not content.get("ok"):
            raise RuntimeError(f"startup sampler command failed: {command}: {result}")
        return content["message"]

    rpc("initialize", {"protocolVersion": "2025-03-26", "capabilities": {},
                       "clientInfo": {"name": "point-sampler-bootstrap", "version": "1"}})
    settings = defer_background_point_sampler(SimpleNamespace(request=request))
    if request("vrun slomo 1").strip().lower() != "ok":
        raise RuntimeError("normal world time was not restored after sampler startup")
    dilation = json.loads(request("vreflect WorldSettings_1 get TimeDilation"))["value"]
    if abs(float(dilation) - 1.0) > 1e-6:
        raise RuntimeError(f"startup left world time dilation at {dilation}")
    return settings


@contextmanager
def unrealcv_bootstrap_options(base_env, runtime_config):
    """Apply opt-in fast paths while the first UnrealCV client is created.

    The packaged executable can load the requested map from its command line.
    Asking UnrealCV to load that same map again tears down the just-created
    server.  UnrealCV also indexes the segmentation color of every world actor
    in ``init_map`` even when a consumer only requests RGB-D.  Both operations
    are retained by default for benchmark compatibility and skipped only when
    the caller explicitly opts in.
    """
    from unrealcv.api import UnrealCv_API

    reuse_launcher_map = bool(runtime_config.get("reuse_launcher_map", False))
    skip_world_color_index = bool(
        runtime_config.get("skip_world_object_color_index", False)
    )
    defer_sampler = bool(runtime_config.get("defer_background_point_sampling", False))
    original_init_map = UnrealCv_API.init_map
    original_set_map = UnrealCv_API.set_map
    launcher_map = getattr(base_env.ue_binary, "env_map", None)
    original_launcher_map = launcher_map
    requested_map = getattr(base_env, "env_name", None)
    original_start = base_env.ue_binary.start if defer_sampler else None
    original_options = base_env.ue_binary.set_ue_options if defer_sampler else None
    if defer_sampler:
        # Keep the target map: reloading a world can crash this package's GPU
        # camera teardown. Slow only startup, configure its live sampler through
        # MCP, then restore normal time before TCP setup or actor initialization.
        base_env.ue_binary.env_map = requested_map
        launcher_map = base_env.ue_binary.env_map

        def options_with_deferred_sampler(*args, **kwargs):
            options = original_options(*args, **kwargs)
            options.append("-ExecCmds=slomo 0")
            commands = args[0] if args else kwargs.get("cmd_exe")
            # The upstream launcher mutates its supplied command list and can
            # ignore the return value; adapters may return a separate list.
            if isinstance(commands, list) and commands is not options:
                commands.append("-ExecCmds=slomo 0")
            return options

        def start_with_deferred_sampler(*args, **kwargs):
            result = original_start(*args, **kwargs)
            base_env._background_sampler_setup = configure_startup_point_sampler(
                base_env.ue_binary,
            )
            return result

        base_env.ue_binary.start = start_with_deferred_sampler
        base_env.ue_binary.set_ue_options = options_with_deferred_sampler

    @functools.wraps(original_init_map)
    def ready_init_map(api):
        from rac_harness.simulation.envs.unrealcv_client import wait_for_camera_registry
        api._camera_registry_startup = wait_for_camera_registry(api.client)
        print("UE camera registry ready: "
              f"wait_s={api._camera_registry_startup['wait_s']:.2f} "
              f"cameras={len(api._camera_registry_startup['camera_ids'])}", flush=True)
        if skip_world_color_index:
            api.cam = api.get_camera_config()
            api.obj_dict = {}
        else:
            original_init_map(api)

    UnrealCv_API.init_map = ready_init_map

    if reuse_launcher_map and launcher_map and launcher_map == requested_map:
        @functools.wraps(original_set_map)
        def skip_redundant_set_map(api, map_name, return_cmd=False):
            if map_name == launcher_map:
                if return_cmd:
                    return f"# map already loaded by launcher: {map_name}"
                return True
            return original_set_map(api, map_name, return_cmd=return_cmd)

        UnrealCv_API.set_map = skip_redundant_set_map

    try:
        yield
    finally:
        UnrealCv_API.init_map = original_init_map
        UnrealCv_API.set_map = original_set_map
        if defer_sampler:
            base_env.ue_binary.start = original_start
            base_env.ue_binary.set_ue_options = original_options
            base_env.ue_binary.env_map = original_launcher_map


def install_unrealcv_launch_lock():
    """Protect the shared INI until the selected UnrealCV port really binds.

    Parallel evaluators launch the same binary and therefore read/write the
    same ``unrealcv.ini``. The upstream fixed sleep is not a readiness check,
    so keep the lock until the exact UE child owns the listening socket.
    """
    try:
        import fcntl
        from gym_unrealcv.envs.utils.launcher import RunUnreal
    except ImportError as exc:
        raise RuntimeError("UnrealCV launch locking is unavailable") from exc

    original_start = RunUnreal.start
    if getattr(original_start, "_x_navdp_launch_locked", False):
        return

    @functools.wraps(original_start)
    def locked_start(self, *args, **kwargs):
        lock_path = unrealcv_launch_lock_path(self.path2binary)
        def launch_and_wait():
            try:
                launch_result = original_start(self, *args, **kwargs)
                host, port = launch_result
                ready_wait_s = wait_for_unrealcv_port(self, host, port)
                print(
                    "UnrealCV port ready: "
                    f"worker={os.environ.get('X_NAVDP_WORKER_ID', 'unknown')} "
                    f"worker_pid={os.getpid()} ue_pid={self.env.pid} "
                    f"endpoint={host}:{port} wait_after_start_s={ready_wait_s:.2f}",
                    flush=True,
                )
                return launch_result
            except BaseException:
                _terminate_unready_launcher(self)
                raise

        if os.environ.get(UNREALCV_LAUNCH_LOCK_HELD_ENV) == str(lock_path):
            return launch_and_wait()
        with unrealcv_launch_transaction(self.path2binary):
            return launch_and_wait()

    locked_start._x_navdp_launch_locked = True
    locked_start._x_navdp_waits_for_port_ready = True
    locked_start._x_navdp_lock_path = None
    RunUnreal.start = locked_start


def configure_episode_limit(env, max_steps):
    target = env
    while target is not None:
        if hasattr(target, "_max_episode_steps"):
            target._max_episode_steps = int(max_steps)
            return True
        target = getattr(target, "env", None)
    return False


def ensure_track_env_registered(config):
    """Register a Track setting that is present locally but absent upstream.

    The frozen dynamic-flow benchmark includes the door-open Suburb map.  The
    upstream Gym registration table only contains the base
    ``SuburbNeighborhood_Day`` name, so ``gym.make`` rejects the exact
    door-open Track id before UE is even launched.  Register the missing id
    from the benchmark's explicit Track setting without changing the upstream
    package registration table.
    """
    from gym.envs.registration import register, registry

    env_id = str(config.get("env_id", ""))
    registered_ids = getattr(registry, "env_specs", {})
    if not env_id.startswith("UnrealTrack-") or env_id in registered_ids:
        return
    config_path = str(config.get("_config_path", ""))
    marker = "/envs/setting/"
    if marker not in config_path:
        return
    setting_file = config_path.split(marker, 1)[1]
    if not setting_file.startswith("Track/") or not setting_file.endswith(".json"):
        return
    register(
        id=env_id,
        entry_point="gym_unrealcv.envs:Track",
        kwargs={
            "env_file": setting_file,
            "action_type": "Mixed",
            "observation_type": "Color",
            "reset_type": 0,
        },
        max_episode_steps=1000,
    )


class UnrealZooTrackEnv:
    """Thin generic UnrealZoo Track wrapper used by benchmark and baseline evaluation."""

    def __init__(
        self,
        config,
        resolution=None,
        render_quality=0,
        offscreen=False,
        use_opengl=False,
        gpu_id=None,
        num_agents=2,
        sleep_time=10,
    ):
        self.config = config
        self.env_id = config["env_id"]
        self.resolution = tuple(resolution or config["sensors"]["resolution"])
        self.render_quality = int(render_quality)
        self.offscreen = bool(offscreen)
        self.use_opengl = bool(use_opengl)
        self.gpu_id = gpu_id
        self.num_agents = int(num_agents)
        self.sleep_time = int(sleep_time)
        self.env = None
        self.base_env = None
        self.robot_name = None
        self.robot_cam_id = None
        self.rvo_avoidance_events = []
        self.default_track_target_parking = None

    def build(self):
        unrealzoo_package_root()
        import gym
        from gym_unrealcv.envs.utils.launcher import RunUnreal
        from gym_unrealcv.envs.wrappers import augmentation, configUE

        install_unrealcv_launch_lock()
        ensure_track_env_registered(self.config)
        env = gym.make(self.env_id)
        # Runtime diagnostics may supply an isolated UnrealZoo binary tree.
        # Rebind the launcher after Gym has loaded the immutable Track setting
        # so the original setting JSON (and Indoor process) remain untouched.
        env_bin_override = self.config.get("env_bin_override")
        if env_bin_override:
            original = env.unwrapped.ue_binary
            env.unwrapped.ue_binary = RunUnreal(
                ENV_BIN=str(Path(env_bin_override).resolve()),
                ENV_MAP=getattr(original, "env_map", None),
            )
        configure_episode_limit(env, self.config["episode"]["max_steps"])
        env = configUE.ConfigUEWrapper(
            env,
            offscreen=self.offscreen,
            resolution=self.resolution,
            render_quality=self.render_quality,
            use_opengl=self.use_opengl,
            gpu_id=self.gpu_id,
            sleep_time=self.sleep_time,
        )
        runtime_categories = self.config.get("runtime", {}).get("agent_categories")
        if runtime_categories:
            env.unwrapped.agents_category = list(runtime_categories)
            self._pin_population_assets(env.unwrapped, runtime_categories)
        else:
            env.unwrapped.agents_category = [self.config["robot"].get("agent_type", "player")]
        # Track's legacy reward path performs a PNG visibility query every
        # step.  Lifecycle/pose-only runners do not consume that metric and
        # can opt out without changing ordinary visual benchmark behavior.
        env.unwrapped.disable_visibility_metrics = bool(
            self.config.get("track_metrics", {}).get("disable_visibility", False)
        )
        env = augmentation.RandomPopulationWrapper(env, self.num_agents, self.num_agents, random_target=False)
        bootstrap = self.config.get("robot", {}).get("pointgoal_bootstrap")
        if bootstrap is not None:
            pin_pointgoal_bootstrap(env.unwrapped, bootstrap)
        if self.config.get("pedestrian_only", False):
            base = env.unwrapped
            sample_init_pose = base.sample_init_pose

            def clock_pawn_poses(*args, **kwargs):
                # Track's reset reads poses before project setup and may move
                # the tracker off the floor. Stabilize its auxiliary pawns
                # before that legacy reset can destroy their controllers.
                self.stabilize_pedestrian_clock_pawns(base)
                return sample_init_pose(*args, **kwargs)

            base.sample_init_pose = clock_pawn_poses
        self.env = env
        return self

    def _pin_population_assets(self, base_env, categories):
        if "car" not in categories:
            return
        car_cfg = self.config.get("dynamic_agents", {}).get("car", {})
        cycle = car_cfg.get("asset_index_cycle", [0])
        try:
            car_tpl = base_env.agent_templates.get("car") or base_env.agent_configs.get("car")
            paths = car_tpl.get("asset_path")
            if not isinstance(paths, list) or not paths:
                return
            asset_index = int(cycle[0]) % len(paths)
            pinned_path = paths[asset_index]
            car_tpl["asset_path"] = pinned_path
            if "car" in base_env.agent_templates:
                base_env.agent_templates["car"]["asset_path"] = pinned_path
            if "car" in base_env.agent_configs:
                base_env.agent_configs["car"]["asset_path"] = pinned_path
            print(f"Pinned official population car asset index={asset_index}: {pinned_path}")
        except Exception as err:
            print(f"Warning: failed to pin official car asset: {err}")

    def reset(self, seed=None):
        if self.env is None:
            self.build()
        if seed is not None:
            try:
                self.env.seed(int(seed))
            except Exception:
                np.random.seed(int(seed))
        base_env = self.env.unwrapped
        if bool(getattr(base_env, "launched", False)):
            obs = self.env.reset()
        else:
            runtime_config = self.config.get("runtime", {})
            reuses_launcher_map = bool(
                runtime_config.get("reuse_launcher_map", False)
                and not runtime_config.get("defer_background_point_sampling", False)
                and getattr(base_env.ue_binary, "env_map", None)
                == getattr(base_env, "env_name", None)
            )
            with unrealcv_bootstrap_options(base_env, runtime_config):
                if reuses_launcher_map:
                    # RunUnreal.start still locks the shared INI through exact
                    # child/port readiness. Once that port binds, this fast path
                    # performs no map reload, so slow camera/world initialization
                    # can safely overlap across independent worker processes.
                    obs = self.env.reset()
                else:
                    # The legacy path calls set_map after the first port bind;
                    # retain the outer transaction because that operation can
                    # recreate the server and reread the shared INI.
                    binary_path = base_env.ue_binary.path2binary
                    with unrealcv_launch_transaction(binary_path):
                        obs = self.env.reset()
        self.base_env = self.env.unwrapped
        if self.config.get("pedestrian_only", False):
            # Freeze the otherwise uncontrolled Track pawns before changing
            # their meshes or capsule scale. Gravity during this setup can
            # invalidate parking poses or the controller's world context.
            client = self.api.client
            response = client.request("vset /action/game/pause", timeout=20)
            if str(response).strip().lower() != "ok":
                raise RuntimeError(f"pedestrian setup pause failed: {response!r}")
            paused = client.request("vget /action/game/is_paused", timeout=20)
            if str(paused).strip().lower() != "true":
                raise RuntimeError(f"pedestrian setup is not paused: {paused!r}")
        self.robot_name = self.base_env.player_list[self.base_env.tracker_id]
        self.robot_cam_id = self.base_env.cam_list[self.base_env.tracker_id]
        self.configure_robot()
        self.park_default_track_target()
        if self.config.get("pedestrian_only", False):
            # These Track pawns only supply the world clock. Prevent them from
            # falling after their collision or capsule size changes, then let
            # newly spawned pedestrians initialize with a running world.
            self.stabilize_pedestrian_clock_pawns(self.base_env)
            response = self.api.client.request("vset /action/game/resume", timeout=20)
            if str(response).strip().lower() != "ok":
                raise RuntimeError(f"pedestrian setup resume failed: {response!r}")
            paused = self.api.client.request("vget /action/game/is_paused", timeout=20)
            if str(paused).strip().lower() != "false":
                raise RuntimeError(f"pedestrian setup is still paused: {paused!r}")
        return obs

    def stabilize_pedestrian_clock_pawns(self, base):
        self.pedestrian_clock_pawns = []
        for name in base.player_list:
            commands = [
                f"vreflect {name} set CharacterMovement.GravityScale 0",
                f"vreflect {name} set CharacterMovement.Velocity (X=0,Y=0,Z=0)",
                f"vreflect {name} get CharacterMovement.GravityScale",
            ]
            responses = [base.unrealcv.client.request(command, timeout=20) for command in commands]
            value = json.loads(responses[-1])["value"]
            if float(value) != 0.0:
                raise RuntimeError(f"pedestrian clock pawn gravity is not disabled: {name} {responses!r}")
            self.pedestrian_clock_pawns.append({"actor": name, "gravity_scale": float(value)})

    @property
    def api(self):
        return self.base_env.unrealcv

    def reconnect_unrealcv(self):
        """Replace a failed UnrealCV client without restarting the episode.

        A disconnected receive thread cannot safely be reused: it may have
        exited with stale items in its request/response queues.  Replacing the
        client gives the current Unreal process a clean socket, clean message
        counters, and a fresh receive thread while preserving simulator state.
        """
        import unrealcv
        import psutil
        from rac_navbench.scripts.indoor_crowd_runtime import connect_unrealcv_with_deadline

        api = self.api
        old_client = api.client
        endpoint = old_client.endpoint
        connection_type = getattr(old_client, "type", "inet")
        deadline = time.monotonic() + UNREALCV_RECONNECT_TIMEOUT_S
        old_client.disconnect()
        # The Linux server can switch to its local Unix listener after the
        # first TCP connection closes. Never select a socket solely because
        # its familiar pathname exists: the owned UE must hold that listener.
        if (connection_type == "inet" and isinstance(endpoint, tuple)
                and endpoint[0] in ("127.0.0.1", "localhost", "0.0.0.0")):
            unix_endpoint = f"/tmp/unrealcv_{int(endpoint[1])}.socket"
            launcher = getattr(self.base_env, "ue_binary", None)
            pid = getattr(launcher, "ue_pid", None)
            discovery_deadline = min(deadline, time.monotonic() + UNREALCV_RECONNECT_ENDPOINT_WAIT_S)
            while pid is not None:
                try:
                    owned = psutil.Process(pid).net_connections(kind="unix")
                    if any(connection.laddr == unix_endpoint for connection in owned):
                        endpoint, connection_type = unix_endpoint, "unix"
                        break
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    break
                if time.monotonic() >= discovery_deadline:
                    break
                time.sleep(min(0.05, max(0.0, discovery_deadline - time.monotonic())))
        client = unrealcv.Client(endpoint, connection_type)
        client.message_handler = api.message_handler
        # Capabilities belong to this same UE process and do not require
        # another SDK probe outside the bounded connection handshake.
        for name in ("_supported_command_templates", "_command_capabilities_available",
                     "_command_capabilities_checked", "_capability_warning_emitted"):
            if hasattr(old_client, name):
                setattr(client, name, getattr(old_client, name))
        client._command_capabilities_checked = True
        try:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("UnrealCV reconnect deadline expired")
            connect_unrealcv_with_deadline(client, remaining)
        except BaseException:
            client.disconnect()
            raise
        api.client = client
        return client

    def configure_robot(self):
        if self.config.get("pedestrian_only", False):
            # This pawn supplies the clock; the lifecycle runner disables it
            # before creating pedestrians. Replacing its skeletal mesh while
            # paused can invalidate the GPU scene proxy, and no robot view is
            # consumed by this mode.
            return
        robot_cfg = self.config["robot"]
        api = self.api
        api.set_viewport(self.robot_name)
        api.set_appearance(self.robot_name, int(robot_cfg.get("appearance_id", 20)))
        try:
            api.set_interval(self.robot_name, self.base_env.interval)
        except Exception as err:
            print(f"Warning: failed to set robot move interval: {err}")
        self.base_env.agents[self.robot_name]["relative_location"] = robot_cfg["camera_offset"]
        self.base_env.agents[self.robot_name]["relative_rotation"] = robot_cfg["camera_rotation"]
        head_actions = self.base_env.agents[self.robot_name].get("head_action")
        if isinstance(head_actions, list) and head_actions:
            # Mixed actions use head index 0 on every navigation tick. Preserve
            # the configured first-person pitch instead of resetting it to zero.
            head_actions[0] = list(robot_cfg["camera_rotation"])
        api.set_cam(self.robot_name, robot_cfg["camera_offset"], robot_cfg["camera_rotation"])
        self.configure_rvo_avoidance(self.robot_name, "robot")

    def configure_rvo_avoidance(self, actor_name, actor_kind):
        cfg = self.config.get("rvo_avoidance", {})
        mode = str(cfg.get("mode", "unchanged")).lower()
        if mode == "unchanged":
            return None
        scope = str(cfg.get("scope", "all")).lower()
        applies = scope == "all" or (scope == "robot" and actor_kind == "robot") or (
            scope == "actors" and actor_kind != "robot"
        )
        if not applies:
            return None
        state = 0 if mode == "disable" else 1
        event = {
            "event": "rvo_avoidance_config",
            "actor": actor_name,
            "actor_kind": actor_kind,
            "mode": mode,
            "scope": scope,
            "state": state,
            "command": f"vbp {actor_name} set_rvoAvoidance {state}",
            "response": None,
            "error": None,
        }
        try:
            event["response"] = self.api.client.request(event["command"], -1)
            print(
                f"RVO avoidance {mode} actor={actor_name} kind={actor_kind} "
                f"response={event['response']}"
            )
        except Exception as err:
            event["error"] = str(err)
            print(f"Warning: failed to configure RVO avoidance for {actor_name}: {err}")
        self.rvo_avoidance_events.append(event)
        return event

    def park_default_track_target(self):
        robot_cfg = self.config.get("robot", {})
        if not robot_cfg.get("park_default_track_target", True):
            return
        target_id = getattr(self.base_env, "target_id", None)
        tracker_id = getattr(self.base_env, "tracker_id", None)
        if target_id is None or target_id == tracker_id:
            return
        if target_id >= len(self.base_env.player_list):
            return
        target_name = self.base_env.player_list[target_id]
        target_type = self.base_env.agents.get(target_name, {}).get("agent_type")
        if target_type != "player":
            print(f"Keeping default Track target {target_name} active because it is agent_type={target_type}")
            return
        strategy = str(robot_cfg.get("track_target_parking_strategy", "preserve_spawn_pose"))
        source_location = self._validated_target_location(
            self.api.get_obj_location(target_name),
            target_name,
            "source",
        )
        configured_location = [
            float(v) for v in robot_cfg.get("track_target_parking_location", source_location)[:3]
        ]
        if strategy == "preserve_spawn_pose":
            location = source_location
        elif strategy == "configured_location":
            location = self._validated_target_location(configured_location, target_name, "configured")
        else:
            raise ValueError(f"unsupported track_target_parking_strategy={strategy!r}")
        scale = [float(v) for v in robot_cfg.get("track_target_parking_scale", [0.01, 0.01, 0.01])[:3]]
        try:
            self.api.set_obj_scale(target_name, scale)
            self.api.set_obj_location(target_name, location)
            self.api.set_phy(target_name, 0)
            verified_location = self._validated_target_location(
                self.api.get_obj_location(target_name),
                target_name,
                "verified",
            )
            error_cm = float(np.linalg.norm(np.asarray(verified_location) - np.asarray(location)))
            if error_cm > 5.0:
                raise RuntimeError(
                    f"default Track target parking verification failed for {target_name}: "
                    f"requested={location} verified={verified_location} error_cm={error_cm:.3f}"
                )
            self.default_track_target_parking = {
                "target_id": int(target_id),
                "tracker_id": int(tracker_id),
                "target_name": target_name,
                "strategy": strategy,
                "source_location": source_location,
                "configured_location": configured_location,
                "applied_location": location,
                "verified_location": verified_location,
                "verification_error_cm": error_cm,
                "scale": scale,
                "physics_state": 0,
                "queryable": True,
            }
            print(
                f"Parked default Track target {target_name} strategy={strategy} "
                f"at {verified_location} scale={scale} queryable=True"
            )
        except Exception as err:
            raise RuntimeError(f"failed to park default Track target {target_name}: {err}") from err

    @staticmethod
    def _validated_target_location(location, target_name, stage):
        if not isinstance(location, (list, tuple, np.ndarray)) or len(location) < 3:
            raise RuntimeError(
                f"default Track target {target_name} returned invalid {stage} location: {location!r}"
            )
        xyz = [float(value) for value in location[:3]]
        if not np.isfinite(xyz).all():
            raise RuntimeError(
                f"default Track target {target_name} returned non-finite {stage} location: {xyz!r}"
            )
        return xyz

    def step(self, robot_action):
        actions = [None for _ in self.base_env.player_list]
        actions[self.base_env.tracker_id] = robot_action
        return self.env.step(actions)

    def pose_step(self, actor_poses=None, *, include_robot=True):
        """Advance a lifecycle-only frame without Track observations/metrics.

        The generic Track ``step`` path always asks UnrealCV for camera data
        and then runs ``check_visibility`` for the Track reward.  Dynamic
        lifecycle validation needs neither.  This method applies optional
        kinematic actor transforms and performs one ordered UnrealCV batch
        containing only object transforms, returning the same pose shape used
        by ``DynamicAgentSpawner``.

        ``actor_poses`` maps object names to ``(x, y, z, yaw)``.  Transform
        commands are sent asynchronously in the same batch as the subsequent
        pose reads, so callers get a coherent low-overhead snapshot without
        per-actor synchronous RPCs.
        """
        if self.base_env is None:
            raise RuntimeError("pose_step requires a reset environment")
        api = self.api
        actor_poses = actor_poses or {}
        names = []
        if include_robot and self.robot_name:
            names.append(self.robot_name)
        names.extend(str(name) for name in actor_poses if str(name) not in names)
        commands = []
        decoders = []
        for name, pose in actor_poses.items():
            values = [float(value) for value in pose[:4]]
            if len(values) < 4:
                raise ValueError(f"pose for {name!r} must contain x, y, z and yaw")
            x, y, z, yaw = values
            commands.extend([
                f"vset /object/{name}/location {x} {y} {z}",
                f"vset /object/{name}/rotation 0.0 {yaw} 0.0",
            ])
            decoders.extend([lambda value: value, lambda value: value])
        for name in names:
            commands.extend([
                api.get_obj_location(name, return_cmd=True),
                api.get_obj_rotation(name, return_cmd=True),
            ])
            decoders.extend([api.decoder.string2floats, api.decoder.string2floats])
        if not commands:
            return {}
        responses = api.batch_cmd(commands, decoders)
        offset = 2 * len(actor_poses)
        poses = {}
        for index, name in enumerate(names):
            pose = list(responses[offset + 2 * index]) + list(responses[offset + 2 * index + 1])
            poses[name] = pose
        return poses

    def population_agents_by_type(self, agent_type):
        matches = []
        if self.base_env is None:
            return matches
        for idx, name in enumerate(self.base_env.player_list):
            if self.base_env.agents.get(name, {}).get("agent_type") == agent_type:
                matches.append((idx, name))
        return matches

    def set_robot_pose(self, location, yaw=None):
        loc = [float(v) for v in location[:3]]
        self.api.set_obj_location(self.robot_name, loc)
        if yaw is not None:
            self.api.set_obj_rotation(self.robot_name, [0.0, float(yaw), 0.0])
        time.sleep(0.05)

    def get_robot_pose(self):
        return self.api.get_obj_pose(self.robot_name)

    def get_actor_pose(self, name):
        return self.api.get_obj_pose(name)

    def close(self):
        env = self.env
        self.env = None
        if env is not None:
            base_env = getattr(env, "unwrapped", None)
            try:
                env.close()
            finally:
                # Upstream only closes the launcher after ``launched=True``.
                # A failed handshake leaves that flag false even though the UE
                # child is alive, so always reap any remaining child here.
                launcher = getattr(base_env, "ue_binary", None)
                process = getattr(launcher, "env", None)
                if process is not None and process.poll() is None:
                    try:
                        launcher.close()
                    except (AttributeError, OSError, ProcessLookupError):
                        pass
                self.base_env = None
                self.robot_name = None
                self.robot_cam_id = None
