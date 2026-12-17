"""Bridge a public Policy to the existing evaluator without exposing evaluator data."""
import importlib
import inspect
import json
import math
import time
from copy import deepcopy
from pathlib import Path
import numpy as np

from .policy_sdk import ActionSpec, ObservationSpec, VelocityAction, TrajectoryAction, make_observation, to_unreal_action, measured_velocity, LEGACY_OBSERVATION_PROTOCOL
from .result_integrity import file_sha256, object_sha256
from .baseline_contracts import UNREAL_CHARACTER_TURN_RATE_DEG_S
from .policy_call_log import PolicyCallLog
from .metrics import VERSION as RELEASE_METRICS


def policy_factory(entrypoint):
    module, separator, name = entrypoint.partition(":")
    if not separator or not module or not name or "." in name:
        raise ValueError("--policy must be importable.module:factory")
    factory = getattr(importlib.import_module(module), name)
    if not callable(factory):
        raise ValueError("policy factory must be callable")
    return factory


def policy_config(args):
    path = getattr(args, "policy_config", None)
    config = json.loads(Path(path).read_text(encoding="utf-8")) if path else {}
    if not isinstance(config, dict):
        raise ValueError("--policy-config must contain a JSON object")
    protocol = config.get("observation_protocol", LEGACY_OBSERVATION_PROTOCOL)
    if protocol != LEGACY_OBSERVATION_PROTOCOL:
        raise ValueError("observation_protocol is unavailable in the public evaluation runtime")
    return config


def trajectory_mode(args, config):
    mode = getattr(args, 'trajectory_controller', 'official')
    if mode not in ('official', 'shared_mpc_v1'):
        raise ValueError('unsupported public trajectory controller')
    if config.get('trajectory_controller', 'official') != mode:
        raise ValueError('public trajectory controller must match the explicitly bound policy config')
    return mode


def adapter_identity(args):
    from rac_harness._runtime.unrealzoo.embodiment import embodiment_profile
    factory = policy_factory(args.policy)
    source = inspect.getsourcefile(factory)
    if not source or not Path(source).is_file():
        raise ValueError("policy factory must have a readable source file")
    profile = embodiment_profile(args.robot_type)
    checkpoint = getattr(args, "checkpoint", None)
    if checkpoint is not None and not Path(checkpoint).is_file():
        raise FileNotFoundError(checkpoint)
    config = policy_config(args)
    mode = trajectory_mode(args, config)
    args._bound_policy_config = deepcopy(config)
    args._bound_policy_factory = factory
    # Include additional implementation files declared by the method. A factory
    # hash alone cannot identify an imported model or controller implementation.
    code = {str(Path(source).resolve()): file_sha256(source)}
    for path in getattr(args, "policy_code", None) or []:
        code[str(Path(path).resolve())] = file_sha256(path)
    return dict(method=args.method, proxy_robot_type=args.robot_type,
        camera_profile="unrealzoo_embodiment_profile_v1",
        unreal_physical_agent="shared UnrealZoo Track action player",
        unreal_visual_appearance={"appearance_id": int(profile.appearance_id),
                                  "asset_family": profile.appearance_family},
        adapter_sha256=file_sha256(__file__),
        checkpoint_sha256=file_sha256(checkpoint) if checkpoint else None,
        policy_definition={"entrypoint": args.policy, "code": code,
                           "config": config, "config_sha256": object_sha256(config)},
        goal_contract="[forward,left] meters", policy_state_inputs={},
        observation_contract=LEGACY_OBSERVATION_PROTOCOL,
        planning_interval_steps=1,
        planning_schedule="public_policy_every_control_step",
        observation_protocol=config.get("observation_protocol", LEGACY_OBSERVATION_PROTOCOL),
        navigation_anchor_source="actual_physical_robot_pose",
        initial_controller_state="reset; actual initial pose odometry at simulation time zero",
        sensor_geometry_source="embodiment profile",
        observation_dt_s=float(config.get("observation_dt_s", .1)),
        comparison_mode="public_policy",
        execution_rejection_response=None,
        trajectory_controller=mode,
        policy_action_type='trajectory_plan' if mode == 'shared_mpc_v1' else 'velocity')


def validate_server(args):
    # In-process policies may themselves connect to a service in their factory.
    policy_factory(args.policy)
    trajectory_mode(args, policy_config(args))
    return {"transport": "in_process_public_policy", "seed": int(args.seed)}


class PolicyController:
    wants_rgb_context = True
    uses_gym_observations = False

    def __init__(self, config, episode, args, trace_path):
        robot = config["robot"]
        self.spec = ObservationSpec(horizontal_fov_deg=float(robot.get("horizontal_fov_deg", 90.0)),
            camera_offset_cm=tuple(robot.get("camera_offset", (0, 0, 0))),
            camera_rotation_deg=tuple(robot.get("camera_rotation", (0, 0, 0))))
        keyboard = config["keyboard_control"]
        self.action_spec = ActionSpec(.1, float(keyboard.get("movement_speed", 100.0)) / 100.0,
                                     math.radians(math.radians(float(keyboard.get("turn_speed", 30.0))) * UNREAL_CHARACTER_TURN_RATE_DEG_S))
        self.goal = list(episode["robot"]["goal"])
        self.seed = int(episode.get("episode_seed", 0))
        self.args = args
        self.factory = getattr(args, "_bound_policy_factory", None) or policy_factory(args.policy)
        self.config = deepcopy(getattr(args, "_bound_policy_config", None)
                               if hasattr(args, "_bound_policy_config") else policy_config(args))
        self.trajectory_controller = trajectory_mode(args, self.config)
        self.tracker = None
        if self.trajectory_controller == 'shared_mpc_v1':
            from .shared_trajectory_control import SharedControlConfig, SharedTrajectoryTracker
            # Keep the public MPC identity and actuator limits identical to the
            # built-in trajectory baselines; never silently clip its output.
            control_config = SharedControlConfig()
            if (self.action_spec.max_linear_mps < control_config.max_linear_speed_m_s - 1e-9
                    or self.action_spec.max_angular_rps < control_config.max_angular_speed_rad_s - 1e-9):
                raise ValueError('actuator limits do not support the bound shared MPC configuration')
            self.tracker = SharedTrajectoryTracker(control_config)
        self.checkpoint = str(args.checkpoint) if args.checkpoint else None
        self.trace_path, self.trace, self.policy = Path(trace_path), None, None
        self.call_log = (PolicyCallLog(self.trace_path.parent/'policy_calls.jsonl')
                         if getattr(args, 'metric_contract_version', None) == RELEASE_METRICS else None)
        self.action = VelocityAction(0.0, 0.0)
        self._previous_pose = None
        self._previous_time = None
        self._context_time = None
        self.observation_dt_s = .1

    def start(self):
        self.policy = getattr(self.args, "_policy_instance", None)
        if self.policy is None:
            self.policy = self.factory(config=self.config, checkpoint=self.checkpoint)
            self.args._policy_instance = self.policy
        from dataclasses import replace
        self.observation_dt_s = float(getattr(self.policy, "observation_dt_s", .1))
        if self.observation_dt_s not in (.05, .1):
            raise ValueError("public policies currently support .05 or .1 s observations")
        if self.observation_dt_s < .1 and not callable(getattr(self.policy, "observe", None)):
            raise ValueError("substep observations require policy.observe")
        if not math.isclose(float(self.config.get("observation_dt_s", .1)), self.observation_dt_s):
            raise ValueError("policy observation interval must be explicitly bound in policy config")
        self.spec = replace(self.spec, observation_dt_s=self.observation_dt_s)
        self._previous_pose = self._previous_time = self._context_time = None
        self.action = VelocityAction(0., 0.)
        if self.tracker is not None:
            self.tracker.reset()
        self.policy.reset(self.spec, self.action_spec, seed=self.seed)
        bind_calls = getattr(self.policy, 'bind_policy_call_log', None)
        if self.call_log is not None and callable(bind_calls):
            bind_calls(self.call_log)
        self._control_pose = None
        bind = getattr(self.policy, "bind_shared_controller", None)
        if self.tracker is not None and callable(bind):
            bind(self.tracker, snapshot=lambda observation: self.tracker.snapshot_in_anchor(self._control_pose))
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        self.trace = self.trace_path.open("w", encoding="utf-8")

    def stop(self):
        if self.trace is not None:
            self.trace.close()
            self.trace = None

    def set_initial_pose(self, pose):
        self._previous_pose, self._previous_time = list(pose), 0.

    def set_observation_time(self, timestamp):
        self._context_time = float(timestamp)

    def _observation(self, depth_cm, pose, step, rgb, timestamp):
        ego = (np.zeros(2, np.float32) if self._previous_pose is None else
               measured_velocity(self._previous_pose, pose, timestamp-self._previous_time))
        obs = make_observation(rgb, depth_cm, pose, self.goal, public_step=int(step)+1,
                               spec=self.spec, sim_time_s=timestamp, measured_ego_vw=ego)
        self._previous_pose, self._previous_time = list(pose), timestamp
        return obs

    def observe_context(self, depth_cm, robot_pose_cm, step, *, rgb_bgr, sim_time_s):
        obs = self._observation(depth_cm, robot_pose_cm, step, rgb_bgr, float(sim_time_s))
        self.policy.observe(obs)
        self.trace.write(json.dumps({"event": "intermediate_policy_observation",
            "public_step": obs.public_step, "sim_time_s": obs.sim_time_s,
            "measured_ego_vw": obs.measured_ego_vw.tolist()})+"\n")

    def _policy_act(self, obs, ready_ns):
        if self.call_log is None:
            return self.policy.act(obs)
        with self.call_log.call(obs.public_step, observation_ready_ns=ready_ns, sim_time_s=obs.sim_time_s,
                role=getattr(self.policy, 'component_role', 'policy'),
                supports_token_usage=getattr(self.policy, 'supports_token_usage', False)) as call:
            prediction = self.policy.act(obs)
            call['response_received_ns'] = time.perf_counter_ns()
            call['raw_output'] = prediction
            call['usage'] = getattr(self.policy, 'last_usage', None)
            if self.tracker is not None:
                if not isinstance(prediction, TrajectoryAction):
                    raise ValueError('shared MPC public policies must return TrajectoryAction')
            else:
                to_unreal_action(prediction, self.action_spec)
            return prediction

    def update_context(self, depth_cm, robot_pose_cm, _agent_states, step, rgb_bgr=None):
        observation_ready_ns = time.perf_counter_ns()
        timestamp = (int(step)+1)*.1 if self._context_time is None else self._context_time
        self._context_time = None
        obs = self._observation(depth_cm, robot_pose_cm, step, rgb_bgr, timestamp)
        self._control_pose = list(robot_pose_cm)
        policy_started = time.perf_counter()
        prediction = self._policy_act(obs, observation_ready_ns)
        policy_s = time.perf_counter() - policy_started
        trajectory_record = {}
        if self.tracker is not None:
            installed = None
            if prediction is not None:
                if not isinstance(prediction, TrajectoryAction):
                    raise ValueError('shared MPC public policies must return TrajectoryAction')
                installed = prediction.plan
                self.tracker.install(installed, robot_pose_cm, robot_pose_cm, step,
                    request_time_s=timestamp, installed_time_s=timestamp)
            v, w = self.tracker.control(robot_pose_cm, step, sim_time_s=timestamp,
                                       measured_velocity=obs.measured_ego_vw)
            action = VelocityAction(float(v), float(w))
            trajectory_record = {'robot_pose_cm': np.asarray(robot_pose_cm).tolist(),
                'trajectory_plan': None if installed is None else installed.to_dict(),
                'trajectory_controller': self.trajectory_controller,
                'trajectory_control': deepcopy(self.tracker.debug)}
        else:
            if not isinstance(prediction, VelocityAction):
                raise ValueError('official public control requires VelocityAction; use shared MPC for trajectories')
            action = prediction
        applied = to_unreal_action(action, self.action_spec)
        self.action = action
        self.trace.write(json.dumps({"public_step": obs.public_step, "sim_time_s": obs.sim_time_s,
            "goal_forward_left_m": obs.goal_forward_left_m.tolist(),
            "measured_ego_vw": obs.measured_ego_vw.tolist(),
            "linear_mps": float(action.linear_mps), "angular_rps": float(action.angular_rps),
            "applied_action": applied, "policy_act_s": policy_s, **trajectory_record}) + "\n")
        self.trace.flush()

    def get_action(self, _last_obs):
        return to_unreal_action(self.action, self.action_spec)

    def get_action_source(self):
        return "public_policy"

    def get_debug_info(self):
        return {"status": "public_policy", "control_dt_s": .1, "planning_interval_steps": 1,
                "observation_dt_s": self.observation_dt_s,
                "trajectory_controller": self.trajectory_controller}

    def should_quit(self):
        return False

    def should_reset(self):
        return False

    def handle_cv2_key(self, _key):
        pass


def build_controller(config, episode, args, trace_path):
    return PolicyController(config, episode, args, trace_path)


def close_policy(args):
    policy = getattr(args, "_policy_instance", None)
    args._policy_instance = None
    if policy is not None and callable(getattr(policy, "close", None)):
        policy.close()
