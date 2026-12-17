"""Shared spatial/timed tracking for the measured UnrealZoo Character bridge.

No simulator calls, map geometry, endpoint goal, or crowd state enter the
tracker. Spatial paths and explicit timed states stay in the request frame.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import threading
import time
from .policy_call_log import PolicyCallLog
from .metrics import VERSION as RELEASE_METRICS

import numpy as np

from .baseline_contracts import (
    BENCHMARK_MAX_LINEAR_SPEED_MPS, BENCHMARK_MAX_ANGULAR_SPEED_RPS,
    array_sha256, depth_cm_to_full_m, goal_world_to_forward_left,
    unreal_render_intrinsic, yaw_rate_to_unreal_turn_input,
)


@dataclass(frozen=True)
class SharedControlConfig:
    horizon_steps: int = 20
    dt_s: float = 0.1
    replan_steps: int = 5
    planning_delay_steps: int = 1
    max_linear_acceleration_m_s2: float = 1.0
    max_angular_acceleration_rad_s2: float = 1.5
    max_linear_speed_m_s: float = BENCHMARK_MAX_LINEAR_SPEED_MPS
    max_angular_speed_rad_s: float = BENCHMARK_MAX_ANGULAR_SPEED_RPS
    desired_speed_m_s: float = BENCHMARK_MAX_LINEAR_SPEED_MPS
    heading_weight: float = 1.0
    position_weight: float = 10.0
    control_weight: float = 0.05
    allow_reverse: bool = True

    def __post_init__(self):
        if any(type(v) is not int for v in (self.horizon_steps, self.replan_steps, self.planning_delay_steps)) or self.horizon_steps < 2 or self.replan_steps < 1:
            raise ValueError('invalid shared control horizon/cadence')
        if not 1 <= self.planning_delay_steps < self.replan_steps:
            raise ValueError('planning delay must be shorter than the observation cadence')
        if not math.isclose(self.dt_s, 0.1):
            raise ValueError('shared controller requires the 0.1 s UE clock')
        if type(self.allow_reverse) is not bool:
            raise ValueError('allow_reverse must be an explicit boolean')
        if any(not math.isfinite(v) or v <= 0 for key, v in asdict(self).items()
               if key != 'allow_reverse'):
            raise ValueError('shared controller parameters must be finite and positive')


def _control_bounds(config):
    upper = np.array([config.max_linear_speed_m_s, config.max_angular_speed_rad_s])
    lower = -upper
    if not config.allow_reverse:
        lower[0] = 0.
    return lower, upper


def _solver_signature(config):
    # Reverse permission changes generated all-stage bounds and must select a
    # separate native solver, independently of per-tick acceleration limits.
    settings = {k: v for k, v in asdict(config).items()
                if k not in ('planning_delay_steps', 'max_angular_acceleration_rad_s2', 'max_linear_acceleration_m_s2')}
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:12]


def shared_controller_identity():
    return {
        'trajectory_controller': 'shared_mpc_v1',
        'trajectory_controller_config': asdict(SharedControlConfig()),
        'planning_schedule': 'fixed_simulation_cadence_5_steps_one_tick_install_v2',
        'mpc_contract': 'shared Acados N20 dt0.1; measured-pose feedback each tick; first control only',
        'baseline_controller_modified_from_released_execution': True,
        'controller_modification': 'shared request-anchored spatial/timed tracker; identical issued-command linear/angular acceleration bounds',
        'terminal_control_contract': {'mode': 'benchmark_success_region_only'},
        'controller_policy_inputs': ['selected_trajectory', 'request_pose', 'current_pose', 'actual_initial_or_pose_derived_velocity'],
        'controller_extra_ue_requests_per_step': 0,
    }


def _pose(pose_cm):
    p = np.asarray(pose_cm, dtype=np.float64)
    if p.shape != (6,) or not np.isfinite(p).all():
        raise ValueError('robot pose must contain six finite values')
    # Unreal XY is left handed; yaw is right positive.
    angle = math.radians(p[4])
    basis = np.array([[math.cos(angle), math.sin(angle)],
                      [math.sin(angle), -math.cos(angle)]])
    return p[:2] / 100., basis


class _AcadosSolver:
    """One cached solver per process/config; tracking history stays per tracker."""
    def __init__(self, config):
        import casadi as ca
        import acados_template
        from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver
        import ctypes
        import fcntl
        import inspect

        self.config = config
        self.lock = threading.Lock()
        source = Path(os.environ.get('ACADOS_SOURCE_DIR',
            str(Path(acados_template.__file__).resolve().parents[3])))
        os.environ.setdefault('ACADOS_SOURCE_DIR', str(source))
        self.libraries = [ctypes.CDLL(str(source / 'lib' / name), mode=ctypes.RTLD_GLOBAL)
            for name in ('libblasfeo.so', 'libhpipm.so', 'libqpOASES_e.so', 'libacados.so')
            if (source / 'lib' / name).is_file()]
        # Scheduling and stage-zero bounds do not change generated dynamics.
        signature = _solver_signature(config)
        name = 'benchmark_shared_unicycle_v1_' + signature
        model = AcadosModel()
        model.name = name
        model.x = ca.SX.sym('x', 3)
        model.u = ca.SX.sym('u', 2)
        model.xdot = ca.SX.sym('xdot', 3)
        model.p = []
        model.f_expl_expr = ca.vertcat(model.u[0]*ca.cos(model.x[2]),
            model.u[0]*ca.sin(model.x[2]), model.u[1])
        model.f_impl_expr = model.xdot - model.f_expl_expr
        ocp = AcadosOcp()
        ocp.model = model
        ocp.name = name
        options = ocp.solver_options
        if hasattr(options, 'N_horizon'):
            options.N_horizon = config.horizon_steps
        else:
            ocp.dims.N = config.horizon_steps
        options.tf = config.dt_s * config.horizon_steps
        options.nlp_solver_type = 'SQP_RTI'
        options.qp_solver = 'PARTIAL_CONDENSING_HPIPM'
        options.hessian_approx = 'GAUSS_NEWTON'
        options.integrator_type = 'ERK'
        options.print_level = 0
        ocp.cost.cost_type = ocp.cost.cost_type_e = 'LINEAR_LS'
        q = np.diag([config.position_weight, config.position_weight, config.heading_weight])
        ocp.cost.W = np.diag([config.position_weight, config.position_weight, config.heading_weight,
                             config.control_weight, config.control_weight])
        ocp.cost.W_e = q
        ocp.cost.Vx = np.vstack((np.eye(3), np.zeros((2, 3))))
        ocp.cost.Vu = np.vstack((np.zeros((3, 2)), np.eye(2)))
        ocp.cost.Vx_e = np.eye(3)
        ocp.cost.yref = np.zeros(5)
        ocp.cost.yref_e = np.zeros(3)
        ocp.constraints.x0 = np.zeros(3)
        lower, upper = _control_bounds(config)
        ocp.constraints.lbu = lower
        ocp.constraints.ubu = upper
        ocp.constraints.idxbu = np.arange(2)
        directory = Path(os.environ.get('BENCHMARK_MPC_CACHE',
            str(Path.home() / '.cache' / 'socialnav' / 'shared_mpc'))) / name
        directory.mkdir(parents=True, exist_ok=True)
        code = getattr(ocp, 'code_gen_options', getattr(ocp, 'code_gen_opts', None))
        if code is None:
            ocp.code_export_directory = str(directory)
        else:
            code.code_export_directory = str(directory)
        json_file = directory / (name + '.json')
        with (directory / 'build.lock').open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            reused = json_file.is_file() and (directory / ('libacados_ocp_solver_' + name + '.so')).is_file()
            kwargs = dict(json_file=str(json_file), generate=not reused, build=not reused, verbose=False)
            if 'check_reuse_possible' in inspect.signature(AcadosOcpSolver.__init__).parameters:
                kwargs['check_reuse_possible'] = False
            self.solver = AcadosOcpSolver(ocp, **kwargs)
        self.codegen_reused = reused

    def solve(self, reference_states, initial_state, warm_controls=None, warm_states=None,
              *, reference_controls=None, first_control_bounds=None):
        started = time.perf_counter()
        n = self.config.horizon_steps
        with self.lock:
            solver = self.solver
            # Full explicit guesses prevent previous episodes leaking through a
            # cached native solver, while preserving each tracker's warm state.
            states = np.repeat(initial_state[None], n+1, axis=0) if warm_states is None else warm_states
            controls = np.zeros((n, 2)) if warm_controls is None else warm_controls
            control_ref = np.zeros((n, 2)) if reference_controls is None else reference_controls
            global_lower, global_upper = _control_bounds(self.config)
            # Only stage0 receives temporary bounds; restore it on every solve
            # so a cached native solver cannot leak a timed hold into space paths.
            if first_control_bounds is None:
                lower, upper = global_lower, global_upper
            else:
                requested_lower, requested_upper = (np.asarray(value, float) for value in first_control_bounds)
                if (requested_lower.shape != (2,) or requested_upper.shape != (2,)
                        or not np.isfinite(np.r_[requested_lower, requested_upper]).all()):
                    raise ValueError('first-control bounds must be finite two-vectors')
                lower, upper = np.maximum(global_lower, requested_lower), np.minimum(global_upper, requested_upper)
                if np.any(lower > upper):
                    raise ValueError('first-control bounds conflict with global control limits')
            solver.constraints_set(0, 'lbu', lower)
            solver.constraints_set(0, 'ubu', upper)
            for i in range(n):
                solver.set(i, 'x', states[i])
                solver.set(i, 'u', controls[i])
                solver.set(i, 'yref', np.r_[reference_states[i], control_ref[i]])
            solver.set(n, 'x', states[n])
            solver.set(n, 'yref', reference_states[n])
            solver.set(0, 'lbx', initial_state)
            solver.set(0, 'ubx', initial_state)
            status = solver.solve()
            result = {'controls': np.asarray([solver.get(i, 'u') for i in range(n)]),
                'states': np.asarray([solver.get(i, 'x') for i in range(n+1)]),
                'status': int(status), 'solve_time_s': time.perf_counter()-started}
        return result


@lru_cache(maxsize=4)
def _solver_for(config):
    return _AcadosSolver(config)


class SharedTrajectoryTracker:
    def __init__(self, config=None, solver=None):
        self.config = config or SharedControlConfig()
        self.solver = solver
        self.reset()

    def initialize(self):
        if self.solver is None:
            self.solver = _solver_for(self.config)

    def reset(self):
        self.world_path = None
        self.arc = None
        self.progress = 0.
        self.segment = 0
        self.path_direction = 1.
        self.initial_tangent_arc = 0.
        self.initial_tangent = None
        self.previous_angular_control = 0.
        self.previous_linear_control = 0.
        self.control_history_initialized = False
        self._feedback_pose = self._feedback_step = None
        self.last_pose = None
        self.warm_controls = self.warm_world_states = None
        self.timed_plan = None
        self.spatial_plan = None
        self.request_time_s = self.installed_time_s = self.last_control_time_s = None
        self._timed_times = self._timed_world_xy = self._timed_world_yaw = self._timed_controls = None
        self.debug = {'progress_m': 0., 'reference_world_xy_m': [], 'world_path_xy_m': [],
                      'solver_solve_s': 0., 'plan_install_s': 0., 'solve_count': 0}

    def feedback_velocity(self, pose_cm, step, measured_velocity=None):
        """Same actual feedback for spatial/timed control; no extra UE queries."""
        pose = np.asarray(pose_cm, float)
        if measured_velocity is not None:
            velocity = np.asarray(measured_velocity, float)
            if velocity.shape != (2,) or not np.isfinite(velocity).all():
                raise ValueError('measured velocity must be finite [v,w]')
        elif self._feedback_pose is not None and step > self._feedback_step:
            duration = (step-self._feedback_step)*self.config.dt_s
            current, basis = _pose(pose)
            previous, _ = _pose(self._feedback_pose)
            yaw = math.radians(self._feedback_pose[4]-pose[4])
            velocity = np.array([((current-previous) @ basis)[0]/duration,
                                 math.atan2(math.sin(yaw), math.cos(yaw))/duration])
        else:
            velocity = np.array([self.previous_linear_control, self.previous_angular_control])
        if not self.control_history_initialized and measured_velocity is not None:
            lower, upper = _control_bounds(self.config)
            self.previous_linear_control, self.previous_angular_control = np.clip(velocity, lower, upper).tolist()
        self.control_history_initialized = True
        self._feedback_pose, self._feedback_step = pose.copy(), int(step)
        self._feedback_velocity = velocity.copy()
        return velocity

    def _acceleration_bounds(self, velocity):
        global_lower, global_upper = _control_bounds(self.config)
        change = self.config.dt_s*np.array([self.config.max_linear_acceleration_m_s2,
                                           self.config.max_angular_acceleration_rad_s2])
        # Outside actuator limits, a command cannot simultaneously preserve a
        # measured acceleration envelope. Issue bounded braking and record this
        # limitation rather than claiming actual dynamics have been verified.
        self.debug['feedback_outside_speed_limits'] = bool(np.any(velocity < global_lower-1e-8) or
                                                         np.any(velocity > global_upper+1e-8))
        center = np.clip(velocity, global_lower, global_upper)
        lower, upper = np.maximum(global_lower, center-change), np.minimum(global_upper, center+change)
        return lower, upper

    def invalidate_plan(self):
        """Discard both references and warm starts after a rejected proposal."""
        self.timed_plan = self.spatial_plan = self.world_path = self.arc = None
        self.warm_controls = self.warm_world_states = None

    def brake(self, current_pose_cm, step=0, *, measured_velocity=None):
        self.invalidate_plan()
        velocity = self.feedback_velocity(current_pose_cm, step, measured_velocity)
        lower, upper = self._acceleration_bounds(velocity)
        measured_target = np.clip(np.zeros(2), lower, upper)
        actual_overspeed = self.debug['feedback_outside_speed_limits']
        # Feedback determines the braking target, but slew limits constrain
        # consecutive issued commands, just as they do for the MPC first step.
        previous_command = np.array([self.previous_linear_control,
                                     self.previous_angular_control])
        lower, upper = self._acceleration_bounds(previous_command)
        action = np.clip(measured_target, lower, upper)
        self.debug['feedback_outside_speed_limits'] = actual_overspeed
        self.previous_linear_control, self.previous_angular_control = action.tolist()
        self.debug.update(status='emergency_braking_unverified', measured_velocity_vw=velocity.tolist(),
                          control_step=int(step), control_v_w=action.tolist(), actual_execution_verified=False)
        return action

    def restore_control_history(self, snapshot):
        """Restore issued-command history independently of measured motion."""
        command = np.array([snapshot['previous_linear_control'], snapshot['previous_angular_control']], float)
        lower, upper = _control_bounds(self.config)
        if not np.isfinite(command).all() or np.any(command<lower-1e-8) or np.any(command>upper+1e-8):
            raise ValueError('restored issued control must be finite and within shared limits')
        if type(snapshot.get('control_history_initialized')) is not bool:
            raise ValueError('restored controller history requires explicit initialized status')
        self.previous_linear_control, self.previous_angular_control = np.clip(command, lower, upper).tolist()
        self.control_history_initialized = snapshot['control_history_initialized']

    def snapshot_in_anchor(self, pose_cm):
        anchor, basis = _pose(pose_cm)
        states = None
        if self.warm_world_states is not None:
            states = self.warm_world_states.copy()
            states[:, :2] = (states[:, :2]-anchor) @ basis
            states[:, 2] += math.radians(pose_cm[4])
        return dict(frame='observation_anchor', control_history_initialized=self.control_history_initialized,
                    previous_linear_control=self.previous_linear_control,
                    previous_angular_control=self.previous_angular_control,
                    warm_controls=None if self.warm_controls is None else self.warm_controls.copy(),
                    warm_world_states=states)

    def _project(self, xy, allowance):
        # Progress can only advance over locally reachable arclength. A distant
        # future crossing/parallel segment cannot win a global nearest search.
        upper = min(self.arc[-1], self.progress + allowance)
        indices = np.arange(self.segment, len(self.arc)-1)
        indices = indices[self.arc[indices] <= upper + 1e-8]
        if not len(indices):
            return
        starts = self.world_path[indices]
        vectors = self.world_path[indices+1] - starts
        lengths = self.arc[indices+1] - self.arc[indices]
        t = np.sum((xy-starts)*vectors, axis=1) / (lengths*lengths)
        t = np.clip(t, np.maximum(0., (self.progress-self.arc[indices])/lengths),
                    np.minimum(1., (upper-self.arc[indices])/lengths))
        candidates = starts + vectors*t[:, None]
        i = int(np.argmin(np.linalg.norm(candidates-xy, axis=1)))
        self.progress = float(self.arc[indices[i]] + t[i]*lengths[i])
        self.segment = int(indices[i])

    def install(self, selected, request_pose_cm, installed_pose_cm, step=0, *,
                request_time_s=None, installed_time_s=None):
        started = time.perf_counter()
        from .trajectory_plan import TrajectoryPlan
        if isinstance(selected, TrajectoryPlan) and selected.is_timed:
            self._install_timed(selected, request_pose_cm, installed_pose_cm, step,
                                request_time_s, installed_time_s, started)
            return
        path = np.asarray(selected.xy_m if isinstance(selected, TrajectoryPlan) else selected,
                          dtype=np.float64)
        if path.shape == (1, 24, 3):
            path = path[0]
        if path.ndim != 2 or path.shape[0] < 1 or path.shape[1] not in (2, 3) or not np.isfinite(path).all():
            raise ValueError('selected trajectory must be finite spatial [N,2] or [N,3]')
        anchor, basis = _pose(request_pose_cm)
        current, _ = _pose(installed_pose_cm)
        local = np.vstack((np.zeros((1, 2)), path[:, :2]))
        local = local[np.r_[True, np.linalg.norm(np.diff(local, axis=0), axis=1) > 1e-8]]
        self.world_path = anchor + local @ basis.T
        self.arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(self.world_path, axis=0), axis=1))]
        # The appended anchor can create a millimetre segment pointing opposite
        # to the supplied path. Resolve its tangent over one control tick's
        # maximum travel, without removing or moving any supplied XY point.
        self.initial_tangent_arc = 0.
        self.initial_tangent = None
        direction = local[1] if len(local) > 1 else np.zeros(2)
        resolution = self.config.dt_s * self.config.max_linear_speed_m_s
        if len(self.arc) > 2 and self.arc[1] < resolution < self.arc[-1]:
            secant = np.array([np.interp(resolution, self.arc, local[:, j]) for j in range(2)])
            if np.linalg.norm(secant) > 1e-8:
                self.initial_tangent_arc = resolution
                self.initial_tangent = secant @ basis.T
                direction = secant
        self.path_direction = -1. if self.config.allow_reverse and direction[0] < -1e-8 else 1.
        self.progress = 0.
        self.segment = 0
        self.last_pose = current
        self.warm_controls = self.warm_world_states = None
        self.timed_plan = None
        self.spatial_plan = selected if isinstance(selected, TrajectoryPlan) else TrajectoryPlan.from_spatial(path)
        self.request_time_s = self.installed_time_s = self.last_control_time_s = None
        self._timed_times = self._timed_world_xy = self._timed_world_yaw = self._timed_controls = None
        for key in ('request_time_s', 'installed_time_s', 'trajectory_times_s',
                    'trajectory_yaw_rad', 'trajectory_linear_mps', 'trajectory_angular_rps',
                    'reference_times_s', 'reference_world_yaw_rad', 'reference_v_w',
                    'timed_elapsed_s'):
            self.debug.pop(key, None)
        if len(self.arc) > 1:
            self._project(current, float(np.linalg.norm(current-anchor)) + .15)
        self.debug.update(progress_m=self.progress, world_path_xy_m=self.world_path.tolist(),
            initial_tangent_arc_m=self.initial_tangent_arc, path_direction=self.path_direction,
            request_pose_cm=list(request_pose_cm), installed_pose_cm=list(installed_pose_cm),
            installed_step=int(step), plan_install_s=time.perf_counter()-started)
        self.debug['trajectory_z_m'] = (None if self.spatial_plan.z_m is None
                                        else self.spatial_plan.z_m.tolist())

    def _install_timed(self, plan, request_pose_cm, installed_pose_cm, step,
                       request_time_s, installed_time_s, started):
        if (request_time_s is None or installed_time_s is None
                or not math.isfinite(request_time_s) or not math.isfinite(installed_time_s)
                or request_time_s < 0 or installed_time_s < request_time_s):
            raise ValueError('timed trajectories require finite ordered request/install world times')
        anchor, basis = _pose(request_pose_cm)
        current, _ = _pose(installed_pose_cm)
        times = np.asarray(plan.times_s, dtype=np.float64)
        xy = np.asarray(plan.xy_m, dtype=np.float64)
        # dt-generated plans begin at dt rather than zero. Interpolate poses
        # from the actual request anchor without rewriting the supplied plan.
        leading_anchor = times[0] > 0
        sample_times = np.r_[0., times] if leading_anchor else times.copy()
        sample_xy = np.vstack((np.zeros((1, 2)), xy)) if leading_anchor else xy.copy()
        if len(sample_times) > 1:
            derivative = np.column_stack([np.gradient(sample_xy[:, j], sample_times) for j in range(2)])
        else:
            derivative = np.zeros((1, 2))
        if plan.yaw_rad is not None:
            yaw = np.unwrap(np.asarray(plan.yaw_rad, dtype=np.float64))
            sample_yaw = np.r_[0., yaw] if leading_anchor else yaw
        else:
            sample_yaw = np.unwrap(np.arctan2(derivative[:, 1], derivative[:, 0]))
            if plan.linear_mps is not None:
                speed_sign = np.asarray(plan.linear_mps)
                if leading_anchor:
                    speed_sign = np.r_[speed_sign[0], speed_sign]
                sample_yaw = np.unwrap(sample_yaw + np.where(speed_sign < 0., np.pi, 0.))
            # A stationary span retains orientation instead of inventing yaw0.
            for i in range(1, len(sample_yaw)):
                if np.linalg.norm(derivative[i]) < 1e-9:
                    sample_yaw[i] = sample_yaw[i-1]
        if plan.linear_mps is None:
            velocity = np.sum(derivative * np.column_stack((np.cos(sample_yaw), np.sin(sample_yaw))), axis=1)
        else:
            velocity = np.asarray(plan.linear_mps, dtype=np.float64)
            if leading_anchor:
                velocity = np.r_[velocity[0], velocity]
        if plan.angular_rps is None:
            angular = np.gradient(sample_yaw, sample_times) if len(sample_times) > 1 else np.zeros(1)
        else:
            angular = np.asarray(plan.angular_rps, dtype=np.float64)
            if leading_anchor:
                angular = np.r_[angular[0], angular]
        if not np.isfinite(np.column_stack((sample_xy, sample_yaw, velocity, angular))).all():
            raise ValueError('derived timed trajectory reference must be finite')
        self.timed_plan = plan
        self.spatial_plan = None
        self.request_time_s = float(request_time_s)
        self.installed_time_s = float(installed_time_s)
        self.last_control_time_s = None
        self._timed_times = sample_times
        self._timed_world_xy = anchor + sample_xy @ basis.T
        self._timed_world_yaw = sample_yaw - math.radians(request_pose_cm[4])
        self._timed_controls = np.column_stack((velocity, angular))
        self.world_path = anchor + xy @ basis.T
        self.arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(self.world_path, axis=0), axis=1))]
        self.progress, self.segment, self.path_direction = 0., 0, 1.
        self.last_pose = current
        self.warm_controls = self.warm_world_states = None
        self.debug.update(progress_m=0., world_path_xy_m=self.world_path.tolist(),
            request_pose_cm=list(request_pose_cm), installed_pose_cm=list(installed_pose_cm),
            installed_step=int(step), request_time_s=self.request_time_s,
            installed_time_s=self.installed_time_s, trajectory_times_s=times.tolist(),
            trajectory_yaw_rad=None if plan.yaw_rad is None else plan.yaw_rad.tolist(),
            trajectory_linear_mps=None if plan.linear_mps is None else plan.linear_mps.tolist(),
            trajectory_angular_rps=None if plan.angular_rps is None else plan.angular_rps.tolist(),
            trajectory_z_m=None if plan.z_m is None else plan.z_m.tolist(),
            plan_install_s=time.perf_counter()-started)

    def _control_timed(self, current_pose_cm, current, basis, step, sim_time_s):
        if (sim_time_s is None or not math.isfinite(sim_time_s)
                or sim_time_s < self.installed_time_s - 1e-5
                or (self.last_control_time_s is not None and sim_time_s < self.last_control_time_s - 1e-5)):
            raise ValueError('timed control requires the current monotonic simulation time')
        self.last_control_time_s = float(sim_time_s)
        elapsed = sim_time_s - self.request_time_s
        cfg = self.config
        query = elapsed + np.arange(cfg.horizon_steps+1)*cfg.dt_s
        world_ref = np.column_stack([np.interp(query, self._timed_times, self._timed_world_xy[:, j]) for j in range(2)])
        yaw = np.interp(query, self._timed_times, self._timed_world_yaw)
        heading = yaw + math.radians(current_pose_cm[4])
        heading -= 2*math.pi*round(float(heading[0])/(2*math.pi))
        refs = np.column_stack(((world_ref-current) @ basis, heading))
        controls = np.column_stack([np.interp(query[:-1], self._timed_times, self._timed_controls[:, j]) for j in range(2)])
        ended = query[:-1] >= self._timed_times[-1] - 1e-9
        controls[ended] = 0.
        lower, upper = self._acceleration_bounds(np.array([self.previous_linear_control, self.previous_angular_control]))
        if abs(controls[0, 0]) < 1e-9:
            lower[0] = upper[0] = np.clip(0., lower[0], upper[0])
            # Future yaw in the MPC horizon must not start a model hold early.
            # A current nonzero yaw target can still request an in-place turn.
            heading_unchanged = abs(heading[0]) < 1e-9
            if abs(controls[0, 1]) < 1e-9 and heading_unchanged:
                lower[1] = upper[1] = np.clip(0., lower[1], upper[1])
        if ended[0]:
            lower[:] = upper[:] = np.clip(np.zeros(2), lower, upper)
        self.debug.update(reference_times_s=query.tolist(), reference_world_yaw_rad=yaw.tolist(),
                          reference_v_w=controls.tolist(), timed_elapsed_s=float(elapsed))
        return self._solve_reference(current_pose_cm, current, basis, refs, world_ref, step,
                                     reference_controls=controls,
                                     first_control_bounds=(lower, upper))

    def spatial_reference_speed(self):
        """Default spatial speed; specialized trackers may supply a measured cap."""
        return self.config.desired_speed_m_s

    def control(self, current_pose_cm, step=0, *, sim_time_s=None, measured_velocity=None):
        self.feedback_velocity(current_pose_cm, step, measured_velocity)
        current, basis = _pose(current_pose_cm)
        if self.timed_plan is not None:
            return self._control_timed(current_pose_cm, current, basis, step, sim_time_s)
        if self.world_path is None or len(self.arc) < 2:
            self.debug.update(progress_m=0., solver_solve_s=0.,
                              reference_world_xy_m=[], reference_heading_rad=[],
                              first_control_bounds=None, control_step=int(step))
            return self.brake(current_pose_cm, step, measured_velocity=self._feedback_velocity)
        displacement = float(np.linalg.norm(current-self.last_pose))
        self.last_pose = current
        # Tolerance is used at installation, never on each stationary tick.
        self._project(current, displacement*1.5 + 1e-9)
        cfg = self.config
        remaining = max(0., float(self.arc[-1]-self.progress))
        requested_speed = float(self.spatial_reference_speed())
        if not math.isfinite(requested_speed) or not 0 <= requested_speed <= cfg.max_linear_speed_m_s:
            raise ValueError('Spatial reference speed must be finite and within physical limits')
        speed = min(requested_speed, remaining/(cfg.dt_s*cfg.horizon_steps))
        # Limit common reference speed at upcoming corners without cutting them.
        k = self.segment
        if k+2 < len(self.world_path):
            a, b = np.diff(self.world_path[k:k+3], axis=0)
            if k == 0 and self.initial_tangent is not None:
                a = self.initial_tangent
                next_segment = min(int(np.searchsorted(self.arc, self.initial_tangent_arc,
                                                       side='right')-1), len(self.arc)-2)
                b = self.world_path[next_segment+1]-self.world_path[next_segment]
            turn = abs(math.atan2(a[0]*b[1]-a[1]*b[0], np.dot(a,b)))
            curvature = turn / max(.05, .5*(np.linalg.norm(a)+np.linalg.norm(b)))
            if curvature > 1e-6:
                speed = min(speed, cfg.max_angular_speed_rad_s/curvature)
        sample_arc = np.minimum(self.arc[-1], self.progress + np.arange(cfg.horizon_steps+1)*speed*cfg.dt_s)
        world_ref = np.column_stack([np.interp(sample_arc, self.arc, self.world_path[:, j]) for j in range(2)])
        local_ref = (world_ref-current) @ basis
        # Tangent heading makes a side-facing path observable to RTI even at
        # zero speed. Preserve the selected path's initial forward/reverse sign.
        segments = np.clip(np.searchsorted(self.arc, sample_arc, side='right')-1,
                           0, len(self.arc)-2)
        tangents = (self.world_path[segments+1]-self.world_path[segments]) @ basis
        if self.initial_tangent is not None:
            tangents[sample_arc < self.initial_tangent_arc] = self.initial_tangent @ basis
        tangents *= self.path_direction
        heading = np.unwrap(np.arctan2(tangents[:, 1], tangents[:, 0]))
        heading -= 2*math.pi*round(float(heading[0])/(2*math.pi))
        refs = np.column_stack((local_ref, heading))
        # Keep angular command continuity across spatial path replacements.
        # A zero-length reference above uses measured bounded braking.
        lower, upper = self._acceleration_bounds(np.array([self.previous_linear_control, self.previous_angular_control]))
        action = self._solve_reference(current_pose_cm, current, basis, refs, world_ref, step,
                                       first_control_bounds=(lower, upper))
        self.previous_angular_control = float(action[1])
        return action

    def _solve_reference(self, current_pose_cm, current, basis, refs, world_ref, step, **solver_kwargs):
        cfg = self.config
        warm_states = None
        if self.warm_world_states is not None:
            shifted = np.vstack((self.warm_world_states[1:], self.warm_world_states[-1]))
            local_heading = shifted[:, 2]+math.radians(current_pose_cm[4])
            # UE wraps yaw at +/-180; RTI must not linearize a spurious 2*pi turn.
            local_heading = np.arctan2(np.sin(local_heading), np.cos(local_heading))
            warm_states = np.column_stack(((shifted[:, :2]-current) @ basis, local_heading))
        self.initialize()
        solved = self.solver.solve(refs, np.zeros(3), warm_controls=self.warm_controls,
                                   warm_states=warm_states, **solver_kwargs)
        controls = np.asarray(solved['controls'], dtype=np.float64)
        states = np.asarray(solved['states'], dtype=np.float64)
        if (solved['status'] != 0 or controls.shape != (cfg.horizon_steps, 2)
                or states.shape != (cfg.horizon_steps+1, 3)
                or not np.isfinite(controls).all() or not np.isfinite(states).all()):
            raise RuntimeError('shared MPC failed or returned non-finite output')
        global_lower, global_upper = _control_bounds(cfg)
        if np.any(controls < global_lower-1e-5) or np.any(controls > global_upper+1e-5):
            raise RuntimeError('shared MPC violated control limits')
        # Only solver roundoff inside the checked tolerance is normalized.
        # A genuinely negative forward-only solution is rejected, never clipped.
        controls = np.clip(controls, global_lower, global_upper)
        if 'first_control_bounds' in solver_kwargs:
            lower, upper = solver_kwargs['first_control_bounds']
            if np.any(controls[0] < lower-1e-5) or np.any(controls[0] > upper+1e-5):
                raise RuntimeError('shared MPC violated the timed first-control constraints')
            controls[0] = np.clip(controls[0], lower, upper)
        self.warm_controls = np.vstack((controls[1:], controls[-1]))
        self.previous_linear_control, self.previous_angular_control = controls[0].tolist()
        self.warm_world_states = np.column_stack((current + states[:, :2] @ basis.T,
            states[:, 2]-math.radians(current_pose_cm[4])))
        self.debug.update(progress_m=self.progress, reference_world_xy_m=world_ref.tolist(),
            reference_heading_rad=refs[:, 2].tolist(),
            first_control_bounds=None if 'first_control_bounds' not in solver_kwargs else
                [np.asarray(v).tolist() for v in solver_kwargs['first_control_bounds']],
            solver_solve_s=float(solved['solve_time_s']), solve_count=self.debug['solve_count']+1,
            control_step=int(step))
        return controls[0].copy()


class SharedTrajectoryController:
    """Model callbacks plus one common no-RPC observation/control scheduler."""
    supports_sensorless_context_update = True
    uses_gym_observations = False

    def __init__(self, config, episode, args, trace_path, *, method, client,
                 reset_policy, request_policy, extra_plan_state=None, tracker_factory=SharedTrajectoryTracker, immediate_replan=False):
        self.episode, self.method, self.client = episode, method, client
        self.reset_policy, self.request_policy = reset_policy, request_policy
        self.extra_plan_state = extra_plan_state
        self.immediate_replan = immediate_replan
        self.control_config = SharedControlConfig()
        self.tracker = tracker_factory(self.control_config)
        self.camera_horizontal_fov_deg = float(config.get('robot', {}).get('horizontal_fov_deg', 90.))
        self.camera_intrinsic = unreal_render_intrinsic(self.camera_horizontal_fov_deg)
        self.max_turn_deg = float(config['keyboard_control'].get('turn_speed', 30.))
        self.max_forward_cm = float(config['keyboard_control'].get('movement_speed', 100.))
        self.trace_path = Path(trace_path)
        self.call_log = (PolicyCallLog(self.trace_path.parent/'policy_calls.jsonl')
                         if getattr(args, 'metric_contract_version', None) == RELEASE_METRICS else None)
        self.trace_file = None
        self._planner = ThreadPoolExecutor(max_workers=1, thread_name_prefix='shared-trajectory')
        self._plan_future = None
        self._pending = None
        self._deferred_input = None
        self._context_step = -1
        self._context_time = None
        self._next_request_step = 0
        self._installed = False
        self._next_control = np.zeros(2)
        self._plan_index = 0
        self._last_pose = None
        self._debug = {}
        self._last_control_step = None
        self.solve_samples, self.install_samples = [], []
        self.observation_count = self.wait_count = 0
        self.wait_s = 0.

    @property
    def wants_rgb_context(self):
        upcoming = self._context_step + 1
        return (self._plan_future is None and upcoming >= self._next_request_step) or (
            self._pending is not None and upcoming >= self._pending['install_step']
            and upcoming >= self._next_request_step and self._installed)

    def _log(self, event):
        if self.trace_file is not None:
            self.trace_file.write(json.dumps(event, allow_nan=False)+'\n')

    def start(self):
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        self.trace_file = self.trace_path.open('w', encoding='utf-8')
        self.tracker.initialize()
        reset = self.reset_policy(self.camera_intrinsic)
        identity = shared_controller_identity()
        if self.immediate_replan:
            identity['planning_schedule'] = 'synchronous_every_public_step'
        self._log({'event': 'episode_reset', 'response': reset, **identity})

    def stop(self):
        if self._plan_future is not None:
            self._plan_future.cancel()
        self._planner.shutdown(wait=True, cancel_futures=True)
        self._log({'event': 'shared_control_performance', 'observations': self.observation_count,
            'wait_count': self.wait_count, 'wait_s': self.wait_s,
            'solve_total_s': sum(self.solve_samples), 'solve_p95_s': float(np.percentile(self.solve_samples,95)) if self.solve_samples else 0.,
            'install_total_s': sum(self.install_samples), 'extra_ue_requests': 0})
        if self.trace_file is not None:
            self.trace_file.close()
            self.trace_file = None
        self.client.close()

    def should_quit(self): return False
    def should_reset(self): return False
    def handle_cv2_key(self, _key): return None
    def success_gate(self, _data): return True
    def get_action_source(self): return 'shared_mpc_v1_'+self.method
    def get_debug_info(self): return dict(self._debug)

    def invalidate_plan_for_new_goal(self):
        """Drain old inference without resetting policy history; bootstrap a fresh goal."""
        if self._plan_future is not None:
            self._plan_future.result(timeout=self.client.timeout_s)
        self._plan_future = self._pending = self._deferred_input = None
        self._installed = False
        self._next_request_step = self._context_step+1
        self._last_control_step = None

    def set_observation_time(self, timestamp):
        self._context_time = float(timestamp)

    def _request(self, plan_input):
        started = time.perf_counter()
        if self.call_log is None:
            response = self.request_policy(plan_input)
        else:
            with self.call_log.call(plan_input['step'], role='s1',
                    observation_ready_ns=plan_input['observation_ready_ns'],
                    sim_time_s=plan_input['observation_sim_time_s']) as call:
                response = self.request_policy(plan_input)
                call['response_received_ns'] = time.perf_counter_ns()
                call['raw_output'] = {k: v for k, v in response.items() if self.method == 'flux' or k != 'candidates'}
                selected = np.asarray(response['selected'])
                if selected.shape == (1, 24, 3):
                    selected = selected[0]
                if selected.ndim != 2 or len(selected) < 1 or selected.shape[1] not in (2, 3) or not np.isfinite(selected).all():
                    raise ValueError('policy returned an invalid executable trajectory')
        return dict(plan_input, response=response, planning_latency_s=time.perf_counter()-started)

    def _control(self, pose, step):
        if self._last_control_step == step:
            return
        self._next_control = self.tracker.control(pose, step)
        self._last_control_step = step
        self.solve_samples.append(self.tracker.debug['solver_solve_s'])
        self._debug = {'status': 'shared_closed_loop', 'trajectory_controller': 'shared_mpc_v1',
            'action_source': self.get_action_source(), 'plan_index': self._plan_index,
            'progress_m': self.tracker.debug['progress_m'], 'mpc_solve_s': self.tracker.debug['solver_solve_s']}
        # Compact regular traces; full reference only at plan boundaries.
        self._log({'event': 'shared_control', 'step': int(step), 'plan_index': self._plan_index,
            'robot_pose_cm': list(pose), 'control_v_w': self._next_control.tolist(),
            'first_control_bounds': self.tracker.debug.get('first_control_bounds'),
            'reference_first_world_xy_m': self.tracker.debug.get('reference_world_xy_m', [])[:1],
            'reference_heading_rad': self.tracker.debug.get('reference_heading_rad', [])[:1],
            'progress_m': self.tracker.debug['progress_m'], 'solve_s': self.tracker.debug['solver_solve_s']})

    def update_context(self, depth_cm, robot_pose_cm, _agent_states, step, rgb_bgr=None):
        _pose(robot_pose_cm)
        self._context_step = int(step)
        self._last_pose = list(robot_pose_cm)
        # Solve once on installation. In particular, don't advance the previous
        # command using the old path on a tick that bootstraps a replacement goal.
        due = self._pending is not None and step >= self._pending['install_step']
        if self._installed and not due and not self.immediate_replan:
            self._control(robot_pose_cm, step)
        if step < self._next_request_step or (not due and self._plan_future is not None):
            return
        if depth_cm is None or rgb_bgr is None:
            raise ValueError('shared planning boundary requires synchronized RGB-D')
        observation_ready_ns = time.perf_counter_ns()
        import cv2
        rgb = np.asarray(rgb_bgr)
        if rgb.shape != (360, 640, 3) or rgb.dtype != np.uint8:
            raise ValueError('shared controller requires uint8 BGR 360x640')
        depth, depth_trace = depth_cm_to_full_m(depth_cm, horizontal_fov_deg=self.camera_horizontal_fov_deg)
        plan_input = {'step': int(step), 'robot_pose_cm': list(robot_pose_cm),
            'observation_ready_ns': observation_ready_ns,
            'observation_sim_time_s': self._context_time,
            'goal_forward_left_m': goal_world_to_forward_left(robot_pose_cm, self.episode['robot']['goal']),
            'rgb_rgb': cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), 'depth_m': depth, 'depth_trace': depth_trace}
        if self.extra_plan_state is not None:
            plan_input.update(self.extra_plan_state(robot_pose_cm))
        if due:
            self._deferred_input = plan_input
        else:
            self._submit(plan_input)

    def _submit(self, plan_input):
        step = plan_input['step']
        self._pending = {'request_step': int(step), 'install_step': int(step) if self.immediate_replan or not self._installed else int(step)+self.control_config.planning_delay_steps}
        self._next_request_step = int(step)+(1 if self.immediate_replan else self.control_config.replan_steps)
        self._plan_future = self._planner.submit(self._request, plan_input)
        self.observation_count += 1

    def wait_for_pending_plan(self, step, robot_pose_cm, *, report_empty=False):
        if self._pending is None or step < self._pending['install_step']:
            return
        started = time.perf_counter()
        plan = self._plan_future.result(timeout=self.client.timeout_s)
        self.wait_s += time.perf_counter()-started
        self.wait_count += 1
        response = plan['response']
        if report_empty and len(response['selected']) == 0:
            self.invalidate_plan_for_new_goal()
            return False
        self.tracker.install(response['selected'], plan['robot_pose_cm'], robot_pose_cm, step)
        self.install_samples.append(self.tracker.debug['plan_install_s'])
        self._plan_index += 1
        self._installed = True
        self._plan_future = self._pending = None
        # Bootstrap is immediate; subsequent plans have one tick of simulation
        # latency. Waiting for inference happens while the world is paused.
        # Observation cadence is request-anchored, independent of installation.
        self._last_control_step = None
        self._control(robot_pose_cm, step)
        self._log({'event': 'shared_prediction_installed', 'request_step': plan['step'],
            'installed_step': int(step), 'plan_index': self._plan_index,
            'trajectory_anchor_robot_pose_cm': plan['robot_pose_cm'], 'installed_robot_pose_cm': list(robot_pose_cm),
            'selected_trajectory_sha256': array_sha256(response['selected']),
            'candidate_trajectories_sha256': array_sha256(response['candidates']),
            'critic_values_sha256': array_sha256(response['values']),
            'world_path_xy_m': self.tracker.debug['world_path_xy_m'],
            'reference_world_xy_m': self.tracker.debug['reference_world_xy_m'],
            'reference_heading_rad': self.tracker.debug.get('reference_heading_rad'),
            'rgb_request_sha256': array_sha256(plan['rgb_rgb']), 'depth': plan['depth_trace'],
            'planning_latency_s': plan['planning_latency_s'], 'controller_extra_ue_requests': 0})
        if self._deferred_input is not None:
            fresh = self._deferred_input
            self._deferred_input = None
            self._submit(fresh)

    def get_action(self, _last_obs):
        v, w = self._next_control
        return ((yaw_rate_to_unreal_turn_input(w, max_turn_input=self.max_turn_deg),
                 float(np.clip(v*100., -self.max_forward_cm, self.max_forward_cm))), 0, 0)
