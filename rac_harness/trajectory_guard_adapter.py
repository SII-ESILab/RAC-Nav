"""Apply the frozen RAC guard to the released spatial PointGoal proposals."""
import os

import numpy as np

from . import agent_flux, flux_shield, navdp_http
from .agent_guard import TrajectoryShield
from .baseline_contracts import goal_world_to_forward_left
from .episode_metrics import reference_points
from .result_integrity import file_sha256
from rac_harness.simulation.envs.navigation_pose import navigation_reference_pose

LOOKAHEAD_M = 10.0


def unpack_proposals(response):
    """Remove the singleton batch. All three released critics rank higher scores first."""
    native = np.asarray(response['selected'])
    candidates = np.asarray(response['candidates'])
    values = np.asarray(response['values'])
    if (native.shape != (1, 24, 3) or candidates.ndim != 4
            or candidates.shape[0] != 1 or candidates.shape[2:] != native.shape[1:]
            or not candidates.shape[1] or values.shape != (1, candidates.shape[1])
            or not all(np.isfinite(x).all() for x in (native, candidates, values))):
        raise ValueError('invalid batched spatial proposals or critic scores')
    # The shared MPC and Guard consume body forward/left metres. They time
    # the same spatial path using their own 0.1 s control and braking model.
    return dict(response, selected=native[0].tolist(), candidates=candidates[0].tolist(),
                values=values[0].tolist())


class NativeClient:
    def __init__(self, policy, args, episode):
        self.client = navdp_http.POLICY_CLIENTS[policy](args.server_port, args.server_timeout_s)
        self.timeout_s = self.client.timeout_s
        self.reset_extra = {'episode_id': str(episode['episode_id'])} if policy == 'x-navdp' else {}
        self.world_state = navdp_http.unreal_pose_to_policy_world_state if policy == 'x-navdp' else None
        self.pose = None

    def reset(self, intrinsic, *, episode_seed):
        return self.client.reset(intrinsic, episode_seed=episode_seed, **self.reset_extra)

    def pointgoal_step(self, goal, rgb, depth):
        state = self.world_state(self.pose) if self.world_state else ()
        return unpack_proposals(self.client.pointgoal_step(goal, rgb, depth, *state))

    def close(self):
        self.client.close()


class OracleWaypoint:
    """Frozen arc-length lookahead. Only the local PointGoal goes to the policy."""
    def __init__(self, config, episode):
        self.config = config
        points = np.asarray(reference_points(episode), float)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2 or not np.isfinite(points).all():
            raise ValueError('Oracle requires a finite frozen XYZ reference path')
        arc_m = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1)) / 100.]
        if arc_m[-1] <= 0:
            raise ValueError('Oracle reference has zero length')
        self.arc = np.r_[np.arange(0., arc_m[-1], .20), arc_m[-1]]
        self.points = np.column_stack([np.interp(self.arc, arc_m, points[:, i]) for i in range(3)])
        self.goal = np.asarray(episode['robot']['goal'], float)
        self.cursor = 0
        self.travel_cm = 0.
        self.last_xyz = None
        self.terminal = False
        self.target = None

    def update(self, pose, step):
        xyz = np.asarray(pose[:3], float)
        if self.last_xyz is not None:
            self.travel_cm += np.linalg.norm(xyz-self.last_xyz)
        self.last_xyz = xyz
        if self.terminal or step % 10:
            return None
        nav_pose = navigation_reference_pose(pose, self.config)
        reachable = np.searchsorted(self.arc, self.arc[self.cursor] + self.travel_cm/100.*1.5 + .5, side='right')
        self.cursor += int(np.argmin(np.linalg.norm(self.points[self.cursor:reachable] - nav_pose[:3], axis=1)))
        self.travel_cm = 0.
        progress = float(self.arc[self.cursor])
        target_arc = progress + LOOKAHEAD_M
        self.terminal = bool(target_arc >= self.arc[-1])
        self.target = self.goal if self.terminal else np.array(
            [np.interp(target_arc, self.arc, self.points[:, i]) for i in range(3)])
        return dict(event='oracle_waypoint', public_step=step, route_progress_m=progress,
                    chosen=self.target.tolist(), terminal_target=self.terminal)


def options(args):
    if getattr(args, 'rac_policy', None):
        return args.rac_policy, False, args.rac_guard
    policy = os.environ['RAC_POLICY']
    arm = os.environ['RAC_ARM']
    if policy not in ('flux', 'navdp', 'navol', 'x-navdp') or arm not in ('standalone_guard', 'oracle_guard', 'oracle_vanilla'):
        raise ValueError(f'invalid RAC policy/arm: {policy}/{arm}')
    if policy == 'flux' and arm == 'oracle_vanilla':
        raise ValueError('FLUX Oracle Vanilla uses existing results')
    return policy, arm.startswith('oracle_'), arm.endswith('_guard')


def adapter_identity(args):
    policy, oracle, guard = options(args)
    if policy == 'flux':
        identity = agent_flux.adapter_identity(args)
    else:
        if args.trajectory_controller != 'shared_mpc_v1':
            raise ValueError('RAC trajectory evaluation requires the shared MPC controller')
        identity = dict(navdp_http.adapter_identity(args), proxy_robot_type=args.robot_type,
                        task_type='pointgoal', goal_contract='[forward,left] meters',
                        adapter_sha256=file_sha256(navdp_http.__file__))
    identity.update(native_adapter_sha256=identity.get('adapter_sha256'),
                    adapter_sha256=file_sha256(__file__), rac_policy=policy, rac_guard=guard,
                    planning_schedule='synchronous_every_public_step', planning_period_sim_s=.1,
                    oracle_lookahead_m=LOOKAHEAD_M if oracle else None)
    if guard:
        from . import agent_guard
        identity.update(guard_sha256=file_sha256(agent_guard.__file__),
                        shield_sha256=file_sha256(flux_shield.__file__),
                        person_detector_sha256=file_sha256(os.environ[flux_shield.DETECTOR_ENV]))
    definition = identity.setdefault('policy_definition', {})
    for field in ('rac_policy', 'rac_guard', 'oracle_lookahead_m', 'native_adapter_sha256',
                  'guard_sha256', 'shield_sha256', 'person_detector_sha256'):
        if identity.get(field) is not None:
            definition[field] = identity[field]
    if getattr(args, 'actor_weights', None):
        definition['actor_weights_sha256'] = file_sha256(args.actor_weights)
    return identity


def validate_server(args):
    policy, _, _ = options(args)
    return agent_flux.validate_server(args) if policy == 'flux' else navdp_http.validate_server(args, policy)


def build_controller(config, episode, args, trace_path):
    policy, oracle, guard = options(args)
    waypoint = OracleWaypoint(config, episode) if oracle else None
    seed = int(episode.get('episode_seed', 0))
    base_client = agent_flux.FluxClient(args) if policy == 'flux' else NativeClient(policy, args, episode)
    client = base_client
    try:
        cls = agent_flux.FluxPointGoalController
        if guard:
            half = config['robot']['proxy_camera']['runtime_calibration']['proxy_geometry']['collision_geometry']['half_height_cm']/100.
            client = flux_shield.ShieldedClient(base_client, TrajectoryShield(half), None,
                                                detector=flux_shield.load_person_detector(os.environ[flux_shield.DETECTOR_ENV]))
            cls = flux_shield.FluxShieldController

        def prepare(pose):
            record = waypoint.update(pose, controller._context_step)
            if record:
                controller._log(record)
            return {'goal_forward_left_m': goal_world_to_forward_left(pose, waypoint.target)}

        def request(plan):
            if isinstance(base_client, NativeClient):
                base_client.pose = plan['robot_pose_cm']
            return client.pointgoal_step(plan['goal_forward_left_m'], plan['rgb_rgb'], plan['depth_m'])

        controller = cls(config, episode, args, trace_path, method=policy, client=client,
            immediate_replan=True, reset_policy=lambda k: client.reset(k, episode_seed=seed),
            request_policy=request, extra_plan_state=prepare if waypoint else None)
        controller.runtime_config = config
        if guard:
            client.context = lambda: (controller.mount, controller.intrinsic,
                                      flux_shield.speed_of(controller.poses), controller.poses[-1])
            client.on_alpha = lambda alpha: flux_shield.scale_speed(controller.tracker, alpha)
            client.log = lambda record: controller._log(dict(record, event='rac_guard', public_step=controller._context_step))
        return controller
    except Exception:
        client.close()
        raise
