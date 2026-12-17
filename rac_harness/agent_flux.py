"""Released FLUX PointGoal policy consuming RGB-D and the pixel-derived local goal."""
from pathlib import Path
from .result_integrity import file_sha256
from .shared_trajectory_control import SharedTrajectoryController


def identity(args):
    from baselines.native import flux_backend as backend
    checkpoint = Path(args.checkpoint).resolve(strict=True)
    return dict(policy='FLUX', checkpoint_sha256=file_sha256(checkpoint),
                backend_sha256=file_sha256(backend.__file__),
                server_sha256=file_sha256(backend.ROOT/'baselines/flux/server.py'),
                cfm_steps=5, sample_num=16, stop_threshold=-3., memory_size=8,
                planning_period_sim_s=.1, trajectory_controller='shared_mpc_v1')


class FluxClient:
    def __init__(self, args):
        from baselines.native.flux_backend import FluxBackend
        self.timeout_s = args.server_timeout_s
        self.backend = FluxBackend(args.checkpoint, device='cuda:0', cfm_steps=5, sample_num=16)

    def reset(self, camera, *, episode_seed):
        self.backend.reset(seed=episode_seed)
        return dict(model='FLUX', seed=episode_seed)

    def pointgoal_step(self, goal, rgb, depth):
        result = self.backend.predict(rgb, depth, goal)
        return dict(selected=result.trajectory[:, :2].tolist(), candidates=result.candidates.tolist(),
                    native_selected_xy_yaw=result.trajectory.tolist(), selected_index=result.selected_index,
                    values=result.critic_scores.tolist(), critic_fallback=result.critic_fallback)

    def close(self):
        del self.backend


def adapter_identity(args):
    if args.trajectory_controller != 'shared_mpc_v1':
        raise ValueError('FLUX requires the shared MPC controller')
    return dict(method=args.method, proxy_robot_type=args.robot_type, task_type='pointgoal',
                online_policy_inputs=['front_rgbd','local_pointgoal_2d'],
                goal_contract='[forward,left] meters', **identity(args))


def validate_server(args):
    return identity(args)


def build_controller(config, episode, args, trace_path):
    client = FluxClient(args)
    controller = FluxPointGoalController(config,episode,args,trace_path,method='flux',client=client,
        immediate_replan=True, reset_policy=lambda k: client.reset(k,episode_seed=int(episode.get('episode_seed',0))),
        request_policy=lambda plan: client.pointgoal_step(plan['goal_forward_left_m'],plan['rgb_rgb'],plan['depth_m']))
    controller.runtime_config = config
    return controller


class FluxPointGoalController(SharedTrajectoryController):
    def bind_environment(self, sim, camera, recorder):
        from .native_sensors import NativeSensorRig
        view = dict(name='front',width=640,height=360,hfov_deg=self.camera_horizontal_fov_deg,
                    yaw_deg=0,pitch_deg=0,depth=True)
        self.rig = NativeSensorRig(sim, self.runtime_config, dict(views=[view],observation_dt_s=.1))

    def set_initial_pose(self, pose):
        front = self.rig.capture()['front']
        self.set_observation_time(0.)
        super().update_context(front['depth_m']*100.,pose,[],0,rgb_bgr=front['rgb'][:,:,::-1])
        super().wait_for_pending_plan(0,pose)

    def update_context(self, depth_cm, pose, agents, step, rgb_bgr=None):
        super().update_context(depth_cm,pose,agents,step+1,rgb_bgr=rgb_bgr)

    def wait_for_pending_plan(self, step, pose):
        super().wait_for_pending_plan(step+1,pose)
