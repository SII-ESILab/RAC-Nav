"""Paused navigation with identical onboard observations and optional FLUX execution."""
import base64
from decimal import Decimal
from io import BytesIO
import math

from .agent_adapter import AgentController
from .agent_bridge import text_result
from .agent_async import waypoint_world, AsyncFluxAgentController
from .agent_map import HeightMap
from .agent_navdp import NavDPAgentController
from .baseline_contracts import goal_world_to_forward_left


def local_target(pose, args):
    if set(args) != {'forward', 'left'} or any(type(n) not in (int, float) or not math.isfinite(n) for n in args.values()):
        raise ValueError('forward and left must be finite distances in metres')
    return waypoint_world(pose, args['forward'], args['left'])


class PairedDirect(AgentController):
    def set_initial_pose(self, pose):
        from rac_navbench.algorithm_source import add_algorithm_source
        add_algorithm_source()
        shape = self.config['robot']['proxy_camera']['runtime_calibration']['proxy_geometry']['collision_geometry']
        self.half_height = shape['half_height_cm']/100.
        self.terrain = HeightMap(pose, radius_m=shape['radius_cm']/100.)
        self.pose = list(pose)
        self.terrain.add_pose(pose, self.half_height)
        self._sample_front()
        super().set_initial_pose(pose)

    def _sample_front(self):
        view = self.rig.capture()['front']
        self.terrain.integrate(view['depth_m'], view['intrinsic'], view['camera_pose_cm_deg'], self.pose, self.half_height)
        return view

    def _history_tick(self, rgb_bgr=None):
        self.terrain.add_pose(self.pose, self.half_height)
        if self.steps % 5 == 0:
            view = self._sample_front()
            super()._history_tick(view['rgb'][:, :, ::-1])

    def spatial_query(self, name, args):
        self._log('spatial_query', dict(tool=name, arguments=args, public_step=self.steps))
        if name == 'get_trajectory':
            start = args.get('since_step', 0)
            if set(args)-{'since_step'} or type(start) is not int or not 0 <= start <= self.steps:
                raise ValueError('since_step must be an elapsed public step')
            rows = self.odometry.rows[start:]
            count = min(32, len(rows))
            indices = [round(i*(len(rows)-1)/max(count-1, 1)) for i in range(count)]
            return text_result(dict(step_forward_left_m=[[rows[i]['public_step'], *[round(v, 3) for v in
                                    rows[i]['forward_left_up_m'][:2]]] for i in indices]))
        if name != 'preview_path' and args:
            raise ValueError(f'{name} takes no arguments')
        if name == 'get_pose':
            return text_result(self.odometry.rows[-1])
        result, path = {}, None
        if name == 'preview_path':
            target = local_target(self.pose, args)
            result = self.terrain.plan(self.pose, target)
            path = result.pop('path_world_m', None)
            if path:
                result['waypoints_forward_left_m'] = [goal_world_to_forward_left(self.pose, [x*100, y*100]).round(3).tolist()
                                                      for x, y in path[::5]]
                end = goal_world_to_forward_left(self.pose, [v*100 for v in path[-1]]).round(3).tolist()
                if end != result['waypoints_forward_left_m'][-1]:
                    result['waypoints_forward_left_m'].append(end)
        image, scale = self.terrain.render(self.pose, None, path_world_m=path)
        buf = BytesIO()
        image.save(buf, format='PNG')
        reply = text_result(dict(public_step=self.steps, **result, **scale))
        reply['content'].append(dict(type='image', mimeType='image/png', data=base64.b64encode(buf.getvalue()).decode()))
        return reply


class PairedFlux(PairedDirect, NavDPAgentController):
    # Both arms use the same tool loop and discrete-action executor.
    _receive = AgentController._receive

    def start_delegation(self, work):
        args = dict(work.arguments)
        end = self.config['episode']['max_steps']
        if 'review_after_s' in args:
            delay = args.pop('review_after_s')
            if type(delay) not in (int, float) or not math.isfinite(delay) or delay < .1:
                raise ValueError('review_after_s must be positive in increments of 0.1 s')
            ticks = Decimal(str(delay))*10
            if ticks != ticks.to_integral_value():
                raise ValueError('review_after_s must use increments of 0.1 s')
            end = min(end, self.steps+int(ticks))
        with self.calls.call(self.last_observation_id, role='s2', observation_ready_ns=self.ready_ns,
                             sim_time_s=self.timestamp, supports_token_usage=self.settings.get('supports_token_usage', True)) as call:
            call['raw_output'] = dict(tool=work.name, arguments=work.arguments)
            if work.name == 'continue':
                if args or self.local_goal_cm is None or self.review_reason == 'local_arrival':
                    raise ValueError('continue requires an active target')
            elif work.name == 'navigate' and self.task_type == 'pointgoal' and not args:
                target = list(self.episode['robot']['goal'])
            elif work.name == 'point':
                if 'forward' in args or 'left' in args:
                    target = local_target(self.pose, args)
                else:
                    if self.observation is None:
                        raise ValueError('pixel point requires a current front observation')
                    target = AsyncFluxAgentController._point(self, args).tolist()
            else:
                raise ValueError('invalid FLUX delegation')
            self.parent_decision = call['call_id']
            if work.name != 'continue':
                self.local.invalidate_plan_for_new_goal()
                self.local_goal_cm = target
                self.goal_start_step = self.steps
            self.next_review = end
            view = self.rig.capture()['front']
            self.local.set_observation_time(self.timestamp)
            self.local.update_context(view['depth_m']*100., self.pose, [], self.steps, rgb_bgr=view['rgb'][:, :, ::-1].copy())
            plan = self.local.wait_for_pending_plan(self.steps, self.pose, report_empty=True)
            self._log('local_goal_continued' if work.name == 'continue' else 'local_goal_replaced',
                      dict(public_step=self.steps, goal_cm=self.local_goal_cm, next_review_step=end, source=work.arguments))
        self.current, self.chunk_start, self.executed = work, self.steps, 0
        if plan is False:
            self.review_reason = 'no_trajectory'
            self._finish_chunk()
            return False
        return True

    def update_context(self, *args, **kwargs):
        if self.local_goal_cm is None:
            return AgentController.update_context(self, *args, **kwargs)
        return NavDPAgentController.update_context(self, *args, **kwargs)

    def _finish_chunk(self):
        if self.local_goal_cm is None:
            return AgentController._finish_chunk(self)
        NavDPAgentController._finish_chunk(self)
        if self.review_reason in ('local_arrival', 'no_trajectory'):
            self.local_goal_cm = None

    def get_action(self, obs):
        return AgentController.get_action(self, obs) if self.local_goal_cm is None else self.local.get_action(obs)

    def get_action_source(self):
        return 'agent_primitive' if self.local_goal_cm is None else super().get_action_source()

    def get_debug_info(self):
        return super().get_debug_info() if self.local_goal_cm is None else self.local.get_debug_info()

    def wait_for_pending_plan(self, step, pose):
        if self.local_goal_cm is not None and not self.over:
            if self.local.wait_for_pending_plan(self.steps, pose, report_empty=True) is False:
                self.review_reason = 'no_trajectory'
                self._finish_chunk()
                self._receive()
