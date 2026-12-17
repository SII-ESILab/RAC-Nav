"""FLUX PointGoal policy with the people guard and no language model."""
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from . import agent_flux
from .agent_guard import TrajectoryShield, robot_points
from .result_integrity import file_sha256

DETECTOR_ENV = 'SOCIALNAV_PERSON_DETECTOR'
TRACE_ENV = 'SOCIALNAV_GUARD_TRACE'
CONFIDENCE = .25


def load_person_detector(path=None):
    """Frozen person detector (COCO class 0) from `SOCIALNAV_PERSON_DETECTOR`; None when not configured."""
    path = path or os.environ.get(DETECTOR_ENV)
    if not path:
        return None
    from ultralytics import YOLO
    from ultralytics.cfg import DEFAULT_CFG_DICT
    model = YOLO(path)
    precision = {'quantize': 16} if 'quantize' in DEFAULT_CFG_DICT else {'half': True}

    def detect(rgb):
        result = model.predict(np.ascontiguousarray(np.asarray(rgb)[:, :, ::-1]), imgsz=640, conf=CONFIDENCE,
                               classes=[0], verbose=False, max_det=50, **precision)[0]
        if not len(result.boxes):
            return np.empty((0, 5))
        return np.c_[result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()]
    detect.identity = dict(person_detector=Path(path).name, person_detector_sha256=file_sha256(path), detector_confidence=CONFIDENCE)
    return detect


def scale_speed(tracker, alpha):
    """Drive the installed path at `alpha` times the shared reference speed."""
    base = tracker.config.desired_speed_m_s
    tracker.spatial_reference_speed = lambda: base*alpha


class ShieldedClient:
    """Wraps the FLUX client; the safety filter may replace the executed path and its speed."""
    def __init__(self, client, shield, context, log=None, detector=None, on_alpha=None, step_of=None, trace_dir=None):
        self.client, self.shield, self.context, self.log = client, shield, context, log
        self.detector, self.on_alpha, self.step_of = detector, on_alpha, step_of
        self.timeout_s = client.timeout_s
        self.trace = None
        self.frame = 0
        self.last_record = None
        self.perception = dict(detect_ms=0., perceive_ms=0., detections=0)
        if trace_dir:
            self.trace_dir = Path(trace_dir)
            (self.trace_dir/'frames').mkdir(parents=True, exist_ok=True)
            self.trace = (self.trace_dir/'guard_visual.jsonl').open('a')

    def reset(self, *args, **kwargs):
        self.shield.reset()
        return self.client.reset(*args, **kwargs)

    def perceive(self, rgb, depth, dt=None):
        """Detect people in this frame and update the guard's tracks, `dt` seconds after the last frame."""
        mount, intrinsic, _, *pose = self.context()
        pose = pose[0] if pose else None
        started = time.perf_counter()
        boxes = self.detector(rgb) if self.detector is not None and rgb is not None else np.empty((0, 5))
        detected = time.perf_counter()
        points = robot_points(depth, intrinsic, mount) if depth is not None else np.empty((0, 3))
        self.shield.perceive(boxes, depth, intrinsic, mount, pose, points=points, dt=dt)
        self.perception = dict(detect_ms=round((detected-started)*1e3, 2),
                               perceive_ms=round((time.perf_counter()-detected)*1e3, 2), detections=len(boxes))
        return self.perception

    def pointgoal_step(self, goal, rgb, depth):
        mount, intrinsic, speed, *pose = self.context()
        pose = pose[0] if pose else None
        started = time.perf_counter()
        result = self.client.pointgoal_step(goal, rgb, depth)
        planned = time.perf_counter()
        if not self.shield.fresh:            # not perceived this tick by the caller: this frame, now
            self.perceive(rgb, depth)
        perceived = time.perf_counter()
        path, record = self.shield.select(result['candidates'], result['values'], result['selected'], self.shield.points, speed, pose)
        done = time.perf_counter()
        if path is not None:
            chosen = (self.shield.visual or {}).get('chosen')
            index = chosen if chosen is not None and chosen < 2*len(result['candidates']) else None
            result = dict(result, selected=np.asarray(path, float)[:, :2].tolist(),
                          selected_index=None if index is None else index % len(result['candidates']))
        if self.on_alpha is not None:
            self.on_alpha(self.shield.alpha)
        record.update(speed_m_s=round(float(speed), 3), **self.perception,
                      guard_ms=round((done-perceived)*1e3, 2), flux_ms=round((planned-started)*1e3, 2))
        self.last_record = dict(record, public_step=self.step_of() if self.step_of is not None else self.frame)
        if self.log is not None:
            self.log(record)
        if self.trace is not None:
            self._write_trace(result, record, rgb, pose)
        return dict(result, shield=record)

    def _write_trace(self, result, record, rgb, pose):
        step = self.step_of() if self.step_of is not None else self.frame
        self.frame += 1
        if rgb is not None:
            from PIL import Image
            Image.fromarray(np.asarray(rgb, np.uint8)).save(self.trace_dir/'frames'/f'{step:06d}.jpg', quality=80)
        self.trace.write(json.dumps(dict(step=step, pose=pose, record=record, **(self.shield.visual or {}),
            people=self.shield.people.last, candidates=np.round(np.asarray(result['candidates'], float)[:, :, :2], 3).tolist(),
            executed=np.round(np.asarray(result['selected'], float)[:, :2], 3).tolist()), allow_nan=False)+'\n')
        self.trace.flush()

    def close(self):
        if self.trace is not None:
            self.trace.close()
        self.client.close()


def speed_of(poses, dt_s=.1):
    if len(poses) < 2:
        return 0.
    return math.dist(poses[-1][:2], poses[0][:2])/100./((len(poses)-1)*dt_s)


def identity(args):
    from . import agent_guard
    detector = os.environ.get(DETECTOR_ENV)
    return dict(agent_flux.identity(args), policy='FLUX + people guard', guard_sha256=file_sha256(agent_guard.__file__),
                shield_sha256=file_sha256(__file__),
                person_detector_sha256=file_sha256(detector) if detector else None)


def adapter_identity(args):
    return dict(agent_flux.adapter_identity(args), **identity(args))


def validate_server(args):
    return identity(args)


class FluxShieldController(agent_flux.FluxPointGoalController):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.poses = []

    def set_initial_pose(self, pose):
        from rac_harness.geometry.pointgoal import camera_to_robot
        front = self.rig.capture()['front']
        self.mount, self.intrinsic = camera_to_robot(front['camera_pose_cm_deg'], pose), front['intrinsic']
        self.poses = [list(pose)]
        super().set_initial_pose(pose)

    def update_context(self, depth_cm, pose, agents, step, rgb_bgr=None):
        self.poses = (self.poses+[list(pose)])[-3:]
        super().update_context(depth_cm, pose, agents, step, rgb_bgr=rgb_bgr)

    def get_action(self, observation):
        # Planning continues every step, so motion resumes as soon as a candidate is free.
        return ((0., 0.), 0, 0) if self.client.shield.blocked else super().get_action(observation)


def build_controller(config, episode, args, trace_path):
    from rac_navbench.algorithm_source import add_algorithm_source
    add_algorithm_source()
    half = config['robot']['proxy_camera']['runtime_calibration']['proxy_geometry']['collision_geometry']['half_height_cm']/100.
    client = ShieldedClient(agent_flux.FluxClient(args), TrajectoryShield(half), None, detector=load_person_detector(),
                            trace_dir=os.environ.get(TRACE_ENV) and Path(trace_path).parent/'guard_visual')
    controller = FluxShieldController(config, episode, args, trace_path, method='flux', client=client,
        immediate_replan=True, reset_policy=lambda k: client.reset(k, episode_seed=int(episode.get('episode_seed', 0))),
        request_policy=lambda plan: client.pointgoal_step(plan['goal_forward_left_m'], plan['rgb_rgb'], plan['depth_m']))
    client.context = lambda: (controller.mount, controller.intrinsic, speed_of(controller.poses), controller.poses[-1])
    client.on_alpha = lambda alpha: scale_speed(controller.tracker, alpha)
    controller.runtime_config = config
    return controller
