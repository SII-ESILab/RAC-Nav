"""Evaluation termination for sustained human contact, using simulation time."""
from collections import deque
import math
from contextlib import nullcontext

import numpy as np

from rac_navbench.data.robot_body_geometry import body_segment_gaps, pedestrian_body, robot_body_profile


class ContactStuckEarlyStopper:
    window_s = 5.
    contact_fraction = .8
    max_displacement_cm = 50.

    def __init__(self, body_profile, dimensions_cm=None, *, capsule_cm=None):
        self.half_box = None
        self.capsule = None
        if capsule_cm is not None:
            radius, half = map(float, capsule_cm)
            if not math.isfinite(radius+half) or not 0 < radius <= half or dimensions_cm is not None:
                raise ValueError('invalid measured capsule dimensions')
            self.capsule = radius, half
        if dimensions_cm is not None or body_profile in ('go2w', 'dingo_o'):
            self.half_box = np.asarray(dimensions_cm, dtype=float) / 2
            if self.half_box.shape != (3,) or not np.isfinite(self.half_box).all() or min(self.half_box) <= 0:
                raise ValueError('Measured box dimensions required')
        elif body_profile not in ('go2', 'g1'):
            raise ValueError('Explicit calibrated body profile required')
        self.body_profile = body_profile
        self.rows = deque()

    def __call__(self, row):
        try:
            stamp = float(row['sim_time_s'])
            robot = np.asarray(row['physical_robot_pose'][:3], float)
            people = row['nearby_agents']
            if not math.isfinite(stamp) or robot.shape != (3,) or not np.isfinite(robot).all() or not isinstance(people, list):
                raise ValueError('Incomplete contact observation')
            contact = False
            with robot_body_profile(self.body_profile) if self.half_box is None else nullcontext():
                for person in people:
                    if person['type'] != 'human':
                        continue
                    if person.get('present') is False and person.get('activity_command_acknowledged') is True:
                        continue
                    pose = np.asarray(person['pose'][:3], float)
                    if pose.shape != (3,) or not np.isfinite(pose).all():
                        raise ValueError('Incomplete human pose')
                    if self.capsule is not None:
                        radius, half = self.capsule
                        human_r, human_half = pedestrian_body(person)
                        dx, dy, dz = pose-robot
                        vertical_gap = max(0., abs(dz) - (half-radius) - (human_half-human_r))
                        gap = math.hypot(dx, dy, vertical_gap) - radius - human_r
                    elif self.half_box is None:
                        gap = body_segment_gaps(np.stack([robot, robot]), np.stack([pose, pose]), person)[0]
                    else:
                        yaw = math.radians(row['physical_robot_pose'][4])
                        dx, dy, dz = pose-robot
                        c, s = math.cos(yaw), math.sin(yaw)
                        radius, height = pedestrian_body(person)
                        local = np.abs([dx*c+dy*s, -dx*s+dy*c, dz])
                        distance = np.maximum(0., local-self.half_box-[0., 0., height-radius])
                        gap = np.linalg.norm(distance)-radius
                    contact |= gap <= 0.
        except (KeyError, TypeError, ValueError):
            self.rows.clear()
            return None
        # Missing/repeated time samples cannot establish sustained contact.
        if self.rows and not 0. < stamp-self.rows[-1][0] <= .150001:
            self.rows.clear()
        self.rows.append((stamp, robot.copy(), bool(contact)))
        start = stamp-self.window_s
        while len(self.rows) > 1 and self.rows[1][0] <= start+1e-7:
            self.rows.popleft()
        if self.rows[0][0] > start+1e-7 or not contact:
            return None
        rows = list(self.rows)
        # Left-held contact integrates only observed intervals, never wall time.
        duration = sum(max(0., b[0]-max(a[0], start))*a[2] for a, b in zip(rows, rows[1:]))
        displacement = max(float(np.linalg.norm(p[:2]-rows[0][1][:2])) for _, p, _ in rows)
        if duration+1e-7 < self.window_s*self.contact_fraction or displacement > self.max_displacement_cm:
            return None
        return dict(result='stuck_timeout', reason='sustained_human_contact_without_motion',
            early_stop_triggered=True, contact_stuck_version='human_contact_stuck_5s_v1',
            window_s=self.window_s, window_contact_fraction=duration/self.window_s,
            window_max_displacement_cm=displacement, window_start_sim_time_s=start,
            window_end_sim_time_s=stamp, body_profile=self.body_profile,
            contact_duration_censored=True, baseline_controller_modified=False)
