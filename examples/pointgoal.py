"""Minimal PointGoal interface example without obstacle avoidance."""
import math
from pathlib import Path

import numpy as np

from rac_harness.policy_sdk import VelocityAction


class TurnAndGo:
    def reset(self, observation_spec, action_spec, *, seed):
        self.limits = action_spec

    def act(self, observation):
        forward, left = observation.goal_forward_left_m
        angle = math.atan2(left, forward)
        bound = self.limits.max_angular_rps
        speed = min(0.3, self.limits.max_linear_mps, math.hypot(forward, left))
        return VelocityAction(speed if abs(angle) < 0.2 else 0.0,
                              max(-bound, min(bound, angle)))


def create(*, config, checkpoint):
    return TurnAndGo()


if __name__ == "__main__":
    # Synthetic sensor input for check-policy. Never read a benchmark episode.
    import sys
    path = Path(sys.argv[1])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        np.savez(handle, rgb_bgr=np.zeros((360, 640, 3), dtype=np.uint8),
                 depth_cm=np.full((360, 640), 200, dtype=np.float32),
                 robot_pose_cm=np.zeros(6), goal_world_cm=[200., 0., 0.])
