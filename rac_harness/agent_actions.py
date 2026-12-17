"""Five bounded primitives executed through real public control ticks."""
import math

from .baseline_contracts import (
    BENCHMARK_MAX_LINEAR_SPEED_MPS, UNREAL_CHARACTER_TURN_RATE_DEG_S, yaw_rate_to_unreal_turn_input,
)

DT_S = .1
HUMAN_BATCHES = {(1, 1), (1, 1, 1, 1), (2,), (3,), (2, 2, 2), (3, 3, 3), (4,), (4, 4), (0,)}


def validate_actions(actions):
    if (not isinstance(actions, list) or not 1 <= len(actions) <= 5 or
            any(type(a) is not int or a not in range(5) for a in actions)):
        raise ValueError('step requires 1..5 integer action IDs in 0..4')
    if 0 in actions and (actions[-1] != 0 or actions.count(0) != 1):
        raise ValueError('no action may follow STOP')
    return actions


def validate_human_actions(actions, task_type):
    if task_type == 'pointgoal' and isinstance(actions, list) and any(type(a) is int and a == 0 for a in actions):
        raise ValueError('STOP is unavailable in PointGoal')
    actions = validate_actions(actions)
    if tuple(actions) not in HUMAN_BATCHES:
        raise ValueError('actions must match a single teleoperation key')
    return actions


class Primitives:
    def __init__(self, max_v, max_w):
        if not all(math.isfinite(x) and x > 0 for x in (max_v, max_w)):
            raise ValueError('positive calibrated actuator limits required')
        self.v, self.w = min(BENCHMARK_MAX_LINEAR_SPEED_MPS, max_v), min(.5, max_w)
        self.turn_limit = math.degrees(math.degrees(max_w))/UNREAL_CHARACTER_TURN_RATE_DEG_S
        self.remaining_ticks = 0
        self.action_id = None

    def start(self, action_id):
        validate_actions([action_id])
        self.action_id = action_id
        self.remaining_ticks = self.tick_count(action_id)
        self.ticks = self.remaining_ticks

    def tick_count(self, action_id):
        duration = {0:0., 1:.25/self.v, 2:math.radians(15)/self.w,
                    3:math.radians(15)/self.w, 4:.5}[action_id]
        return math.ceil(duration/DT_S-1e-9)

    def command(self):
        if self.remaining_ticks <= 0:
            raise RuntimeError('primitive has no unexecuted tick')
        # Distribute the requested rotation across whole public ticks, without overshoot.
        v = .25/(self.ticks*DT_S) if self.action_id == 1 else 0.
        w = math.radians(15)/(self.ticks*DT_S) * (1 if self.action_id == 2 else -1) if self.action_id in (2,3) else 0.
        return ((yaw_rate_to_unreal_turn_input(w, max_turn_input=self.turn_limit), v*100.), 0, 0)

    def executed_tick(self):
        if self.remaining_ticks <= 0:
            raise RuntimeError('unrequested control tick')
        self.remaining_ticks -= 1
