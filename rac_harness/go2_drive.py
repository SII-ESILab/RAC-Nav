"""Go2 benchmark collision and ground following."""
import math

import numpy as np

from .robot_visuals import VisualRig, vector
from .wheeled_drive import (
    TRACE_DRAW, SweptBoxDrive, axes, rotation, spawn_evaluation_box,
)

SIZE_CM = (72., 34., 42.)
CAMERA_CM = (20., 0., 16.)
MODEL = 'go2_ground_following_box_v1'
MAX_RISE_CM = 8.
MAX_DROP_CM = 8.
MIN_FLOOR_NORMAL = math.cos(math.radians(30.))


def footprint_floor(rig, actor, position, yaw, floor, *, rise=MAX_RISE_CM):
    # Look below the high side of the footprint while descending inclines.
    heights = []
    trace_top = floor + rise + .1
    orientation = axes(yaw)
    half_xy = np.asarray(SIZE_CM[:2])/2-.25
    for signs in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        xy = position[:2] + orientation @ (half_xy*signs)
        hit = rig.call(
            'class:KismetSystemLibrary', 'LineTraceSingle',
            WorldContextObject=actor, Start=vector([*xy, trace_top]),
            End=vector([*xy, floor-44.]), TraceChannel='TraceTypeQuery1',
            bTraceComplex=False, ActorsToIgnore=[actor], **TRACE_DRAW)
        result = hit['OutHit']
        if not hit['ReturnValue']:
            return None, False
        height = float(result['ImpactPoint']['Z'])
        # An initial overlap reports the start of the ray as its impact.
        if result.get('bStartPenetrating') or height > floor+rise+.001:
            return None, True
        if result['ImpactNormal']['Z'] < MIN_FLOOR_NORMAL:
            return None, False
        heights.append(height)
    return max(heights), False


class EvaluationGo2Drive(SweptBoxDrive):
    """Translate a full-length oriented box and sweep every change in height."""

    def __init__(self, sim, start, yaw):
        rig = VisualRig(sim.api.client)
        def floor_at_start(ignore, floor):
            height, _ = footprint_floor(rig, ignore, start, yaw, floor, rise=42.)
            return height
        actor, center, self.center_height = spawn_evaluation_box(
            sim, rig, SIZE_CM, start, min_floor_normal=MIN_FLOOR_NORMAL, floor_at_start=floor_at_start)
        super().__init__(rig, actor, SIZE_CM)
        self.bind_robot(sim, center, yaw, CAMERA_CM)

    def sweep(self, offset, *, settle=False):
        result = self.rig.call(self.actor, 'K2_AddActorWorldOffset',
                               DeltaLocation=vector(offset), bSweep=True, bTeleport=False)
        hit = result['SweepHitResult']
        if not hit['bBlockingHit']:
            return False
        return not (settle and not hit['bStartPenetrating']
                    and hit['ImpactNormal']['Z'] >= MIN_FLOOR_NORMAL)

    def step_over_low_contact(self, target, floor, supported_floor):
        stopped, yaw = self.pose()
        remaining = [*(target[:2]-stopped[:2]), 0.]
        raised = floor+self.center_height+MAX_RISE_CM
        lift = raised-stopped[2]
        if np.linalg.norm(remaining) <= .05 or lift <= .05:
            return True
        if not self.turn_clear(stopped+[0., 0., lift], yaw, 0., translation=remaining):
            return True
        # A thin obstacle can fall between the endpoint support rays. Sweep
        # the remaining movement at step height, then settle onto real support.
        if self.sweep([0., 0., lift]):
            current, _ = self.pose()
            self.sweep([0., 0., stopped[2]-current[2]])
            return True
        blocked = self.sweep(remaining)
        if blocked:
            supported_floor = stopped[2]-self.center_height
        drop = supported_floor+self.center_height-raised
        if drop < -.05:
            blocked = self.sweep([0., 0., drop], settle=True) or blocked
        return blocked

    def step(self, forward, left, ccw, dt=.1):
        if left or not np.isfinite([forward, ccw, dt]).all() or not 0 < dt <= .1:
            raise ValueError('Go2 requires finite forward and yaw commands and 0 < dt <= 0.1 s')
        delta = -ccw*dt
        advance = forward*dt
        if not delta and not advance:
            return 'stationary'
        position, yaw = self.pose()
        if delta and not self.turn_clear(position, yaw, delta):
            return 'blocked_turn'
        offset = axes(yaw+delta/2)[:, 0] * advance
        floor = position[2]-self.center_height
        supported_floor, obstructed = footprint_floor(
            self.rig, self.actor, position+[*offset, 0.], yaw+delta, floor)
        if obstructed:
            return 'blocked'
        if supported_floor is None or floor-supported_floor > MAX_DROP_CM:
            # Start the query at valid support, since an already-overlapping
            # endpoint can hide the wall hit that made its floor rays invalid.
            if advance and not self.turn_clear(position, yaw+delta, 0., translation=[*offset, 0.]):
                return 'blocked'
            return 'unsupported_floor'
        dz = supported_floor-floor
        if dz > .05 and self.sweep([0., 0., dz]):
            return 'blocked'
        if delta:
            self.rig.call(self.actor, 'K2_SetActorRotation',
                          NewRotation=rotation(yaw+delta), bTeleportPhysics=False)
        if advance and self.sweep([*offset, 0.]):
            target = position+[*offset, 0.]
            return 'blocked' if self.step_over_low_contact(target, floor, supported_floor) else 'moved'
        if dz < -.05 and self.sweep([0., 0., dz], settle=True):
            return 'blocked'
        return 'moved'
