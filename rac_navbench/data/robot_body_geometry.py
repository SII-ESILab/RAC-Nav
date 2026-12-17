"""Scoped robot bodies and exact continuous vertical-capsule clearance (cm)."""
from contextlib import contextmanager
from contextvars import ContextVar
import math
import numpy as np

_PROFILE = ContextVar('robot_body_profile', default='legacy')

@contextmanager
def robot_body_profile(name):
    if name not in ('legacy', 'go2', 'g1'):
        raise ValueError('unknown robot body profile')
    token = _PROFILE.set(name)
    try:
        yield
    finally:
        _PROFILE.reset(token)

def body_profile():
    return _PROFILE.get()

def robot_body():
    if body_profile() == 'g1':
        from rac_harness._runtime.unrealzoo.robot_geometry import G1_CAPSULE_RADIUS_CM, G1_CAPSULE_HALF_HEIGHT_CM
        return G1_CAPSULE_RADIUS_CM, G1_CAPSULE_HALF_HEIGHT_CM
    return (32., 32.) if body_profile() == 'go2' else (42., 96.)

def pedestrian_body(person=None):
    person = person or {}
    radius = float(person.get('body_radius_cm', person.get('capsule_radius_cm', person.get('radius_cm', 42.))))
    height = float(person.get('body_half_height_cm', person.get('capsule_half_height_cm', person.get('half_height_cm', 96.))))
    if not math.isfinite(radius+height) or radius < 0 or height < radius:
        raise ValueError('invalid pedestrian capsule')
    return radius, height

def capsule_segment_gaps(robot, human, person=None):
    """Exact minimum surface gap on each synchronized linear centre segment.

    Split at vertical spine-overlap transitions, then minimize the quadratic
    squared distance on each piece. Coordinates already are capsule centres.
    """
    rr, rh = robot_body()
    pr, ph = pedestrian_body(person)
    spine = rh-rr+ph-pr
    relative = np.asarray(robot, float)-np.asarray(human, float)
    gaps = []
    for start, delta in zip(relative[:-1], np.diff(relative, axis=0)):
        cuts = [0., 1.]
        if abs(delta[2]) > 1e-20:
            cuts.extend(u for z in (-spine, spine) if 0. < (u := (z-start[2])/delta[2]) < 1.)
        cuts.sort()
        squared = math.inf
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            z = start[2]+delta[2]*(lo+hi)*.5
            a, b = start.copy(), delta.copy()
            if z > spine:
                a[2] -= spine
            elif z < -spine:
                a[2] += spine
            else:
                a[2] = b[2] = 0.
            u = np.clip(-np.dot(a,b)/max(np.dot(b,b), 1e-20), lo, hi)
            squared = min(squared, float(np.dot(a+u*b, a+u*b)))
        gaps.append(math.sqrt(max(0., squared))-rr-pr)
    return np.asarray(gaps)

def body_segment_gaps(robot, human, person=None):
    """G1/Go2 exact capsule gap; legacy retains its XY/height box semantics."""
    if body_profile() != 'legacy':
        return capsule_segment_gaps(robot, human, person)
    relative = np.asarray(robot)-np.asarray(human)
    delta = np.diff(relative, axis=0)
    u = np.clip(-np.sum(relative[:-1,:2]*delta[:,:2], axis=1)/np.maximum(np.sum(delta[:,:2]**2, axis=1),1e-20),0.,1.)
    gaps = np.linalg.norm(relative[:-1,:2]+u[:,None]*delta[:,:2], axis=1)-84.
    dz = relative[:,2]
    same = (np.minimum(abs(dz[:-1]), abs(dz[1:])) <= 192.) | (dz[:-1]*dz[1:] <= 0.)
    return np.where(same, gaps, np.inf)
