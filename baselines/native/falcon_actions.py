"""Social-HM3D discrete action increments, executed within UE actuator limits.

Official falcon_hm3d.yaml uses 25 m/s and +/-10 rad/s; DiscreteBaseVelAction
integrates once at ctrl_freq=120 Hz. UE retains its measured 0.1 s control step.
"""
import math
import numpy as np

FORWARD_M=25./120.
TURN_RAD=10./120.


def pointgoal_polar(forward_left_m):
    goal=np.asarray(forward_left_m,dtype=float)
    if goal.shape!=(2,) or not np.isfinite(goal).all():
        raise ValueError('Falcon PointGoal must be finite [forward,left] meters')
    return np.array([np.linalg.norm(goal),math.atan2(goal[1],goal[0])],np.float32)


def primitive(action,spec):
    if type(action) is not int or action not in (0,1,2,3):
        raise ValueError('Falcon action must be an ID in [0,3]')
    if action==0:return dict(kind='stop',ticks=0)
    dt=float(spec['control_dt_s'])
    limit=float(spec['max_linear_mps'] if action==1 else spec['max_angular_rps'])
    if not math.isclose(dt,.1) or not math.isfinite(limit) or limit<=0:
        raise ValueError('Falcon requires the public 0.1 s clock and finite actuator limits')
    amount=FORWARD_M if action==1 else TURN_RAD
    ticks=max(1,math.ceil(amount/(limit*dt)-1e-12))
    speed=amount/(ticks*dt)
    return dict(kind='velocity',ticks=ticks,
        velocity_mps_rps=[speed,0.] if action==1 else [0.,speed if action==2 else -speed],
        native_displacement_m=FORWARD_M if action==1 else 0.,
        native_yaw_increment_rad=0. if action==1 else TURN_RAD if action==2 else -TURN_RAD)
