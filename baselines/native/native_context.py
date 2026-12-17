"""Control metadata for policies whose images come from the actual native rig."""
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class NativeControlContext:
    goal_forward_left_m: np.ndarray
    measured_ego_vw: np.ndarray
    public_step: int
    sim_time_s: float


def uses_native_context(config, *, v4=False):
    mode=config.get('native_context_mode','benchmark')
    views=config.get('camera_profile',{}).get('views',[])
    return bool(not v4 and views and (mode=='native' or
        (mode=='depth_only' and all(v.get('depth') and not v.get('rgb') for v in views))))


def native_control_context(pose,goal,step,timestamp,velocity):
    pose=np.asarray(pose,float);goal=np.asarray(goal,float)
    if pose.ndim!=1 or pose.size<5 or goal.shape!=(3,) or not np.isfinite(pose[:5]).all() or not np.isfinite(goal).all():
        raise ValueError('invalid robot pose or point goal')
    if isinstance(step,bool) or not isinstance(step,int) or step<0:
        raise ValueError('public_step must be a nonnegative integer')
    timestamp=float(timestamp);lower=max(0.,(step-1)*.1);upper=step*.1
    tolerance=max(1e-5,upper*2.**-23)
    if not math.isfinite(timestamp) or not lower-tolerance<=timestamp<=upper+tolerance:
        raise ValueError('observation time lies outside the public action window')
    velocity=np.array(velocity,dtype=np.float32,copy=True)
    if velocity.shape!=(2,) or not np.isfinite(velocity).all():
        raise ValueError('measured ego velocity must be finite [forward m/s,left rad/s]')
    dx,dy=(goal[:2]-pose[:2])/100.;yaw=math.radians(pose[4])
    local=np.array([dx*math.cos(yaw)+dy*math.sin(yaw),dx*math.sin(yaw)-dy*math.cos(yaw)],np.float32)
    local.setflags(write=False);velocity.setflags(write=False)
    return NativeControlContext(local,velocity,step,timestamp)
