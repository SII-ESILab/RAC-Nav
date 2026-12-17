"""OmniNav's released executor uses its first radius and learned bearing head."""
import numpy as np


REVISION = 'omninav_native_polar_arrival_v3'


def first_polar_waypoint(result):
    points=np.asarray(result['action'],dtype=float)
    angles=np.asarray(result['recover_angle'],dtype=float).reshape(-1)
    if points.ndim!=2 or points.shape[1]!=2 or not len(points) or not len(angles):
        raise ValueError('OmniNav needs its native Nx2 waypoints and recover_angle head')
    radius=float(np.linalg.norm(points[0]));theta=float(angles[0])
    if not np.isfinite([radius,theta]).all():
        raise ValueError('OmniNav returned non-finite native polar action')
    # Habitat rotates forward about +UP: positive theta is robot-left.
    pose=np.array([[radius*np.cos(theta),radius*np.sin(theta),theta]])
    return pose,dict(result,native_radius_m=radius,native_bearing_rad=theta,
        native_waypoint_index=0,adapter_revision=REVISION)


def arrival_paced_output(output,config):
    """Execute a native OmniNav waypoint the way the released executor paces it.

    The released evaluator issues one GO_TOWARD_POINT(r, theta) per model call
    and observes again only after the agent has arrived. The physical tracker
    must not brake to zero at the waypoint before the next decision, so the
    straight segment is continued along the same native bearing; the next model
    call is triggered on arrival at the native waypoint, so the continuation is
    never followed past it without a fresh decision.
    Other outputs are returned unchanged with ``None``.
    """
    raw=output.get('raw') or {}
    if raw.get('adapter_revision')!=REVISION:
        return output,None
    xy=np.asarray(output['xy_m'],dtype=float);yaw=np.asarray(output['path_yaw_rad'],dtype=float)
    if xy.shape!=(1,2) or yaw.shape!=(1,):
        raise ValueError('OmniNav arrival pacing expects one native polar waypoint')
    theta=float(yaw[0]);lookahead=float(config.desired_speed_m_s)*float(config.dt_s)*int(config.horizon_steps)
    extension=xy[0]+lookahead*np.array([np.cos(theta),np.sin(theta)])
    executed=dict(output,xy_m=np.vstack((xy,extension[None])),path_yaw_rad=np.array([theta,theta]))
    radius=float(np.linalg.norm(xy[0]))
    yaw_equivalent=float(config.max_linear_speed_m_s)/float(config.max_angular_speed_rad_s)*abs(theta)
    arc=max(radius,yaw_equivalent)
    return executed,dict(segments=1,native_waypoint_equivalent_m=arc,continuation_m=lookahead,
        tolerance_m=0.02,timeout_s=arc/float(config.max_linear_speed_m_s)+2.0,
        pacing='native_waypoint_arrival_v1')
