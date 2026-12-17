"""Native pose paths: retain heading without inventing model timestamps.

Timed plans and XYZ paths keep the frozen tracker's implementation. Pose paths
use measured SE(2) progress, including segments which rotate at constant XY.
"""
from dataclasses import dataclass
import math
import numpy as np
from rac_harness.trajectory_plan import TrajectoryPlan
from rac_harness.shared_trajectory_control import SharedTrajectoryTracker,_pose
from rac_harness.policy_sdk import VelocityAction


class NativeStopAction(VelocityAction):
    """An explicit policy STOP which also satisfies the public velocity API."""
    def __init__(self):super().__init__(0.,0.)


@dataclass(frozen=True,eq=False)
class PosePathPlan(TrajectoryPlan):
    path_yaw_rad: np.ndarray | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.is_timed or self.z_m is not None or self.path_yaw_rad is None:
            raise ValueError('pose path needs explicit spatial yaw, without Z or model timestamps')
        yaw=np.array(self.path_yaw_rad,dtype=float,copy=True)
        if yaw.shape!=(len(self.xy_m),) or not np.isfinite(yaw).all():
            raise ValueError('pose path yaw must be finite with one angle per XY waypoint')
        yaw.setflags(write=False);object.__setattr__(self,'path_yaw_rad',yaw)

    def to_dict(self):
        return dict(super().to_dict(),path_yaw_rad=self.path_yaw_rad.tolist(),
                    heading_alignment='measured_se2_path_progress_v1')


def plan_from_output(output):
    values={name:None if output.get(name) is None else np.asarray(output[name])
        for name in ('times_s','yaw_rad','linear_mps','angular_rps','z_m')}
    if output.get('path_yaw_rad') is not None:
        return PosePathPlan(xy_m=np.asarray(output['xy_m']),
            path_yaw_rad=np.asarray(output['path_yaw_rad']),**values)
    return TrajectoryPlan(xy_m=np.asarray(output['xy_m']),**values)


class NativeTrajectoryTracker(SharedTrajectoryTracker):
    def reset(self):
        super().reset();self.pose_path=None

    def invalidate_plan(self):
        super().invalidate_plan();self.pose_path=None

    def install(self,selected,request_pose_cm,installed_pose_cm,step=0,**kwargs):
        self.pose_path=None
        super().install(selected,request_pose_cm,installed_pose_cm,step,**kwargs)
        if not isinstance(selected,PosePathPlan):return
        xy=np.vstack((np.zeros((1,2)),selected.xy_m))
        yaw=np.unwrap(np.r_[0.,selected.path_yaw_rad])
        keep=np.r_[True,(np.linalg.norm(np.diff(xy,axis=0),axis=1)>1e-9)|(np.abs(np.diff(yaw))>1e-9)]
        xy,yaw=xy[keep],yaw[keep]
        # Equivalent metres parameterize references; no model time is assigned.
        # Projection uses measured translation and rotation, never wall time.
        self.yaw_radius=self.config.max_linear_speed_m_s/self.config.max_angular_speed_rad_s
        distance=np.linalg.norm(np.diff(xy,axis=0),axis=1)
        increments=np.maximum(distance,self.yaw_radius*np.abs(np.diff(yaw)))
        self.pose_path=np.column_stack((xy,yaw))
        self.pose_arc=np.r_[0.,np.cumsum(increments)]
        self.translation_arc=np.r_[0.,np.cumsum(distance)]
        self.pose_anchor,self.pose_basis=_pose(request_pose_cm)
        self.request_yaw_deg=float(request_pose_cm[4])
        self.pose_segment=0;self.pose_fraction=0.;self.progress=0.
        self.debug.update(trajectory_path_yaw_rad=selected.path_yaw_rad.tolist(),
            heading_alignment='measured_se2_path_progress_v1',pose_progress_equivalent_m=0.,
            pose_path_local_xy_yaw=self.pose_path.tolist())

    def _project_pose(self,current_pose_cm,current):
        local=(current-self.pose_anchor)@self.pose_basis
        yaw=math.radians(self.request_yaw_deg-current_pose_cm[4])
        last=len(self.pose_arc)-2
        while True:
            k=self.pose_segment;a,b=self.pose_path[k:k+2];direction=b-a
            yaw_near=yaw+2*math.pi*round((a[2]+self.pose_fraction*direction[2]-yaw)/(2*math.pi))
            delta=np.r_[local-a[:2],self.yaw_radius*(yaw_near-a[2])]
            vector=direction*np.array([1.,1.,self.yaw_radius])
            fraction=float(np.clip(np.dot(delta,vector)/np.dot(vector,vector),0.,1.))
            self.pose_fraction=max(self.pose_fraction,fraction)
            close=(np.linalg.norm(local-b[:2])<=.03 and
                   abs(math.atan2(math.sin(yaw-b[2]),math.cos(yaw-b[2])))<=.03)
            if close and k<last:
                self.pose_segment+=1;self.pose_fraction=0.;continue
            self.progress=float(self.pose_arc[k]+self.pose_fraction*(self.pose_arc[k+1]-self.pose_arc[k]))
            self.debug.update(pose_segment=k,pose_fraction=self.pose_fraction,
                pose_progress_equivalent_m=self.progress,
                progress_m=float(self.translation_arc[k]+self.pose_fraction*(self.translation_arc[k+1]-self.translation_arc[k])))
            return

    def control(self,current_pose_cm,step=0,*,sim_time_s=None,measured_velocity=None):
        if self.pose_path is None:
            return super().control(current_pose_cm,step,sim_time_s=sim_time_s,measured_velocity=measured_velocity)
        self.feedback_velocity(current_pose_cm,step,measured_velocity)
        if len(self.pose_arc)<2:return self.brake(current_pose_cm,step,measured_velocity=self._feedback_velocity)
        current,basis=_pose(current_pose_cm);self._project_pose(current_pose_cm,current)
        cfg=self.config
        speed=min(self.spatial_reference_speed(),(self.pose_arc[-1]-self.progress)/(cfg.dt_s*cfg.horizon_steps))
        query=np.minimum(self.pose_arc[-1],self.progress+np.arange(cfg.horizon_steps+1)*speed*cfg.dt_s)
        local=np.column_stack([np.interp(query,self.pose_arc,self.pose_path[:,j])for j in range(3)])
        world_ref=self.pose_anchor+local[:,:2]@self.pose_basis.T
        heading=local[:,2]+math.radians(current_pose_cm[4]-self.request_yaw_deg)
        heading-=2*math.pi*round(float(heading[0])/(2*math.pi))
        refs=np.column_stack(((world_ref-current)@basis,heading))
        # Derivatives follow the model heading, including signed reverse motion.
        segments=np.clip(np.searchsorted(self.pose_arc,query[:-1],side='right')-1,0,len(self.pose_arc)-2)
        derivative=np.diff(self.pose_path,axis=0)[segments]/np.diff(self.pose_arc)[segments,None]*speed
        controls=np.column_stack((np.sum(derivative[:,:2]*np.column_stack((np.cos(local[:-1,2]),np.sin(local[:-1,2]))),axis=1),derivative[:,2]))
        controls[query[:-1]>=self.pose_arc[-1]-1e-9]=0.
        bounds=self._acceleration_bounds(np.array([self.previous_linear_control,self.previous_angular_control]))
        # A pure native rotation keeps its position rather than cutting a chord.
        if np.linalg.norm(derivative[0,:2])<1e-10:
            bounds[0][0]=bounds[1][0]=np.clip(0.,bounds[0][0],bounds[1][0])
        translation_progress=self.debug['progress_m']
        action=self._solve_reference(current_pose_cm,current,basis,refs,world_ref,step,
            reference_controls=controls,first_control_bounds=bounds)
        self.debug.update(progress_m=translation_progress,reference_path_yaw_rad=local[:,2].tolist(),
                          reference_v_w=controls.tolist())
        return action
