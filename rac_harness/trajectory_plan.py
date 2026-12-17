"""Explicit robot-frame spatial paths and timed trajectories for shared control.

Lengths are unrestricted. XY uses forward/left meters; yaw and yaw rate are
left-positive radians. Spatial XYZ must never be interpreted as XY/yaw.
"""
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True, eq=False)
class TrajectoryPlan:
    xy_m: np.ndarray
    times_s: np.ndarray | None = None
    yaw_rad: np.ndarray | None = None
    linear_mps: np.ndarray | None = None
    angular_rps: np.ndarray | None = None
    z_m: np.ndarray | None = None

    def __post_init__(self):
        xy = np.asarray(self.xy_m, dtype=float)
        if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 1 or not np.isfinite(xy).all():
            raise ValueError('trajectory XY must be finite nonempty Nx2')
        if self.times_s is None and any(value is not None for value in
                                       (self.yaw_rad, self.linear_mps, self.angular_rps)):
            raise ValueError('yaw and velocity references require explicit trajectory times')
        for name in ('xy_m', 'times_s', 'yaw_rad', 'linear_mps', 'angular_rps', 'z_m'):
            value = getattr(self, name)
            if value is None:
                continue
            value = np.array(value, dtype=float, copy=True)
            if name != 'xy_m' and value.shape != (len(xy),):
                raise ValueError(f'{name} must have one value per trajectory point')
            if not np.isfinite(value).all():
                raise ValueError(f'{name} must be finite')
            if name == 'times_s' and (value[0] < 0 or np.any(np.diff(value) <= 0)):
                raise ValueError('trajectory times must be nonnegative and strictly increasing')
            value.setflags(write=False)
            object.__setattr__(self, name, value)

    @property
    def is_timed(self):
        return self.times_s is not None

    @classmethod
    def from_spatial(cls, points):
        values = np.asarray(points, dtype=float)
        if values.ndim != 2 or values.shape[1] not in (2, 3):
            raise ValueError('spatial path must be Nx2 XY or Nx3 XYZ')
        return cls(values[:, :2], z_m=values[:, 2] if values.shape[1] == 3 else None)

    @classmethod
    def from_timed(cls, values, *, dt_s=None, times_s=None):
        values = np.asarray(values, dtype=float)
        if values.ndim != 2 or values.shape[1] != 5:
            raise ValueError('timed trajectory must be Nx5 [x,y,yaw,v,w]')
        if (dt_s is None) == (times_s is None):
            raise ValueError('specify exactly one of dt_s or times_s')
        if dt_s is not None:
            dt_s = float(dt_s)
            if not math.isfinite(dt_s) or dt_s <= 0:
                raise ValueError('trajectory dt_s must be finite and positive')
            times_s = (np.arange(len(values)) + 1) * dt_s
        return cls(values[:, :2], times_s=times_s, yaw_rad=values[:, 2],
                   linear_mps=values[:, 3], angular_rps=values[:, 4])

    def to_dict(self):
        return {name: None if getattr(self, name) is None else getattr(self, name).tolist()
                for name in ('xy_m', 'times_s', 'yaw_rad', 'linear_mps', 'angular_rps', 'z_m')}
