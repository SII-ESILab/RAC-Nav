"""Identity and robot-frame output of the corrected native NavOL entry point."""
from pathlib import Path
import numpy as np


REVISION = 'navol_native_rgbd_v2'


def initialization_path(root):
    return Path(root)/'pointgoal/NavOL/.weights/models/navdp-cross-modal.ckpt'


def centered_trajectories(result):
    """The first decoded sample is the present pose, not commanded motion."""
    selected=np.asarray(result['trajectory_m'])
    candidates=np.asarray(result['candidate_xy_m'])
    xy=selected[:,:2]
    return xy-xy[:1], dict(selected_xyz=selected, candidates=candidates-candidates[:,:1],
        critic_scores=result['critic_values'],selected_origin_xy_m=xy[0],adapter_revision=REVISION)
