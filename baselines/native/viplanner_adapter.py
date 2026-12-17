"""Released ViPlanner goal projection and the assets that determine inference."""
from pathlib import Path
import numpy as np

REVISION = 'viplanner_projected_goal_v2'


def goal_limit(train_cfg):
    data = train_cfg.data_cfg
    return float((data[0] if isinstance(data, list) else data).max_goal_distance)


def project_goal(goal, limit):
    """Crop in the body frame, before applying the camera extrinsic transform."""
    result = np.asarray(goal, dtype=np.float64).copy()
    if result.shape != (3,) or not np.isfinite(result).all() or not np.isfinite(limit) or limit <= 0:
        raise ValueError('ViPlanner requires a finite XYZ goal and positive trained goal distance')
    distance = float(np.linalg.norm(result[:2]))
    cropped = distance > limit
    if cropped:
        result[:2] = result[:2] / distance * (limit / 2.)
    return result, dict(adapter_revision=REVISION, body_goal_xyz_m=np.asarray(goal).tolist(),
        projected_body_goal_xyz_m=result.tolist(), goal_distance_m=distance,
        max_goal_distance_m=limit, goal_projection_applied=cropped)


def auxiliary_paths(project, checkpoint):
    project = Path(project)
    return dict(training_config=Path(checkpoint).parent/'model.yaml',
        semantic_checkpoint=project/'deployment/mask2former/model.pth',
        semantic_config=project/'deployment/mask2former/mask2former_r50_coco.py')


def auxiliary_identity(project, checkpoint):
    from rac_harness.result_integrity import file_sha256 as file_digest
    return {name:file_digest(path) for name,path in auxiliary_paths(project, checkpoint).items()}
