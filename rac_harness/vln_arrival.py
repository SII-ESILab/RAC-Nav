"""VLN arrival: explicit STOP near the fixed navigation anchor, without heading labels."""
import json
import math
from pathlib import Path

from .result_integrity import object_sha256
from rac_navbench.vln.task import ARRIVAL, validate_task, protocol_for

VERSION = ARRIVAL


def load_task(root, episode):
    from .task_episode import load_task_episode
    root = Path(root).resolve()
    matches = []
    for route in json.loads((root/'tasks/index.json').read_text())['routes']:
        if route['map_id'] != episode['map_id']:
            continue
        for paths in route['levels'].values():
            task = json.loads((root/paths['vln']).read_text())
            if task['source_episode_id'] == episode['episode_id']:
                if object_sha256(load_task_episode(root, paths['vln'])) != object_sha256(episode):
                    raise ValueError('VLN task and selected episode bytes disagree')
                validate_task(task)
                radius(task)
                scoring_episode(task, episode)
                matches.append(task)
    if len(matches) != 1:
        raise ValueError('expected exactly one bound VLN task')
    return matches[0]


def scoring_episode(task, episode):
    """Use the VLN reference locally in the scorer; never alter the shared episode."""
    anchor = task['stop_anchor_m']
    result = dict(episode, robot=dict(episode['robot'], goal=[float(x)*100 for x in anchor]))
    points = task.get('reference_path_m')
    if points is not None:
        if (len(points) < 2 or any(len(p) != 3 or not all(math.isfinite(x) for x in p) for p in points)
                or math.dist(points[0], [x/100 for x in episode['robot']['start'][:3]]) > .01
                or math.dist(points[-1], anchor) > .01):
            raise ValueError('VLN reference must join the shared start to its stop anchor')
        result['reference_path'] = dict(points=[[float(x)*100 for x in p] for p in points])
    elif math.dist(anchor, [x/100 for x in episode['robot']['goal']]) > .01:
        raise ValueError('adjusted VLN endpoint needs its matching reference path')
    return result


def radius(task):
    if task.get('scene_category') == 'mixed':
        return 2.
    value = protocol_for(task)['radius_m'].get(task['stop_context'])
    if value is None:
        raise ValueError('VLN stop context must be fixed before evaluation')
    return float(value)


def evaluate(task, navigation_pose_cm, *, stopped):
    if type(stopped) is not bool:
        raise ValueError('STOP must be an explicit boolean event')
    xyz = [float(x)/100. for x in navigation_pose_cm[:3]]
    anchor = task['stop_anchor_m']
    if len(xyz) != 3 or not all(math.isfinite(x) for x in xyz + list(anchor)):
        raise ValueError('invalid measured navigation pose or stop anchor')
    distance = math.hypot(xyz[0]-anchor[0], xyz[1]-anchor[1])
    limit = radius(task)
    return dict(task_id=task['task_id'], completion_protocol=VERSION,
        explicit_stop=stopped, success=stopped and distance <= limit,
        final_stop_anchor_distance_m=distance, radius_m=limit,
        stop_context_used='mixed_fixed_2m' if task.get('scene_category') == 'mixed' else task['stop_context'],
        final_yaw_required=False, floor_side_labels_required=False)
