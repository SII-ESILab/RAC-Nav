import json

import numpy as np
import pytest

from rac_harness.vln_arrival import evaluate
from rac_navbench.scripts.indoor_crowd_runtime import prewarm_navmesh_map_id
from rac_navbench.vln.task import validate_task


def test_surface_prewarm_does_not_require_a_graph(tmp_path):
    (tmp_path / 'manifest.json').write_text(json.dumps({'map_id': 'Park'}))
    arrays = dict(actor_xyz_cm=[[0, 0, 98]], ground_xyz_cm=[[0, 0, 0]])
    np.savez(tmp_path / 'surface.npz', **arrays)
    assert prewarm_navmesh_map_id(tmp_path, 'Park') is None
    np.savez(tmp_path / 'surface.npz', **arrays, component_ids=[0])
    assert prewarm_navmesh_map_id(tmp_path, 'Park') == 'Park'


@pytest.fixture
def anchor():
    return dict(task_id='goal', task_type='sparse_route', source_route_family_id='r',
                source_episode_id='e', protocol_version='vln_instruction_arrival_v2',
                completion_protocol='vln_stop_anchor_v1', instruction='Stop at the tree.',
                instruction_accepted=True, scene_category='mixed', stop_context='mixed',
                target=dict(kind='area', id='tree', description='the tree'),
                stop_anchor_m=[0, 0, 0])


def test_anchor_without_authoring_records(anchor):
    validate_task(anchor)
    assert evaluate(anchor, [200, 0, 0], stopped=True)['success']
    assert not evaluate(anchor, [201, 0, 0], stopped=True)['success']
    assert not evaluate(anchor, [0, 0, 0], stopped=False)['success']


@pytest.mark.parametrize('change', [
    dict(stop_anchor_m=[0, 0, float('nan')]), dict(stop_context='unknown'),
    dict(instruction_accepted=False), dict(required_passages=['gate']),
    dict(radius_m=50), dict(completion_protocol='unsupported'),
    dict(reference_path_m=[[0, 1, 2]]),
])
def test_invalid_anchor_task_is_rejected(anchor, change):
    with pytest.raises(ValueError):
        validate_task({**anchor, **change})
