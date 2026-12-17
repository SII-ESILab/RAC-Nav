import json
from types import SimpleNamespace

import numpy as np
import pytest

from rac_harness.robot_visuals import (
    G1_ASSET, VisualRig, install_robot_visual, load_visual_profile, stage_visual_assets,
)


def package(tmp_path):
    assets = tmp_path/'source'; assets.mkdir()
    np.savez_compressed(assets/'standing_visual.npz', vertices_0=np.zeros((3,3)))
    (assets/'visual_manifest.json').write_text('{}')
    (assets/'LICENSE').write_text('upstream license')
    root = tmp_path/'package'; root.mkdir()
    stage_visual_assets(root,assets)
    (root/'manifest.json').write_text(json.dumps(dict(robot_visuals='configs/robot_visuals.json')))
    return root


def test_portable_assets_and_profile_keep_release_capsules(tmp_path):
    root = package(tmp_path)
    go2 = load_visual_profile(root,'unitree_go2')
    g1 = load_visual_profile(root,'unitree_g1')
    assert [go2['radius_cm'],go2['half_height_cm']] == [32,32]
    assert [g1['radius_cm'],g1['half_height_cm']] == [25,70]
    assert g1['asset'] == G1_ASSET
    assert go2['geometry'].startswith(str(root))
    assert load_visual_profile(root,'dingo') is None
    (root/'robot_visuals/go2/LICENSE').write_text('changed')
    with pytest.raises(ValueError,match='checksum'): load_visual_profile(root,'unitree_go2')


def test_legacy_source_stays_opt_out_and_paths_stay_inside(tmp_path):
    (tmp_path/'manifest.json').write_text('{}')
    assert load_visual_profile(tmp_path,'unitree_go2') is None
    (tmp_path/'manifest.json').write_text('{"robot_visuals":"../outside.json"}')
    with pytest.raises(ValueError,match='escapes'): load_visual_profile(tmp_path,'unitree_go2')


def test_owner_and_failed_native_commands_rejected():
    client = SimpleNamespace(request=lambda *a,**kw: '{"ReturnValue":{"name":"Human"}}')
    with pytest.raises(RuntimeError,match='another actor'):
        VisualRig(client).owned(dict(name='Mesh'),'Robot')
    client.request=lambda *a,**kw: 'error component not found'
    with pytest.raises(RuntimeError,match='command failed'): VisualRig(client).request('test')
    # UE also returns false for a successful location no-op, not just errors.
    client.request=lambda *a,**kw: '{"ReturnValue":false}'
    assert VisualRig(client).call('Robot','K2_SetActorLocation')['ReturnValue'] is False


def test_setup_cannot_run_during_navigation():
    sim = SimpleNamespace(api=SimpleNamespace(client=SimpleNamespace(request=lambda *a,**kw:'false')),robot_name='Robot')
    with pytest.raises(RuntimeError,match='paused'): install_robot_visual(sim,{})
