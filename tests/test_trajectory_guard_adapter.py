import json
import unittest
from types import SimpleNamespace

import numpy as np
import pytest

from rac_harness import navdp_http
from rac_harness.baseline_contracts import goal_world_to_forward_left
from rac_harness.trajectory_guard_adapter import NativeClient, OracleWaypoint, unpack_proposals


@pytest.mark.parametrize('policy, algorithm', [('navdp','navdp'), ('navol','navol'), ('x-navdp','navdp-rl')])
def test_guard_uses_packaged_client_and_preserves_policy_protocol(monkeypatch, policy, algorithm):
    requests = []
    paths = np.zeros((1, 1, 24, 3))
    paths[..., 0] = np.arange(24) + 2

    class Session:
        def post(self, url, **kwargs):
            requests.append((url, kwargs))
            payload = (dict(algo=algorithm, episode_reseeded=True, benchmark_episode_seed=7)
                       if url.endswith('/navigator_reset') else
                       dict(trajectory=paths[:, 0].tolist(), all_trajectory=paths.tolist(), all_values=[[1.]]))
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: payload)

        def close(self):
            requests.append('closed')

    monkeypatch.setattr(navdp_http.requests, 'Session', Session)
    client = NativeClient(policy, SimpleNamespace(server_port=8090, server_timeout_s=3), {'episode_id':'sample'})
    try:
        client.pose = [100, 200, 300, 0, 90, 0]
        client.reset(np.eye(3), episode_seed=7)
        result = client.pointgoal_step([4, -1], np.zeros((8, 8, 3), np.uint8), np.ones((8, 8)))
    finally:
        client.close()
    reset, proposal, closed = requests
    assert reset[1]['json']['episode_seed'] == 7
    assert json.loads(proposal[1]['data']['goal_data']) == {'goal_x':[4.], 'goal_y':[-1.]}
    assert result['selected'][0][0] == (0. if policy == 'navol' else 2.)
    assert result['values'] == [1.] and closed == 'closed'
    if policy == 'x-navdp':
        assert reset[1]['json']['scene_name'] == 'sample' and 'stop_threshold' not in reset[1]['json']
        state = json.loads(proposal[1]['data']['state_data'])
        assert state['robot_pos'] == [[1., -2., 3.]]
        np.testing.assert_allclose(state['robot_quat'], [[0., 0., -2**-.5, 2**-.5]])
    else:
        assert reset[1]['json']['stop_threshold'] == -3. and 'state_data' not in proposal[1]['data']


class TrajectoryGuardAdapterTests(unittest.TestCase):
    def test_native_proposals_keep_metres_and_score_order(self):
        paths = np.zeros((1, 2, 24, 3))
        paths[:, 0, :, :2] = [1, -.5]
        paths[:, 1, :, :2] = [.5, .25]
        source = dict(selected=paths[:, 1], candidates=paths, values=np.array([[-2., 3.]]))
        actual = unpack_proposals(source)
        self.assertEqual(actual['selected'][0], [.5, .25, 0.])
        self.assertEqual(actual['candidates'][0][0], [1., -.5, 0.])
        self.assertEqual(actual['values'], [-2., 3.])
        with self.assertRaises(ValueError):
            unpack_proposals(dict(source, values=np.zeros((1, 3))))

    def test_oracle_uses_arc_metres_and_latches_goal_on_tick(self):
        episode = {'reference_path': {'points': [[0, 0, 0], [500, 0, 0], [500, 1500, 0]]},
                   'robot': {'goal': [500, 1505, 0]}}
        oracle = OracleWaypoint({}, episode)
        pose = [0, 0, 0, 0, 0, 0]
        first = json.loads(json.dumps(oracle.update(pose, 0)))
        self.assertEqual(first['chosen'], [500., 500., 0.])
        self.assertFalse(first['terminal_target'])
        np.testing.assert_array_equal(goal_world_to_forward_left(pose, oracle.target), [5., -5.])
        pose = [500, 550, 0, 0, 90, 0]
        self.assertIsNone(oracle.update(pose, 9))
        self.assertTrue(oracle.update(pose, 10)['terminal_target'])
        self.assertEqual(oracle.target.tolist(), episode['robot']['goal'])
        self.assertIsNone(oracle.update([0, 0, 0, 0, 0, 0], 20))
