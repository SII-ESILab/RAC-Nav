import time

import numpy as np
import pytest

from rac_harness import agent_guard
from rac_harness.agent_guard import (
    CONTACT_M, MIN_DETOUR_M, REACH_M, PersonTracker, TrajectoryShield, clearances, free_arcs, guard_distance, upright_obstacles)
from rac_harness.flux_shield import ShieldedClient, speed_of

HALF = .32


def box(x, y, z, n=14):
    g = np.stack(np.meshgrid(np.linspace(*x, n), np.linspace(*y, n), np.linspace(*z, n)), -1).reshape(-1, 3)
    g[:, 2] -= HALF
    return g


def person(x, y=0.):
    return box((x, x+.12), (y-.2, y+.2), (0., 1.2))


def fan(offsets, length=2., n=24):
    """Candidates that bend to a lateral offset at their end."""
    t = np.linspace(1/n, 1., n)
    return np.stack([np.c_[t*length, o*t**1.5, 0*t] for o in offsets])


OFFSETS = np.linspace(-3., 3., 16)
CANDIDATES = fan(OFFSETS)
SCORES = -np.abs(OFFSETS)           # the policy likes going straight
STRAIGHT = fan([0.])[0]


@pytest.fixture
def everything_moves(monkeypatch):
    """Treat every obstacle as a stationary moving one, to test selection apart from motion detection."""
    monkeypatch.setattr(agent_guard.MotionTracker, 'update', lambda self, o, pose: (np.ones(len(o), bool), np.zeros((len(o), 2))))
    monkeypatch.setattr(agent_guard, 'MOTION_MIN_M', 0.)


def test_stopping_distance_follows_speed():
    assert guard_distance(0.) == CONTACT_M and guard_distance(1.) == pytest.approx(1.3) and REACH_M >= guard_distance(1.)
    assert guard_distance(.5) == pytest.approx(.5+.15+.125)
    assert speed_of([[0, 0], [10, 0], [20, 0]]) == pytest.approx(1.)


def test_only_upright_surfaces_become_obstacles():
    floor, kerb = box((.2, 3.), (-1, 1), (0., 0.)), box((.8, 1.6), (-1, 1), (.0, .18))
    assert not len(upright_obstacles(np.vstack((floor, kerb)), HALF))
    for rise, tread in ((.15, .30), (.17, .28), (.18, .25)):
        steps = np.vstack([np.vstack((box((.7+tread*k, .7+tread*k+.001), (-.6, .6), (rise*k, rise*(k+1))),
                                      box((.7+tread*k, .7+tread*(k+1)), (-.6, .6), (rise*(k+1), rise*(k+1)+.001)))) for k in range(9)])
        arcs, _ = free_arcs(STRAIGHT[None], upright_obstacles(steps, HALF), REACH_M)
        assert np.isinf(arcs[0]), (rise, tread)
    assert len(upright_obstacles(person(1.), HALF)) and len(upright_obstacles(box((1., 1.01), (-1, 1), (0, 2.), 30), HALF))


def test_paths_are_judged_over_their_own_length_and_corridor():
    obstacles = upright_obstacles(person(1.2), HALF)
    short, straight, side = fan([0.], .5), fan([0.]), fan([1.5])
    arcs, lengths = free_arcs(np.concatenate((short, straight, side)), obstacles, REACH_M)
    assert np.isinf(arcs[0]) and .6 < arcs[1] < 1.2 and lengths[0] == pytest.approx(.5, abs=.01)
    walker = np.array([[1.5, -1.5]])                         # 1.5 m right, walking left at 1 m/s
    assert np.isinf(free_arcs(straight, walker, REACH_M)[0][0])
    assert 1. < free_arcs(straight, walker, REACH_M, np.array([[0., 1.]]), 1.)[0][0] < 1.6
    assert np.isinf(free_arcs(straight, walker, REACH_M, np.array([[0., -1.]]), 1.)[0][0])     # walking away


def test_clearances_split_the_view():
    r = clearances(box((1.5, 1.6), (1., 1.2), (0, 1.2)), HALF)
    assert r['left_clear_m'] < 2.2 and r['right_clear_m'] == 6. and r['center_clear_m'] == 6.


def test_wrapper_changes_only_the_executed_candidate_and_is_fast(everything_moves):
    depth = np.full((360, 640), 30.)
    v, u = np.mgrid[0:360, 0:640]
    depth[(np.abs((u-319.5)/320*1.0) < .2) & (np.abs((v-179.5)/320*1.0) < .5)] = 1.0
    mount = np.eye(4)
    mount[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
    mount[:3, 3] = [.2, 0, .23]
    inner = type('C', (), dict(timeout_s=1, reset=lambda *a, **k: {}, close=lambda self: None, pointgoal_step=lambda self, g, r, d: dict(
        selected=STRAIGHT[:, :2].tolist(), candidates=CANDIDATES.tolist(), values=SCORES.tolist(), selected_index=7)))()
    log = []
    c = ShieldedClient(inner, TrajectoryShield(HALF), lambda: (mount, [[320, 0, 319.5], [0, 320, 179.5], [0, 0, 1]], 1.), log.append)
    out = c.pointgoal_step([5, 0], None, depth)
    assert out['selected'] != STRAIGHT[:, :2].tolist() and out['candidates'] == CANDIDATES.tolist() and log[0]['state'] in ('RESELECT', 'DWA')
    started = time.perf_counter()
    for _ in range(10):
        c.pointgoal_step([5, 0], None, depth)
    assert (time.perf_counter()-started)/10 < .05


def _world_to_robot(points, pose):
    """World-metre points (x, y, z) into the robot frame of a UE pose [cm.., yaw deg at index 4]."""
    yaw = np.radians(pose[4])
    d = points[:, :2]-np.asarray(pose[:2])/100.
    f = d@np.array([np.cos(yaw), np.sin(yaw)])
    l = d@np.array([np.sin(yaw), -np.cos(yaw)])
    return np.c_[f, l, points[:, 2]]


def test_a_walker_closing_from_the_side_blocks_but_a_wall_passed_while_driving_does_not():
    yaw = 30.
    heading = np.array([np.cos(np.radians(yaw)), np.sin(np.radians(yaw))])
    left = np.array([np.sin(np.radians(yaw)), -np.cos(np.radians(yaw))])
    wall = box((-1., 4.), (.55, .6), (0., 1.5), 60)                           # in an aligned frame, beside the path
    wall_world = np.c_[wall[:, :1]*heading+wall[:, 1:2]*left, wall[:, 2:]]
    s, w = TrajectoryShield(HALF), TrajectoryShield(HALF)
    for k in range(14):
        at = k*.1*heading                                                     # driving at 1 m/s
        pose = [at[0]*100, at[1]*100, 0., 0., yaw, 0.]
        # a person 2.6 m ahead of the start and 1.6 m to the right, walking left at 1 m/s into the path
        body = person(0., 0.)
        centre = 2.6*heading+(-1.6+.1*k)*left
        walker = np.c_[body[:, :1]*heading+body[:, 1:2]*left+centre, body[:, 2:]]
        _, record = s.select(CANDIDATES[7:9], SCORES[7:9], STRAIGHT, _world_to_robot(walker, pose), 1., pose)
        _, plain = w.select(CANDIDATES[7:9], SCORES[7:9], STRAIGHT, _world_to_robot(wall_world, pose), 1., pose)
        assert plain['moving'] == 0 and plain['native_free_m'] is None
    assert record['moving'] > 0


def test_a_person_standing_beside_the_path_is_not_moving():
    s = TrajectoryShield(HALF)
    for k in range(6):
        pose = [k*10., 0., 0., 0., 0., 0.]
        standing = person(2., 0.)+np.array([0., -.9, 0.])
        _, record = s.select(CANDIDATES, SCORES, STRAIGHT, _world_to_robot(standing, pose), 1., pose)
    assert record['moving'] == 0


def test_static_surfaces_never_steer_or_stop_the_robot():
    pillar = box((1.8, 2.3), (.25, .5), (0., 1.5), 30)                     # passed at 0.25 m
    wall = box((3.2, 3.3), (-2.4, 2.4), (0, 1.5), 40)                      # driven up to
    doorway = np.vstack((box((2.5, 2.6), (.45, .9), (0, 2.)), box((2.5, 2.6), (-.9, -.45), (0, 2.))))
    world = np.vstack((pillar, wall, doorway))
    s, actions = TrajectoryShield(HALF), set()
    for k in range(21):                                                     # up to 1.2 m from the wall
        pose = [k*10., 0., 0., 0., 0., 0.]                                  # 1 m/s straight ahead
        _, record = s.select(CANDIDATES, SCORES, STRAIGHT, _world_to_robot(world, pose), 1., pose)
        actions.add(record['action'])
        assert not s.blocked and record['moving'] == 0
    assert actions == {'kept'}
    pose = [27*10., 0., 0., 0., 0., 0.]                                     # 0.5 m from the wall at 1 m/s: cannot stop
    _, record = s.select(CANDIDATES, SCORES, STRAIGHT, _world_to_robot(world, pose), 1., pose)
    assert record['action'] != 'kept' and record['conflict_with'] == 'wall'


def _front_mount():
    """Optical camera (right, down, forward) 0.2 m ahead of and 0.23 m above the robot centre (forward, left, up)."""
    m = np.eye(4)
    m[:3, :3] = [[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]]
    m[:3, 3] = [.2, 0., .23]
    return m


def _standing(x, k=((320., 0., 319.5), (0., 320., 179.5), (0., 0., 1.))):
    """Depth with a 0.5 m wide figure x metres ahead, and the detector box around it."""
    depth = np.full((360, 640), 30.)
    v, u = np.mgrid[0:360, 0:640]
    lateral, down = (u-k[0][2])/320*x, (v-k[1][2])/320*x
    body = (np.abs(lateral) < .25) & (down < .5) & (down > -1.2)
    depth[body] = x
    rows, cols = np.nonzero(body)
    return depth, np.array([[cols.min(), rows.min(), cols.max(), rows.max(), .9]], float), np.asarray(k)


def test_a_detected_person_is_protected_from_the_first_frame_and_released_when_the_ray_clears():
    from rac_harness.agent_guard import PersonTracker
    mount, pose = _front_mount(), [0., 0., 32., 0., 0., 0.]
    depth, boxes, k = _standing(2.)
    t = PersonTracker(HALF)
    xy, vel, sigma = t.update(boxes, depth, k, mount, pose)
    assert len(xy) == 1 and xy[0][0] == pytest.approx(2.4, abs=.3) and abs(xy[0][1]) < .2
    t.update(boxes, depth, k, mount, pose)                                     # confirmed by the next frame
    assert len(t.update(np.empty((0, 5)), depth, k, mount, pose)[0]) == 1      # missed but still visible in depth
    assert len(t.update(np.empty((0, 5)), np.full((360, 640), 30.), k, mount, pose)[0]) == 0   # the ray now passes through
    far, fboxes, _ = _standing(7.)
    assert len(PersonTracker(HALF).update(fboxes, far, k, mount, pose)[0]) == 0


def test_a_walker_is_checked_where_it_is_when_the_robot_gets_there():
    gone = free_arcs(STRAIGHT[None], np.array([[1.2, -.3]]), 2., np.array([[0., -1.]]), 1., np.zeros(1))[0]
    assert np.isinf(gone).all()             # it walks off the path before the robot arrives


def _shield_with(person_local, velocity_local):
    s = TrajectoryShield(HALF)
    s.pose = [0., 0., 32., 0., 0., 0.]       # yaw 0: world (x, y) = (forward, -left)
    s.people.tracks = [dict(local=np.array(person_local, float), seen=True, sigma=.2,
                            x=np.r_[person_local[0], -person_local[1], velocity_local[0], -velocity_local[1]])]
    return s


def _dev(s, path):
    return s.visual['chosen'] is not None and np.degrees(np.arctan2(path[min(9, len(path)-1)][1], path[min(9, len(path)-1)][0]))


def test_flux_runs_untouched_when_clear_and_a_safe_arc_replaces_it_when_not():
    clear = _shield_with((2., 2.5), (0., 0.))
    assert clear.select(CANDIDATES, SCORES, STRAIGHT, np.empty((0, 3)), 1.)[1]['state'] == 'PASS'
    s = _shield_with((1.5, 0.), (0., 0.))
    path, record = s.select(CANDIDATES, SCORES, STRAIGHT, np.empty((0, 3)), 1.)
    assert record['state'] in ('RESELECT', 'DWA') and path is not None and not s.blocked and s.visual['safe'][s.visual['chosen']]
    assert np.min(np.linalg.norm(np.asarray(path)[:, :2]-[1.5, 0.], axis=1)) >= .85


def test_the_detour_keeps_its_side_while_the_person_sways():
    sides = []
    for k in range(12):
        s = _shield_with((1.5, .04*(-1)**k), (0., 0.)) if k == 0 else s
        s.people.tracks[0]['local'] = np.array([1.5, .04*(-1)**k])
        s.people.tracks[0]['x'][:2] = [1.5, -.04*(-1)**k]
        path, record = s.select(CANDIDATES, SCORES, STRAIGHT, np.empty((0, 3)), 1.)
        sides.append(np.sign(record['heading_dev_deg']))
    assert len(set(sides)) == 1


def test_a_crossing_person_is_passed_behind():
    s = _shield_with((2., -1.6), (0., 1.))                 # walking from right to left into the path
    path, record = s.select(CANDIDATES, SCORES, STRAIGHT, np.empty((0, 3)), 1.)
    assert record['state'] in ('RESELECT', 'DWA') and record['heading_dev_deg'] <= 3.


def test_substitute_paths_keep_off_walls():
    s = _shield_with((1.5, 0.), (0., 0.))
    wall = box((.3, 3.), (-.7, -.6), (0., 1.5), 40)                # a wall 0.6 m to the right
    path, record = s.select(CANDIDATES, SCORES, STRAIGHT, wall, 1.)
    assert record['state'] in ('RESELECT', 'DWA') and record['heading_dev_deg'] > 0


def test_a_person_already_too_close_is_escaped_not_waited_for():
    s = _shield_with((.3, .6), (0., 0.))                       # inside the envelope, ahead on the left
    path, record = s.select(CANDIDATES, SCORES, STRAIGHT, np.empty((0, 3)), .5)
    assert record['state'] in ('RESELECT', 'DWA') and not s.blocked and record['heading_dev_deg'] < 0


def test_stops_only_when_every_path_is_blocked():
    s = _shield_with((.9, 0.), (0., 0.))
    for y in (-1.2, -.9, -.6, -.3, .3, .6, .9, 1.2):          # a line of people across the way
        s.people.tracks.append(dict(local=np.array([.9, y]), seen=True, sigma=.2, x=np.r_[.9, -y, 0., 0.]))
    path, record = s.select(CANDIDATES, SCORES, STRAIGHT, np.empty((0, 3)), 1.)
    assert path is None and s.blocked and record['state'] == 'HOLD'
    assert set(s.details) == {'distance_m', 'limit_m', 'left_clear_m', 'center_clear_m', 'right_clear_m'}
    s.people.tracks = []
    assert s.select(CANDIDATES, SCORES, STRAIGHT, np.empty((0, 3)), 0.)[1]['state'] == 'PASS' and not s.blocked


def test_an_undetected_track_grows_uncertain_with_real_time_and_is_released_after_a_second():
    mount, pose = _front_mount(), [0., 0., 32., 0., 0., 0.]
    depth, boxes, k = _standing(2.)
    t = PersonTracker(HALF)
    t.update(boxes, depth, k, mount, pose)
    t.update(boxes, depth, k, mount, pose)
    kept, sigma = [], []
    for _ in range(11):
        kept.append(len(t.update(np.empty((0, 5)), depth, k, mount, pose, dt=.1)[0]))
        sigma.append(t.tracks[0]['sigma'] if t.tracks else None)
    n = sum(kept)
    assert 5 <= n <= 10 and kept == [1]*n+[0]*(11-n)                   # kept at least 0.5 s, gone after 1 s
    assert all(b > a for a, b in zip(sigma[:n-1], sigma[1:n]))
    slow, fast = PersonTracker(HALF), PersonTracker(HALF)
    for tr in (slow, fast):
        tr.update(boxes, depth, k, mount, pose)
        tr.update(boxes, depth, k, mount, pose)
    slow.update(np.empty((0, 5)), depth, k, mount, pose, dt=.1)
    fast.update(np.empty((0, 5)), depth, k, mount, pose, dt=.4)          # a late tick predicts further
    assert fast.tracks[0]['sigma'] > slow.tracks[0]['sigma'] and fast.tracks[0]['sigma_v'] > slow.tracks[0]['sigma_v']
    assert len(fast.update(np.empty((0, 5)), depth, k, mount, pose, dt=.7)[0]) == 0
    t = PersonTracker(HALF)
    t.update(boxes, depth, k, mount, pose)
    t.tracks[0]['x'] = np.array([-.5, 0., -1., 0.])       # behind the robot, walking away
    assert len(t.update(np.empty((0, 5)), depth, k, mount, pose)[0]) == 0


def test_the_full_turn_rate_dodges_a_walker_closing_diagonally_and_the_stop_is_left_only_by_opening_the_gap():
    s = _shield_with((1.3, -1.), (-.6, .4))                    # front right, walking at the robot
    path, record = s.select(CANDIDATES, SCORES, STRAIGHT, np.empty((0, 3)), 1.)
    assert record['state'] in ('RESELECT', 'DWA')
    held = _shield_with((.95, 0.), (0., 0.))
    held.blocked = True                                        # stopped with a person just outside contact
    path, record = held.select(CANDIDATES, SCORES, STRAIGHT, np.empty((0, 3)), 0.)
    assert path is None or min(np.linalg.norm(np.asarray(path)[-1, :2]-[.95, 0.]), 9.) >= .95+.2


def test_a_person_walking_at_the_robot_in_a_dead_end_is_not_reversed_from_blind():
    s = _shield_with((1.1, 0.), (-.4, 0.))
    for y in (-1.2, -.6, .6, 1.2):
        s.people.tracks.append(dict(local=np.array([1.1, y]), seen=True, sigma=.2, x=np.r_[1.1, -y, 0., 0.]))
    assert s.select(CANDIDATES, SCORES, STRAIGHT, np.empty((0, 3)), 0.)[1]['state'] == 'HOLD'     # no rear view


LONG, LONG_STRAIGHT = fan(OFFSETS, 3.5), fan([0.], 3.5)[0]     # FLUX's candidates reach about 3.5 m


def test_an_early_conflict_is_answered_with_a_flux_candidate_at_full_speed():
    s = _shield_with((3., 0.), (0., 0.))                       # met in about 2.5 s on FLUX's straight path
    path, record = s.select(LONG, SCORES, LONG_STRAIGHT, np.empty((0, 3)), 1.)
    assert record['state'] == 'RESELECT' and record['alpha'] == 1. and record['kind'] == 'flux'
    assert any(np.allclose(path, c[:, :2]) for c in LONG) and 1.5 < record['conflict_s'] <= 3.5
    assert s.visual['counterfactual']['contact'][0] > 1.8


def test_an_early_conflict_no_flux_candidate_avoids_takes_a_gentle_full_speed_arc():
    s = _shield_with((3., 0.), (0., 0.))
    narrow = fan(np.zeros(16), 3.5)                                # every candidate goes straight
    path, record = s.select(narrow, SCORES, LONG_STRAIGHT, np.empty((0, 3)), 1.)
    assert record['state'] == 'DWA' and record['kind'] == 'gentle_arc' and record['path_speed_m_s'] == 1.
    assert record['reselect_horizon_s'] == agent_guard.EARLY_S and abs(record['heading_dev_deg']) > 0
    assert s.visual['counterfactual'] is not None


def test_the_early_check_sees_people_beyond_the_end_of_a_short_flux_path():
    s = _shield_with((3., 0.), (0., 0.))
    short = np.c_[np.linspace(.1, 1.5, 15), np.zeros(15)]          # FLUX slowing: 1.5 m path straight at the person
    scene = s._protected(np.empty((0, 3)), None)
    assert np.isfinite(s._free(short, 1., 1., scene, agent_guard.EARLY_S)[0])
    walls = (np.empty((0, 2)), np.empty((0, 2)), np.empty(0), np.empty((0, 2)), np.array([[2.5, 0.]]))
    assert np.isinf(s._free(short, 1., 1., walls, agent_guard.EARLY_S)[0])


def test_a_person_faster_than_the_reverse_speed_is_not_backed_away_from():
    s = _shield_with((1.1, 0.), (-.8, 0.))
    for y in (-1.2, -.6, .6, 1.2):
        s.people.tracks.append(dict(local=np.array([1.1, y]), seen=True, sigma=.2, x=np.r_[1.1, -y, 0., 0.]))
    path, record = s.select(CANDIDATES, SCORES, STRAIGHT, np.empty((0, 3)), 0.)
    assert record['state'] == 'HOLD' and path is None


def _arc(v, w, seconds=3.5):
    return agent_guard.dwa_arcs((v,), (w,), seconds)[0][0]


def test_a_person_in_the_margin_is_never_stepped_into_the_contact_distance():
    s = _shield_with((.233, -.765), (0., 0.))                 # static, 0.800 m away, front right
    turn = _arc(1., -1.)                                       # reaches 0.7463 m from them at 0.2 s
    assert np.linalg.norm(turn[1]-[.233, -.765]) < agent_guard.HARD_M
    s.people.tracks[0]['sigma'] = 0.
    path, record = s.select(turn[None], np.zeros(1), turn, np.empty((0, 3)), 1.)
    assert record['state'] != 'PASS' and record['conflict_s'] <= .3
    scene = s._protected(np.empty((0, 3)), None)
    assert np.isfinite(s._free(turn, 1., 1., scene, agent_guard.EARLY_S)[0])
    assert np.isinf(s._free(_arc(1., 1.), 1., 1., scene, agent_guard.EARLY_S)[0])      # turning away is fine


def test_a_person_already_in_contact_allows_only_paths_that_open_the_gap():
    s = _shield_with((-.1, .66), (0., 0.))                     # 0.67 m behind on the left: already in contact
    scene = s._protected(np.empty((0, 3)), None)
    assert np.isinf(s._free(_arc(.5, 0.), .5, 0., scene, agent_guard.SHORT_S)[0])           # straight on opens it
    assert np.isfinite(s._free(_arc(.5, 1.), .5, 0., scene, agent_guard.HORIZON_S)[0])      # turning in closes it


def test_substitutes_must_be_executable_and_follow_the_policy_scores():
    wall = box((.9, 1.0), (.25, 1.6), (0., 1.5), 30)           # an upright surface 0.9 m ahead on the left
    paths = np.stack((fan([2.4], 3.5)[0], fan([-2.4], 3.5)[0], fan([-3.], 3.5)[0]))
    s = _shield_with((2.5, 0.), (0., 0.))                      # FLUX's straight path meets a person
    path, record = s.select(paths, np.array([3., 2., 1.]), LONG_STRAIGHT, wall, 1.)
    assert record['state'] == 'RESELECT' and record['flux_index'] == 1          # the best one not driving into the wall
    s = _shield_with((2.5, 0.), (0., 0.))
    path, record = s.select(paths, np.array([1., 2., 3.]), LONG_STRAIGHT, np.empty((0, 3)), 1.)
    assert record['flux_index'] == 2                                            # FLUX's own order, not the heading


def test_a_scripted_step_is_checked_against_people_and_walls():
    s = _shield_with((.95, 0.), (0., 0.))
    ahead = np.c_[np.linspace(.05, .5, 10), np.zeros(10)]
    s.perceive(np.empty((0, 5)), None, None, None, s.pose, points=np.empty((0, 3)))
    s.people.tracks = [dict(local=np.array([.95, 0.]), seen=True, sigma=.0, x=np.r_[.95, 0., 0., 0.])]
    s.scene = s._protected(np.empty((0, 3)), s.pose)
    ok, why = s.check_primitive(ahead, .5, 0.)
    assert not ok and why == 'person'
    s.scene = s._protected(box((.6, .7), (-.5, .5), (0., 1.5), 30), s.pose)
    s.people.tracks = []
    s.scene = s._protected(box((.6, .7), (-.5, .5), (0., 1.5), 30), s.pose)
    assert s.check_primitive(ahead, .5, 0.) == (False, 'wall')
    s.scene = s._protected(np.empty((0, 3)), s.pose)
    assert s.check_primitive(ahead, .5, 0.) == (True, None)


def test_a_detection_never_repeated_in_the_next_frame_is_released():
    mount, pose = _front_mount(), [0., 0., 32., 0., 0., 0.]
    depth, boxes, k = _standing(.9)                  # e.g. a pillar at the image edge taken for a person once
    t = PersonTracker(HALF)
    assert len(t.update(boxes, depth, k, mount, pose)[0]) == 1          # protected at once
    assert len(t.update(np.empty((0, 5)), depth, k, mount, pose)[0]) == 0
