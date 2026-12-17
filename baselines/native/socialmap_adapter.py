"""Coordinate and depth boundaries for the released SocialNav-Map planner."""
import numpy as np


REVISION = 'socialmap_rgbd_goal_depth_v2'


def goal_map_position(goal_forward_left_m, map_size_cm):
    """The mapper starts facing +column; its +row direction is robot-left.

    The released goal-map writer takes (row metres, column metres), whereas
    Semantic_Mapping's pose is (column metres, row metres, heading degrees).
    Anchor the fixed goal in the mapper's initial body frame, just like its
    integrated relative odometry, rather than reusing Habitat world axes.
    """
    goal = np.asarray(goal_forward_left_m, dtype=float)
    if goal.shape != (2,) or not np.isfinite(goal).all():
        raise ValueError('SocialNav-Map requires a finite forward/left PointGoal')
    center = float(map_size_cm) / 200.
    return center + float(goal[1]), center + float(goal[0])


def normalized_depth(depth_m, minimum, maximum):
    if not 0 <= minimum < maximum:
        raise ValueError('SocialNav-Map depth bounds must be increasing metres')
    return (np.asarray(depth_m) - minimum) / (maximum - minimum)


def reset_depth_input(depth_m, minimum, maximum):
    """Undo exactly the released reset's fixed (depth - .5) / 4.5 transform.

    Subsequent observations already enter _preprocess_obs normalized to the
    declared backend range. reset() must produce that same normalized tensor.
    """
    return .5 + 4.5 * normalized_depth(depth_m, minimum, maximum)


def human_map_position(habitat_position, origin_pose, map_size_cm):
    """Put a perceived world point into the same initial-body map as the goal."""
    position = np.asarray(habitat_position)
    delta = np.array([-position[2], -position[0]]) - np.asarray(origin_pose)[:2]
    c, s = np.cos(origin_pose[3]), np.sin(origin_pose[3])
    return goal_map_position([c*delta[0]+s*delta[1], -s*delta[0]+c*delta[1]], map_size_cm)
