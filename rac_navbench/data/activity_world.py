"""Finite, explicit closed-population activity worlds and task-time views.

An observation window does not retime the world. Missing continuation is an
error, never a reason to invent a wait, loop, portal, or disappearance.
"""
from __future__ import annotations

from copy import deepcopy
import math
import numpy as np

from rac_navbench.data.social_motion import motion_positions

WORLD_SCHEMA = 'closed_activity_world_v1'


def require_motion_interval(motion, times):
    if motion.get('bounds_policy') != 'error':
        return
    t = np.asarray(times, dtype=float)
    lo, hi = motion['time_s'][0], motion['time_s'][-1]
    if not np.isfinite(t).all() or np.any(t < lo-1e-4) or np.any(t > hi+1e-4):
        raise ValueError(f'activity world motion queried outside [{lo}, {hi}]')


def require_actor_motion_interval(actor, times):
    """Require complete motion only while a nonresident actor is authored present."""
    values = np.asarray(times, dtype=float)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError('activity world actor interval query must be finite and nonempty')
    from rac_navbench.data.pedestrian_lifecycle import is_resident
    if is_resident(actor):
        require_motion_interval(actor['motion'], values)
        return
    start = float(actor.get('start_time_s', actor.get('start_delay_s', 0.0)))
    end = float(actor.get('end_time_s', actor.get('planned_exit_time_s')))
    if not math.isfinite(start) or not math.isfinite(end) or end <= start:
        raise ValueError(f"{actor.get('id', '<actor>')}: invalid authored presence interval")
    lo = max(float(np.min(values)), start)
    hi = min(float(np.max(values)), end)
    if hi >= lo - 1e-7:
        require_motion_interval(actor['motion'], [lo, hi])


def state_at(actor, time_s):
    """Target state only; native velocity/animation require real history replay."""
    motion = actor['motion']
    if ((actor.get('activity_world') or {}).get('presence_policy')
            == 'authored_journey_lifecycle'):
        from rac_navbench.data.pedestrian_lifecycle import is_resident
        if not is_resident(actor):
            now = float(time_s)
            start = float(actor.get('start_time_s', actor.get('start_delay_s', 0.0)))
            end = float(actor.get('end_time_s', actor.get('planned_exit_time_s')))
            if now < start:
                return dict(present=False, phase='not_entered', phase_index=None)
            if now > end:
                return dict(present=False, phase='exited', phase_index=None)
    require_motion_interval(motion, [time_s])
    t = np.asarray(motion['time_s'], float)
    # Match the explicit boundary tolerance used for native clock readbacks.
    time_s = float(np.clip(time_s, t[0], t[-1]))
    p = np.asarray(motion['points_cm'], float)
    index = min(len(t)-2, max(0, int(np.searchsorted(t, time_s, side='right')-1)))
    phase_index = next((i for i, phase in enumerate(actor['activity']['phases'])
                        if phase['start_time_s'] <= time_s < phase['end_time_s']), None)
    if (phase_index is None and actor['activity'].get('phases')
            and abs(time_s-t[-1]) <= 1e-4):
        phase_index = len(actor['activity']['phases'])-1
    phase = (actor['activity']['phases'][phase_index]
             if phase_index is not None else None)
    if phase is None and actor['activity'].get('phases'):
        from rac_navbench.data.social_activity_protocol import activity_state_at
        authored = activity_state_at(actor, time_s)
        if not authored['present']:
            return authored
    return dict(present=True, position_cm=motion_positions(motion, [time_s])[0].tolist(),
                velocity_cm_s=((p[index+1]-p[index])/(t[index+1]-t[index])).tolist(),
                yaw_deg=float(np.degrees(np.interp(time_s, t, np.unwrap(np.radians(motion['yaw_deg']))))),
                phase_index=phase_index, phase=phase['kind'] if phase else 'passage',
                phase_elapsed_s=(float(time_s-phase['start_time_s']) if phase else None),
                phase_remaining_s=(float(phase['end_time_s']-time_s) if phase else None),
                reason=phase.get('reason') if phase else None,
                site_id=phase.get('site_id') if phase else None,
                group_id=actor['activity'].get('group_id'),
                animation=phase.get('animation') if phase else None,
                animation_phase_restored=False)


def episode_view(source, actors, units, *, world_start_s, tail_s=30., seed=0,
                 level='high', allow_authored_journey_lifecycles=False,
                 world_id=None):
    """Shift one common clock, retaining the full initialization history."""
    origin, tail = float(world_start_s), float(tail_s)
    if not math.isfinite(origin) or origin < 0 or not math.isfinite(tail) or tail < 0:
        raise ValueError('world origin and tail must be finite and nonnegative')
    horizon = float(source['task_horizon_s'])
    result = deepcopy(source)
    result.update(is_frozen=False, human_validated=False, runtime_accepted=False,
                  native_runtime_validated=False, release_scope='development_review_only',
                  design_revision=WORLD_SCHEMA,
                  benchmark_level='dynamic_'+level,
                  difficulty='dynamic_'+level,
                  episode_id=f"{source['base_episode_id']}__world_s{seed}_w{origin:g}__{level}")
    resolved_world_id = world_id or f"{source['base_episode_id']}__world_s{seed}"
    if world_id:
        result['world_id'] = str(world_id)
        result['episode_id'] = f"{source['base_episode_id']}__{world_id}__{level}"
    population = ('authored_journey_lifecycles' if allow_authored_journey_lifecycles
                  else 'closed_resident_population')
    result['world_window'] = dict(schema=WORLD_SCHEMA, seed=int(seed), world_start_s=origin,
                                 world_clock_origin_s=origin,
                                 world_id=resolved_world_id,
                                 source_split=source['split'],
                                 world_history_start_s=0., tail_s=tail,
                                 required_episode_interval_s=[-origin, horizon+tail],
                                 initialization='native_shared_clock_history_replay',
                                 population=population,
                                 presence_policy=population,
                                 eta_conditioned=False,
                                 source_episode_id=source['episode_id'])
    result['dynamic_agents'] = []
    for source_actor in actors:
        if allow_authored_journey_lifecycles:
            require_actor_motion_interval(source_actor, [0., origin+horizon+tail])
            from rac_navbench.data.social_activity_protocol import activity_state_at
            initial_state = activity_state_at(source_actor, origin)
            if initial_state['present']:
                initial_state = state_at(source_actor, origin)
        else:
            require_motion_interval(source_actor['motion'], [0., origin+horizon+tail])
            initial_state = state_at(source_actor, origin)
        actor = deepcopy(source_actor)
        actor['world_initial_state'] = initial_state
        actor['motion']['time_s'] = [float(t-origin) for t in actor['motion']['time_s']]
        for key in ('start_time_s', 'start_delay_s', 'end_time_s', 'planned_exit_time_s'):
            if key in actor:
                actor[key] -= origin
        for phase in actor['activity']['phases']:
            phase['start_time_s'] -= origin
            phase['end_time_s'] -= origin
        actor['activity_world'] = dict(schema=WORLD_SCHEMA, seed=int(seed), world_origin_s=origin,
            world_clock_origin_s=origin, world_id=resolved_world_id,
            presence_policy=('authored_journey_lifecycle' if allow_authored_journey_lifecycles
                             else 'closed_resident_population'))
        result['dynamic_agents'].append(actor)
    result['dynamic_agent_count'] = len(actors)
    result['activity_units'] = deepcopy(units)
    for unit in result['activity_units']:
        for event in unit.get('events', []):
            event['start_time_s'] -= origin
            event['end_time_s'] -= origin
        unit['stages'] = [dict(actor_id=a['id'], phases=deepcopy(a['activity']['phases']))
                          for a in result['dynamic_agents'] if a['id'] in unit['members']]
        unit['source_goal'] = [dict(actor_id=a['id'], source_cm=a['spawn'], goal_cm=a['goal'])
                               for a in result['dynamic_agents'] if a['id'] in unit['members']]
    result['itinerary_reference_window_scheduling'] = False
    result['observation_windows'] = {'ordinary': dict(robot_departure_s=0.,
        selection='world phase fixed before task audit', world_start_s=origin)}
    # These results belonged to a different human schedule. Never inherit them.
    for key in ('itinerary_validation', 'itineraryValidation', 'sampling_diagnostics',
                'navigation_exposure', 'lifecycle_revision', 'runtime_validation',
                'reference_passage_verified', 'pair_audit'):
        result.pop(key, None)
    for key in ('capacity_sampling', 'itinerary_route_strata', 'pre_roll_s', 'scene_warmup_seconds'):
        result.pop(key, None)
    from rac_navbench.data.social_activity_itinerary import composition
    result['composition'] = composition(result['dynamic_agents'])
    return result
