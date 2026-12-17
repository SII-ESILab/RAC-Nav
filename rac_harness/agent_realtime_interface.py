"""Tool schema and briefing for the paused/real-time execution comparison.

Every arm exposes the paired FLUX tools, with `point` authorizing a finite route of one to three
waypoints. Motion replies carry the new front view and pose so a decision takes one model request.
All arms share the initial state, the route buffer and the base prompt; they differ only in the
clock, in whether FLUX keeps driving after a reply, and in the depth guard.
"""
from . import agent_paired_interface as paired
from .agent_actions import DT_S, Primitives
from .baseline_contracts import BENCHMARK_MAX_LINEAR_SPEED_MPS

MAX_WAYPOINTS = 3

# execution -> (robot holds when control returns, world runs while the agent thinks, depth guard)
MODES = dict(realtime_sync=(True, True, False), realtime_async=(False, True, False), realtime_async_guard=(False, True, True),
             # No time passes while a paused agent thinks, so the serial and asynchronous arms are one condition.
             paused=(False, False, False), paused_async_guard=(False, False, True))


def step_timing(primitives):
    """Simulated seconds per action ID and the batch limit, as the controller executes them."""
    seconds = {a: round(primitives.tick_count(a)*DT_S, 1) for a in range(1, 5)}
    return (f'Each action takes whole 0.1 s ticks: 1 forward {seconds[1]:g} s, 2 left {seconds[2]:g} s, 3 right {seconds[3]:g} s, '
            f'4 wait {seconds[4]:g} s, 0 STOP none. Their sum must stay within 1 s, so at most {int(1/seconds[1]+1e-9)} forwards, '
            f'{int(1/seconds[2]+1e-9)} turn or {int(1/seconds[4]+1e-9)} waits fit in one batch; send longer motions as further calls.')


def tools(task, execution):
    if execution not in MODES:
        raise ValueError('unknown execution')
    result = paired.tools(task, 'paired_flux')
    for tool in result:
        if tool['name'] == 'point':
            schema = tool['inputSchema']
            pixel = {k: schema['properties'][k] for k in ('observation_id', 'view_id', 'u', 'v')}
            pair = dict(type='array', minItems=2, maxItems=2, items=dict(type='number'))
            schema['properties'] = dict(waypoints=dict(type='array', minItems=1, maxItems=MAX_WAYPOINTS, items=pair),
                                        mode=dict(type='string', enum=['replace', 'append']), **pixel,
                                        review_after_s=schema['properties']['review_after_s'])
            schema['oneOf'] = [dict(required=['waypoints'], **{'not': dict(anyOf=[dict(required=[k]) for k in pixel])}),
                               dict(required=list(pixel), **{'not': dict(required=['waypoints'])})]
            tool['description'] = (
                f'Authorize a route for FLUX: 1 to {MAX_WAYPOINTS} ordered waypoints [forward, left] in metres in the body frame '
                'of your latest result, or one pixel (observation_id, view_id, u, v) of the current front RGB. FLUX passes '
                'through intermediate waypoints without slowing and stops only at the last. mode replace (default) drops the '
                'old route; append adds the waypoints after it, keeping the plan running. The route holds the current segment '
                'and at most 2 more.')
        if tool['name'] == 'step':
            # Nominal robot limits: forward at the benchmark speed cap, turns at the primitive's 0.5 rad/s.
            tool['description'] += ' '+step_timing(Primitives(BENCHMARK_MAX_LINEAR_SPEED_MPS, .5))
        if tool['name'] in ('step', 'navigate', 'point', 'continue'):
            tool['description'] += ' Returns the current front RGB with its observation ID, your pose and new events.'
    return result


def briefing(task, execution, instruction, steps, radius_cm):
    holds, realtime, guard = MODES[execution]
    text = paired.briefing(task, 'paired_flux', instruction, steps, radius_cm)
    paused = 'The simulation pauses while you think or query.'
    handover = 'Arrival at a local target ends that delegation.'
    if text.count(paused) != 1 or text.count(handover) != 1:
        raise ValueError('paired briefing changed')
    if realtime:
        text = text.replace(paused, 'The world does not wait for you: every second you spend thinking advances the simulation by one second and spends budget.'
                            +(' The robot stands still while you think.' if holds else ' FLUX keeps driving to its active target while you think.'))
    head, _ = text.split('\n\nAvailable tools\n')
    head += (' Your first message carries the current front RGB with its observation ID and time, your pose, the target or '
             'instruction and the budget, so you can act on it at once. Each motion call already returns the latest view, so a separate '
             'observe is only needed for history or after a pause.')
    if not holds:
        head = head.replace(handover, handover+' Any other return leaves FLUX driving to the same target until you send a new command.')
    head += (' FLUX drives only the route you authorize. If the route would run out while you are still deciding, control returns '
             'early with route_low listing the current and pending waypoints and the remaining time. Answer it with point and '
             'mode "append", adding one or two waypoints beyond the last one listed, while FLUX keeps driving; continue keeps the plan '
             'without extending it, so the robot then stops at the end of the route. Giving two or three waypoints at once, '
             'several metres apart along your intended way, keeps the robot moving between decisions. When the route ends FLUX '
             'stops at its last waypoint and returns the view; it never drives on by itself. Forward and left distances refer to your pose when you received your latest result.')
    if task == 'pointgoal':
        head += ' navigate without review_after_s reports back every 4 s.'
    if task == 'vln':
        head += ' Your first STOP is answered with the current view for a final check; repeat STOP to confirm.'
    if guard:
        head += (' A guard watches people in the front view: it makes FLUX slow down or take a free trajectory around them and stops only if none is free, '
                 'reporting proximity_guard with the free range to the left, centre and right. It resumes by itself when the way clears. '
                 'A motion command based on a result from before that report is refused, except wait and STOP. '
                 'A forward step that would meet a person or the robot body against a surface within 1 s is refused.')
    return '\n\n'.join([head, 'Available tools\n'+'\n'.join(t['name']+' — '+t['description'] for t in tools(task, execution))])
