"""Model-facing interface for the paused, matched direct/FLUX comparison."""
import math

MODES = ('paired_direct', 'paired_flux')


def tools(task, execution):
    if task not in ('pointgoal', 'vln') or execution not in MODES:
        raise ValueError('unknown paired navigation task or execution')
    result = []

    def add(name, description, properties=None, required=(), *, motion=False):
        schema = dict(type='object', properties=properties or {}, required=list(required), additionalProperties=False)
        result.append(dict(name=name, description=description, inputSchema=schema,
                           annotations=dict(readOnlyHint=not motion, destructiveHint=False, openWorldHint=False)))
        return schema

    axes = dict(forward=dict(type='number'), left=dict(type='number'))
    add('observe', 'Read the current front RGB and observation ID. Set history=true to include up to eight earlier thumbnails sampled every 0.5 simulated seconds.',
        dict(history=dict(type='boolean')))
    add('get_pose', 'Read forward, left and up displacement in metres relative to the start, and heading change in degrees (positive right).')
    add('get_trajectory', 'Read up to 32 evenly sampled trajectory points in time order as [step, forward, left] in the start frame (metres). Optionally set since_step.',
        dict(since_step=dict(type='integer', minimum=0)))
    add('get_map', 'Read the observed terrain map. Up is your current heading, blue is your track, dark cells are obstacles and grey is unknown.')
    add('preview_path', 'Supply forward and left in metres in your current body frame. Preview a route across observed ground without moving. Returns reachability, a map and waypoints when available.', axes, axes)
    add('step', 'Supply actions as an ordered array of 1 to 5 IDs, at most 1 simulated second per batch. 0 STOP (ends the episode, must be last), 1 forward 0.25 m, 2 left 15 degrees, 3 right 15 degrees, 4 wait 0.5 s. Contact ends the batch early.',
        dict(actions=dict(type='array', minItems=1, maxItems=5, items=dict(type='integer', enum=list(range(5))))), ['actions'], motion=True)
    if task == 'pointgoal':
        add('getpointgoal', 'Read the target vector [forward, left] in metres in your current body frame.')
    if execution == 'paired_flux':
        review = dict(review_after_s=dict(type='number', minimum=.1, multipleOf=.1))
        if task == 'pointgoal':
            add('navigate', 'Delegate travel toward the task PointGoal to FLUX.', review, motion=True)
        pixel = dict(observation_id=dict(type='string'), view_id=dict(type='string', enum=['front']),
                     u=dict(type='integer', minimum=0, maximum=639), v=dict(type='integer', minimum=0, maximum=359))
        schema = add('point', 'Delegate one local target to FLUX. Supply either forward and left in metres or observation_id, view_id, u and v from the current front RGB (pixels right and down from top left). A new target replaces the previous one.',
                     {**axes, **pixel, **review}, motion=True)
        schema['oneOf'] = [dict(required=list(group), **{'not':dict(anyOf=[dict(required=[key]) for key in other])})
                           for group, other in ((axes, pixel), (pixel, axes))]
        add('continue', 'Continue toward the active target, preserving FLUX planner state.', review, motion=True)
    return result


def briefing(task, execution, instruction, steps, radius_cm):
    definitions = tools(task, execution)
    if type(steps) is not int or steps < 1 or not isinstance(radius_cm, (int, float)) or not math.isfinite(radius_cm) or radius_cm <= 0:
        raise ValueError('paired briefing requires episode budget and collision radius')
    target = 'Use getpointgoal to locate the relative target and reach it. Arrival ends the episode automatically.'
    if task == 'pointgoal' and instruction.strip():
        raise ValueError('PointGoal takes no route instruction')
    if task == 'vln':
        if not instruction or not instruction.strip():
            raise ValueError('VLN requires the original instruction')
        target = 'Follow the route instruction below and issue STOP at its endpoint.\n'+instruction
    paragraphs = [
        'You control a Go2 mobile robot. '+target,
        f'Your horizontal collision radius is {radius_cm/100:g} m and your width is {radius_cm/50:g} m. Leave space for the whole body in narrow passages. '
        f'You have {steps} public steps of 0.1 simulated seconds each. Moves, turns, waits and blocked motion spend this budget. The simulation pauses while you think or query.',
        'Choose when to observe, query the map or act. The map accumulates front metric depth using ideal odometry and covers observed terrain. Check current conditions before following a preview. '
        'You may write episode-local programs, take notes and branch on tool results. Check progress, contact and remaining budget before repeating motion. Shorten batches near people or blind corners and wait when needed.',
        'Outdoors, follow pedestrian traffic rules. Prefer sidewalks and footpaths, and avoid lawns and vehicle lanes. Before crossing a road, look around and use a marked crossing where available. '
        'If none is present after checking, cross only when no nearby vehicles are moving and it is safe. Respect visible barriers and access restrictions. Yield when someone temporarily blocks a path. Avoid unnecessary stops or detours to search for absent infrastructure. Avoid contact with people and obstacles.']
    if execution == 'paired_flux':
        paragraphs.append('You can use step yourself or delegate motion to FLUX, which uses RGB-D. On any delegation, choose an optional review_after_s in increments of 0.1 simulated seconds. '
                          'Omit it to run until an event or the remaining budget. Arrival, contact, sustained lack of progress or an empty trajectory returns control early. Arrival at a local target ends that delegation. '
                          'Use continue to let FLUX finish a detour. Send a new target when you intend to change destination. A step cancels the active delegation.')
    return '\n\n'.join(paragraphs+['Available tools\n'+'\n'.join(t['name']+' — '+t['description'] for t in definitions)])
