"""One isolated external agent process per episode; no model calls in the evaluator."""
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import math
from .agent_bridge import tools

DEFAULT_SYSTEM2_PERIOD_SIM_S = 1.0

ROAD_RULES = (
    'Outdoors, follow the traffic rules that apply to pedestrians. Use sidewalks and footpaths, '
    'and avoid walking on lawns or along vehicle lanes. Before crossing a road, look around for '
    'sidewalks and marked crossings. Use them where available. If you see none after checking '
    'your surroundings, cross only when you can see that no vehicles are moving nearby and it is safe. '
    'Respect visible barriers and access restrictions. '
    'People temporarily blocking a path do not mean the path is absent. '
    'Do not stop or make unnecessary detours to search for pedestrian infrastructure the scene does not provide. '
    'Avoid contact with people and obstacles.'
)


ASYNC_MOVEMENT = (
    'The world does not wait for you. Every second between receiving a tool result and sending your next call '
    'advances the simulation by one second. FLUX, a learned local planner that drives from RGB-D and avoids the '
    'obstacles it can see, is already driving toward the task goal when the episode starts and keeps executing '
    'your last motion command while you think. goto() and point() give it a nearer target; on arrival FLUX carries '
    'on to the task goal unless that would turn it back the way it came, so a detour is not undone. '
    'While FLUX drives to a waypoint, you can plan the next leg and pass queue=true so it starts the moment the current one is reached. '
    'When it stops, follow quickly with the next target, or chain several moves in one program, so the robot does not stand still. '
    'Leave FLUX driving when it is making progress; step in when it is stuck, heading into a dead end, or the '
    'route needs judgment. look_around() shows all four directions without turning. turn(), forward() and '
    'backward() are short blocking moves; FLUX cannot reverse, so back out with backward() when it is pinned '
    'against something it cannot see. Use wait() to let time pass until something happens instead of polling. '
    'Every result reports the goal vector, mode, recent movement and new events. Programs you run call tools '
    'almost instantly, so you may write them to supervise FLUX or to recover from being stuck.')
ASYNC_MAP = (
    ' get_map() and preview_path() show the ground you have seen so far and plan routes over it without moving; '
    'follow_path() hands the planned route to FLUX. Use them to avoid dead ends and to pick a way around.')


def briefing(task_type, instruction, budget, *, scene_category='unspecified', stop_radius_m=None,
             execution='direct', system2_period_sim_s=DEFAULT_SYSTEM2_PERIOD_SIM_S, local=False, radius_cm=None):
    from . import agent_paired_interface as paired
    if execution in paired.MODES:
        return paired.briefing(task_type, execution, instruction, budget, radius_cm)
    from . import agent_realtime_interface as realtime
    if execution in realtime.MODES:
        return realtime.briefing(task_type, execution, instruction, budget, radius_cm)
    from .agent_actions import DT_S
    if task_type not in ('pointgoal', 'vln') or execution not in ('direct', 'navdp', 'flux', 'flux_async', 'flux_async_map'):
        raise ValueError('unknown navigation task or execution mode')
    if type(budget) is not int or budget <= 0 or scene_category not in ('indoor', 'outdoor', 'mixed', 'unspecified'):
        raise ValueError('declare a positive execution budget and scene category')
    if task_type == 'vln':
        if (not isinstance(instruction, str) or not instruction.strip() or
                type(stop_radius_m) not in (int, float) or not math.isfinite(stop_radius_m) or stop_radius_m <= 0):
            raise ValueError('VLN needs the full instruction and the scorer stop radius')
        target = (f'Follow this complete navigation instruction to its endpoint:\n{instruction}\n'
            'Issue STOP when you reach the destination described in the instruction.')
    elif execution in ('flux_async', 'flux_async_map'):
        target = ('Reach the PointGoal target. Every tool result reports it as goal_forward_left_m: [forward, left] '
            'in metres in your current robot frame. Arrival ends the task automatically; '
            'STOP permanently ends an attempt if issued earlier.')
    else:
        target = ('Reach the target supplied by getpointgoal(): [forward, left] in metres in your current robot frame. '
            'Arrival ends the task automatically; '
            'STOP permanently ends an attempt if issued earlier.')
    definitions = tools(task_type, execution, local)
    tool_lines = []
    for tool in definitions:
        parameters = ', '.join(tool['inputSchema'].get('required', ()))
        tool_lines.append(f"{tool['name']}({parameters}): {tool['description']}")
    map_info = ('The task target is marked on the plot.' if task_type == 'pointgoal'
                else '')
    if execution == 'direct':
        movement = ('Choose your batch length from the visible space and recent movement of people. '
            'For example, [1,1,1] requests 0.75 m of forward travel. You cannot see a new frame '
            'or revise actions during a batch. Near people or blind corners, consider a shorter '
            'batch, a turn to look, or WAIT to yield. Check actual progress using the next observation.')
    else:
        if type(system2_period_sim_s) not in (int, float) or not math.isfinite(system2_period_sim_s) or system2_period_sim_s <= 0:
            raise ValueError('declare a positive System2 simulation period')
        movement = (f'Choose a local goal at the start and review it every {system2_period_sim_s:g} s of simulation time. '
            'Observe at each review. Select ground you judge suitable for the robot and people around it. '
            'If none is visible, turn and observe again. Finish each review with a valid point or stop. '
            f"{'FLUX' if execution=='flux' else 'NavDP'} uses its own RGB-D input to drive. The plot can show your last point. "
            'Reaching that point completes only the local movement.')
    if local:
        if not isinstance(radius_cm,(int,float)) or not math.isfinite(radius_cm) or radius_cm <= 0:
            raise ValueError('need measured collision radius')
        map_info = (f'Your horizontal collision radius is {radius_cm/100:.2f} m (width {radius_cm/50:.2f} m). '
            'Allow clearance on both sides along the whole path. Visible floor alone does not guarantee enough room. '
            'Latest RGB is full resolution. Motion returns text feedback. You decide when to request images or odometry.')
        if execution in ('flux_async', 'flux_async_map'):
            movement = ASYNC_MOVEMENT+(ASYNC_MAP if execution == 'flux_async_map' else '')
        elif execution == 'flux':
            movement = (f'Pick a reachable ground point that leaves room to pass. FLUX uses RGB-D and may steer around obstacles. '
                f'Choose when to review each delegation (at most {system2_period_sim_s:g} simulated seconds). Control can return earlier on arrival at the point, '
                'contact or lack of progress. Use continue to give FLUX time to finish a detour; send a new point only to change its destination. '
                'Observe before selecting a new pixel. You can continue without a new image.')
    return ('You are a mobile robot. Use the navigation tools below.\n'
        + target+'\n\n'+'\n'.join(tool_lines)+'\n\n'+((map_info+' ') if map_info else '')+movement+'\n'
        + '\nNavigation rules:\n'+ROAD_RULES+'\n\n'
        + f'Budget: {budget*DT_S:g} seconds of simulated execution time ({budget} steps of {DT_S:g}s). '
        + ('Simulated time runs while you think and while you wait; the budget ends the episode wherever the robot is. '
           if execution in ('flux_async', 'flux_async_map') else
        'All executed motion, turns and waits consume this budget, including blocked motion. '
        'Observing and model inference do not advance simulation time. '
        'A movement action can require several simulation steps; the budget is not a count of model calls. ')
        + ('Use only the provided navigation interface.' if local else
           'Do not access files, other tools or external services. Begin with observe().'))


class AgentProcess:
    def __init__(self, command, directory, bridge, prompt, environment=None):
        self.bridge = bridge
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        (directory/'prompt.txt').write_text(prompt)
        (directory/'tools.json').write_text(json.dumps(tools(bridge.task_type, bridge.execution, getattr(bridge,"local",False)), indent=2)+'\n')
        env = dict(os.environ)
        env.update(environment or {})
        env.update(SOCIALNAV_AGENT_ENDPOINT=bridge.url, SOCIALNAV_AGENT_TOKEN=bridge.token,
            SOCIALNAV_AGENT_TASK=bridge.task_type, SOCIALNAV_AGENT_TIMEOUT_S=str(bridge.timeout_s),
            SOCIALNAV_AGENT_EXECUTION=bridge.execution,
            SOCIALNAV_AGENT_LEDGER=str((directory/'provider_requests.jsonl').resolve()))
        self.stdout = (directory/'agent_stdout.jsonl').open('wb')
        self.stderr = (directory/'agent_stderr.log').open('wb')
        self.workspace = tempfile.TemporaryDirectory(prefix='socialnav_agent_')
        try:
            self.process = subprocess.Popen(command, cwd=self.workspace.name, env=env, stdin=subprocess.PIPE,
                stdout=self.stdout, stderr=self.stderr, start_new_session=True)
            self.process.stdin.write(prompt.encode())
            self.process.stdin.close()
        except Exception:
            self.stdout.close()
            self.stderr.close()
            self.workspace.cleanup()
            raise

    def close(self, grace_s=2):
        # Allow the final tool receipt and provider usage report to be flushed.
        self.bridge.finish_episode()
        try:
            self.process.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            pass
        if self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGTERM)
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait(timeout=3)
        self.stdout.close()
        self.stderr.close()
        self.workspace.cleanup()


def episode_usage(path):
    """Keep provider-specific accounting separate from relay billing."""
    records = []
    claude = None
    for line in Path(path).read_text(errors='replace').splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        if row.get('type') == 'result' and isinstance(row.get('usage'), dict):
            claude = row
        elif row.get('type') == 'turn.completed' and isinstance(row.get('usage'), dict):
            records.append(row['usage'])
    usage = None
    cli_cost = None
    if claude is not None:
        raw = claude['usage']
        counts = [raw.get(k) for k in ('input_tokens','cache_read_input_tokens','cache_creation_input_tokens','output_tokens')]
        counts = [v if type(v) is int and v >= 0 else None for v in counts]
        usage = dict(input_tokens=sum(counts[:3]) if None not in counts[:3] else None,
            output_tokens=counts[3],cached_input_tokens=counts[1],cache_write_tokens=counts[2])
        cli_cost = claude.get('total_cost_usd')
        if type(cli_cost) not in (int, float) or not math.isfinite(cli_cost) or cli_cost < 0:
            cli_cost = None
    elif records:
        usage = {key:sum(r[key] for r in records) if all(type(r.get(key)) is int and r[key]>=0 for r in records) else None
                 for key in ('input_tokens','output_tokens','cached_input_tokens')}
    return dict(usage=usage, status='reported' if usage and all(v is not None for v in usage.values())
                else 'partial' if usage else 'not_reported', scope='episode',
                cli_estimated_cost_usd=cli_cost, billed_cost_usd=None,
                **provider_attempts(Path(path).with_name('provider_requests.jsonl')))


def provider_attempts(path):
    if not path.exists():
        return dict(provider_request_count=None, provider_usage_status='not_reported')
    starts, finishes = set(), {}
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            return dict(provider_request_count=None, provider_usage_status='incomplete_log')
        if not row.get('is_inference'):
            continue
        key = row['attempt_id']
        if row['event'] == 'request_started':
            starts.add(key)
        elif row['event'] == 'request_finished':
            finishes[key] = row
    complete = starts == finishes.keys() and all(row.get('usage') for row in finishes.values())
    return dict(provider_request_count=len(starts), provider_usage_status='reported' if complete else 'partial',
                provider_responses_with_usage=sum(bool(r.get('usage')) for r in finishes.values()),
                provider_calls_without_receipt=len(starts-finishes.keys()))


def codex_usage(path):
    return episode_usage(path)['usage']
