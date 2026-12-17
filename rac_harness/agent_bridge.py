"""A navigation-only tool channel; UE calls stay on the evaluator thread."""
from dataclasses import dataclass, field
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import queue
import secrets
import threading

from . import agent_paired_interface as paired
from . import agent_realtime_interface as realtime


class EpisodeOver(Exception):
    pass


@dataclass
class Request:
    name: str
    arguments: dict
    done: threading.Event = field(default_factory=threading.Event)
    cancelled: threading.Event = field(default_factory=threading.Event)
    result: dict | None = None
    timing: dict | None = None

    def finish(self, result):
        self.result = result
        self.done.set()


class AgentBridge:
    def __init__(self, timeout_s, task_type, execution='direct', local=False, *, allowed_tools=None):
        self.timeout_s, self.task_type = timeout_s, task_type
        self.execution = execution
        self.local = local
        allowed = {t['name'] for t in tools(task_type, execution, local)}
        if allowed_tools is not None:
            allowed &= set(allowed_tools)
        self.token, self.requests = secrets.token_urlsafe(32), queue.Queue()
        self.closed = threading.Event()
        bridge = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                if self.path != '/tool' or not hmac.compare_digest(
                        self.headers.get('Authorization', ''), 'Bearer '+bridge.token):
                    self.send_error(403)
                    return
                try:
                    length = int(self.headers.get('Content-Length', '0'))
                    if not 0 < length <= 8192:
                        raise ValueError('invalid tool request size')
                    value = json.loads(self.rfile.read(length))
                    if bridge.closed.is_set():
                        raise EpisodeOver()
                    if (not isinstance(value, dict) or
                            set(value)-{'timing'} != {'name', 'arguments'} or not isinstance(value['arguments'], dict)
                            or not isinstance(value.get('timing', {}), dict)):
                        raise ValueError('invalid tool request')
                    if not isinstance(value['name'], str) or value['name'] not in allowed:
                        raise ValueError('unknown tool')
                    if value['name'] == 'getpointgoal' and bridge.task_type != 'pointgoal':
                        raise ValueError('getpointgoal is unavailable for VLN')
                    work = Request(**value)
                    bridge.requests.put(work)
                    if bridge.closed.is_set():
                        work.cancelled.set()
                        raise EpisodeOver()
                    if not work.done.wait(bridge.timeout_s):
                        work.cancelled.set()
                        raise TimeoutError('navigation tool timed out')
                    payload = work.result
                except EpisodeOver:
                    payload = text_result({'episode_over': True})
                except (ValueError, TypeError, TimeoutError) as error:
                    payload = {'content': [{'type': 'text', 'text': str(error)}], 'isError': True}
                data = json.dumps(payload, allow_nan=False).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                try:
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f'http://127.0.0.1:{self.server.server_port}/tool'

    def finish_episode(self):
        self.closed.set()
        while True:
            try:
                work = self.requests.get_nowait()
            except queue.Empty:
                return
            work.finish(text_result({'episode_over': True}))

    def close(self):
        self.finish_episode()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)


def text_result(value):
    return {'content': [{'type': 'text', 'text': json.dumps(value, allow_nan=False)}]}


def async_tools(with_map=False):
    """System 2 tools while FLUX keeps driving; the world does not wait for the caller."""
    obj = lambda properties={}, required=(): dict(type='object', properties=properties,
        required=list(required), additionalProperties=False)
    number = dict(type='number')
    then = dict(type='string', enum=['auto', 'hold', 'goal'])
    queue_description = 'queue=true adds it after the current waypoint instead of replacing it, so FLUX continues without stopping.'
    result = [
        dict(name='observe', description=('Current front RGB (640x360) with its observation ID and status. '
             'history=true adds up to eight earlier thumbnails, one per 0.5 simulated seconds.'),
             inputSchema=obj({'history': dict(type='boolean')})),
        dict(name='look_around', description=('Front, right, back and left RGB views at once, without turning, plus '
             'measured walkable distance in each direction. Takes no simulated time.'), inputSchema=obj()),
        dict(name='status', description='Goal vector, motion mode, recent movement and new events, without an image.',
             inputSchema=obj()),
        dict(name='navigate', description=('FLUX drives toward the task goal using its own RGB-D. This is the default '
             'at the start. Returns at once; FLUX keeps driving until another motion command or the end.'),
             inputSchema=obj()),
        dict(name='goto', description=('FLUX drives to a point in metres in your current robot frame (distance 0.3 to 15). '
             'Returns at once. On arrival it reports "arrived"; by default (then="auto") FLUX carries on to the task goal '
             'unless that would turn it back the way it came, in which case the robot stops. then="hold" always stops, '
             'then="goal" always carries on. '+queue_description),
             inputSchema=obj({'forward': number, 'left': number, 'then': then, 'queue': dict(type='boolean')},
                 ('forward', 'left'))),
        dict(name='point', description=('FLUX drives to the ground at pixel (u right, v down) of your latest observation. '
             'Stairs and ramps are accepted when they rise in climbable steps. Returns at once. Arrival works as for goto '
             '(then="auto", "hold" or "goal"). '+queue_description),
             inputSchema=obj({'observation_id': dict(type='string'), 'view_id': dict(type='string'),
                 'u': dict(type='integer', minimum=0), 'v': dict(type='integer', minimum=0), 'then': then,
                 'queue': dict(type='boolean')},
                 ('observation_id', 'view_id', 'u', 'v'))),
        dict(name='turn', description=('Rotate in place by a nonzero multiple of 15 degrees, positive left, at most 180. '
             'Returns when done (0.6 s per 15 degrees); FLUX then resumes its target.'),
             inputSchema=obj({'degrees': number}, ('degrees',))),
        dict(name='forward', description=('Walk straight 0.25 to 2.0 m in 0.25 m units without obstacle avoidance. '
             'Returns when done or on contact; FLUX then resumes its target.'),
             inputSchema=obj({'meters': number}, ('meters',))),
        dict(name='backward', description=('Walk straight backwards 0.25 to 1.0 m, for example to free yourself from '
             'something you cannot see. Returns when done or on contact; FLUX then resumes its target.'),
             inputSchema=obj({'meters': number}, ('meters',))),
        dict(name='hold', description='Stop all motion and clear the FLUX target.', inputSchema=obj()),
        dict(name='wait', description=('Let simulated time pass until one of the listed events happens or max_s '
             '(0.1 to 30) simulated seconds elapse. Events: arrived, stuck, contact, terrain_contact, idle. '
             'Default: arrived, stuck, contact, idle.'),
             inputSchema=obj({'max_s': number, 'until': dict(type='array', items=dict(type='string',
                 enum=['arrived', 'stuck', 'contact', 'terrain_contact', 'idle']))}, ('max_s',))),
        dict(name='odometry', description=('Start-relative pose and recent motion as compact numbers. '
             'map=true adds a plotted trajectory with the task goal.'), inputSchema=obj({'map': dict(type='boolean')})),
        dict(name='stop', description='Permanently end the episode at the current location.', inputSchema=obj()),
    ]
    if with_map:
        result[3:3] = [
            dict(name='get_map', description=('Heading-up height map built from every depth view so far: you are the '
                 'orange triangle at the centre facing up, the task goal is the red X, your path is blue, dark cells '
                 'are obstacles, grey is unseen, walkable ground is tinted by height (warm above you, cool below). '
                 'Grid lines every 5 m. Takes no simulated time.'), inputSchema=obj()),
            dict(name='preview_path', description=('Plan a walkable route over known ground, drawn in magenta on the map, '
                 'with its length and waypoints [forward, left]. Without arguments it plans to the task goal; when the goal '
                 'is not yet on known ground it plans to the most promising edge of unexplored ground and lists other '
                 'unexplored edges with their distances. Nothing moves. Takes no simulated time.'),
                 inputSchema=obj({'forward': number, 'left': number})),
            dict(name='follow_path', description=('FLUX follows the waypoints of your latest preview_path, avoiding '
                 'obstacles locally, then continues to the task goal. Returns at once.'), inputSchema=obj()),
        ]
    return result


def tools(task_type, execution='direct', local=False):
    if execution in paired.MODES:
        return paired.tools(task_type, execution)
    if execution in realtime.MODES:
        return realtime.tools(task_type, execution)
    if execution in ('flux_async', 'flux_async_map'):
        if task_type != 'pointgoal' or not local:
            raise ValueError('asynchronous FLUX is a local PointGoal harness')
        result = async_tools(execution == 'flux_async_map')
        for tool in result:
            tool['annotations'] = dict(readOnlyHint=tool['name'] in ('observe', 'look_around', 'status', 'odometry', 'wait',
                                                                     'get_map', 'preview_path'),
                                       destructiveHint=False, openWorldHint=False)
        return result
    if task_type not in ('pointgoal', 'vln') or execution not in ('direct', 'navdp', 'flux'):
        raise ValueError('unknown task or execution tools')
    result = [dict(name='observe', description=(
        'Read the current labelled RGB view(s), observation ID, simulation time and public step. '
        'The pose and ideal odometry plot show your executed path and heading relative to the start. '
        'Map-up is your initial forward direction. Reading takes no simulation time.'),
        inputSchema=dict(type='object', properties={}, additionalProperties=False)),
        dict(name='step', description=(
            'Execute 1 to 5 primitives in order: 0 STOP, 1 FORWARD 0.25m, 2 LEFT 15deg, '
            '3 RIGHT 15deg, 4 WAIT 0.5 simulation seconds. STOP is permanent and must be last. '
            'Returns the executed primitive count, remaining public steps and episode status. '
            'Call observe() before each batch, including the first.'),
        inputSchema=dict(type='object', properties={'actions':dict(type='array', minItems=1, maxItems=5,
            items=dict(type='integer', enum=[0,1,2,3,4]))}, required=['actions'], additionalProperties=False))]
    if execution in ('navdp','flux'):
        result = result[:1]+[
            dict(name='point', description=(
                'Select visible ground in the latest RGB view using its observation ID, view label and '
                'original integer pixels (u right, v down from the top left). A valid point replaces '
                f"your previous local goal immediately. {'FLUX' if execution=='flux' else 'NavDP'} executes until the next scheduled review "
                'or episode end. Returns executed and remaining public steps, episode status and '
                'distance to your local point. A rejected pixel returns an error so you can choose again.'),
                 inputSchema=dict(type='object', properties={
                     'observation_id':dict(type='string'), 'view_id':dict(type='string'),
                     'u':dict(type='integer',minimum=0), 'v':dict(type='integer',minimum=0)},
                     required=['observation_id','view_id','u','v'], additionalProperties=False)),
            dict(name='turn', description='Rotate 15 degrees with TURN_LEFT or TURN_RIGHT. Call observe() again after turning.',
                 inputSchema=dict(type='object', properties={'direction':dict(type='string',enum=['TURN_LEFT','TURN_RIGHT'])},
                                  required=['direction'],additionalProperties=False)),
            dict(name='stop', description='Permanently end the episode at the current location.',
                 inputSchema=dict(type='object',properties={},additionalProperties=False))]
    if task_type == 'pointgoal':
        result.append(dict(name='getpointgoal', description='Current target [forward,left] in metres; no height or world coordinates.',
            inputSchema=dict(type='object', properties={}, additionalProperties=False)))
    if local:
        if task_type != 'pointgoal' or execution not in ('direct', 'flux'):
            raise ValueError('local PointGoal requires direct or FLUX execution')
        result[0]['description'] = ('Request the current front RGB and observation ID when useful. '
            'Set history=true to include up to eight earlier front thumbnails sampled every 0.5 simulation seconds.')
        result[0]['inputSchema']['properties']['history'] = dict(type='boolean')
        if execution == 'direct':
            result[1]['description'] = ('Execute 1 to 5 primitives within 1 simulation second: 0 STOP (last), '
                '1 FORWARD 0.25m, 2 LEFT 15deg, 3 RIGHT 15deg, 4 WAIT 0.5s. Forward takes 0.3s and a turn 0.6s at the Go2 settings. Contact ends the batch early. Returns motion feedback as text.')
        else:
            result[1]['description'] = ('Select ground in the current front RGB using observation_id, view_id, u, v. '
                'Choose review_after_s from 0.1 to 4.0 in 0.1s increments. FLUX drives and returns text feedback.')
            duration = dict(type='number',minimum=0.1,maximum=4.0,multipleOf=0.1)
            result[1]['inputSchema']['properties']['review_after_s'] = duration
            result[1]['inputSchema']['required'].append('review_after_s')
            result[2]['description'] = 'Rotate 15 degrees with TURN_LEFT or TURN_RIGHT; this cancels the current delegation.'
            result.append(dict(name='continue',description='Keep the active point and FLUX planner state. Choose the next review delay (0.1 to 4.0s in 0.1s increments). Returns text feedback.',
                inputSchema=dict(type='object',properties={'review_after_s':duration},required=['review_after_s'],additionalProperties=False)))
        result.append(dict(name='odometry', description='On demand, read your start-relative pose and recent motion as compact numbers. Set map=true for a plotted trajectory.',
            inputSchema=dict(type='object', properties={'map':dict(type='boolean')}, additionalProperties=False)))
    for tool in result:
        tool['annotations'] = dict(readOnlyHint=tool['name'] in ('observe','getpointgoal','odometry'), destructiveHint=False,
                                   openWorldHint=False)
    return result
