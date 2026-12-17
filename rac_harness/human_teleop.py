"""Run one operator's paused 1.0 teleoperation queue over a loopback web server."""
import argparse
import csv
import fcntl
import hashlib
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
import uuid

from .agent_actions import validate_human_actions
from .agent_session import ROAD_RULES
from .metrics import VERSION, validate_result

METHOD = 'Human Teleoperation'
PRACTICE = [('pointgoal', '004'), ('vln', '022')]
LOADING_TIMEOUT_S = 240
IDLE_RELEASE_S = 30 * 60
LOAD_PHASES = ('starting_ue', 'scene_setup', 'pedestrians', 'first_frame')
DEFAULT_LOAD_S = dict(starting_ue=45., scene_setup=30., pedestrians=15., first_frame=20.)
SCORED_STATUSES = frozenset({'success', 'failed', 'timeout', 'stuck_timeout'})
RESULT_COLUMNS = ('order', 'task_type', 'status', 'steps', 'SR', 'SafeSR', 'SPL', 'DCR',
                  'HCR_event_count', 'collision_or_contact_events')
POINTGOAL_ZH = '根据箭头、距离和楼层提示前往目标，进入目标范围后本局自动结束。'
ROAD_RULES_ZH = (
    '在室外遵守行人交通规则。走人行道和步道，避免踩草坪或沿机动车道行走。过街前先观察周围有无人行道和标线明确的过街设施，'
    '有就使用。观察后仍未发现过街设施时，只在确认附近没有行驶车辆且安全的情况下过街。遵守可见的围挡和通行限制。'
    '有人临时挡路时，通路依然存在。无需为寻找场景里没有的行人设施停下或额外绕路。避免接触行人和障碍物。'
)


def read_json(path):
    return json.loads(path.read_text())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, data):
    temporary = path.with_name(path.name + '.writing')
    with open(temporary, 'w', opener=lambda name, flags: os.open(name, flags, 0o600)) as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def load_queue(benchmark, acceptance_map=None):
    subset_file = benchmark/'subsets/paired32.json'
    subset_bytes = subset_file.read_bytes()
    subset = json.loads(subset_bytes)
    roots = [benchmark/'dev_city', benchmark]
    hashes = []
    for practice, root in zip((True, False), roots):
        manifest_bytes = (root/'manifest.json').read_bytes()
        manifest = json.loads(manifest_bytes)
        checksums_bytes = (root/manifest['asset_checksums']).read_bytes()
        if (manifest['metric_contract_version'] != VERSION or
                (manifest.get('evaluation_scope') == 'development') != practice):
            raise ValueError('teleoperation dataset split or metric version differs')
        hashes.append((sha(manifest_bytes), sha(checksums_bytes),
                       {row['path']: row['sha256'] for row in json.loads(checksums_bytes)['files']}))
    if sha(subset_bytes) != hashes[1][2]['subsets/paired32.json']:
        raise ValueError('Paired-32 does not match the packaged test release')
    routes = subset['routes']
    if len(routes) != 32 or len({row['map_id'] for row in routes}) != 32:
        raise ValueError('Paired-32 requires one family on each of 32 maps')
    selected = []
    for task_type, number in PRACTICE:
        selected.append((True, task_type, 'ModularVictorianCity', 'static',
                         f'tasks/{task_type}/ModularVictorianCity/city_dev_{number}/Static.json', None))
    for task_type in ('vln', 'pointgoal'):
        for route in routes:
            if acceptance_map is None or route['map_id'] == acceptance_map:
                selected.append((False, task_type, route['map_id'], 'dynamic_moderate',
                                 route['levels']['moderate'][task_type], route))
    if acceptance_map is not None and len(selected) != 4:
        raise ValueError('acceptance map must occur in Paired-32')
    tasks = []
    for practice, task_type, map_id, difficulty, relative, route in selected:
        root = roots[0 if practice else 1]
        manifest_sha, assets_sha, checksums = hashes[0 if practice else 1]
        descriptor_path = (root/relative).resolve()
        if not descriptor_path.is_relative_to(root) or sha(raw := descriptor_path.read_bytes()) != checksums[relative]:
            raise ValueError(f'task checksum differs: {relative}')
        task = json.loads(raw)
        episode_path = (root/task['episode_file']).resolve()
        if not episode_path.is_relative_to(root):
            raise ValueError('episode must be inside the release')
        with episode_path.open('rb') as stream:
            stream.seek(task['byte_offset'])
            line = stream.read(task['byte_length'])
        episode = json.loads(line)
        if (sha(line) != task['line_sha256'] or episode['episode_id'] != task['source_episode_id'] or
                episode['map_id'] != map_id or episode['difficulty'] != difficulty or
                task['task_type'] not in ({'sparse_route','landmark_goal'} if task_type=='vln' else {task_type}) or
                (route and (route['route_id'] != episode['route_id'] or
                            route['route_family_id'] != task['source_route_family_id']))):
            raise ValueError(f'episode binding differs: {relative}')
        tasks.append(dict(task_type=task_type, map_id=map_id, difficulty=difficulty, practice=practice,
                          source=str(root), descriptor=relative, descriptor_sha256=sha(raw),
                          episode_id=episode['episode_id'], episode_index=task['episode_index'],
                          episode_sha256=task['episode_sha256'], episode_line_sha256=task['line_sha256'],
                          source_manifest_sha256=manifest_sha, asset_checksums_sha256=assets_sha))
    return dict(subset_sha256=sha(subset_bytes), acceptance=acceptance_map is not None, tasks=tasks)


def localize_queue(queue, translations):
    for task in queue['tasks']:
        task['map_name'] = translations['maps'][task['map_id']]
        task['instruction_zh'] = (translations['instructions'][task['descriptor_sha256']]
                                  if task['task_type'] == 'vln' else POINTGOAL_ZH)
    queue['operator_language'] = 'zh-CN'


class Rejected(Exception):
    def __init__(self, message, status=409):
        super().__init__(message)
        self.status = status


class Teleop:
    def __init__(self, output, operator, queue, launch):
        self.root, self.launch = output, launch
        self.realtime = queue.get('execution') == 'realtime_continuous'
        self.load_profile_path = output/'load_profile.json'
        self.load_profile = dict(DEFAULT_LOAD_S)
        if self.load_profile_path.is_file():
            self.load_profile.update(read_json(self.load_profile_path))
        self.lock = threading.RLock()
        self.queue = dict(queue, operator=operator, metric_version=VERSION)
        self.tasks = queue['tasks']
        self.selectable = queue.get('execution') == 'realtime_continuous'
        self.vln_by_map = {task['map_id']: index for index, task in enumerate(self.tasks)
                           if self.selectable and not task['practice'] and task['task_type'] == 'vln'}
        self.active = None
        self.release_reason = None
        self.owner = None
        self.owner_until = 0
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock_file = (self.root/'queue.lock').open('a')
        fcntl.flock(self.lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        binding = self.root/'queue.json'
        if binding.exists() and read_json(binding) != self.queue:
            raise ValueError('existing queue belongs to different inputs or an operator')
        if not binding.exists():
            write_json(binding, self.queue)
        self.completed = {}
        for path in sorted(self.root.glob('attempts/*/attempt.json')):
            record = read_json(path)
            if record['status'] == 'infrastructure_failure':
                continue
            row = self.scored(path.parent, record)
            if row:
                self.complete(path.parent, record, row)
            else:
                self.fail(path.parent, record, 'service_interrupted')
        self.export_results()

    def queue_status(self):
        counts = {'practice': [0, 0], 'vln': [0, 0], 'pointgoal': [0, 0]}
        finished, upcoming = [], []
        for index, task in enumerate(self.tasks):
            kind = 'practice' if task['practice'] else task['task_type']
            counts[kind][1] += 1
            public = dict(order=index+1, task_type=task['task_type'], practice=task['practice'])
            if index in self.completed:
                counts[kind][0] += 1
                finished.append(public)
            else:
                upcoming.append(public)
        status = dict(counts=counts, completed=finished, next=upcoming[0] if upcoming else None)
        if self.selectable:
            status['choices'] = [
                dict(order=index+1, task_type=task['task_type'], practice=task['practice'],
                     map_id=task['map_id'], map_name=task['map_name'], status=self.choice_status(index))
                for index, task in enumerate(self.tasks)]
        return status

    def choice_status(self, index):
        if index in self.completed:
            return 'completed'
        task = self.tasks[index]
        if (not task['practice'] and task['task_type'] == 'pointgoal' and
                self.vln_by_map[task['map_id']] not in self.completed):
            return 'awaiting_vln'
        return 'available'

    def log(self, attempt, event, **fields):
        with (attempt['directory']/'teleop.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(event=event, host_monotonic_s=time.monotonic(), **fields),
                                    ensure_ascii=False, allow_nan=False)+'\n')

    def claim(self, client):
        now = time.monotonic()
        if self.owner != client:
            if self.owner is not None and now < self.owner_until:
                return False
            self.owner = client
        self.owner_until = now+5
        if self.active and self.active.get('browser') != client:
            self.active['browser'] = client
            self.log(self.active, 'browser_connected')
        return True

    def check_controller(self, client):
        if not self.claim(client):
            raise Rejected('另一个窗口正在操作', 423)

    def state(self, client, frame=''):
        with self.lock:
            control = self.claim(client)
            visible = (dict(self.active['state']) if self.active else
                       dict(status='idle', attempt_id=None, release_reason=self.release_reason))
            if visible['status'] == 'loading':
                phase = self.active['directory']/'loading.json'
                if phase.is_file():
                    visible['load_phase'] = read_json(phase)['phase']
                self.track_phase(self.active, visible.get('load_phase', 'starting_ue'))
                visible['load_elapsed_s'] = int(time.monotonic() - self.active['started'])
                visible['load_phases'] = [dict(phase=name, started_s=round(at, 1))
                                          for name, at in self.active['phases']]
                visible['load_expected_s'] = {name: round(value, 1) for name, value in self.load_profile.items()}
            if frame == f"{visible['attempt_id']}/{visible.get('frame_id')}":
                visible.pop('rgb', None)
                visible.pop('history', None)
            return dict(visible, controller=control, queue=self.queue_status())

    def scored(self, directory, record):
        run = directory/'evaluation'
        if not (run/'results.csv').is_file() or not (run/'eval_summary.json').is_file():
            return None
        metadata = list(run.glob('episodes/*/metadata.json'))
        if len(metadata) != 1:
            return None
        row = read_json(metadata[0]).get('result_row', {})
        task = self.tasks[record['index']]
        if (row.get('status') not in SCORED_STATUSES or
                not row.get('runtime_valid') or not row.get('algorithm_valid') or row.get('cleanup_errors') or
                row.get('metric_contract_version') != VERSION or row.get('latency_status') != 'not_applicable' or
                row.get('episode_id') != task['episode_id'] or row.get('task_type') != task['task_type'] or
                row.get('episode_input_sha256') != task['episode_sha256']):
            return None
        validate_result(row)
        return row

    def export_results(self):
        fields = ('order', 'operator', 'attempt_id', 'task_type', 'map', 'episode_id', 'status', 'steps',
                  'SR', 'SafeSR', 'SPL', 'DCR', 'HCR_event_count', 'collision_or_contact_events', 'Latency')
        output = self.root/('acceptance_results.csv' if self.queue['acceptance'] else 'human_results.csv')
        temporary = output.with_suffix('.writing')
        with temporary.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fields)
            writer.writeheader()
            for index, (record, row) in sorted(self.completed.items()):
                if not self.tasks[index]['practice']:
                    writer.writerow(dict(self.result_row(index, row, fields),
                                         operator=self.queue['operator'], attempt_id=record['attempt_id'],
                                         Latency='n/a'))
        temporary.replace(output)

    @staticmethod
    def result_row(index, row, fields):
        return dict({key: row.get(key) for key in fields}, order=index+1,
                    SR=int(row['task_completed']), SafeSR=int(row['SR']))

    def results(self):
        with self.lock:
            if self.queue['acceptance']:
                return []
            return [self.result_row(index, row, RESULT_COLUMNS)
                    for index, (_, row) in sorted(self.completed.items())
                    if not self.tasks[index]['practice']]

    def complete(self, directory, record, row):
        if record['index'] in self.completed:
            raise RuntimeError('two valid attempts for the same queue entry')
        record.update(status='completed')
        write_json(directory/'attempt.json', record)
        self.completed[record['index']] = (record, row)

    @staticmethod
    def fail(directory, record, reason):
        record.update(status='infrastructure_failure', reason=reason)
        write_json(directory/'attempt.json', record)

    @staticmethod
    def stop_process(process, directory):
        from .human_teleop_worker import terminate_engine
        # Gym launches UE in a separate session. Match the attempt's exact log path.
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            terminate_engine(directory)
            try:
                process.wait(timeout=6)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=6)
        terminate_engine(directory)

    def start(self, index):
        task = self.tasks[index]
        ident = uuid.uuid4().hex
        directory = self.root/'attempts'/f'{index+1:02d}_{ident}'
        directory.mkdir(mode=0o700, parents=True)
        record = dict(index=index, attempt_id=ident, operator=self.queue['operator'], task=task,
                      started_at_ns=time.time_ns(),
                      acceptance=self.queue['acceptance'], status='running')
        write_json(directory/'attempt.json', record)
        self.release_reason = None
        attempt = self.active = dict(directory=directory, record=record, receipts={}, browser=self.owner,
            started=time.monotonic(),
            state=dict(attempt_id=ident, task_type=task['task_type'], status='loading', frame_id=None,
                       load_phase='starting_ue', load_elapsed_s=0,
                       last_action_seq=0, pending_action_seq=None, practice=task['practice']))
        if self.selectable:
            attempt['state']['map_name'] = task['map_name']
        try:
            with (directory/'worker.log').open('wb') as log:
                attempt['process'] = self.launch(directory, task, log)
        except OSError:
            self.fail(directory, record, 'worker_launch_failed')
            attempt['state']['status'] = 'failed'
            raise
        threading.Thread(target=self.watch, args=(attempt,), daemon=True).start()
        return dict(attempt['state'])

    def next(self, client, expected, order=None):
        with self.lock:
            self.check_controller(client)
            state = self.active['state'] if self.active else {}
            can_choose = self.selectable and order is not None
            if expected != state.get('attempt_id') or (state and state['status'] != 'ended' and
                                                       not (can_choose and state['status'] == 'failed')):
                raise Rejected('当前一局尚未结束')
            if order is not None:
                if not can_choose or type(order) is not int or not 1 <= order <= len(self.tasks):
                    raise Rejected('请选择队列里的回合', 400)
                index = order-1
                if self.choice_status(index) != 'available':
                    raise Rejected('这局已测评，或需先完成同地图的语言导航')
                return self.start(index)
            index = next((i for i in range(len(self.tasks)) if i not in self.completed), None)
            if index is None:
                return dict(status='done')
            return self.start(index)

    def abort(self, attempt, reason):
        self.fail(attempt['directory'], attempt['record'], reason)
        self.log(attempt, 'infrastructure_failure', reason=reason)
        attempt['state'].update(status='failed', pending_action_seq=None)
        if 'process' in attempt:
            self.stop_process(attempt['process'], attempt['directory'])

    def release_attempt(self, attempt, reason):
        row = self.scored(attempt['directory'], attempt['record'])
        if row:
            self.settle(attempt, row)
            return dict(attempt['state'])
        self.abort(attempt, reason)
        self.active = None
        self.release_reason = reason
        return dict(status='idle', attempt_id=None, release_reason=reason)

    def release(self, client, expected):
        with self.lock:
            self.check_controller(client)
            attempt = self.active
            if (not attempt or attempt['state']['attempt_id'] != expected or
                    attempt['state']['status'] not in ('loading', 'ready')):
                raise Rejected('当前回合无法释放')
            return self.release_attempt(attempt, 'operator_released')

    def release_if_idle(self, attempt):
        with self.lock:
            if (self.active is attempt and attempt['state']['status'] == 'ready' and
                    time.monotonic()-attempt['last_activity'] >= IDLE_RELEASE_S):
                self.release_attempt(attempt, 'idle_timeout')
                return True
        return False

    def reset(self, client, expected):
        with self.lock:
            self.check_controller(client)
            attempt = self.active
            if attempt and attempt['record'].get('replaces') == expected and expected is not None:
                return dict(attempt['state'])
            if not attempt or attempt['state']['attempt_id'] != expected or attempt['state']['status'] == 'ended':
                raise Rejected('当前回合已换局或结束')
            if attempt['record']['status'] == 'running':
                row = self.scored(attempt['directory'], attempt['record'])
                if row:
                    self.settle(attempt, row)
                    raise Rejected('当前回合已保存')
                self.abort(attempt, 'operator_reset')
            state = self.start(attempt['record']['index'])
            self.active['record']['replaces'] = expected
            write_json(self.active['directory']/'attempt.json', self.active['record'])
            return state

    def settle(self, attempt, row):
        self.complete(attempt['directory'], attempt['record'], row)
        self.export_results()
        attempt['state'].update(status='ended', pending_action_seq=None)
        if 'end_reason' not in attempt['state']:
            attempt['state']['end_reason'] = 'episode_ended'

    def watch(self, attempt):
        directory, record, process = attempt['directory'], attempt['record'], attempt['process']
        try:
            bridge_path = directory/'bridge.json'
            deadline = time.monotonic()+LOADING_TIMEOUT_S
            phase_path = directory/'loading.json'
            while not bridge_path.is_file() and process.poll() is None and time.monotonic() < deadline:
                try:
                    with self.lock:
                        self.track_phase(attempt, read_json(phase_path)['phase'])
                except (OSError, ValueError, KeyError):
                    pass
                time.sleep(.15)
            if bridge_path.is_file() and process.poll() is None:
                attempt['bridge'] = read_json(bridge_path)
                bridge_path.unlink()
                if attempt['bridge'].get('realtime', False) != self.realtime:
                    raise RuntimeError('episode execution differs from the queue')
                frame = (self.realtime_frame(attempt) if self.realtime else
                         self.observe(attempt, attempt['bridge']['max_steps']))
                with self.lock:
                    if self.active is attempt and record['status'] == 'running':
                        attempt['last_activity'] = time.monotonic()
                        attempt['state'].update(frame, status='ready')
                        self.learn_load_time(attempt)
            elif process.poll() is None:
                raise TimeoutError('runtime start timed out')
            while process.poll() is None:
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    if self.release_if_idle(attempt):
                        return
            with self.lock:
                if self.active is not attempt or record['status'] != 'running':
                    return
                row = self.scored(directory, record)
                if process.returncode == 0 and row:
                    self.settle(attempt, row)
                else:
                    self.abort(attempt, 'worker_or_scorer_failed')
        except Exception as error:
            with self.lock:
                if self.active is attempt and record['status'] == 'running':
                    self.log(attempt, 'worker_error', error=str(error))
                    self.abort(attempt, 'runtime_unavailable')

    def tool(self, attempt, name, arguments):
        bridge = attempt['bridge']
        request = Request(bridge['endpoint'], json.dumps(dict(name=name, arguments=arguments)).encode(),
                          {'Authorization': 'Bearer '+bridge['token'], 'Content-Type': 'application/json'})
        with urlopen(request, timeout=65) as response:
            reply = json.load(response)
        if reply.get('isError'):
            raise RuntimeError(reply['content'][0]['text'])
        return reply['content']

    def observe(self, attempt, remaining, feedback=None):
        started = time.monotonic()
        content = self.tool(attempt, 'observe', {'history': True})
        data = json.loads(content[0]['text'])
        images = [f"data:{item['mimeType']};base64,{item['data']}"
                  for item in content if item['type'] == 'image']
        state = dict(frame_id=data['observation_id'], public_step=data['public_step'],
                     sim_time_s=data['sim_time_s'], remaining_steps=remaining,
                     rgb=images[-1], history=images[:-1][-3:], feedback=feedback, rules=ROAD_RULES)
        if attempt['record']['task']['task_type'] == 'pointgoal':
            target = json.loads(self.tool(attempt, 'getpointgoal', {})[0]['text'])
            if (target['public_step'], target['sim_time_s']) != (state['public_step'], state['sim_time_s']):
                raise RuntimeError('PointGoal query moved outside the observed frame')
            forward, left = target['forward_left_m']
            state['pointgoal'] = dict(direction_deg=math.degrees(math.atan2(-left, forward)),
                                      distance_m=math.hypot(forward, left), height_delta_m=target['height_delta_m'])
        else:
            state['instruction'] = attempt['bridge']['instruction']
        self.log(attempt, 'frame', frame_id=state['frame_id'], public_step=state['public_step'],
                 capture_s=time.monotonic()-started)
        return state

    def action(self, client, payload):
        if self.realtime:
            raise Rejected('实时模式通过按住按键控制', 400)
        if set(payload) != {'attempt_id', 'frame_id', 'action_seq', 'actions'}:
            raise Rejected('动作请求字段不正确', 400)
        with self.lock:
            self.check_controller(client)
            attempt = self.active
            if not attempt or payload['attempt_id'] != attempt['state']['attempt_id']:
                raise Rejected('动作来自旧回合')
            state = attempt['state']
            try:
                actions = validate_human_actions(payload['actions'], state['task_type'])
            except ValueError as error:
                raise Rejected(str(error), 400) from error
            seq = payload['action_seq']
            if type(seq) is not int or seq <= 0:
                raise Rejected('动作序号无效', 400)
            key = (payload['frame_id'], actions)
            previous = attempt['receipts'].get(seq)
            if previous:
                if previous[0] != key:
                    raise Rejected('同一动作序号的内容不同')
                return dict(receipt=previous[1], state=dict(state))
            if state['status'] != 'ready' or payload['frame_id'] != state['frame_id'] or seq != state['last_action_seq']+1:
                raise Rejected('画面已更新或上一个动作仍在执行')
            state.update(status='busy', pending_action_seq=seq)
            attempt['receipts'][seq] = (key, None)
            initial_step = state['public_step']
            self.log(attempt, 'action_accepted', action_seq=seq, actions=actions,
                     frame_id=state['frame_id'], public_step=initial_step)
        try:
            started = time.monotonic()
            motion = json.loads(self.tool(attempt, 'step', {'actions': actions})[0]['text'])
            duration = time.monotonic()-started
            end_step = initial_step+motion['public_steps_executed']
            feedback = dict(contact=bool(motion['contact']),
                            blocked=actions[0] == 1 and not motion['episode_over'] and not motion['contact']
                            and motion['displacement_xy_m'] < .15*len(actions))
            reason = ('stop' if actions == [0] else 'budget_exhausted' if not motion['remaining_public_steps']
                      else 'pointgoal_arrival')
            frame = (dict(public_step=end_step, sim_time_s=round(state['sim_time_s']+motion['elapsed_sim_s'], 6),
                          remaining_steps=motion['remaining_public_steps'], feedback=feedback, end_reason=reason)
                     if motion['episode_over'] else self.observe(attempt, motion['remaining_public_steps'], feedback))
            with self.lock:
                if self.active is not attempt or state['status'] == 'failed':
                    raise Rejected('回合已重置')
                status = state['status'] if state['status'] == 'ended' else 'saving' if motion['episode_over'] else 'ready'
                state.update(frame, status=status, last_action_seq=seq, pending_action_seq=None)
                attempt['last_activity'] = time.monotonic()
                receipt = dict(action_seq=seq, actions=actions, before_frame=key[0],
                               after_frame=None if motion['episode_over'] else frame['frame_id'],
                               start_public_step=initial_step, end_public_step=end_step,
                               executed=motion['executed'], elapsed_sim_s=motion['elapsed_sim_s'], **feedback)
                attempt['receipts'][seq] = (key, receipt)
                self.log(attempt, 'action_completed', execution_s=duration, **receipt)
                return dict(receipt=receipt, state=dict(state))
        except Rejected:
            raise
        except Exception as error:
            with self.lock:
                if self.active is attempt and attempt['record']['status'] == 'running':
                    self.log(attempt, 'action_error', action_seq=seq, error=str(error))
                    self.abort(attempt, 'action_or_capture_unconfirmed')
            raise Rejected('动作状态无法确认，请重置本局', 503) from error

    def track_phase(self, attempt, phase):
        phases = attempt.setdefault('phases', [('starting_ue', 0.)])
        if phase != phases[-1][0]:
            phases.append((phase, time.monotonic()-attempt['started']))

    def learn_load_time(self, attempt):
        """Blend observed phase durations into the progress estimate shown while loading."""
        phases = attempt.get('phases', [('starting_ue', 0.)])
        ends = [at for _name, at in phases[1:]]+[time.monotonic()-attempt['started']]
        for (name, started), ended in zip(phases, ends):
            if name in self.load_profile:
                self.load_profile[name] = .5*self.load_profile[name]+.5*(ended-started)
        write_json(self.load_profile_path, self.load_profile)
        self.log(attempt, 'loading_finished', phases=phases, total_s=ends[-1])

    def realtime_frame(self, attempt):
        task = attempt['record']['task']
        state = dict(remaining_steps=attempt['bridge']['max_steps'], rules=ROAD_RULES, realtime=True,
                     allow_arc=attempt['bridge'].get('allow_arc', True))
        if self.queue.get('operator_language') == 'zh-CN':
            state.update(instruction=task['instruction_zh'], rules=ROAD_RULES_ZH)
        elif task['task_type'] == 'vln':
            state['instruction'] = attempt['bridge']['instruction']
        self.log(attempt, 'realtime_bridge_ready')
        return state

    def realtime_target(self, client, attempt_id):
        with self.lock:
            self.check_controller(client)
            attempt = self.active
            if (not self.realtime or not attempt or attempt['state']['attempt_id'] != attempt_id or
                    'bridge' not in attempt or attempt['state']['status'] not in ('ready', 'running')):
                raise Rejected('当前没有进行中的实时回合')
            return attempt

    def realtime_post(self, client, path, payload):
        attempt = self.realtime_target(client, payload.get('attempt_id'))
        if path == '/stop' and attempt['record']['task']['task_type'] != 'vln':
            raise Rejected('点目标由到达自动结束', 400)
        body = {key: value for key, value in payload.items() if key != 'attempt_id'}
        bridge = attempt['bridge']
        request = Request(bridge['endpoint']+path, json.dumps(body).encode(),
                          {'Authorization': 'Bearer '+bridge['token'], 'Content-Type': 'application/json'})
        try:
            with urlopen(request, timeout=3) as response:
                reply = json.load(response)
        except OSError as error:
            raise Rejected('实时回合连接中断', 503) from error
        with self.lock:
            if self.active is attempt:
                attempt['last_activity'] = time.monotonic()
                if path == '/start' and attempt['state']['status'] == 'ready':
                    attempt['state']['status'] = 'running'
                    self.log(attempt, 'realtime_started')
                elif path == '/stop':
                    self.log(attempt, 'realtime_stop_requested')
        return reply

    def client_event(self, client, payload):
        event = payload.get('event')
        with self.lock:
            if self.owner != client or not self.active:
                return {}
            attempt = self.active
            if event == 'disconnect':
                self.log(attempt, 'browser_disconnected')
                attempt['browser'] = None
                self.owner_until = 0
            elif event == 'action_displayed' and payload.get('attempt_id') == attempt['state']['attempt_id']:
                fields = {key: payload.get(key) for key in ('action_seq', 'key_ms', 'response_ms', 'display_ms')}
                if all(type(value) in (int, float) and math.isfinite(value) for value in fields.values()):
                    self.log(attempt, event, **fields)
            return {}

    def close(self):
        with self.lock:
            if self.active and self.active['record']['status'] == 'running':
                row = self.scored(self.active['directory'], self.active['record'])
                if row:
                    self.settle(self.active, row)
                else:
                    self.abort(self.active, 'service_stopped')
            self.lock_file.close()


def handler(service):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'
        disable_nagle_algorithm = True

        def log_message(self, *_args):
            pass

        def proxy_stream(self, client, attempt_id):
            attempt = service.realtime_target(client, attempt_id)
            endpoint = urlsplit(attempt['bridge']['endpoint'])
            upstream = HTTPConnection(endpoint.hostname, endpoint.port, timeout=30)
            upstream.request('GET', '/stream', headers={'Authorization': 'Bearer '+attempt['bridge']['token']})
            response = upstream.getresponse()
            if response.status != 200:
                upstream.close()
                raise Rejected('实时画面不可用', 503)
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Accel-Buffering', 'no')
            self.send_header('Connection', 'close')
            self.end_headers()
            self.close_connection = True
            try:
                while chunk := response.read1(1 << 16):
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                upstream.close()

        def send_data(self, value, status=200):
            data = json.dumps(value, ensure_ascii=False, allow_nan=False).encode() if not isinstance(value, bytes) else value
            self.send_response(status)
            self.send_header('Content-Type', 'text/html; charset=utf-8' if isinstance(value, bytes)
                             else 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('X-Frame-Options', 'DENY')
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def handle_request(self, method):
            host = self.headers.get('Host', '')
            if not re.fullmatch(r'(127\.0\.0\.1|localhost)(:[0-9]+)?', host):
                raise Rejected('loopback host required', 403)
            if method == 'GET' and self.path == '/':
                page = 'human_teleop_rt.html' if service.realtime else 'human_teleop.html'
                return Path(__file__).with_name(page).read_bytes()
            if method == 'GET' and self.path == '/queue':
                with service.lock:
                    return service.queue_status()
            if method == 'GET' and self.path == '/results':
                return service.results()
            client = self.headers.get('X-Teleop-Client', '')
            if not re.fullmatch('[a-f0-9-]{36}', client):
                raise Rejected('browser identifier required', 400)
            if method == 'GET' and self.path == '/state':
                return service.state(client, self.headers.get('X-Teleop-Frame', ''))
            if method == 'GET' and self.path.startswith('/rt/stream?attempt='):
                self.connection.settimeout(None)
                self.proxy_stream(client, self.path.split('=', 1)[1])
                return None
            if method == 'POST':
                if self.headers.get('Origin') != 'http://'+host:
                    raise Rejected('same origin required', 403)
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 4096 or self.headers.get_content_type() != 'application/json':
                    raise Rejected('JSON request required', 400)
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise Rejected('JSON object required', 400)
                if self.path == '/action':
                    return service.action(client, payload)
                if self.path == '/session/next':
                    return service.next(client, payload.get('attempt_id'), payload.get('order'))
                if self.path == '/session/reset':
                    return service.reset(client, payload.get('attempt_id'))
                if self.path == '/session/release':
                    return service.release(client, payload.get('attempt_id'))
                if self.path == '/client-event':
                    return service.client_event(client, payload)
                if self.path in ('/rt/input', '/rt/start', '/rt/stop'):
                    return service.realtime_post(client, self.path[3:], payload)
            raise Rejected('接口不存在', 404)

        def dispatch(self, method):
            try:
                self.connection.settimeout(10)
                reply = self.handle_request(method)
                if reply is not None:
                    self.send_data(reply)
            except Rejected as error:
                self.send_data(dict(error=str(error)), error.status)
            except (ValueError, TypeError) as error:
                self.send_data(dict(error=str(error)), 400)

        def do_GET(self):
            self.dispatch('GET')

        def do_POST(self):
            self.dispatch('POST')

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', type=Path, required=True, help='shared benchmark directory')
    parser.add_argument('--workspace', type=Path, required=True, help='workspace with runtime and GPU locks')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--operator', required=True)
    parser.add_argument('--node', required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--gpu-uuid', required=True)
    parser.add_argument('--graphics-adapter', type=int, default=0)
    parser.add_argument('--port', type=int, default=26477, help='web port; reserve the next six ports for private UE slots')
    parser.add_argument('--translations', type=Path, help='optional Chinese instruction map for the selected package')
    parser.add_argument('--acceptance-map', help='one Moderate pair after City; use a dedicated acceptance output')
    parser.add_argument('--realtime', action='store_true',
                        help='keep the world running while the operator thinks; held keys drive the robot')
    parser.add_argument('--no-arc', action='store_true', help='real-time only: forbid turning while moving')
    args = parser.parse_args()
    if not all(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', key) for key in (args.operator, args.node)):
        parser.error('operator and node must use letters, digits, underscore or hyphen')
    if not 1024 <= args.port <= 65529 or min(args.gpu, args.graphics_adapter) < 0:
        parser.error('invalid port or GPU')
    for name in ('benchmark', 'workspace', 'output'):
        setattr(args, name, getattr(args, name).resolve())
    queue = load_queue(args.benchmark, args.acceptance_map)
    runtime_files = ['agent_adapter.py', 'agent_actions.py', 'agent_bridge.py', 'native_sensors.py',
                     'runtime_setup.py', 'metric_contract.py', 'human_teleop.py',
                     'human_teleop_worker.py', 'human_teleop.html', 'metrics.py', 'unrealzoo_baseline_runner.py']
    if args.realtime:
        queue.update(execution='realtime_continuous', allow_arc=not args.no_arc)
        runtime_files += ['human_realtime.py', 'human_teleop_rt.html']
    if args.translations:
        localize_queue(queue, read_json(args.translations))
    if args.no_arc and not args.realtime:
        parser.error('--no-arc requires --realtime')
    source = Path(__file__).resolve().parents[1]
    (args.workspace/'recordings/.locks').mkdir(parents=True,exist_ok=True)
    queue['runtime'] = {name: sha((Path(__file__).parent/name).read_bytes()) for name in runtime_files}

    def launch(directory, task, log):
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None,(str(source),os.environ.get('PYTHONPATH')))),
                   SOCIALNAV_TELEOP_BRIDGE=str(directory/'bridge.json'),
                   SOCIALNAV_TELEOP_REALTIME='1' if args.realtime else '0',
                   SOCIALNAV_TELEOP_ALLOW_ARC='0' if args.no_arc else '1')
        env.pop('SOCIALNAV_RT_DIAG', None) if task['practice'] is False else None
        command = [sys.executable, '-u', '-m', 'rac_harness.human_teleop_worker',
                   str(directory), str(args.workspace), str(args.benchmark), args.node,
                   str(args.gpu), args.gpu_uuid, str(args.graphics_adapter), str(args.port)]
        return subprocess.Popen(command, cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)

    service = Teleop(args.output, args.operator, queue, launch)
    try:
        with ThreadingHTTPServer(('127.0.0.1', args.port), handler(service)) as server:
            signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
            print(f'Teleoperation ready on http://127.0.0.1:{args.port}/', flush=True)
            server.serve_forever()
    finally:
        service.close()


if __name__ == '__main__':
    main()
