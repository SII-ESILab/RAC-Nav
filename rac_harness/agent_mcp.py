"""Minimal stdio MCP relay to the current episode's private navigation bridge."""
import json
import os
import sys
import time
from urllib.request import Request, urlopen

from .agent_bridge import tools


class AgentClock:
    """Agent-side latency for the real-time arms; failed requests are excluded and reported."""
    def __init__(self, ledger=None):
        self.ledger, self.received, self.base = ledger, None, None

    def timing(self):
        if self.received is None or self.base is None:
            return None
        from .agent_timing import attempts, charged_latency, in_flight
        now = time.time()
        try:
            rows = in_flight(attempts(self.ledger), now) if self.ledger else []
            rows = [r for r in rows if r[0] < now and (r[1] is None or r[1] > self.received)]
        except OSError:
            rows = []
        charged, excluded = charged_latency(rows, self.received, now)
        return dict(think_s=charged, base_sim_s=self.base, raw_s=now-self.received, excluded_s=excluded)

    def saw(self, result):
        for item in result.get('content', ()):
            if item.get('type') == 'text':
                try:
                    value = json.loads(item['text'])
                except ValueError:
                    continue
                if isinstance(value, dict) and type(value.get('sim_time_s')) in (int, float):
                    self.received, self.base = time.time(), value['sim_time_s']
                    return


def dispatch(message, endpoint, token, task_type, timeout_s, execution='direct', clock=None):
    method, params = message['method'], message.get('params', {})
    if method == 'initialize':
        return dict(protocolVersion=params['protocolVersion'], capabilities={'tools':{}},
                    serverInfo={'name':'socialnav-navigation', 'version':'1'})
    if method == 'ping':
        return {}
    if method == 'tools/list':
        return {'tools': tools(task_type, execution)}
    if method != 'tools/call':
        raise ValueError('unsupported MCP method')
    if params['name'] not in {t['name'] for t in tools(task_type, execution)}:
        raise ValueError('tool is unavailable for this task')
    body = dict(name=params['name'], arguments=params.get('arguments', {}))
    timing = clock.timing() if clock is not None else None
    if timing is not None:
        body['timing'] = timing
    request = Request(endpoint, data=json.dumps(body).encode(),
        headers={'Content-Type':'application/json', 'Authorization':'Bearer '+token})
    with urlopen(request, timeout=timeout_s) as response:
        result = json.load(response)
    if clock is not None:
        clock.saw(result)
    return result


def main():
    endpoint, token = os.environ['SOCIALNAV_AGENT_ENDPOINT'], os.environ['SOCIALNAV_AGENT_TOKEN']
    task = os.environ['SOCIALNAV_AGENT_TASK']
    execution = os.environ.get('SOCIALNAV_AGENT_EXECUTION', 'direct')
    from .agent_realtime_interface import MODES
    clock = AgentClock(os.environ.get('SOCIALNAV_AGENT_LEDGER')) if execution in MODES else None
    for line in sys.stdin:
        reply = dict(jsonrpc='2.0', id=None)
        try:
            message = json.loads(line)
            if not isinstance(message, dict):
                raise ValueError('MCP request must be an object')
            if 'id' not in message:
                continue
            reply['id'] = message['id']
            reply['result'] = dispatch(message, endpoint, token, task,
                float(os.environ.get('SOCIALNAV_AGENT_TIMEOUT_S', '600')),
                execution, clock)
        except Exception as error:
            reply['error'] = dict(code=-32602, message=str(error))
        print(json.dumps(reply, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
