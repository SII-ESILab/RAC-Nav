"""Passive episode endpoint. No model client, credentials or external HTTP routes."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener


def passive_command():
    return ['python3', '-m', 'rac_harness.pointgoal_link', 'serve']


def serve():
    session = Path(os.environ['SOCIALNAV_AGENT_LEDGER']).parent
    private = session/'local_link'
    private.mkdir(mode=0o700)
    descriptor = private/'endpoint.json'
    settings = {k:os.environ['SOCIALNAV_AGENT_'+k.upper()] for k in ('endpoint','token','timeout_s')}
    with tempfile.NamedTemporaryFile(mode='w',dir=private,delete=False) as file:
        json.dump(settings,file)
    Path(file.name).replace(descriptor)
    try:
        sys.stdin.read()
        while not (private/'finished').exists():
            time.sleep(.1)
    finally:
        descriptor.unlink(missing_ok=True)


def query(session, request):
    private = session/'local_link'
    settings = json.loads((private/'endpoint.json').read_text())
    url = urlsplit(settings['endpoint'])
    if (url.scheme,url.hostname,url.path) != ('http','127.0.0.1','/tool') or not url.port:
        raise ValueError('expected private loopback episode endpoint')
    data = json.dumps(request).encode()
    req = Request(url.geturl(),data=data,headers={'Authorization':'Bearer '+settings['token'],
                                                  'Content-Type':'application/json'})
    with build_opener(ProxyHandler({})).open(req,timeout=float(settings['timeout_s'])+5) as response:
        result = json.load(response)
    first = result['content'][0]
    if not result.get('isError') and json.loads(first['text']).get('episode_over'):
        (private/'finished').touch()
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action',required=True)
    commands.add_parser('serve')
    commands.add_parser('call').add_argument('session',type=Path)
    args = parser.parse_args()
    if args.action == 'serve':
        serve()
    else:
        print(json.dumps(query(args.session,json.load(sys.stdin))))
