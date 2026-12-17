"""OpenAI Chat Completions and Anthropic Messages navigation tool clients."""
import argparse
import base64
from pathlib import Path
import json
import os
import sys
import time
from urllib.request import Request, urlopen

from .agent_bridge import tools
from .agent_mcp import AgentClock, dispatch
from .agent_realtime_interface import MODES


def tool_content(result, anthropic):
    content = []
    for part in result.get('content', []):
        if part['type']=='text':
            content.append({'type':'text','text':part['text']})
        elif part['type']=='image':
            media = part['mimeType']
            if anthropic:
                content.append({'type':'image','source':{'type':'base64','media_type':media,'data':part['data']}})
            else:
                content.append({'type':'image_url','image_url':{'url':f'data:{media};base64,{part["data"]}'}})
    return content or [{'type':'text','text':json.dumps(result)}]


def initial_message(prompt, clock, anthropic):
    if clock is None:
        return prompt
    state = json.loads(Path(os.environ['SOCIALNAV_AGENT_INITIAL_STATE']).read_text())
    frame = Path(state.pop('front_rgb'))
    payload = dict(content=[dict(type='text', text=json.dumps(state)),
                            dict(type='image', mimeType='image/png',
                                 data=base64.b64encode(frame.read_bytes()).decode('ascii'))])
    clock.saw(payload)
    return [dict(type='text', text=prompt), *tool_content(payload, anthropic)]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--provider',choices=['openai','anthropic'],required=True)
    parser.add_argument('--model',required=True)
    parser.add_argument('--base-url')
    parser.add_argument('--max-tokens',type=int,default=4096)
    args=parser.parse_args()
    anthropic=args.provider=='anthropic'
    endpoint=os.environ['SOCIALNAV_AGENT_ENDPOINT']
    token=os.environ['SOCIALNAV_AGENT_TOKEN']
    task=os.environ['SOCIALNAV_AGENT_TASK']
    execution=os.environ['SOCIALNAV_AGENT_EXECUTION']
    timeout=float(os.environ['SOCIALNAV_AGENT_TIMEOUT_S'])
    ledger=os.environ['SOCIALNAV_AGENT_LEDGER']
    clock=AgentClock(ledger) if execution in MODES else None
    api='https://api.anthropic.com/v1' if anthropic else 'https://api.openai.com/v1'
    base=(args.base_url or os.environ.get(f'{args.provider.upper()}_BASE_URL') or api).rstrip('/')
    key=os.environ[f'{args.provider.upper()}_API_KEY']
    headers={'Content-Type':'application/json'}
    if anthropic:
        headers.update({'x-api-key':key,'anthropic-version':'2023-06-01'})
    else:
        headers['Authorization']='Bearer '+key
    definitions=tools(task,execution)
    if anthropic:
        declared=[{'name':x['name'],'description':x['description'],'input_schema':x['inputSchema']} for x in definitions]
    else:
        declared=[{'type':'function','function':{'name':x['name'],'description':x['description'],'parameters':x['inputSchema']}} for x in definitions]
    messages=[{'role':'user','content':initial_message(sys.stdin.read(), clock, anthropic)}]
    path='/messages' if anthropic else '/chat/completions'
    while True:
        body={'model':args.model,'messages':messages,'tools':declared}
        body['max_tokens' if anthropic else 'max_completion_tokens']=args.max_tokens
        if not anthropic:
            body['parallel_tool_calls']=False
        request=Request(base+path,data=json.dumps(body).encode(),headers=headers)
        attempt = dict(attempt_id=time.time_ns(), is_inference=True, model=args.model)
        with open(ledger, 'a', encoding='utf-8') as receipt:
            receipt.write(json.dumps(dict(attempt, event='request_started', wall_ns=time.time_ns()))+'\n')
        with urlopen(request,timeout=timeout) as response:
            reply=json.load(response)
        with open(ledger, 'a', encoding='utf-8') as receipt:
            receipt.write(json.dumps(dict(attempt, event='request_finished', wall_ns=time.time_ns(),
                                          status=200, model=reply.get('model',args.model),
                                          usage=reply.get('usage',{})))+'\n')
        if anthropic:
            response=reply['content']
            calls=[c for c in response if c['type']=='tool_use']
            messages.append({'role':'assistant','content':response})
        else:
            response=reply['choices'][0]['message']
            calls=response.get('tool_calls') or []
            messages.append({k:v for k,v in response.items() if k in {'role','content','tool_calls'}})
        if not calls:
            return
        results=[]
        images=[]
        for call in calls:
            if anthropic:
                name,arguments=call['name'],call['input']
            else:
                function=call['function']
                name,arguments=function['name'],json.loads(function['arguments'])
            result=dispatch({'method':'tools/call','params':{'name':name,'arguments':arguments}},
                            endpoint,token,task,timeout,execution,clock)
            content=tool_content(result,anthropic)
            if anthropic:
                results.append({'type':'tool_result','tool_use_id':call['id'],'content':content,
                                'is_error':bool(result.get('isError'))})
            else:
                # Chat Completions tool messages carry text. Send labeled views
                # after all tool results so multiple tool calls stay paired.
                text = '\n'.join(part['text'] for part in content if part['type'] == 'text')
                if any(part['type'] == 'image_url' for part in content):
                    images.extend([{'type':'text','text':f"Observation from {name} ({call['id']})"}, *content])
                messages.append({'role':'tool','tool_call_id':call['id'],'content':text or 'See observation.'})
        if images:
            messages.append({'role':'user','content':images})
        if anthropic:
            messages.append({'role':'user','content':results})


if __name__=='__main__':
    main()
