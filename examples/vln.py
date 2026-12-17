"""A direct RGB/instruction client. Replace ExampleModel with your own policy."""
import base64
from io import BytesIO
import os
import sys

from PIL import Image
from rac_harness.agent_mcp import dispatch


class ExampleModel:
    """Exercise a forward command, read the next observation, then issue STOP."""

    def __init__(self, instruction):
        self.instruction = instruction
        self.calls = 0

    def act(self, rgb):
        self.calls += 1
        return [1] if self.calls == 1 else [0]


def tool(name, **arguments):
    result = dispatch(dict(method='tools/call', params=dict(name=name, arguments=arguments)),
                      os.environ['SOCIALNAV_AGENT_ENDPOINT'], os.environ['SOCIALNAV_AGENT_TOKEN'],
                      'vln', float(os.environ['SOCIALNAV_AGENT_TIMEOUT_S']))
    if result.get('isError'):
        raise RuntimeError(result['content'][0]['text'])
    return result['content']


def main():
    sys.stdin.read()  # Drain the evaluator briefing before the first observation.
    model = ExampleModel(os.environ['SOCIALNAV_AGENT_INSTRUCTION'])
    while True:
        front = next(part for part in tool('observe') if part['type'] == 'image')
        with Image.open(BytesIO(base64.b64decode(front['data']))) as image:
            actions = model.act(image.convert('RGB'))
        tool('step', actions=actions)
        if actions[-1] == 0:
            break


if __name__ == '__main__':
    main()
