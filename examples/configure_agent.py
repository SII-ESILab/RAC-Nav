"""Generate a provider configuration without writing any API credential."""
import argparse
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=['vln','pointgoal'], required=True)
    parser.add_argument('--provider', choices=['openai','anthropic'], required=True)
    parser.add_argument('--model', required=True)
    from rac_harness.agent_realtime_interface import MODES
    parser.add_argument('--execution', choices=['direct', *MODES], default='direct')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    template = Path(__file__).resolve().parents[1]/'configs/agent.example.json'
    config = json.loads(template.read_text())
    config['execution'] = args.execution
    config['sensors']['views'][0]['depth'] = args.execution in MODES
    config.update(model=args.model, task_type=args.task,
                  command=[sys.executable, '-m', 'rac_harness.provider_agent',
                           '--provider', args.provider, '--model', args.model])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as f:
        json.dump(config, f, indent=2)
        f.write('\n')


if __name__ == '__main__':
    main()
