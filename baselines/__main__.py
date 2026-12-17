"""List models and check local installations for rac-nav-eval."""
import argparse
import json
import os

from .launch import describe
from .native.model_registry import registry


def main(argv=None):
    models = registry()
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('list')
    check = commands.add_parser('check', help='inspect installation paths without starting a model')
    check.add_argument('key', choices=sorted(models))
    args = parser.parse_args(argv)
    if args.command == 'list':
        for key, model in sorted(models.items(), key=lambda pair: (pair[1]['task_type'], pair[0])):
            print(f"{model['task_type']:10} {key:17} {model['modality']:18} {model['output']}")
        return 0
    info = describe(args.key)
    model = models[args.key]
    if args.command == 'check':
        missing = [str(path) for path in info['auxiliary'] if not path.is_file() or not path.stat().st_size]
        for key in ('source', 'python', 'checkpoint'):
            path = info[key]
            if path is None:
                continue
            if key == 'source':
                ok = path.is_dir()
            elif key == 'python':
                ok = path.is_file() and os.access(path, os.X_OK)
            else:
                ok = (path.is_file() and path.stat().st_size > 0) or (
                    path.is_dir() and any(f.is_file() and f.stat().st_size for f in path.rglob('*')
                                          if f.suffix in {'.ckpt', '.safetensors', '.bin', '.pt', '.pth', '.onnx'}))
            if not ok:
                missing.append(key)
        print(json.dumps(dict(info, revision=model['revision'], weights_url=model['weights_url'],
                              reference_python=model['python'], packages=model['packages'],
                              missing=missing, scope='local paths only'), indent=2, default=str))
        return int(bool(missing))


if __name__ == '__main__':
    raise SystemExit(main())
