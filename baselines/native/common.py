from __future__ import annotations

import json
import os
from pathlib import Path
import time
import uuid

from .model_registry import registry

ROOT = Path(os.environ.get('RAC_MODELS', Path.home()/"rac-models"))
HOME = Path(os.environ.get("RAC_CACHE",Path.home()/".cache/rac-nav"))


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
