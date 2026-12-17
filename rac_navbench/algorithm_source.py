"""Optional external adapter discovery for locally installed baselines."""
import os
from pathlib import Path
import sys

configured = os.environ.get('RAC_BASELINE_ADAPTER_ROOT')
ALGORITHM_ROOT = Path(configured).expanduser().resolve() if configured else Path.cwd()


def add_algorithm_source():
    if configured:
        if not (ALGORITHM_ROOT/'baselines').is_dir():
            raise FileNotFoundError(f'Expected an adapter package under {ALGORITHM_ROOT}')
        if str(ALGORITHM_ROOT) not in sys.path:
            sys.path.insert(0,str(ALGORITHM_ROOT))
    return ALGORITHM_ROOT
