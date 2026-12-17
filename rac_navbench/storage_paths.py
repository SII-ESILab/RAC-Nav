"""Use the shared reader from this complete source checkout."""

from pathlib import Path
import sys

source = str(Path(__file__).resolve().parents[1] / "src")
if source not in sys.path:
    sys.path.insert(0, source)

from rac_harness._runtime.storage_paths import resolve_recording_path  # noqa: E402,F401
