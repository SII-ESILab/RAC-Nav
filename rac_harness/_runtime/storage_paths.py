"""Resolve paths without consulting a workstation-specific storage map."""
from pathlib import Path

def resolve_recording_path(path, *, env=None):
    return Path(path).expanduser()
