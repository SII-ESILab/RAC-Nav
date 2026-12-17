"""Load package-declared UE startup settings before simulator construction."""
import json
from pathlib import Path

from .result_integrity import file_sha256

OPTIONS = {"reuse_launcher_map", "skip_world_object_color_index", "defer_background_point_sampling"}


def load_scene_runtime(source_root):
    root = Path(source_root).resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    declared = manifest.get("scene_runtime_config")
    if declared is None:
        return {}, None
    path = Path(declared)
    path = path if path.is_absolute() else root / path
    settings = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(settings, dict):
        raise ValueError("scene_runtime_config must be a map-to-options object")
    for map_id, options in settings.items():
        if not isinstance(map_id, str) or not isinstance(options, dict) or set(options) - OPTIONS:
            raise ValueError(f"invalid scene runtime settings: {map_id}")
        if any(type(value) is not bool for value in options.values()):
            raise ValueError(f"scene runtime options must be booleans: {map_id}")
    return settings, file_sha256(path)
