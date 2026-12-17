import json
import os
from copy import deepcopy
from pathlib import Path


BENCHMARK_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BENCHMARK_ROOT.parents[1]


def default_unreal_env_root():
    """Return the project root containing the default UE v3.1 package."""
    return PROJECT_ROOT


def ensure_default_unreal_env():
    """Use the project root as UnrealEnv, preserving custom runtime roots."""
    default_root = default_unreal_env_root()
    current = os.environ.get("UnrealEnv")
    if not current:
        os.environ["UnrealEnv"] = str(default_root)
        return default_root
    try:
        current_path = Path(current).expanduser().resolve()
    except Exception:
        current_path = Path(current)
    legacy_shim = PROJECT_ROOT / ".unrealenv_v3_0_2"
    binary_root = PROJECT_ROOT / "UnrealZoo_UE5_7_Linux_v3.1.1"
    recognized_roots = {
        PROJECT_ROOT.resolve(),
        legacy_shim.resolve(),
        binary_root.resolve(),
        (PROJECT_ROOT / "UnrealZoo_UE5_7_Linux_v3.1.0").resolve(),
    }
    if current_path in recognized_roots:
        os.environ["UnrealEnv"] = str(default_root)
        return default_root
    return Path(current)


def load_config(path):
    config_path = Path(path).expanduser()
    if not config_path.is_absolute():
        config_path = (PROJECT_ROOT / config_path).resolve()
    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)
    config["_config_path"] = str(config_path)
    return config


def resolve_project_path(path):
    value = Path(path).expanduser()
    if value.is_absolute():
        return value
    return (PROJECT_ROOT / value).resolve()


def deep_update(base, updates):
    merged = deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_update(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def parse_size(value):
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return int(value[0]), int(value[1])
    parts = str(value).lower().split("x")
    if len(parts) == 1:
        size = int(parts[0])
        return size, size
    if len(parts) == 2:
        return int(parts[0]), int(parts[1])
    raise ValueError(f"Invalid size: {value!r}. Use WIDTHxHEIGHT or SIZE.")


def require_section(config, key):
    if key not in config:
        raise KeyError(f"Missing config section: {key}")
    return config[key]
