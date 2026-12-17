"""Build simulator configuration for a selected episode."""
import argparse
import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRACK_DIR = Path("gym_unrealcv/envs/setting/Track")


def relpath(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_runtime_config(track_config: dict[str, Any], episode: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    map_id = episode["map_id"]
    player_template = (track_config.get("agents") or {}).get("player", {})
    human_scale = player_template.get("scale", [1.0, 1.0, 1.0])
    resolution = list(args.resolution)
    robot = {
        "agent_type": "player",
        "appearance_id": int(args.robot_appearance_id),
        "scale": [1.0, 1.0, 1.0],
        "camera_offset": [40.0, 0.0, 50.0],
        "camera_rotation": [0.0, 0.0, 0.0],
        "success_distance": float(episode.get("success_distance_cm", 50.0)),
        "park_default_track_target": True,
        "track_target_parking_location": [0.0, 0.0, -10000.0],
        "track_target_parking_scale": [0.01, 0.01, 0.01],
    }
    return {
        "_config_path": relpath(TRACK_DIR / f"{map_id}.json"),
        "map_name": map_id,
        "env_id": f"UnrealTrack-{map_id}-MixedColor-v0",
        "random_seed": int(episode.get("episode_seed", 0)),
        "robot": robot,
        "episode": {
            "num_episodes": 1,
            "max_steps": int(args.max_steps),
            "success_distance": float(episode.get("success_distance_cm", 50.0)),
        },
        "dynamic_agents": {
            "human": {
                "enabled": True,
                "scale": human_scale,
                "appearance_ids": [int(v) for v in args.human_appearance_ids],
                "speed_range": [60.0, 120.0],
            },
            "animal": {"enabled": False},
            "car": {"enabled": False},
            "drone": {"enabled": False},
            "motorbike": {"enabled": False},
        },
        "dynamic_navigation": {
            "goal_radius": [300.0, 900.0],
            "pedestrian_control_mode": "navmesh",
            "human_animal_replan_every": 0,
            "human_animal_goal_tolerance": 160.0,
            "pedestrian_route_goal_tolerance": 70.0,
            "pedestrian_stuck_recovery": {"enabled": True, "window_steps": 30, "min_displacement": 40.0},
            "car_fallback": {"enabled": False},
        },
        "keyboard_control": {
            "movement_speed": 100,
            "turn_speed": 30,
            "lateral_or_turn_mode": "turn",
            "key_bindings": {},
        },
        "sensors": {
            "resolution": resolution,
            "fps": 8,
            "first_person_rgb": False,
            "first_person_depth": False,
            "first_person_semantic": False,
            "third_person_rgb": False,
            "synchronized_multiview": False,
        },
        "recording": {"save_video": False, "save_raw_depth": False, "save_depth_npy": False},
        "debug": {"show_2x2_viewer": False},
        "runtime": {"agent_categories": ["player"]},
    }


def filter_pedestrians(episode: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    allowed = []
    rejected = []
    itinerary = episode.get("schema_version") == "racnav_social_activity_episode_v2"
    for spec in episode.get("dynamic_agents", []):
        if spec.get("type") == "human" and (
            spec.get("role") == "pedestrian"
            or (itinerary and spec.get("activity", {}).get("protocol_version") == 2
                and spec.get("role") in (None, "pedestrian"))
        ):
            allowed.append(spec)
        else:
            rejected.append({"id": spec.get("id"), "type": spec.get("type"), "role": spec.get("role")})
    if itinerary and (not allowed or rejected):
        raise ValueError("v2 itinerary evaluation must retain every authored human")
    return allowed, rejected
