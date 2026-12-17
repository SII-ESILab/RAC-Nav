"""HTTP clients for the released spatial PointGoal policy services."""
from __future__ import annotations
import io
import json
import math
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
import requests
from .baseline_contracts import sha256_file, unreal_render_intrinsic

X_NAVDP_EMBODIMENTS = {
    "dingo": "wheeled", "dingo_o": "wheeled", "unitree_go2w": "wheeled",
    "unitree_go2": "quadruped", "unitree_g1": "humanoid",
}

class NavDPHttpClient:
    algorithm_name = "navdp"
    def __init__(self, port: int, timeout_s: float) -> None:
        self.base_url = f"http://127.0.0.1:{int(port)}"
        self.timeout_s = float(timeout_s)
        self.session = requests.Session()

    def reproducibility(self) -> dict[str, Any]:
        response = self.session.get(f"{self.base_url}/reproducibility", timeout=self.timeout_s)
        response.raise_for_status()
        return response.json()

    def reset(self, intrinsic: np.ndarray, *, episode_seed: int) -> dict[str, Any]:
        return self._reset(episode_seed, {
            "intrinsic": np.asarray(intrinsic, dtype=np.float32).astype(float).tolist(),
            "stop_threshold": -3.0,
        })

    def _reset(self, episode_seed, fields):
        response = self.session.post(
            f"{self.base_url}/navigator_reset",
            json=dict(fields, batch_size=1, episode_seed=int(episode_seed)),
            timeout=self.timeout_s,
        )
        response.raise_for_status()
        payload = response.json()
        if payload.get("algo") != self.algorithm_name:
            raise RuntimeError(f"unexpected {self.algorithm_name} reset response: {payload}")
        if not payload.get("episode_reseeded"):
            raise RuntimeError(f"NavDP server did not reseed the episode: {payload}")
        if int(payload.get("benchmark_episode_seed", -1)) != int(episode_seed):
            raise RuntimeError(f"NavDP episode seed mismatch: {payload}")
        return payload

    def pointgoal_step(
        self,
        goal_forward_left_m: np.ndarray,
        rgb_rgb: np.ndarray,
        depth_m: np.ndarray,
    ) -> dict[str, Any]:
        return self._pointgoal_step(goal_forward_left_m, rgb_rgb, depth_m, {})

    def _pointgoal_step(self, goal_forward_left_m, rgb_rgb, depth_m, fields):
        # Preserve the released client's numeric RGB order through its
        # OpenCV-encode/PIL-decode/server-conversion transport.
        ok_rgb, encoded_rgb = cv2.imencode(".jpg", rgb_rgb)
        depth_u16 = np.clip(depth_m * 10000.0, 0.0, 65535.0).astype(np.uint16)
        ok_depth, encoded_depth = cv2.imencode(".png", depth_u16)
        if not ok_rgb or not ok_depth:
            raise RuntimeError("failed to encode NavDP RGB-D request")
        started = time.time()
        response = self.session.post(
            f"{self.base_url}/pointgoal_step",
            files={
                "image": ("front.jpg", io.BytesIO(encoded_rgb.tobytes()), "image/jpeg"),
                "depth": ("front_depth.png", io.BytesIO(encoded_depth.tobytes()), "image/png"),
            },
            data={
                "goal_data": json.dumps(
                    {
                        "goal_x": [float(goal_forward_left_m[0])],
                        "goal_y": [float(goal_forward_left_m[1])],
                    }
                ),
                **fields,
            },
            timeout=self.timeout_s,
        )
        response.raise_for_status()
        payload = response.json()
        selected = np.asarray(payload.get("trajectory"), dtype=np.float32)
        candidates = np.asarray(payload.get("all_trajectory"), dtype=np.float32)
        values = np.asarray(payload.get("all_values"), dtype=np.float32)
        if selected.shape != (1, 24, 3):
            raise ValueError(f"unexpected NavDP trajectory shape: {selected.shape}")
        if candidates.ndim != 4 or candidates.shape[0] != 1 or candidates.shape[2:] != (24, 3):
            raise ValueError(f"unexpected NavDP candidates shape: {candidates.shape}")
        if not candidates.shape[1] or values.shape != (1, candidates.shape[1]):
            raise ValueError(f"unexpected NavDP critic shape: {values.shape}")
        if not all(np.isfinite(value).all() for value in (selected, candidates, values)):
            raise ValueError("NavDP response contains NaN or Inf")
        return {
            "selected": selected,
            "candidates": candidates,
            "values": values,
            "latency_s": time.time() - started,
        }

    def close(self) -> None:
        self.session.close()


class NavOLHttpClient(NavDPHttpClient):
    algorithm_name = "navol"

    def pointgoal_step(self, goal_forward_left_m, rgb_rgb, depth_m):
        result = super().pointgoal_step(goal_forward_left_m, rgb_rgb, depth_m)
        for name in ("selected", "candidates"):
            path = result[name]
            result[name] = path.copy()
            result[name][..., :2] -= path[..., :1, :2]
        return result


class XNavDPHttpClient(NavDPHttpClient):
    algorithm_name = "navdp-rl"

    def reset(self, intrinsic, *, episode_seed, episode_id):
        camera = unreal_render_intrinsic() if intrinsic is None else np.asarray(intrinsic, dtype=np.float32)
        if camera.shape != (3, 3) or not np.isfinite(camera).all():
            raise ValueError("expected a finite 3x3 X-NavDP camera intrinsic")
        return self._reset(episode_seed, dict(intrinsic=camera.astype(float).tolist(), scene_name=str(episode_id)))

    def pointgoal_step(self, goal_forward_left_m, rgb_rgb, depth_m, robot_pos_m, robot_quat_xyzw):
        position, quat = np.asarray(robot_pos_m, float), np.asarray(robot_quat_xyzw, float)
        if (position.shape != (1, 3) or quat.shape != (1, 4)
                or not np.isfinite(position).all() or not np.isfinite(quat).all()):
            raise ValueError("expected finite X-NavDP position (1,3) and quaternion (1,4)")
        return self._pointgoal_step(goal_forward_left_m, rgb_rgb, depth_m, {
            "state_data": json.dumps(dict(robot_pos=position.tolist(), robot_quat=quat.tolist())),
            "depth_time": time.time(), "rgb_time": time.time(),
        })


def unreal_pose_to_policy_world_state(robot_pose_cm):
    pose = np.asarray(robot_pose_cm, dtype=float)
    if pose.ndim != 1 or pose.size < 5 or not np.isfinite(pose[:5]).all():
        raise ValueError("expected a finite UnrealZoo robot pose")
    x, y, z = pose[:3] / 100.0
    half_yaw = -math.radians(pose[4]) / 2.0
    return np.array([[x, -y, z]]), np.array([[0., 0., math.sin(half_yaw), math.cos(half_yaw)]])


POLICY_CLIENTS = {"navdp": NavDPHttpClient, "navol": NavOLHttpClient, "x-navdp": XNavDPHttpClient}


def adapter_identity(args):
    path = Path(args.checkpoint)
    return {'checkpoint_sha256': sha256_file(path), 'server_port': int(args.server_port)}


def validate_server(args, policy="navdp"):
    client = POLICY_CLIENTS[policy](args.server_port, args.server_timeout_s)
    try:
        payload = client.reproducibility()
    finally:
        client.close()
    if (int(payload.get("seed", -1)) != int(args.seed)
            or not payload.get("torch_deterministic_algorithms")
            or not payload.get("episode_reseed_supported")):
        raise RuntimeError(f"{policy} server must match the evaluation seed and support deterministic per-episode reseeding")
    if not payload.get("checkpoint_loaded") or payload.get("checkpoint_sha256") != sha256_file(args.checkpoint):
        raise RuntimeError(f"{policy} server checkpoint differs from the evaluation checkpoint")
    actor = getattr(args, "actor_weights", None)
    if policy != "x-navdp" and payload.get("actor_weights_sha256") != (sha256_file(actor) if actor else None):
        raise RuntimeError(f"{policy} server actor weights differ from the evaluation actor weights")
    if policy == "navdp" and payload.get("pointgoal_postprocess") != "terminal_disk_v2":
        raise RuntimeError("NavDP server must implement the released terminal_disk_v2 PointGoal behavior")
    if policy == "navol" and (payload.get("algorithm") != "NavOL" or not payload.get("initialization_sha256")):
        raise RuntimeError("NavOL server must identify the bound visual encoder")
    if policy == "x-navdp":
        report = payload.get("checkpoint_load_report") or {}
        goal_cap = 25.0 if report.get("migrated_bounded_pointgoal", True) else 160.0
        if (payload.get("embodiment") != X_NAVDP_EMBODIMENTS[args.robot_type]
                or payload.get("pointgoal_max_distance_m") != goal_cap
                or payload.get("waypoint_inconsistency_delay_s") != 1.5):
            raise RuntimeError("X-NavDP server embodiment or PointGoal settings differ from the release")
    return payload
