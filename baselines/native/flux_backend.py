"""Run the released FLUX PointGoal model with its original client/server inputs."""
from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import io
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from .common import ROOT as MODEL_ROOT
ROOT = MODEL_ROOT / "pointgoal" / "FLUX"


def original_server():
    """Import helpers without starting Flask or enabling server video recording."""
    name = "_flux_native_server"
    if name in sys.modules:
        return sys.modules[name]
    directory = ROOT / "baselines" / "flux"
    sys.path.insert(0, str(directory))
    spec = importlib.util.spec_from_file_location(name, directory / "server.py")
    module = importlib.util.module_from_spec(spec)
    saved = sys.argv
    try:
        sys.argv = [str(directory / "server.py")]
        sys.modules[name] = module
        spec.loader.exec_module(module)
    finally:
        sys.argv = saved
    return module


def encode_native_inputs(rgb, depth_m):
    """Match utils_tasks.client_utils.pointgoal_step, including JPEG and depth units.

    The original Isaac RGB array is passed to OpenCV's JPEG encoder, then the
    server uses PIL RGB -> OpenCV BGR. Preserve that complete channel convention
    instead of adding another RGB/BGR conversion at the public SDK boundary.
    """
    rgb = np.asarray(rgb)
    depth = np.asarray(depth_m, dtype=np.float32).squeeze()
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8 or depth.shape != rgb.shape[:2]:
        raise ValueError("FLUX requires RGB uint8[H,W,3] and metric depth[H,W]")
    depth = np.where(np.isfinite(depth) & (depth > 0), depth, 0.)
    ok_rgb, encoded_rgb = cv2.imencode(".jpg", rgb)
    ok_depth, encoded_depth = cv2.imencode(".png", np.clip(depth * 10000., 0, 65535.).astype(np.uint16))
    if not ok_rgb or not ok_depth:
        raise ValueError("Failed to encode native FLUX observations")
    return encoded_rgb.tobytes(), encoded_depth.tobytes()


@dataclass(frozen=True)
class Prediction:
    trajectory: np.ndarray
    candidates: np.ndarray
    critic_scores: np.ndarray
    selected_index: int
    critic_fallback: bool


class FluxBackend:
    """One episode state per worker; no environment or evaluator-only information."""

    def __init__(self, checkpoint=None, *, device="cuda:0", cfm_steps=5, sample_num=16, stop_threshold=-3.):
        checkpoint = Path(checkpoint or ROOT / "checkpoints" / "flux_v1.ckpt").resolve()
        if not checkpoint.is_file() or Path(str(checkpoint) + ".aria2").exists():
            raise FileNotFoundError(f"Complete FLUX checkpoint required: {checkpoint}")
        if not isinstance(cfm_steps, int) or cfm_steps < 1 or not isinstance(sample_num, int) or sample_num < 1:
            raise ValueError("cfm_steps and sample_num must be positive integers")
        if not np.isfinite(stop_threshold):
            raise ValueError("stop_threshold must be finite")
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        self.server = original_server()
        self.device = str(device)
        self.sample_num = sample_num
        self.stop_threshold = float(stop_threshold)
        self.checkpoint = checkpoint
        self.model = self.server.CFM_RL_Policy(
            image_size=224, memory_size=8, predict_size=24, temporal_depth=16,
            heads=8, token_dim=384, device=self.device, normalization_config=None,
            cfm_num_steps=cfm_steps,
        )
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        state = state.get("state_dict", state)
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()
        self.reset(seed=0)

    def reset(self, *, seed):
        self.history = [[]]
        self.calls = 0
        torch.manual_seed(int(seed))
        if self.device.startswith("cuda"):
            torch.cuda.manual_seed(int(seed))

    def predict(self, rgb, depth_m, goal_forward_left_m):
        goal = np.asarray(goal_forward_left_m, dtype=np.float32)
        if goal.shape != (2,) or not np.isfinite(goal).all():
            raise ValueError("FLUX PointGoal input must be finite [forward_m,left_m]")
        encoded_rgb, encoded_depth = encode_native_inputs(rgb, depth_m)
        image, depth, _ = self.server._decode_image_depth(
            SimpleNamespace(stream=io.BytesIO(encoded_rgb)),
            SimpleNamespace(stream=io.BytesIO(encoded_depth)), 1,
        )
        processed_rgb = self.server._process_image(image)
        processed_depth = self.server._process_depth(depth)
        self.server._memory_queues = self.history
        images = self.server._get_input_images(processed_rgb)
        goals = self.server._process_pointgoal(np.array([[goal[0], goal[1], 0.]], dtype=np.float32))
        with torch.no_grad():
            trajectories, scores, _ = self.model.forward_train_pointgoal(goals, images, processed_depth, sample_num=self.sample_num)
        trajectories = trajectories.detach().cpu().numpy()[0]
        scores = scores.detach().cpu().numpy()[0]
        if trajectories.shape != (self.sample_num, 24, 3) or scores.shape != (self.sample_num,):
            raise RuntimeError("Native FLUX output has unexpected dimensions")
        if not np.isfinite(trajectories).all() or not np.isfinite(scores).all():
            raise RuntimeError("Native FLUX output is non-finite")
        index = int(scores.argmax())
        selected = trajectories[index].copy()
        fallback = bool(scores.max() < self.stop_threshold)
        if fallback:
            selected[:, 0] = 0.
            selected[:, 1] = np.sign(selected[:, 1].mean())
        self.calls += 1
        return Prediction(selected, trajectories, scores, index, fallback)
