"""Standalone NavOL RGB-D inference, without initializing Isaac Sim.

Input NPZ: rgb uint8 [T,H,W,3], depth float32 metres [T,H,W],
goal float32 [T,3] in the current robot frame (forward, left, zero).
Frames must be consecutive observations of one episode. Call reset between episodes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from navol.paths import model_path
from rsl_rl.modules import NavdpPolicy
from rsl_rl.networks import NavDP_RGBD_Backbone


class NavOLInference:
    def __init__(self, checkpoint: Path, initialization: Path, device: str = "cuda:0"):
        self.device = torch.device(device)
        self.encoder = NavDP_RGBD_Backbone(224, 384, memory_size=8)
        initial = torch.load(initialization, map_location="cpu", weights_only=True)
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        weights = weights.get("model_state_dict", weights)
        encoder_weights = {k.removeprefix("rgbd_encoder."): v for k, v in initial.items()
                           if k.startswith("rgbd_encoder.")}
        self.encoder.load_state_dict(encoder_weights, strict=True)
        # Isaac's RGBD_feature uses the initialization encoder, independently of the policy.
        self.encoder.to(self.device).eval()
        self.policy = NavdpPolicy(task_name="pointgoal", pretrained_model_path=None)
        policy_weights = {k: v for k, v in weights.items()
                          if not k.startswith(("rgbd_encoder.", "image_encoder.", "pixel_encoder."))}
        self.policy.navi_former.load_state_dict(policy_weights, strict=True)
        self.policy.to(self.device).eval()
        self.loaded = {"encoder_tensors": len(encoder_weights), "policy_tensors": len(policy_weights)}

    def reset(self):
        self.encoder.memory_queue = None
        self.encoder.zero_image_token = None
        self.policy.reset()

    @staticmethod
    def _resize(tensor):
        h, w = tensor.shape[-2:]
        scale = 224 / max(h, w)
        tensor = F.interpolate(tensor, size=(int(h * scale + 0.5), int(w * scale + 0.5)),
                               mode="bilinear", align_corners=False)
        ph, pw = (224 - tensor.shape[-2]) // 2, (224 - tensor.shape[-1]) // 2
        tensor = F.pad(tensor, (pw, pw, ph, ph))
        return F.interpolate(tensor, size=(224, 224), mode="bilinear", align_corners=False)

    @torch.inference_mode()
    def step(self, rgb, depth, goal):
        rgb, depth, goal = np.asarray(rgb), np.asarray(depth), np.asarray(goal, dtype=np.float32)
        if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
            raise ValueError("rgb must be uint8 [H,W,3]")
        if depth.shape != rgb.shape[:2] or not np.issubdtype(depth.dtype, np.floating):
            raise ValueError("depth must be floating point [H,W] in metres, distance to image plane")
        if np.isnan(depth).any() or (depth < 0).any():
            raise ValueError("depth contains NaN or negative values")
        if goal.shape != (3,) or not np.isfinite(goal).all() or goal[2] != 0:
            raise ValueError("goal must be finite [forward,left,0] in metres")
        image = torch.as_tensor(rgb.copy(), device=self.device).permute(2, 0, 1)[None].float() / 255
        metric_depth = torch.as_tensor(depth.copy(), device=self.device)[None, None].float()
        metric_depth = torch.where(torch.isinf(metric_depth), 0.0, metric_depth)
        image, metric_depth = self._resize(image), self._resize(metric_depth)
        metric_depth[(metric_depth > 5) | (metric_depth < 0.1)] = 0
        embedding = self.encoder.get_rgbd_token(image, metric_depth)
        observation = torch.cat((embedding.flatten(1), torch.as_tensor(goal, device=self.device)[None]), dim=1)
        raw = self.policy.act_inference(observation).reshape(1, 24, 3)
        trajectory = torch.cumsum(raw / 4.0, dim=1)
        outputs = {"raw_action": raw[0], "trajectory_m": trajectory[0],
                   "candidate_xy_m": self.policy.all_trajectory[0],
                   "critic_values": self.policy.critic_values[0]}
        if not all(torch.isfinite(v).all() for v in outputs.values()):
            raise RuntimeError("Non-finite model output")
        return {k: v.cpu().numpy() for k, v in outputs.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=model_path("checkpoints/navol-mpc-iter1000.pt", must_exist=False))
    parser.add_argument("--initialization", type=Path, default=model_path("navdp-cross-modal.ckpt", must_exist=False))
    parser.add_argument("--input", type=Path, help="NPZ with consecutive rgb, depth, goal frames")
    parser.add_argument("--smoke", action="store_true", help="Use two synthetic RGB-D frames; tests execution only")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if bool(args.input) == args.smoke:
        parser.error("choose exactly one of --input or --smoke")
    if args.output.exists():
        parser.error("output already exists; choose a fresh path")
    if args.smoke:
        rgb = np.full((2, 360, 640, 3), 127, dtype=np.uint8)
        depth = np.full((2, 360, 640), 2.0, dtype=np.float32)
        goal = np.array([[3, 0, 0], [2.9, 0.1, 0]], dtype=np.float32)
    else:
        with np.load(args.input, allow_pickle=False) as data:
            rgb, depth, goal = data["rgb"], data["depth"], data["goal"]
    if len(rgb) == 0 or len(rgb) != len(depth) or len(rgb) != len(goal):
        parser.error("rgb, depth and goal need equal, nonzero frame counts")
    torch.manual_seed(0)
    model = NavOLInference(args.checkpoint, args.initialization, args.device)
    frames = [model.step(r, d, g) for r, d, g in zip(rgb, depth, goal)]
    outputs = {k: np.stack([f[k] for f in frames]) for k in frames[0]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, **outputs)
    print(json.dumps({"synthetic_input": args.smoke, "frames": len(frames), **model.loaded,
                      "shapes": {k: list(v.shape) for k, v in outputs.items()},
                      "device": str(model.device), "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
