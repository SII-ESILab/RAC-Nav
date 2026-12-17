import json
import time
from pathlib import Path

import cv2
import numpy as np


def _json_default(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {value.__class__.__name__} is not JSON serializable")


class EpisodeRecorder:
    def __init__(self, output_root, config, episode_id=0, run_id=None, overwrite=False, episode_dir=None):
        self.output_root = Path(output_root)
        self.config = config
        self.episode_id = int(episode_id)
        self.run_id = run_id
        self.overwrite = bool(overwrite)
        base_name = f"episode_{self.episode_id:06d}"
        if episode_dir is not None:
            self.episode_dir = Path(episode_dir)
        elif self.run_id:
            self.episode_dir = self.output_root / self.run_id / base_name
        else:
            self.episode_dir = self.output_root / base_name
        self.files = {}
        self.metadata = {}
        self.closed = False

    def start(self, metadata):
        self._resolve_episode_dir()
        self.metadata = dict(metadata)
        self.episode_dir.mkdir(parents=True, exist_ok=True)
        (self.episode_dir / "logs").mkdir(parents=True, exist_ok=True)
        self._write_metadata()
        for name in ["step_data", "robot_states", "agent_states", "actions", "events"]:
            self.files[name] = (self.episode_dir / "logs" / f"{name}.jsonl").open("w", encoding="utf-8")
        nav_path = metadata.get("sampled_navmesh_path") or metadata.get("path")
        (self.episode_dir / "logs" / "navmesh_path.json").write_text(
            json.dumps(nav_path, indent=2, ensure_ascii=False, default=_json_default),
            encoding="utf-8",
        )

    def _resolve_episode_dir(self):
        if self.overwrite or not self.episode_dir.exists():
            return
        if not any(self.episode_dir.iterdir()):
            return
        stamp = time.strftime("%Y%m%d_%H%M%S")
        base = self.episode_dir.name
        parent = self.episode_dir.parent
        candidate = parent / f"{base}_{stamp}"
        suffix = 1
        while candidate.exists():
            suffix += 1
            candidate = parent / f"{base}_{stamp}_{suffix:02d}"
        self.episode_dir = candidate

    def record_depth(self, step, depth_raw, step_data, robot_state=None, agent_states=None, action=None):
        frame_paths = {}
        if self.config.get("recording", {}).get("save_depth_npy", True):
            stem = f"{step:06d}"
            depth_dir = self.episode_dir / "frames" / "raw_depth"
            depth_dir.mkdir(parents=True, exist_ok=True)
            np.save(depth_dir / f"{stem}.npy", np.asarray(depth_raw, dtype=np.float32))
            frame_paths["raw_depth"] = str(depth_dir / f"{stem}.npy")
        step_data = dict(step_data)
        step_data["frame_paths"] = frame_paths
        self._write_jsonl("step_data", step_data)
        if robot_state is not None:
            self._write_jsonl("robot_states", {"step": step, **robot_state})
        if agent_states is not None:
            self._write_jsonl("agent_states", {"step": step, "agents": agent_states})
        if action is not None:
            self._write_jsonl("actions", {"step": step, "action": action})

    def record_multiview(self, step, capture):
        """Persist the synchronized RGB views produced by CameraManager.

        Raw metric depth continues to be written by ``record_depth``.  These
        PNGs are an inspection/provenance stream so that the direct batched
        capture can be compared against the asynchronous C++ recording without
        treating a visualization video as metric depth.
        """
        if not self.config.get("recording", {}).get("save_raw_frames", False):
            return
        if not capture or capture.get("capture_source") not in (
                "synchronized_get_img_batch", "paused_mvrc_rgb_then_original_depth",
                "paused_histogram_rgb_then_original_depth"):
            return
        stem = f"{int(step):06d}.png"
        roots = {
            "first_rgb": self.episode_dir / "frames" / "synchronized" / "first_rgb",
            "third_rgb": self.episode_dir / "frames" / "synchronized" / "third_rgb",
            "local_topdown_rgb": self.episode_dir / "frames" / "synchronized" / "local_topdown_rgb",
            "object_mask": self.episode_dir / "frames" / "synchronized" / "object_mask",
        }
        for root in roots.values():
            root.mkdir(parents=True, exist_ok=True)
        for key, root in roots.items():
            image = capture.get(key)
            if image is None:
                continue
            image = np.asarray(image)
            if image.ndim == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            output_path = root / stem
            if not cv2.imwrite(str(output_path), image):
                raise OSError(f"Failed to save synchronized frame: {output_path}")

    def record_step_metadata(self, step, step_data, robot_state=None, agent_states=None, action=None):
        self._write_jsonl("step_data", dict(step_data))
        if robot_state is not None:
            self._write_jsonl("robot_states", {"step": step, **robot_state})
        if agent_states is not None:
            self._write_jsonl("agent_states", {"step": step, "agents": agent_states})
        if action is not None:
            self._write_jsonl("actions", {"step": step, "action": action})

    def log_event(self, event):
        self._write_jsonl("events", event)

    def finalize(self, result, extra=None):
        self.metadata["episode_result"] = result
        self.metadata["end_time"] = time.time()
        # Write total_steps from step_data.jsonl line count if not already set.
        # This ensures suite runners can read total_steps from metadata
        # without needing to count step_data.jsonl themselves.
        if not self.metadata.get("total_steps"):
            step_file = self.episode_dir / "logs" / "step_data.jsonl"
            if step_file.exists():
                try:
                    with open(step_file) as f:
                        self.metadata["total_steps"] = sum(
                            1 for line in f if json.loads(line).get("sample_kind") != "initial")
                except Exception:
                    pass
        if extra:
            self.metadata.update(extra)
        self._write_metadata()

    def close(self):
        if self.closed:
            return
        for file in self.files.values():
            file.close()
        self.closed = True

    def _write_metadata(self):
        (self.episode_dir / "metadata.json").write_text(
            json.dumps(self.metadata, indent=2, ensure_ascii=False, default=_json_default),
            encoding="utf-8",
        )

    def _write_jsonl(self, name, row):
        file = self.files.get(name)
        if file is None:
            return
        file.write(json.dumps(row, ensure_ascii=False, default=_json_default) + "\n")
        file.flush()
