"""Monotonic wall-time measurements, separate from the simulation clock."""
from functools import wraps
import inspect
import json
from pathlib import Path
import time

import numpy as np


class EpisodePerformance:
    def __init__(self, clock=time.perf_counter):
        self.clock = clock
        self.started = clock()
        self.last = self.step_started = None
        self.samples = {}
        self.completed_steps = 0

    def begin_step(self):
        self.last = self.step_started = self.clock()

    def mark(self, phase):
        now = self.clock()
        self.samples.setdefault(phase, []).append(max(0.0, now - self.last))
        self.last = now

    def finish_step(self):
        self.mark("recording_and_display")
        self.samples.setdefault("step_total", []).append(self.last - self.step_started)
        self.completed_steps += 1
        self.step_started = None

    def summary(self):
        return {"clock": "monotonic_wall_time", "completed_steps": self.completed_steps,
            "loop_elapsed_s": self.clock() - self.started, "partial_step": self.step_started is not None,
            "phases": {name: {"samples": len(values), "total_s": float(sum(values)),
                "mean_s": float(np.mean(values)), "p50_s": float(np.percentile(values, 50)),
                "p95_s": float(np.percentile(values, 95))} for name, values in self.samples.items()},
            "policy_update_includes": "observation conversion, synchronous inference and controller update",
            "policy_wait_includes": "remaining asynchronous planning and plan installation"}


def profile_episode(function):
    signature = inspect.signature(function)

    @wraps(function)
    def wrapped(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        recorder = bound.arguments.get("recorder")
        profiler = EpisodePerformance()
        bound.arguments["performance"] = profiler
        try:
            return function(*bound.args, **bound.kwargs)
        finally:
            summary = profiler.summary()
            if recorder is not None:
                recorder.log_event({"event": "episode_performance", **summary})
                if hasattr(recorder, "metadata"):
                    recorder.metadata["performance"] = summary
                if hasattr(recorder, "episode_dir"):
                    path = Path(recorder.episode_dir) / "logs" / "performance.json"
                    if path.parent.is_dir():
                        path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return wrapped
