"""Task validation and the strict separation of instructions from evaluator data."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

LEGACY_PROTOCOL = json.loads(Path(__file__).with_name("protocol.json").read_text())
PROTOCOL = json.loads(Path(__file__).with_name("protocol_arrival.json").read_text())
PROTOCOLS = {p['version']: p for p in (LEGACY_PROTOCOL, PROTOCOL)}
ARRIVAL = "vln_stop_anchor_v1"


def protocol_for(task):
    try:
        return PROTOCOLS[task['protocol_version']]
    except KeyError:
        raise ValueError('unexpected VLN protocol version') from None


def finite(value, shape):
    array = np.asarray(value, dtype=float)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"expected finite coordinates of shape {shape}")
    return array


def validate_task(task):
    if protocol_for(task) != PROTOCOL or task.get("completion_protocol") != ARRIVAL:
        raise ValueError("expected the released VLN stop-anchor protocol")
    if not task.get("task_id") or task.get("instruction_accepted") is not True:
        raise ValueError("an accepted instruction and task ID are required")
    if task.get("human_review") == "rejected" or "failed" in task.get("checks", {}).values():
        raise ValueError("rejected VLN task")
    if task["task_type"] not in ("landmark_goal", "sparse_route"):
        raise ValueError("unknown VLN task type")
    if task["scene_category"] not in ("indoor", "outdoor", "mixed"):
        raise ValueError("unknown scene category")
    if task["target"]["kind"] not in ("object", "room", "area"):
        raise ValueError("unknown semantic target kind")
    if not task.get("source_route_family_id") or not task.get("source_episode_id"):
        raise ValueError("original route-family binding is required")
    for key in ("id", "description"):
        if not isinstance(task["target"].get(key), str) or not task["target"][key].strip():
            raise ValueError("target needs an identity and visible description")
    if task["target"].get("mobile", False):
        raise ValueError("a paired task cannot depend on a moving target")
    if not isinstance(task.get("instruction"), str) or not task["instruction"].strip():
        raise ValueError("full fixed instruction is required")
    finite(task["stop_anchor_m"], (3,))
    if "radius_m" in task:
        raise ValueError("per-task radius overrides are not allowed")
    if task.get("required_passages"):
        raise ValueError("stop-anchor scoring does not evaluate passage constraints")
    if task.get("stop_context") != task["scene_category"]:
        raise ValueError("stop context must match the scene category")
    if "reference_path_m" in task:
        points = task["reference_path_m"]
        if len(points) < 2:
            raise ValueError("reference path needs at least two points")
        finite(points, (len(points), 3))


def instruction(task, condition):
    if condition not in ("A", "B"):
        raise ValueError("normal candidate supports only fixed-instruction A/B")
    text = task["instruction"].strip()
    if not text:
        raise ValueError("instruction is still pending")
    return text if condition == "A" else text + "\n" + protocol_for(task)["rule_reminder"]


def check_pair(tasks):
    """Only task data are compared here; pedestrian programs remain external references."""
    if {t["difficulty"] for t in tasks} != {"static", "moderate", "high"} or len(tasks) != 3:
        raise ValueError("exactly one task per crowd level is required")
    keys = ("source_route_family_id", "task_type", "instruction", "target", "stop_anchor_m",
            "stop_context", "protocol_version", "completion_protocol", "reference_path_m")
    for task in tasks:
        validate_task(task)
        if any(task.get(k) != tasks[0].get(k) for k in keys):
            raise ValueError("paired levels changed instruction, target, or route semantics")
