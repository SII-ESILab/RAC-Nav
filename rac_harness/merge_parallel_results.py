#!/usr/bin/env python3
"""Validate and merge independent evaluation-lane artifacts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

from rac_harness import unrealzoo_baseline_runner as runner
from rac_harness.metric_contract import reject_legacy_metrics
from rac_harness.result_integrity import object_sha256


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
        reject_legacy_metrics(value)
        return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    lane_dirs = sorted((output_dir / "lanes").glob("lane_*"))
    if not lane_dirs:
        parser.error(f"no lane artifacts found under {output_dir / 'lanes'}")

    tasks = []
    rows = []
    lane_records = []
    method = robot_type = checkpoint_sha256 = metric_contract_version = None
    shard_indices = set()
    shard_count = None
    maps = []
    difficulties = []
    batch_signature = None
    selection_inventory = None

    for lane_dir in lane_dirs:
        task_manifest = read_json(lane_dir / "task_selection_manifest.json")
        method_manifest = read_json(lane_dir / "method_manifest.json")
        signature = method_manifest.get("execution_binding", {}).get("signature")
        definition = method_manifest.get("execution_binding", {}).get("definition")
        if not definition or object_sha256(definition) != signature:
            raise RuntimeError(f"corrupt input/execution binding in {lane_dir}")
        if not signature or task_manifest.get("evaluation_batch_signature") != signature:
            raise RuntimeError(f"missing input/execution binding in {lane_dir}")
        if batch_signature is None:
            batch_signature = signature
        elif batch_signature != signature:
            raise RuntimeError("parallel lanes have different inputs or execution versions")
        if task_manifest.get("run_kind") != "formal":
            raise RuntimeError("parallel merge requires complete formal executions; smoke/debug cannot be promoted")
        inventory = task_manifest.get("selection_inventory")
        if not inventory or len({tuple(key) for key in inventory}) != len(inventory):
            raise RuntimeError("missing or duplicate full selection inventory")
        if selection_inventory is None:
            selection_inventory = inventory
        elif selection_inventory != inventory:
            raise RuntimeError("parallel lanes disagree on full source selection")
        shard = task_manifest.get("shard") or {}
        index, count = int(shard.get("index", -1)), int(shard.get("count", -1))
        if index in shard_indices or count < 1 or not 0 <= index < count:
            raise RuntimeError(f"invalid or duplicate shard metadata in {lane_dir}")
        shard_indices.add(index)
        if shard_count is None:
            shard_count = count
        elif shard_count != count:
            raise RuntimeError("parallel lanes disagree on shard count")

        current_method = task_manifest["method"]
        current_robot = task_manifest["robot_type"]
        current_checkpoint = method_manifest.get("adapter", {}).get("checkpoint_sha256")
        current_metric_contract = method_manifest.get("metric_contract_version")
        if current_metric_contract not in (runner.calibrated_runner.METRIC_CONTRACT_VERSION, runner.metrics.VERSION):
            raise RuntimeError(
                f"lane {lane_dir} uses unsupported metric contract {current_metric_contract!r}"
            )
        if method is None:
            method, robot_type, checkpoint_sha256, metric_contract_version = (
                current_method,
                current_robot,
                current_checkpoint,
                current_metric_contract,
            )
        elif (current_method, current_robot, current_checkpoint, current_metric_contract) != (
            method,
            robot_type,
            checkpoint_sha256,
            metric_contract_version,
        ):
            raise RuntimeError(
                "parallel lanes use different methods, robots, checkpoints, or metric contracts"
            )

        for value in task_manifest.get("maps", []):
            if value not in maps:
                maps.append(value)
        for value in task_manifest.get("difficulties", []):
            if value not in difficulties:
                difficulties.append(value)
        lane_tasks = task_manifest.get("tasks", [])
        with (lane_dir / "results.csv").open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            reject_legacy_metrics(dict.fromkeys(reader.fieldnames or []))
            lane_rows = list(reader)
        tasks.extend(lane_tasks)
        expected_hashes = {(t["map_id"], t["difficulty"], t["episode_id"]): t.get("episode_input_sha256") for t in lane_tasks}
        for row in lane_rows:
            key = (row["map"], row["difficulty"], row["episode_id"])
            if (row.get("evaluation_batch_signature") != signature
                    or not row.get("episode_input_sha256")
                    or row["episode_input_sha256"] != expected_hashes.get(key)
                    or row.get("run_kind") != "formal" or str(row.get("reportable")).lower() not in {"true", "1"}):
                raise RuntimeError(f"result input/execution/formal binding mismatch in {lane_dir}: {key}")
        rows.extend(lane_rows)
        lane_records.append({
            "lane": index,
            "path": str(lane_dir),
            "expected": len(lane_tasks),
            "completed": len(lane_rows),
        })

    if shard_count != len(lane_dirs) or shard_indices != set(range(shard_count)):
        raise RuntimeError(
            f"incomplete lane set: found={sorted(shard_indices)} expected={list(range(shard_count or 0))}"
        )

    task_keys = [
        (task["map_id"], task["difficulty"], task["episode_id"])
        for task in tasks
    ]
    result_keys = [
        (row["map"], row["difficulty"], row["episode_id"])
        for row in rows
    ]
    if len(set(task_keys)) != len(task_keys):
        raise RuntimeError("parallel task shards overlap")
    if set(task_keys) != {tuple(key) for key in selection_inventory}:
        raise RuntimeError("parallel shards omit part of the full selected source")
    if set(result_keys) != set(task_keys) or len(result_keys) != len(task_keys):
        raise RuntimeError(
            f"parallel result coverage mismatch: completed={len(result_keys)} expected={len(task_keys)}"
        )

    map_order = {value: index for index, value in enumerate(maps)}
    difficulty_order = {value: index for index, value in enumerate(difficulties)}
    tasks.sort(key=lambda task: (
        map_order[task["map_id"]],
        difficulty_order[task["difficulty"]],
        int(task["episode_index"]),
    ))
    task_keys = [
        (task["map_id"], task["difficulty"], task["episode_id"])
        for task in tasks
    ]
    order = {key: index for index, key in enumerate(task_keys)}
    rows.sort(key=lambda row: order[(row["map"], row["difficulty"], row["episode_id"])])
    for row in rows:
        for key in ("cleanup_errors",):
            if isinstance(row.get(key), str):
                try:
                    row[key] = json.loads(row[key])
                except json.JSONDecodeError:
                    pass
    runner.write_csv(output_dir / "results.csv", rows)
    summary_args = SimpleNamespace(
        metric_contract_version=metric_contract_version,
        maps=maps,
        difficulties=difficulties,
        method=method,
        robot_type=robot_type,
        canary=False,
    )
    summary = runner.build_summary(rows, summary_args)
    summary.update(completed=len(rows), expected=len(tasks), parallelism=shard_count)
    runner.write_json(output_dir / "eval_summary.json", summary)
    runner.write_report(output_dir / "summary.md", summary)
    runner.write_json(output_dir / "parallel_manifest.json", {
        "schema_version": "racnav_parallel_evaluation_v3",
        "metric_contract_version": metric_contract_version,
        "method": method,
        "robot_type": robot_type,
        "checkpoint_sha256": checkpoint_sha256,
        "evaluation_batch_signature": batch_signature,
        "parallelism": shard_count,
        "expected": len(tasks),
        "completed": len(rows),
        "unique_tasks": len(set(task_keys)),
        "lanes": sorted(lane_records, key=lambda item: item["lane"]),
    })
    print(json.dumps(summary["overall"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
