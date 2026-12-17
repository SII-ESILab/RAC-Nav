"""Supervise isolated evaluation workers with durable, version-bound retries.

Workers own UE/model isolation and validate their episode results. This layer
never turns a worker exit or a stalled process into a navigation timeout.
Optional max_concurrent_workers limits live children; each non-null resource_key
allows one live child. Queued workers acquire an attempt only when dispatched.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path
import signal
import subprocess
import time


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as stream:
        json.dump(value, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def config_digest(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def process_start(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return fields[19] if fields[0] != "Z" else None
    except FileNotFoundError:
        return None


def completion_digest(worker):
    path = worker.get("completion_file")
    if not path:
        return None
    data = Path(path).read_bytes()
    record = json.loads(data)
    if any(record.get(k) != v for k, v in worker.get("completion_checks", {}).items()):
        raise ValueError("worker completion checks failed")
    return hashlib.sha256(data).hexdigest()


def load_state(config, directory, resume):
    for path, expected in config.get("file_bindings", {}).items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError("configured input or worker file changed: " + path)
    ids = [worker["id"] for worker in config["workers"]]
    if not ids or len(ids) != len(set(ids)) or any(not re.fullmatch(r"[A-Za-z0-9_-]+", name) for name in ids):
        raise ValueError("worker IDs must be unique and nonempty")
    limit = config.get("max_concurrent_workers")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("max_concurrent_workers must be a positive integer or null")
    for worker in config["workers"]:
        if not isinstance(worker.get("command"), list) or not worker["command"]:
            raise ValueError("each worker requires an argv command")
        if not isinstance(worker.get("resume_args", []), list):
            raise ValueError("resume_args must be an argv list")
        resource = worker.get("resource_key")
        if resource is not None and (not isinstance(resource, str) or not resource.strip()):
            raise ValueError("resource_key must be a nonempty string or null")
    path = Path(directory) / "checkpoint.json"
    if path.exists():
        if not resume:
            raise ValueError("existing run requires explicit resume")
        state = json.loads(path.read_text())
        if state["config_sha256"] != config_digest(config):
            raise ValueError("resume configuration changed")
        for worker in config["workers"]:
            row = state["workers"][worker["id"]]
            if row.get("status") == "running" and row.get("process_start") is not None and process_start(row["pid"]) == row["process_start"]:
                raise ValueError("previous worker is still running")
            if row.get("status") == "complete" and completion_digest(worker) != row.get("completion_sha256"):
                raise ValueError("completed worker output changed")
            if row.get("status") != "complete":
                row["status"] = "pending"
        return state
    if resume:
        raise ValueError("cannot resume without a checkpoint")
    return {"config_sha256": config_digest(config), "workers": {
        name: {"status": "pending", "attempts": []} for name in ids}}


def stop(process, grace_s=40):
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def run(config, directory, *, resume=False, pass_fds=(), poll_s=1):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "supervisor.lock").open("a+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = load_state(config, directory, resume)
        checkpoint = directory / "checkpoint.json"
        active, streams, tries = {}, {}, {}
        worker_resources = {worker["id"]: worker.get("resource_key") for worker in config["workers"]}
        concurrency_limit = config.get("max_concurrent_workers")
        max_tries = int(config.get("max_attempts_per_start", 3))
        if max_tries < 1:
            raise ValueError("max_attempts_per_start must be positive")
        previous_signals = {}
        def interrupt(*_):
            raise KeyboardInterrupt("evaluation supervisor interrupted")
        for sig in (signal.SIGTERM, signal.SIGINT):
            previous_signals[sig] = signal.signal(sig, interrupt)
        try:
            while True:
                occupied_resources = {worker_resources[name] for name in active if worker_resources[name] is not None}
                for worker in config["workers"]:
                    name = worker["id"]
                    row = state["workers"][name]
                    if row["status"] != "pending":
                        continue
                    if concurrency_limit is not None and len(active) >= concurrency_limit:
                        break
                    resource = worker_resources[name]
                    if resource is not None and resource in occupied_resources:
                        continue
                    index = len(row["attempts"])
                    env = dict(os.environ, **config.get("environment", {}), **worker.get("environment", {}))
                    env["BENCHMARK_WORKER_ATTEMPT"] = str(index)
                    command = worker["command"] + (worker.get("resume_args", []) if index else [])
                    row.update(status="starting", pid=None, process_start=None)
                    row["attempts"].append({"started_at": time.time(), "command": command})
                    atomic_json(checkpoint, state)
                    stream = (directory / f"{name}.attempt_{index:04d}.log").open("x")
                    streams[name] = stream
                    process = subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                               start_new_session=True, pass_fds=pass_fds)
                    active[name] = process
                    if resource is not None:
                        occupied_resources.add(resource)
                    tries[name] = tries.get(name, 0) + 1
                    row.update(status="running", pid=process.pid, process_start=process_start(process.pid))
                    atomic_json(checkpoint, state)
                atomic_json(checkpoint, state)
                for worker in config["workers"]:
                    name = worker["id"]
                    if name not in active:
                        continue
                    process = active[name]
                    row = state["workers"][name]
                    attempt = row["attempts"][-1]
                    timeout = worker.get("stall_timeout_s", config.get("stall_timeout_s"))
                    if timeout and process.poll() is None:
                        paths = [Path(p) for p in worker.get("progress_paths", [])]
                        files = [f for p in paths for f in (p.rglob("step_data.jsonl") if p.is_dir() else [p]) if f.is_file()]
                        timestamps = [attempt["started_at"]]
                        for file in files:
                            try:
                                timestamps.append(file.stat().st_mtime)
                            except FileNotFoundError:
                                pass  # An episode can be archived during recovery.
                        newest = max(timestamps)
                        if time.time() - newest > timeout:
                            attempt["runtime_error"] = "worker made no recorded progress"
                            stop(process)
                    code = process.poll()
                    if code is None:
                        continue
                    if code == 0:
                        try:
                            row["completion_sha256"] = completion_digest(worker)
                        except (OSError, ValueError) as error:
                            code = 1
                            attempt["runtime_error"] = str(error)
                    attempt.update(finished_at=time.time(), returncode=code)
                    row["status"] = "complete" if code == 0 else ("pending" if tries[name] < max_tries else "runtime_failed")
                    streams.pop(name).close()
                    del active[name]
                atomic_json(checkpoint, state)
                if not active and all(r["status"] in ("complete", "runtime_failed") for r in state["workers"].values()):
                    return 0 if all(r["status"] == "complete" for r in state["workers"].values()) else 1
                time.sleep(poll_s)
        finally:
            for name, process in active.items():
                stop(process)
                state["workers"][name]["status"] = "interrupted"
                state["workers"][name]["attempts"][-1].update(finished_at=time.time(), returncode=process.returncode)
            for stream in streams.values():
                stream.close()
            atomic_json(checkpoint, state)
            for sig, handler in previous_signals.items():
                signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    return run(json.loads(args.config.read_text()), args.output_dir, resume=args.resume)


if __name__ == "__main__":
    raise SystemExit(main())
