"""Recompute a complete episode using its recorded scoring version and task."""
import argparse
import json
from pathlib import Path
from .episode_metrics import compute_metrics
from .metric_contract import METRIC_CONTRACT_VERSION, MetricDataError, validate_result
from .result_integrity import file_sha256, object_sha256


def load_episode(path, episode_id):
    if path.suffix.lower() == ".jsonl":
        if not episode_id:
            raise MetricDataError("JSONL scoring requires metadata episode_id")
        with path.open() as stream:
            matches = [episode for line in stream if line.strip()
                       if (episode := json.loads(line)).get("episode_id") == episode_id]
        if len(matches) != 1:
            raise MetricDataError("episode_id must select exactly one JSONL episode")
        return matches[0]
    episode = json.loads(path.read_text())
    if episode_id and episode.get("episode_id") != episode_id:
        raise MetricDataError("episode input does not match log metadata episode_id")
    return episode


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-json", type=Path, required=True)
    parser.add_argument("--episode-dir", type=Path, required=True)
    parser.add_argument("--social-navmesh-root", type=Path)
    parser.add_argument("--source-root", type=Path, help="release package declaring social_occupancy")
    parser.add_argument("--social-occupancy-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    occupancy = args.social_occupancy_root
    if occupancy is None and args.source_root:
        manifest = json.loads((args.source_root / "manifest.json").read_text())
        declared = manifest.get("social_occupancy")
        if declared:
            occupancy = Path(declared)
            if not occupancy.is_absolute():
                occupancy = args.source_root / occupancy
    if occupancy is None:
        parser.error("supply --social-occupancy-root or a --source-root declaring social_occupancy")
    occupancy = occupancy.resolve()
    if not occupancy.is_dir():
        parser.error("Social Occupancy directory does not exist")
    metadata = json.loads((args.episode_dir / "metadata.json").read_text())
    episode = load_episode(args.episode_json, metadata.get("episode_id"))
    from . import metrics
    version = metadata.get('metric_contract_version')
    if version not in (METRIC_CONTRACT_VERSION, metrics.VERSION):
        raise MetricDataError("Old runtime contract requires execution review/rerun, not relabeling")
    result = metadata.get("episode_result", metadata.get("runner_result"))
    if result is None:
        raise MetricDataError("metadata lacks episode_result/runner_result")
    options = {}
    if version == metrics.VERSION and metadata.get('task_type') == 'vln':
        options['vln_task'] = json.loads((args.episode_dir/'vln_task.json').read_text())
    scorer = metrics.compute_metrics if version == metrics.VERSION else compute_metrics
    row = scorer(episode, metadata["status"], result,
        args.episode_dir, float(metadata.get("runtime_s", 0)), int(metadata["max_steps"]),
        social_navmesh_root=args.social_navmesh_root, social_occupancy_root=occupancy,
        recorded_episode_dir=metadata.get("episode_dir"), **options)
    row["episode_input_sha256"] = object_sha256(episode)
    row["offline_input_binding"] = {
        "episode_file_sha256": file_sha256(args.episode_json),
        "metadata_sha256": file_sha256(args.episode_dir / "metadata.json"),
        "logs": {path.name: file_sha256(path) for path in sorted((args.episode_dir / "logs").glob("*.jsonl"))},
        "occupancy_files": {str(path.relative_to(occupancy)): file_sha256(path)
                            for path in sorted((occupancy / episode["map_id"]).rglob("*")) if path.is_file()},
    }
    if options:
        row['offline_input_binding']['vln_task_sha256'] = file_sha256(args.episode_dir/'vln_task.json')
    validate_result(row)
    with args.output.open("x") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, indent=2)+"\n")

if __name__ == "__main__":
    main()
