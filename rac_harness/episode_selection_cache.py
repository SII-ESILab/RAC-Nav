"""Read a frozen JSONL selection without decoding episodes in other shards.

The index belongs in a separate execution directory. Source files remain
unchanged and are checked in full before any indexed record is consumed.
"""
import hashlib
import json
from pathlib import Path

from rac_harness.metric_contract import reject_legacy_metrics


SCHEMA = "episode_selection_byte_index_v1"


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_selection_index(source_root, maps, difficulties, validate_episode):
    """Build once from the full immutable input, validating every episode."""
    root = Path(source_root).resolve()
    files = {}
    for map_id in maps:
        for difficulty in difficulties:
            relative = f"episodes/{map_id}_{difficulty}.jsonl"
            source = root / relative
            rows = []
            with source.open("rb") as stream:
                while True:
                    offset = stream.tell()
                    line = stream.readline()
                    if not line:
                        break
                    if not line.strip():
                        continue
                    episode = json.loads(line)
                    reject_legacy_metrics(episode)
                    validate_episode(episode)
                    if episode.get("map_id") != map_id or episode.get("difficulty") != difficulty:
                        raise ValueError(f"episode metadata mismatch in {source}")
                    rows.append({
                        "offset": offset, "length": len(line),
                        "line_sha256": hashlib.sha256(line).hexdigest(),
                        "episode_id": episode["episode_id"],
                        "reference_path": {"reference_path_length_cm": episode.get("reference_path", {}).get("reference_path_length_cm")},
                        "robot": {"path_distance_cm": episode.get("robot", {}).get("path_distance_cm", 1.0)},
                    })
            files[relative] = {"sha256": _sha256(source), "size": source.stat().st_size, "rows": rows}
    return {"schema_version": SCHEMA, "files": files}


def load_indexed_selection(args, index, validate_episode, partition_selection):
    """Preserve selection order, full inventory and existing shard assignment.

    ``index`` is a parsed, execution-bound index produced by the builder. The
    caller retains responsibility for checking its saved index-file binding.
    ``partition_selection`` is the evaluator's existing partition function.
    """
    if index.get("schema_version") != SCHEMA:
        raise ValueError("unsupported episode selection index")
    root = Path(args.source_root).resolve()
    selection = []
    for map_id in args.maps:
        for difficulty in args.difficulties:
            relative = f"episodes/{map_id}_{difficulty}.jsonl"
            source = root / relative
            entry = index["files"][relative]
            if source.stat().st_size != entry["size"] or _sha256(source) != entry["sha256"]:
                raise ValueError(f"episode source changed: {source}")
            rows = entry["rows"]
            if args.episode_index is not None:
                indices = [int(args.episode_index)]
            elif args.canary:
                indices = [0]
            elif args.episodes_per_map is not None:
                indices = range(min(len(rows), int(args.episodes_per_map)))
            else:
                indices = range(len(rows))
            for ordinal in indices:
                if ordinal < 0 or ordinal >= len(rows):
                    raise IndexError(f"episode index {ordinal} is out of range for {source} ({len(rows)} episodes)")
                row = rows[ordinal]
                selection.append({"map_id": map_id, "difficulty": difficulty,
                    "episode_index": ordinal, "source": str(source),
                    "episode": {key: row[key] for key in ("episode_id", "reference_path", "robot")}})
    num_shards = int(getattr(args, "num_shards", 1))
    shard_index = int(getattr(args, "shard_index", 0))
    if num_shards < 1 or not 0 <= shard_index < num_shards:
        raise ValueError(f"invalid evaluation shard {shard_index}/{num_shards}")
    args.selection_inventory = [[item["map_id"], item["difficulty"], item["episode"]["episode_id"]] for item in selection]
    if len({tuple(key) for key in args.selection_inventory}) != len(selection):
        raise ValueError("duplicate episode identity in selected input")
    if num_shards > 1:
        selection = partition_selection(selection, num_shards, shard_index)
    handles = {}
    try:
        for item in selection:
            relative = f"episodes/{item['map_id']}_{item['difficulty']}.jsonl"
            row = index["files"][relative]["rows"][item["episode_index"]]
            source = item["source"]
            if source not in handles:
                handles[source] = Path(source).open("rb")
            stream = handles[source]
            stream.seek(row["offset"])
            line = stream.read(row["length"])
            if hashlib.sha256(line).hexdigest() != row["line_sha256"]:
                raise ValueError(f"indexed episode bytes changed: {source}")
            episode = json.loads(line)
            reject_legacy_metrics(episode)
            validate_episode(episode)
            if (episode.get("map_id"), episode.get("difficulty"), episode.get("episode_id")) != (item["map_id"], item["difficulty"], row["episode_id"]):
                raise ValueError(f"indexed episode metadata mismatch: {source}")
            item["episode"] = episode
    finally:
        for stream in handles.values():
            stream.close()
    return selection
