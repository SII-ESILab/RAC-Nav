import hashlib
import json

import pytest

from rac_harness.result_integrity import object_sha256
from rac_harness.task_episode import load_task_episode


def test_task_binding(tmp_path):
    episode = {"episode_id": "example"}
    raw = (json.dumps(episode) + "\n").encode()
    (tmp_path / "episodes.jsonl").write_bytes(b"{}\n" + raw)
    task = dict(episode_file="episodes.jsonl", byte_offset=3, byte_length=len(raw),
                line_sha256=hashlib.sha256(raw).hexdigest(), source_episode_id="example",
                episode_sha256=object_sha256(episode))
    path = tmp_path / "task.json"
    path.write_text(json.dumps(task))
    assert load_task_episode(tmp_path, path.name) == episode
    for change, message in [
        ({"episode_file": "../outside"}, "inside"),
        ({"byte_offset": 0}, "bytes changed"),
        ({"source_episode_id": "other"}, "different episode"),
    ]:
        path.write_text(json.dumps(task | change))
        with pytest.raises(ValueError, match=message):
            load_task_episode(tmp_path, path.name)
