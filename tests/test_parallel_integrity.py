import json
import sys
import pytest
from rac_harness import unrealzoo_baseline_runner as runner
from rac_harness.merge_parallel_results import main
from rac_harness.result_integrity import object_sha256
from tests.test_seven_metrics import evaluate, episode


def lanes(root, *, mismatch=False, omitted=False, kind="formal"):
    inventory = [["Demo", "static", "a"], ["Demo", "static", "b"]]
    if omitted:
        inventory.append(["Demo", "static", "missing"])
    for index, identity in enumerate(["a", "b"]):
        folder = root / "lanes" / f"lane_{index:02d}"
        folder.mkdir(parents=True)
        ep = episode()
        ep["episode_id"] = identity
        definition = {"fixture_input": "different" if mismatch and index else "same", "runtime": "same"}
        signature = object_sha256(definition)
        task = dict(map_id="Demo", difficulty="static", episode_id=identity, episode_index=index,
                    episode_input_sha256=object_sha256(ep))
        (folder / "task_selection_manifest.json").write_text(json.dumps(dict(method="fixture", robot_type="dingo",
            run_kind=kind, evaluation_batch_signature=signature, selection_inventory=inventory,
            shard={"index": index, "count": 2}, maps=["Demo"], difficulties=["static"], tasks=[task])))
        (folder / "method_manifest.json").write_text(json.dumps(dict(metric_contract_version=runner.calibrated_runner.METRIC_CONTRACT_VERSION,
            adapter={"checkpoint_sha256": "fixture"}, execution_binding={"signature": signature, "definition": definition})))
        row = evaluate(folder, [[0, 0, 100], [1000, 0, 100]], "success", ep)
        row.update(evaluation_batch_signature=signature, episode_input_sha256=task["episode_input_sha256"], run_kind=kind)
        runner.write_csv(folder / "results.csv", [row])


def test_compatible_complete_parallel_merge(tmp_path, monkeypatch):
    lanes(tmp_path)
    monkeypatch.setattr(sys, "argv", ["merge", "--output-dir", str(tmp_path)])
    assert main() == 0
    summary = json.loads((tmp_path / "eval_summary.json").read_text())
    assert summary["completed"] == summary["expected"] == 2
    assert summary["reportable"] is True


@pytest.mark.parametrize("options, message", [
    ({"mismatch": True}, "different inputs"),
    ({"omitted": True}, "omit part"),
    ({"kind": "smoke"}, "formal executions"),
])
def test_parallel_merge_rejects_wrong_version_missing_source_or_debug(tmp_path, monkeypatch, options, message):
    lanes(tmp_path, **options)
    monkeypatch.setattr(sys, "argv", ["merge", "--output-dir", str(tmp_path)])
    with pytest.raises(RuntimeError, match=message):
        main()
    assert not (tmp_path / "results.csv").exists()
