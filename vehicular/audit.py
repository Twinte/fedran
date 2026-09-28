"""Independent artifact checks for the bounded vehicular fixture."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import save_json, sha256


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def audit_run(run_dir: Path) -> dict:
    manifest = json.loads((run_dir / "manifest.json").read_text())
    counts = {"checks": 0, "methods": len(manifest["methods"])}
    learning_by_method = {}
    budgets_by_method = {}
    for name, expected in manifest["methods"].items():
        method_dir = run_dir / name
        for filename, digest in expected["logs_sha256"].items():
            assert sha256(method_dir / filename) == digest
            counts["checks"] += 1
        transfers = read_jsonl(method_dir / "transfers.jsonl")
        learning = read_jsonl(method_dir / "learning.jsonl")
        aggregations = read_jsonl(method_dir / "aggregations.jsonl")
        transitions = read_jsonl(method_dir / "transitions.jsonl")
        learning_by_method[name] = {
            (row["round"], row["vehicle"]): row["available_sample_ids"]
            for row in learning}
        budgets_by_method[name] = {
            (row["round"], row["vehicle"]): len(row["sample_ids"])
            for row in learning}
        seen = {}
        for row in learning:
            prior = seen.setdefault(row["vehicle"], set())
            assert all(sample_id in prior for sample_id in row["replay_sample_ids"])
            assert len(row["sample_ids"]) == (
                row["current_examples_trained"] + row["replay_examples_trained"])
            assert set(row["current_sample_ids"]) <= set(row["available_sample_ids"])
            prior.update(row["available_sample_ids"])
            counts["checks"] += 3 + len(row["replay_sample_ids"])
        completed = {row["transfer_id"] for row in transfers
                     if row["status"] == "complete"}
        for row in transfers:
            assert 0 <= row["bytes_completed"] <= row["bytes_requested"] + 1e-6
            if row["status"] == "complete":
                assert abs(row["bytes_completed"] - row["bytes_requested"]) < 1e-6
                assert row["completed_at_s"] is not None
            else:
                assert row["completed_at_s"] is None
            counts["checks"] += 3
        versions = {}
        inputs = []
        for row in aggregations:
            prior = versions.get(row["region"], 0)
            expected_version = prior + bool(row["input_upload_ids"])
            assert row["server_version"] == expected_version
            assert row["zero_participants"] == (not row["input_upload_ids"])
            assert len(row["weights"]) == len(row["input_upload_ids"])
            assert all(weight > 0 for weight in row["weights"])
            for transfer_id in row["input_upload_ids"]:
                assert transfer_id in completed
                assert transfer_id.endswith(":upload")
                assert f":{row['round']}:" in transfer_id
                inputs.append(transfer_id)
            versions[row["region"]] = row["server_version"]
            counts["checks"] += 5 + 3 * len(row["input_upload_ids"])
        assert len(inputs) == len(set(inputs))
        assert len(inputs) == expected["successful_uploads"]
        assert versions == expected["server_versions"]
        assert len(transitions) == expected["transition_metrics"]
        for row in transitions:
            assert row["source_region"] != row["destination_region"]
            assert 0 <= row["source_accuracy_before"] <= 1
            assert 0 <= row["destination_accuracy_before"] <= 1
            counts["checks"] += 3
        counts["checks"] += 4
    reference = next(iter(learning_by_method.values()))
    for method, schedule in learning_by_method.items():
        assert schedule == reference, f"Learning samples differ for {method}"
        counts["checks"] += len(schedule)
    budget_reference = next(iter(budgets_by_method.values()))
    for method, budgets in budgets_by_method.items():
        assert budgets == budget_reference, f"Processed-example budget differs for {method}"
        counts["checks"] += len(budgets)
    return {"schema_version": 1, "status": "pass", **counts,
            "scope": "bounded CIFAR integration fixture only"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    result = audit_run(args.run_dir)
    save_json(args.run_dir / "audit.json", result)
    print(f"{result['checks']} fixture artifact checks passed")


if __name__ == "__main__":
    main()
