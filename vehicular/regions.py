"""Deterministic region visits from sampled positions."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .config import input_path, load_config, save_json, sha256


SCHEMA_VERSION = 1


def assign_region(x_m: float, y_m: float, boundary: dict) -> str:
    """Fixture-only half-plane map; the main scenario must declare its own map."""
    if boundary.get("kind") != "axis_cut":
        raise ValueError("Only the audited axis_cut fixture rule is implemented")
    axis = boundary["axis"]
    if axis not in ("x", "y"):
        raise ValueError("Region axis must be x or y")
    coordinate = x_m if axis == "x" else y_m
    return boundary["lower"] if coordinate < float(boundary["threshold_m"]) else boundary["upper"]


def build_visits(positions: Path, output: Path, *, boundary: dict | None = None,
                 assigner=None, rule_text: str | None = None,
                 vehicle_filter=None) -> dict:
    """Derive visits with either the fixture axis cut (`boundary`) or a
    declared main-scenario `assigner(row) -> region`. `vehicle_filter(row)`
    may exclude non-client vehicle types; excluded rows never open visits."""
    if (boundary is None) == (assigner is None):
        raise ValueError("Provide exactly one of boundary or assigner")
    if boundary is not None:
        assigner = lambda row: assign_region(row["x_m"], row["y_m"], boundary)
        rule_text = (f"{boundary['axis']}<{boundary['threshold_m']}:"
                     f"{boundary['lower']};else:{boundary['upper']}")
    elif not rule_text:
        raise ValueError("A declared assigner needs a rule_text for provenance")
    schema = pa.schema([
        ("schema_version", pa.int16()), ("traffic_seed", pa.int64()),
        ("vehicle_id", pa.string()), ("trip_segment", pa.int32()),
        ("visit_id", pa.int32()), ("region_id", pa.string()),
        ("entry_time_s", pa.float64()), ("exit_time_s", pa.float64()),
        ("previous_region", pa.string()), ("return_to_prior_region", pa.bool_()),
        ("entry_uncertainty_s", pa.float64()), ("end_reason", pa.string()),
        ("boundary_rule", pa.string()),
    ])
    output.parent.mkdir(parents=True, exist_ok=True)
    states: dict[str, dict] = {}
    segment_counts: Counter[str] = Counter()
    visit_counts: Counter[str] = Counter()
    rows: list[dict] = []
    summary = Counter()
    boundary_rule = rule_text

    def close(vehicle_id: str, reason: str) -> None:
        state = states.pop(vehicle_id)
        rows.append({
            "schema_version": SCHEMA_VERSION, "traffic_seed": state["seed"],
            "vehicle_id": vehicle_id, "trip_segment": state["segment"],
            "visit_id": state["visit_id"], "region_id": state["region"],
            "entry_time_s": state["entry"], "exit_time_s": state["last_time"],
            "previous_region": state["previous_region"],
            "return_to_prior_region": state["return"],
            "entry_uncertainty_s": state["uncertainty"],
            "end_reason": reason, "boundary_rule": boundary_rule,
        })
        summary["visits"] += 1
        summary[f"end_{reason}"] += 1

    for batch in pq.ParquetFile(positions).iter_batches(batch_size=100_000):
        for row in batch.to_pylist():
            if vehicle_filter is not None and not vehicle_filter(row):
                summary["filtered_positions"] += 1
                continue
            vehicle_id = row["vehicle_id"]
            time_s = row["time_s"]
            region = assigner(row)
            current = states.get(vehicle_id)
            if current and (row["gap_before"] or row["spawn_observed"]):
                close(vehicle_id, "gap" if row["gap_before"] else "identity_reappeared")
                current = None
            if current and region != current["region"]:
                previous_region = current["region"]
                visited = current["visited"].copy()
                uncertainty = time_s - current["last_time"]
                close(vehicle_id, "crossing")
                visit_counts[vehicle_id] += 1
                states[vehicle_id] = {
                    "seed": row["traffic_seed"], "segment": segment_counts[vehicle_id],
                    "visit_id": visit_counts[vehicle_id], "region": region,
                    "entry": time_s, "last_time": time_s,
                    "previous_region": previous_region,
                    "return": region in visited, "visited": visited | {region},
                    "uncertainty": uncertainty,
                }
                summary["crossings"] += 1
            elif current is None:
                segment_counts[vehicle_id] += 1
                visit_counts[vehicle_id] += 1
                states[vehicle_id] = {
                    "seed": row["traffic_seed"], "segment": segment_counts[vehicle_id],
                    "visit_id": visit_counts[vehicle_id], "region": region,
                    "entry": time_s, "last_time": time_s,
                    "previous_region": None, "return": False,
                    "visited": {region}, "uncertainty": None,
                }
            else:
                current["last_time"] = time_s
            if row["despawn_observed"]:
                close(vehicle_id, "disappearance_unverified")
    for vehicle_id in sorted(states):
        close(vehicle_id, "trace_end_censored")
    rows.sort(key=lambda row: (row["vehicle_id"], row["visit_id"]))
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), output, compression="zstd")
    return {
        "schema_version": SCHEMA_VERSION, "input_sha256": sha256(positions),
        "boundary": boundary, "boundary_rule": boundary_rule,
        "filtered_positions": summary["filtered_positions"],
        "visits": summary["visits"], "crossings": summary["crossings"],
        "return_visits": sum(row["return_to_prior_region"] for row in rows),
        "censored_ends": summary["end_trace_end_censored"],
        "unverified_disappearances": summary["end_disappearance_unverified"],
        "output_sha256": sha256(output),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config, config_file = load_config(args.config)
    fixture = config["fixture"]
    output_dir = input_path(config_file, fixture["output_dir"])
    report = build_visits(output_dir / "traces" / "vehicles.parquet",
                          output_dir / "regions" / "visits.parquet",
                          boundary=fixture["region_boundary"])
    save_json(output_dir / "regions" / "manifest.json", report)
    print(f"Built {report['visits']} visits, {report['crossings']} crossings, "
          f"{report['return_visits']} returns")


if __name__ == "__main__":
    main()
