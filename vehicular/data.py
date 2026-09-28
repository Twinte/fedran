"""Paired, region-dependent CIFAR observation schedule for integration checks."""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pilot.core import load_cifar, split_train

from .config import input_path, load_config, save_json, sha256
from .regions import assign_region


def keyed_seed(*parts: object) -> int:
    value = "|".join(map(str, parts)).encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:8], "little")


def build_cifar_schedule(positions: Path, data_dir: Path, output: Path,
                         *, boundary: dict, vehicle_ids: list[str],
                         slot_s: float, samples_per_slot: int, seed: int,
                         validation_per_class: int = 50) -> dict:
    if slot_s <= 0 or samples_per_slot <= 0:
        raise ValueError("Observation slot and sample count must be positive")
    if len(vehicle_ids) != len(set(vehicle_ids)):
        raise ValueError("Vehicle cohort contains duplicate identities")
    train_images, train_labels, _, _, checksums = load_cifar(data_dir)
    allowed, validation = split_train(train_labels, validation_per_class, seed)
    # Fixture domains create a clear, measured label-prior difference. The
    # main driving-data adapter must use supported BDD metadata instead.
    classes = {boundary["lower"]: set(range(5)),
               boundary["upper"]: set(range(5, 10))}
    pools = {region: allowed[np.isin(train_labels[allowed], list(labels))]
             for region, labels in classes.items()}
    if any(len(pool) == 0 for pool in pools.values()):
        raise ValueError("A region observation pool is empty")
    cohort = set(vehicle_ids)
    positions_by_vehicle: dict[str, list[dict]] = {vehicle: [] for vehicle in cohort}
    for batch in pq.ParquetFile(positions).iter_batches(batch_size=100_000):
        for row in batch.to_pylist():
            if row["vehicle_id"] in cohort:
                positions_by_vehicle[row["vehicle_id"]].append(row)
    missing = cohort - {vehicle for vehicle, rows in positions_by_vehicle.items() if rows}
    if missing:
        raise ValueError(f"Cohort vehicles absent from trace: {sorted(missing)}")
    rows = []
    counts = Counter()
    for vehicle in sorted(cohort):
        trace = positions_by_vehicle[vehicle]
        start = trace[0]["time_s"]
        end = trace[-1]["time_s"]
        slot = 0
        index = 0
        permutations: dict[str, np.ndarray] = {}
        cursors = Counter()
        while start + slot * slot_s <= end:
            time_s = start + slot * slot_s
            while index + 1 < len(trace) and trace[index + 1]["time_s"] <= time_s:
                index += 1
            position = trace[index]
            if time_s - position["time_s"] > slot_s or position["despawn_observed"]:
                slot += 1
                continue
            region = assign_region(position["x_m"], position["y_m"], boundary)
            if region not in permutations:
                permutations[region] = np.random.default_rng(
                    keyed_seed(seed, vehicle, region)).permutation(pools[region])
            order = permutations[region]
            for ordinal in range(samples_per_slot):
                count = cursors[region]
                sample_id = int(order[count % len(order)])
                reused = count >= len(order)
                cursors[region] += 1
                rows.append({
                    "schema_version": 1, "block_seed": seed,
                    "vehicle_id": vehicle, "slot": slot,
                    "ordinal": ordinal, "time_s": time_s, "region_id": region,
                    "sample_id": sample_id, "label": int(train_labels[sample_id]),
                    "reused_within_vehicle_region": reused,
                })
                counts["reused"] += reused
            slot += 1
    rows.sort(key=lambda row: (row["time_s"], row["vehicle_id"], row["ordinal"]))
    schema = pa.schema([
        ("schema_version", pa.int16()), ("block_seed", pa.int64()),
        ("vehicle_id", pa.string()), ("slot", pa.int32()), ("ordinal", pa.int16()),
        ("time_s", pa.float64()), ("region_id", pa.string()),
        ("sample_id", pa.int64()), ("label", pa.int16()),
        ("reused_within_vehicle_region", pa.bool_()),
    ])
    output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), output,
                   compression="zstd")
    return {
        "schema_version": 1, "task": "CIFAR-10 fixture label pools",
        "data_dir": str(data_dir), "cifar_file_sha256": checksums,
        "positions_sha256": sha256(positions), "vehicle_ids": sorted(cohort),
        "slot_s": slot_s, "samples_per_slot": samples_per_slot,
        "seed": seed, "validation_per_class": validation_per_class,
        "validation_count": len(validation),
        "pool_counts": {region: len(pool) for region, pool in pools.items()},
        "observations": len(rows), "reused_within_vehicle_region": counts["reused"],
        "output_sha256": sha256(output),
        "limitation": "Synthetic CIFAR label pools for integration only; not driving data.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config, source = load_config(args.config)
    fixture = config["fixture"]
    data = fixture["data"]
    output = input_path(source, fixture["output_dir"])
    result = build_cifar_schedule(
        output / "traces" / "vehicles.parquet",
        input_path(source, data["cifar_data_dir"]),
        output / "data" / "observations.parquet",
        boundary=fixture["region_boundary"],
        vehicle_ids=data["vehicle_ids"],
        slot_s=float(data["slot_s"]),
        samples_per_slot=int(data["samples_per_slot"]),
        seed=int(data["seed"]),
    )
    save_json(output / "data" / "manifest.json", result)
    print(f"Prepared {result['observations']} paired observations")


if __name__ == "__main__":
    main()
