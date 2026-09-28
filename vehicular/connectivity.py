"""Deterministic coverage fixture and transfer-service input tables.

The fixed-rate coverage model is an integration fixture, not the main radio
model. Main-campaign rates require the packet-level comparison in the plan.
"""

from __future__ import annotations

import argparse
import math
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .config import input_path, load_config, save_json, sha256


def load_rsus(path: Path) -> dict[str, tuple[float, float]]:
    root = ET.parse(path).getroot()
    rsus = {}
    for poi in root.findall("poi"):
        if poi.attrib.get("type") == "rsu":
            rsus[poi.attrib["id"]] = (float(poi.attrib["x"]),
                                      float(poi.attrib["y"]))
    if not rsus:
        raise ValueError("No RSU points found")
    return rsus


def build_fixture_contacts(positions: Path, rsus_file: Path, output: Path,
                           *, radius_m: float, link_bps: float,
                           server_for_region) -> dict:
    if radius_m <= 0 or link_bps <= 0:
        raise ValueError("radius_m and link_bps must be positive")
    rsus = load_rsus(rsus_file)
    rows = []
    previous = {}
    for batch in pq.ParquetFile(positions).iter_batches(batch_size=100_000):
        for row in batch.to_pylist():
            vehicle_id = row["vehicle_id"]
            prior = previous.get(vehicle_id)
            if prior and not row["spawn_observed"] and not row["gap_before"]:
                start, end = prior["time_s"], row["time_s"]
                candidates = sorted((math.hypot(prior["x_m"] - x,
                                                prior["y_m"] - y), rsu_id)
                                    for rsu_id, (x, y) in rsus.items())
                distance, rsu_id = candidates[0]
                if distance <= radius_m:
                    rows.append({
                        "schema_version": 1, "vehicle_id": vehicle_id,
                        "rsu_id": rsu_id, "region_server": server_for_region(prior),
                        "start_s": start, "end_s": end,
                        "link_bps": link_bps, "distance_m": distance,
                        "model": "fixed_rate_coverage_fixture",
                    })
            previous[vehicle_id] = row
    schema = pa.schema([
        ("schema_version", pa.int16()), ("vehicle_id", pa.string()),
        ("rsu_id", pa.string()), ("region_server", pa.string()),
        ("start_s", pa.float64()), ("end_s", pa.float64()),
        ("link_bps", pa.float64()), ("distance_m", pa.float64()),
        ("model", pa.string()),
    ])
    output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), output,
                   compression="zstd")
    return {"schema_version": 1, "model": "fixed_rate_coverage_fixture",
            "positions_sha256": sha256(positions), "rsus_sha256": sha256(rsus_file),
            "radius_m": radius_m, "link_bps": link_bps,
            "intervals": len(rows), "output_sha256": sha256(output)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config, source = load_config(args.config)
    fixture = config["fixture"]
    network = fixture["connectivity"]
    output = input_path(source, fixture["output_dir"])
    from .regions import assign_region
    result = build_fixture_contacts(
        output / "traces" / "vehicles.parquet",
        input_path(source, fixture["rsus"]),
        output / "connectivity" / "contacts.parquet",
        radius_m=float(network["radius_m"]), link_bps=float(network["link_bps"]),
        server_for_region=lambda row: assign_region(row["x_m"], row["y_m"],
                                                     fixture["region_boundary"]),
    )
    result["rsu_shared_capacity_bps"] = float(network["rsu_shared_capacity_bps"])
    save_json(output / "connectivity" / "manifest.json", result)
    print(f"Built {result['intervals']} fixture contact intervals")


if __name__ == "__main__":
    main()
