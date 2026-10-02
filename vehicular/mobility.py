"""Streaming SUMO FCD importer; importing an existing trace needs no SUMO runtime."""

from __future__ import annotations

import argparse
import gzip
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .config import input_path, load_config, save_json, sha256


# v2 adds `vehicle_type` (SUMO vType) so non-client vehicles can be excluded.
SCHEMA_VERSION = 2
_VERSION = re.compile(r"SUMO(?: sumo)? Version ([^\s]+)")


def _open(path: Path):
    return gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb")


def trace_version(path: Path) -> str | None:
    with _open(path) as stream:
        header = stream.read(4096).decode(errors="replace")
    match = _VERSION.search(header)
    return match.group(1) if match else None


def import_fcd(path: Path, output: Path, *, traffic_seed: int, max_gap_s: float = 1.5,
               batch_size: int = 100_000, vehicle_types: set[str] | None = None,
               time_window: tuple[float, float] | None = None) -> dict:
    """Preserve every sampled position and flag uncertain continuity.

    `despawn_observed` means only that an ID is absent at the next FCD tick; it
    does not assert trip termination, which requires SUMO trip/teleport records.
    Optional `vehicle_types` keeps only those SUMO vTypes; optional
    `time_window=(start, end)` keeps timesteps with start <= t <= end. A vehicle
    already present at `start` is flagged `spawn_observed` (window censoring).
    """
    if max_gap_s <= 0:
        raise ValueError("max_gap_s must be positive")
    if time_window is not None and not time_window[0] < time_window[1]:
        raise ValueError("time_window must be (start, end) with start < end")
    schema = pa.schema([
        ("schema_version", pa.int16()), ("traffic_seed", pa.int64()),
        ("vehicle_id", pa.string()), ("vehicle_type", pa.string()),
        ("time_s", pa.float64()),
        ("x_m", pa.float64()), ("y_m", pa.float64()),
        ("speed_mps", pa.float64()), ("lane_id", pa.string()),
        ("road_id", pa.string()), ("spawn_observed", pa.bool_()),
        ("reappeared_after_absence", pa.bool_()),
        ("despawn_observed", pa.bool_()), ("gap_before", pa.bool_()),
        ("teleport_unknown", pa.bool_()),
    ])
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = pq.ParquetWriter(output, schema, compression="zstd")
    rows: list[dict] = []
    pending: dict[str, dict] = {}
    ever_seen: set[str] = set()
    counts = Counter()
    seen_times: set[float] = set()
    first_time = last_time = None

    def emit(row: dict) -> None:
        rows.append(row)
        if len(rows) >= batch_size:
            flush()

    def flush() -> None:
        if rows:
            writer.write_table(pa.Table.from_pylist(rows, schema=schema))
            rows.clear()

    try:
        stream = _open(path)
        for _, element in ET.iterparse(stream, events=("end",)):
            if element.tag != "timestep":
                continue
            time_s = float(element.attrib["time"])
            if time_window is not None and time_s < time_window[0]:
                element.clear()
                continue
            if time_window is not None and time_s > time_window[1]:
                element.clear()
                break
            if time_s in seen_times:
                raise ValueError(f"Duplicate FCD timestep {time_s}")
            if last_time is not None and time_s <= last_time:
                raise ValueError("FCD timesteps must be strictly increasing")
            seen_times.add(time_s)
            first_time = time_s if first_time is None else first_time
            this_tick: set[str] = set()
            for vehicle in element.findall("vehicle"):
                if (vehicle_types is not None
                        and vehicle.attrib.get("type", "") not in vehicle_types):
                    continue
                vehicle_id = vehicle.attrib["id"]
                if vehicle_id in this_tick:
                    raise ValueError(f"Duplicate vehicle {vehicle_id} at {time_s}")
                this_tick.add(vehicle_id)
                previous = pending.pop(vehicle_id, None)
                if previous is not None:
                    emit(previous)
                gap = previous is not None and time_s - previous["time_s"] > max_gap_s
                if gap:
                    counts["gaps"] += 1
                lane = vehicle.attrib.get("lane", "")
                road = lane.rsplit("_", 1)[0] if lane else ""
                pending[vehicle_id] = {
                    "schema_version": SCHEMA_VERSION, "traffic_seed": traffic_seed,
                    "vehicle_id": vehicle_id,
                    "vehicle_type": vehicle.attrib.get("type", ""),
                    "time_s": time_s,
                    "x_m": float(vehicle.attrib["x"]),
                    "y_m": float(vehicle.attrib["y"]),
                    "speed_mps": float(vehicle.attrib.get("speed", 0.0)),
                    "lane_id": lane, "road_id": road,
                    "spawn_observed": previous is None,
                    "reappeared_after_absence": previous is None and vehicle_id in ever_seen,
                    "despawn_observed": False, "gap_before": gap,
                    "teleport_unknown": gap,
                }
                if previous is None and vehicle_id in ever_seen:
                    counts["reappearances"] += 1
                ever_seen.add(vehicle_id)
                counts["positions"] += 1
            for vehicle_id in sorted(set(pending) - this_tick):
                prior = pending.pop(vehicle_id)
                prior["despawn_observed"] = True
                emit(prior)
                counts["disappearances"] += 1
            last_time = time_s
            element.clear()
        for vehicle_id in sorted(pending):
            emit(pending[vehicle_id])
        flush()
    finally:
        writer.close()
        if "stream" in locals():
            stream.close()
    if not counts["positions"]:
        raise ValueError("FCD contains no vehicles")
    return {
        "schema_version": SCHEMA_VERSION, "source": str(path),
        "source_sha256": sha256(path), "source_sumo_version": trace_version(path),
        "traffic_seed": traffic_seed,
        "vehicle_types": sorted(vehicle_types) if vehicle_types is not None else None,
        "time_window": list(time_window) if time_window is not None else None,
        "first_time_s": first_time,
        "last_time_s": last_time, "positions": counts["positions"],
        "gaps": counts["gaps"], "observed_disappearances": counts["disappearances"],
        "observed_reappearances": counts["reappearances"],
        "trip_termination_verified": False, "teleports_verified": False,
        "coordinate_system": "SUMO network x/y, meters; projection unverified",
        "output_sha256": sha256(output),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config, config_file = load_config(args.config)
    fixture = config["fixture"]
    source = input_path(config_file, fixture["fcd"])
    output_dir = input_path(config_file, fixture["output_dir"])
    report = import_fcd(source, output_dir / "traces" / "vehicles.parquet",
                        traffic_seed=int(fixture["traffic_seed"]),
                        max_gap_s=float(fixture.get("max_gap_s", 1.5)))
    save_json(output_dir / "traces" / "manifest.json", report)
    print(f"Imported {report['positions']} positions; {report['gaps']} gaps")


if __name__ == "__main__":
    main()
