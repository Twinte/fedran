"""Parked intervals of cohort vehicles (work 3 parking check, docs/protocols/work3_parkcheck.md).

A vehicle is parked during every run of consecutive trace seconds with speed
below `speed_mps` that lasts at least `min_stop_s` (whole run, including its
first seconds: the car is switched off when it parks). Runs are broken by trace
gaps longer than 1.5 s. Shorter stops (traffic lights, queues) stay active.

    python -m vehicular.parking --config configs/work3/vedra_shared_parked.json
writes the intervals file named by the config key main.parked_inactive.intervals.
"""

from __future__ import annotations

import argparse
import json
from bisect import bisect_right
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .config import input_path, save_json, sha256
from .most import load_main_config


def stop_intervals(times: np.ndarray, speeds: np.ndarray, *, min_stop_s: float,
                   speed_mps: float, max_gap_s: float = 1.5) -> list[tuple[float, float]]:
    """Intervals [first, last] (trace seconds) of stops lasting >= min_stop_s, for one vehicle."""
    order = np.argsort(times)
    t, stopped = times[order], speeds[order] < speed_mps
    out, start, prev = [], None, None
    for k in range(len(t)):
        if stopped[k] and start is not None and t[k] - prev <= max_gap_s:
            prev = t[k]
            continue
        if start is not None and prev - start + 1 >= min_stop_s:
            out.append((float(start), float(prev)))
        start, prev = (t[k], t[k]) if stopped[k] else (None, None)
    if start is not None and prev - start + 1 >= min_stop_s:
        out.append((float(start), float(prev)))
    return out


class ParkedLookup:
    def __init__(self, intervals: dict[str, list[list[float]]]):
        self.starts = {v: [a for a, _ in iv] for v, iv in intervals.items()}
        self.intervals = intervals

    def __call__(self, vehicle: str, t: float) -> bool:
        starts = self.starts.get(vehicle)
        if not starts:
            return False
        k = bisect_right(starts, t) - 1
        return k >= 0 and t <= self.intervals[vehicle][k][1]


def prepare(config_file: Path) -> dict:
    config, source = load_main_config(config_file)
    main = config["main"]
    spec = main["parked_inactive"]
    inputs = input_path(source, config["output_dir"]) / "inputs"
    cohort = sorted(json.loads((inputs / "cohort.json").read_text())["vehicles"])
    table = pq.read_table(inputs / "traces.parquet", columns=["vehicle_id", "time_s", "speed_mps"])
    table = table.filter(pc.is_in(table["vehicle_id"], value_set=pa.array(cohort)))
    vid = np.asarray(table["vehicle_id"].to_pylist(), dtype=object)
    times, speeds = table["time_s"].to_numpy(), table["speed_mps"].to_numpy()
    order = np.argsort(vid, kind="stable")
    vid, times, speeds = vid[order], times[order], speeds[order]
    bounds = np.flatnonzero(np.r_[True, vid[1:] != vid[:-1], True])
    intervals, total, parked = {}, 0, 0.0
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        iv = stop_intervals(times[lo:hi], speeds[lo:hi], min_stop_s=float(spec["min_stop_s"]),
                            speed_mps=float(spec["speed_mps"]))
        total += hi - lo
        parked += sum(b - a + 1 for a, b in iv)
        if iv:
            intervals[str(vid[lo])] = [[a, b] for a, b in iv]
    path = input_path(source, spec["intervals"])
    path.parent.mkdir(parents=True, exist_ok=True)
    save_json(path, {"spec": spec, "traces_sha256": sha256(inputs / "traces.parquet"), "intervals": intervals})
    return {"vehicles_with_parking": len(intervals), "cohort": len(cohort),
            "parked_share_of_cohort_trace_seconds": parked / total, "file": str(path)}


def load(config_file_source: Path, spec: dict) -> ParkedLookup:
    data = json.loads(input_path(config_file_source, spec["intervals"]).read_text())
    if data["spec"]["min_stop_s"] != spec["min_stop_s"] or data["spec"]["speed_mps"] != spec["speed_mps"]:
        raise ValueError("parked intervals were computed with another specification")
    return ParkedLookup(data["intervals"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    print(json.dumps(prepare(parser.parse_args().config), indent=1))


if __name__ == "__main__":
    main()
