"""Build replay-ready main-scenario inputs (M1/M2): traces, visits, cohort,
RSU deployments and contacts. Traffic/coverage criteria only.

Outputs under <output_dir>/inputs/:
  traces.parquet, visits.parquet, cohort.json, rsus_<deployment>.json,
  contacts_<deployment>.parquet, manifest.json

Scenario-dependent keys (defaults reproduce MoST):
  config.network                 road network, relative to scenario_dir (default in/most.net.xml)
  main.region_rule               {"rule": "road_class"} (default) or {"rule": "grid", "cell_m": ...}
  main.radio.deployments.<name>  RSU spacing in m (grid snapped to roads), or
                                 {"file": path, "crs": "xy" | "lonlat"} for given RSU positions
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import xml.etree.ElementTree as ET

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .config import input_path, save_json, sha256
from .mobility import import_fcd
from .most import load_main_config
from .radio import RadioParams, link_rate_bps, place_rsus
from .regions import build_visits
from .zones import GridAssigner, RoadClassAssigner, load_network


def region_assigner(rule: dict, classes: dict[str, str], shapes: list):
    """Declared region map of a scenario: road class of the current edge (default) or grid cells."""
    kind = rule.get("rule", "road_class")
    if kind == "road_class":
        return RoadClassAssigner(classes)
    if kind == "grid":
        return GridAssigner(shapes, cell_m=float(rule["cell_m"]))
    raise ValueError(f"Unknown region rule {kind!r}")


def network_location(net_file: Path) -> dict:
    """netOffset and projection of a SUMO network (needed to place RSUs given in lon/lat)."""
    for _, element in ET.iterparse(net_file, events=("end",)):
        if element.tag == "location":
            return {"net_offset": tuple(map(float, element.get("netOffset", "0,0").split(","))),
                    "proj": element.get("projParameter", "!")}
    raise ValueError(f"No <location> element in {net_file}")


def load_rsu_file(path: Path, crs: str = "xy", net_file: Path | None = None) -> dict[str, tuple[float, float]]:
    """Given RSU positions. JSON: {"rsus": {id: [x, y]}} or a list of {"id", "x", "y"} /
    {"id", "lon", "lat"}. crs "xy" = SUMO network metres; "lonlat" = WGS84, projected with the
    network's projParameter and shifted by its netOffset (needs pyproj)."""
    if crs not in ("xy", "lonlat"):
        raise ValueError(f"Unknown RSU crs {crs!r}")
    if crs == "lonlat" and net_file is None:
        raise ValueError("crs lonlat needs the network file")
    data = json.loads(path.read_text())
    items = data["rsus"] if isinstance(data, dict) else data
    if isinstance(items, dict):
        points = {str(k): (float(v[0]), float(v[1])) for k, v in items.items()}
    else:
        keys = ("x", "y") if crs == "xy" else ("lon", "lat")
        points = {str(item["id"]): (float(item[keys[0]]), float(item[keys[1]])) for item in items}
    if crs == "xy":
        rsus = points
    else:
        location = network_location(net_file)
        if location["proj"] in ("!", ""):
            raise ValueError("The network has no geo projection; give RSUs in SUMO x/y")
        from pyproj import Proj                          # optional dependency, only for lon/lat input
        proj = Proj(location["proj"])
        dx, dy = location["net_offset"]
        rsus = {}
        for name, (lon, lat) in points.items():
            x, y = proj(lon, lat)
            rsus[name] = (x + dx, y + dy)
    if not rsus:
        raise ValueError(f"No RSUs in {path}")
    return {name: (round(x, 1), round(y, 1)) for name, (x, y) in sorted(rsus.items())}


def _rank(seed: int, *parts: object) -> int:
    return int.from_bytes(hashlib.sha256("|".join(map(str, (seed, *parts))).encode()).digest()[:8], "big")


def select_cohort(visits: list[dict], *, window: tuple[float, float], min_presence_s: float,
                  max_vehicles: int, seed: int, movers: set[str] | None = None,
                  min_moving_s: float | None = None) -> dict:
    """Eligible: client vehicles with total in-window presence >= min_presence_s.
    Ordered by a keyed hash (not by any outcome) and capped.
    Optional (main.cohort.min_moving_s): only vehicles in `movers`, i.e. that drive for at least
    min_moving_s inside the window; excludes cars parked for the whole window (absent = old rule)."""
    presence = defaultdict(float)
    crossings = defaultdict(int)
    for visit in visits:
        presence[visit["vehicle_id"]] += visit["exit_time_s"] - visit["entry_time_s"]
        if visit["previous_region"] is not None:
            crossings[visit["vehicle_id"]] += 1
    eligible = sorted((v for v, p in presence.items()
                       if p >= min_presence_s and (movers is None or v in movers)),
                      key=lambda v: _rank(seed, "cohort", v))
    chosen = sorted(eligible[:max_vehicles])
    rule = f"in-window presence >= {min_presence_s} s; keyed-hash order; cap {max_vehicles}"
    if movers is not None:
        rule += f"; drives >= {min_moving_s} s in window"
    return {"vehicles": chosen, "eligible": len(eligible), "rule": rule,
            "crossings_in_cohort": int(sum(crossings[v] for v in chosen))}


def moving_vehicles(traces: Path, min_moving_s: float, period_s: float, speed_mps: float = 0.1) -> set[str]:
    """Vehicles with >= min_moving_s of trace samples faster than speed_mps (traces are already
    restricted to the window); same speed threshold as the parked rule."""
    t = pq.read_table(traces, columns=["vehicle_id", "speed_mps"]).to_pydict()
    moving = defaultdict(float)
    for v, sp in zip(t["vehicle_id"], t["speed_mps"]):
        if sp > speed_mps:
            moving[v] += period_s
    return {v for v, m in moving.items() if m >= min_moving_s}


def road_points(shapes: list, step_m: float = 10.0) -> np.ndarray:
    points = []
    for _, line in shapes:
        for (xa, ya), (xb, yb) in zip(line, line[1:]):
            n = max(1, int(math.hypot(xb - xa, yb - ya) / step_m))
            for k in range(n):
                t = k / n
                points.append((xa + t * (xb - xa), ya + t * (yb - ya)))
    return np.asarray(points)


def build_contacts(traces: Path, visits: list[dict], cohort: set[str],
                   rsus: dict[str, tuple[float, float]], params: RadioParams,
                   channel_seed: int, output: Path) -> dict:
    """One contact row per (vehicle, RSU, FCD interval) with positive rate.
    The serving region server is the vehicle's data region at the interval
    start (region identity is independent of RSU)."""
    by_vehicle = defaultdict(list)
    for visit in visits:
        if visit["vehicle_id"] in cohort:
            by_vehicle[visit["vehicle_id"]].append(visit)
    ids = list(rsus)
    xy = np.array([rsus[r] for r in ids])
    rows = []
    previous = {}

    def region_at(vehicle: str, t: float) -> str | None:
        for visit in by_vehicle[vehicle]:
            if visit["entry_time_s"] <= t <= visit["exit_time_s"]:
                return visit["region_id"]
        return None

    for batch in pq.ParquetFile(traces).iter_batches(batch_size=200_000):
        for row in batch.to_pylist():
            vehicle = row["vehicle_id"]
            if vehicle not in cohort:
                continue
            prior = previous.get(vehicle)
            previous[vehicle] = row
            if prior is None or row["spawn_observed"] or row["gap_before"]:
                continue
            start, end = prior["time_s"], row["time_s"]
            region = region_at(vehicle, start)
            if region is None or region == "unresolved":
                continue
            d = np.hypot(xy[:, 0] - prior["x_m"], xy[:, 1] - prior["y_m"])
            best = None
            for k in np.flatnonzero(d <= params.max_range_m):
                rate = link_rate_bps(float(d[k]), params, seed=channel_seed,
                                     vehicle=vehicle, rsu=ids[k], time_s=start)
                # The replay rule always serves a transfer on the eligible
                # contact with the highest rate (ties: RSU id), and all of a
                # vehicle's contacts in one interval share its region server,
                # so storing only that contact leaves replay results unchanged.
                if rate > 0 and (best is None or (-rate, ids[k]) < (-best[0], best[1])):
                    best = (rate, ids[k], float(d[k]))
            if best is not None:
                rows.append({"schema_version": 1, "vehicle_id": vehicle,
                             "rsu_id": best[1], "region_server": region,
                             "start_s": start, "end_s": end, "link_bps": best[0],
                             "distance_m": best[2], "model": "tr38901_umi_shannon_best"})
    schema = pa.schema([("schema_version", pa.int16()), ("vehicle_id", pa.string()),
                        ("rsu_id", pa.string()), ("region_server", pa.string()),
                        ("start_s", pa.float64()), ("end_s", pa.float64()),
                        ("link_bps", pa.float64()), ("distance_m", pa.float64()),
                        ("model", pa.string())])
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), output, compression="zstd")
    covered = {(r["vehicle_id"], r["start_s"]) for r in rows}
    return {"intervals": len(rows), "covered_vehicle_seconds": len(covered),
            "output_sha256": sha256(output)}


def prepare(config_file: Path) -> dict:
    config, source = load_main_config(config_file)
    main = config["main"]
    out = input_path(source, config["output_dir"]) / "inputs"
    out.mkdir(parents=True, exist_ok=True)
    window = (float(main["window"]["start_s"]), float(main["window"]["end_s"]))
    fcd = input_path(source, config["output_dir"]) / "traffic" / "vehicles.fcd.xml.gz"
    traces = out / "traces.parquet"
    trace_report = import_fcd(fcd, traces, traffic_seed=int(config["traffic"]["seed"]),
                              vehicle_types=set(main["client_vehicle_types"]),
                              time_window=window)
    net = input_path(source, config["scenario_dir"]) / config.get("network", "in/most.net.xml")
    classes, shapes = load_network(net)
    assigner = region_assigner(main.get("region_rule", {"rule": "road_class"}), classes, shapes)
    visits_file = out / "visits.parquet"
    visit_report = build_visits(traces, visits_file, assigner=assigner,
                                rule_text=assigner.rule_text)
    visit_report["unresolved_first_samples"] = getattr(assigner, "unresolved", 0)
    visits = pq.read_table(visits_file).to_pylist()
    min_moving = main["cohort"].get("min_moving_s")      # optional; absent in MoST/LuST configs
    movers = None if min_moving is None else moving_vehicles(
        traces, float(min_moving), float(config["traffic"]["fcd_period_s"]))
    cohort = select_cohort([v for v in visits if v["region_id"] != "unresolved"],
                           window=window, min_presence_s=float(main["cohort"]["min_presence_s"]),
                           max_vehicles=int(main["cohort"]["max_vehicles"]),
                           seed=int(main["cohort"]["seed"]), movers=movers,
                           min_moving_s=None if min_moving is None else float(min_moving))
    save_json(out / "cohort.json", cohort)
    params = RadioParams(**main["radio"].get("params", {}))
    points = road_points(shapes)
    deployments = {}
    for name, spec in main["radio"]["deployments"].items():
        if isinstance(spec, dict):                       # given positions (e.g., a real RSU network)
            rsu_file = input_path(source, spec["file"])
            rsus = load_rsu_file(rsu_file, spec.get("crs", "xy"), net)
            described = {"file": spec["file"], "file_sha256": sha256(rsu_file), "crs": spec.get("crs", "xy")}
        else:
            rsus = place_rsus(points, float(spec))
            described = {"spacing_m": spec}
        save_json(out / f"rsus_{name}.json", {**described, "rsus": rsus})
        report = build_contacts(traces, visits, set(cohort["vehicles"]), rsus, params,
                                int(main["radio"]["channel_seed"]),
                                out / f"contacts_{name}.parquet")
        deployments[name] = {**described, "rsus": len(rsus), **report}
    manifest = {"schema_version": 1, "config_sha256": sha256(source), "window": window,
                "trace": trace_report, "visits": visit_report,
                "cohort": {k: v for k, v in cohort.items() if k != "vehicles"},
                "cohort_size": len(cohort["vehicles"]),
                "radio_params": params.__dict__, "deployments": deployments}
    save_json(out / "manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    manifest = prepare(Path(args.config))
    print(json.dumps({k: manifest[k] for k in ("cohort", "cohort_size", "deployments")}, indent=1))


if __name__ == "__main__":
    main()
