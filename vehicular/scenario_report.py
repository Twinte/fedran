"""Scenario readiness report: the mobility and coverage quantities VEDRA's results depend on.

Reads only prepared inputs (visits, cohort, contacts, parked intervals); no learning outcome.
Run it on every new scenario before freezing a campaign, and on MoST for the reference values.

    python -m vehicular.scenario_report --config configs/vehicular/main_most_corrected.json \
        --out artifacts/vehicular/scenario_report_most.json

Quantities (cohort, study window):
  time shares per region, all in-window time and driving time (parked intervals removed);
  crossings between the study regions: direct, and via a region outside them (e.g., highway);
  crossings per vehicle; share of returns; stay length in the destination (censored at the
  window end); parked share; RSUs per deployment; share of driving seconds with a contact;
  share of stays (of crossings) without any contact.
"""

from __future__ import annotations

import argparse
import json
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .config import input_path, save_json
from .most import load_main_config

DEFAULT_REGIONS = ("city street", "residential")


def overlap(lo: float, hi: float, intervals: list) -> float:
    """Seconds of [lo, hi) inside parked intervals [a, b] (inclusive trace seconds)."""
    return sum(max(0.0, min(hi, b + 1) - max(lo, a)) for a, b in intervals)


def summarize(visits: list[dict], cohort: set[str], window: tuple[float, float], regions: tuple[str, ...],
              parked: dict[str, list] | None = None, contacts: dict[str, list] | None = None) -> dict:
    """Pure function over visit rows ({vehicle_id, region_id, entry_time_s, exit_time_s,
    previous_region, return_to_prior_region}), parked intervals per vehicle and, per deployment,
    contact rows ({vehicle_id, start_s, region_server})."""
    t0, t1 = window
    parked = parked or {}
    rows = sorted((v for v in visits if v["vehicle_id"] in cohort),
                  key=lambda v: (v["vehicle_id"], v["entry_time_s"]))
    time_all, time_driving = defaultdict(float), defaultdict(float)
    for v in rows:
        lo, hi = max(v["entry_time_s"], t0), min(v["exit_time_s"], t1)
        if hi <= lo:
            continue
        time_all[v["region_id"]] += hi - lo
        time_driving[v["region_id"]] += hi - lo - overlap(lo, hi, parked.get(v["vehicle_id"], ()))
    share = lambda d: {k: round(x / sum(d.values()), 4) for k, x in sorted(d.items())} if d else {}
    in_regions = {k: x for k, x in time_driving.items() if k in regions}

    # crossings: direct (previous visit in another study region) and via an outside region
    direct, via, stays, returns = [], defaultdict(int), [], 0
    by_vehicle = defaultdict(list)
    for v in rows:
        by_vehicle[v["vehicle_id"]].append(v)
    for vs in by_vehicle.values():
        last_study = None                                  # last study region of the vehicle's trace
        for k, v in enumerate(vs):
            region = v["region_id"]
            if region not in regions:
                continue
            prev = v["previous_region"]
            if prev in regions and prev != region:
                direct.append(v)
                stays.append(v["exit_time_s"] - v["entry_time_s"])
                returns += bool(v["return_to_prior_region"])
            elif prev is not None and prev not in regions and last_study not in (None, region):
                via[prev] += 1                              # e.g., city street -> highway -> residential
            last_study = region
    stays_a = np.array(stays) if stays else np.zeros(0)
    out = {
        "cohort": len(cohort),
        "time_share_all": share(time_all),
        "time_share_driving": share(time_driving),
        "driving_share_study_regions": share(in_regions),
        "parked_share_in_regions": round(1 - sum(in_regions.values()) /
                                         max(1e-9, sum(x for k, x in time_all.items() if k in regions)), 4),
        "crossings_direct": len(direct),
        "crossings_via_outside_region": dict(via),
        "crossings_per_vehicle": round(len(direct) / max(1, len(cohort)), 3),
        "return_share": round(returns / max(1, len(direct)), 4),
        "stay_s": ({"median": float(np.median(stays_a)), "p25": float(np.percentile(stays_a, 25)),
                    "p75": float(np.percentile(stays_a, 75)),
                    "share_below_30s": round(float(np.mean(stays_a < 30)), 4),
                    "share_below_120s": round(float(np.mean(stays_a < 120)), 4)} if len(stays_a) else None),
        "stay_note": "destination visit length; censored at the window end or a trace gap",
    }
    if contacts is not None:
        cov = {}
        parked_starts = {v: [a for a, _ in iv] for v, iv in parked.items()}
        for name, crow in contacts.items():
            starts = defaultdict(list)
            covered = 0.0
            for c in crow:
                if c["vehicle_id"] not in cohort or c["region_server"] not in regions or not t0 <= c["start_s"] < t1:
                    continue
                iv = parked.get(c["vehicle_id"])
                if iv:
                    k = bisect_right(parked_starts[c["vehicle_id"]], c["start_s"]) - 1
                    if k >= 0 and c["start_s"] <= iv[k][1]:
                        continue                            # switched off
                covered += 1.0
                starts[c["vehicle_id"]].append(c["start_s"])
            for s in starts.values():
                s.sort()
            none = 0
            for v in direct:
                s = starts.get(v["vehicle_id"], [])
                k = bisect_right(s, v["entry_time_s"] - 1e-9)
                none += not (k < len(s) and s[k] <= v["exit_time_s"])
            cov[name] = {"covered_share_of_driving_s": round(covered / max(1e-9, sum(in_regions.values())), 4),
                         "stays_without_contact_share": round(none / max(1, len(direct)), 4)}
        out["coverage"] = cov
    return out


def report(config_file: Path) -> dict:
    config, source = load_main_config(config_file)
    main = config["main"]
    regions = tuple(main.get("regions", DEFAULT_REGIONS))
    inputs = input_path(source, config["output_dir"]) / "inputs"
    window = (float(main["window"]["start_s"]), float(main["window"]["end_s"]))
    cohort = set(json.loads((inputs / "cohort.json").read_text())["vehicles"])
    visits = pq.read_table(inputs / "visits.parquet").to_pylist()
    parked = None
    if main.get("parked_inactive"):
        parked = json.loads(input_path(source, main["parked_inactive"]["intervals"]).read_text())["intervals"]
    contacts, rsus = {}, {}
    for name in main["radio"]["deployments"]:
        path = inputs / f"contacts_{name}.parquet"
        if path.is_file():
            contacts[name] = pq.read_table(path, columns=["vehicle_id", "start_s", "region_server"]).to_pylist()
            rsus[name] = len(json.loads((inputs / f"rsus_{name}.json").read_text())["rsus"])
    out = summarize(visits, cohort, window, regions, parked, contacts)
    out.update({"config": str(config_file), "regions": list(regions), "window_s": list(window),
                "rsus": rsus, "parked_rule": main.get("parked_inactive")})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = report(args.config)
    if args.out:
        save_json(args.out, result)
    print(json.dumps(result, indent=1, default=str))


if __name__ == "__main__":
    main()
