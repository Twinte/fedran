"""EXPLORATORY, post hoc (not in docs/protocols/lust_freeze.md): does the SHIFT direction contrast
depend on how long the crossing vehicle's model has existed, and does that explain why the contrast
is smaller in LuST (1.4 pp) than in MoST (5.3 pp)?

Per crossing of the full_nominal SHIFT runs (test pools, eligible at 60 s as in the primary):
  arrival gap (supported macro), accuracy of the carried model on source and destination data,
  model age = crossing time minus the round in which the vehicle's personal model was created
  (main_run: first round start in a study region while not parked; window start for vehicles
  already present), and whether that round was in the crossing's source region.
Groups: assignments with fog only in the residential region ("res_fog") or only in the city-street
region ("city_fog"); contrast = mean gap res_fog - mean gap city_fog (pooled over crossings).

    python -m vehicular.direction_age --out artifacts/vehicular/lust_direction_age.json
"""

from __future__ import annotations

import argparse
import json
import math
from bisect import bisect_right
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .config import input_path, save_json
from .freeze_analysis import transition_outcomes
from .most import load_main_config

CITIES = {"most": ("shift_most", "shift_most_traffic43", "shift_most_traffic44"),
          "lust": ("shift_lust", "shift_lust_traffic43", "shift_lust_traffic44")}
REGIONS = ("city street", "residential")
FOG = ("Fog", "Hfog")
OTHER = ("Fair", "Overc", "Rain", "Hrain")
GROUPS = {"res_fog": [f"c{c}_r{r}" for c in OTHER for r in FOG],
          "city_fog": [f"c{c}_r{r}" for c in FOG for r in OTHER]}
AGE_BINS = (0, 20, 120, 600, 1800, math.inf)            # s; < 20 s: usually no download yet
HORIZON = 60


def model_origin(config_rel: str, root: Path) -> dict[str, tuple[float, str]]:
    """vehicle -> (time its personal model was created, region of creation)."""
    config, source = load_main_config(root / "configs/vehicular" / f"{config_rel}.json")
    main = config["main"]
    inputs = input_path(source, config["output_dir"]) / "inputs"
    t0, t1 = float(main["window"]["start_s"]), float(main["window"]["end_s"])
    step = float(main["learning"]["round_s"])
    cohort = set(json.loads((inputs / "cohort.json").read_text())["vehicles"])
    parked = json.loads(input_path(source, main["parked_inactive"]["intervals"]).read_text())["intervals"]
    starts = {v: [a for a, _ in iv] for v, iv in parked.items()}

    def is_parked(v, t):
        iv = parked.get(v)
        if not iv:
            return False
        k = bisect_right(starts[v], t) - 1
        return k >= 0 and t <= iv[k][1]

    visits = defaultdict(list)
    for r in pq.read_table(inputs / "visits.parquet").to_pylist():
        if r["vehicle_id"] in cohort and r["region_id"] in REGIONS:
            visits[r["vehicle_id"]].append(r)
    origin = {}
    for v, vs in visits.items():
        for r in sorted(vs, key=lambda x: x["entry_time_s"]):
            lo, hi = max(r["entry_time_s"], t0), min(r["exit_time_s"], t1)
            t = t0 + math.ceil((lo - t0) / step) * step          # first round start inside the visit
            while t <= hi:
                if not is_parked(v, t):
                    origin[v] = (t, r["region_id"])
                    break
                t += step
            if v in origin:
                break
    return origin


def crossings(args) -> list[tuple]:
    path, group, classes, origin = args
    out = []
    with open(path) as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("status") != "evaluated":
                continue
            o = transition_outcomes(row, classes, HORIZON)
            if o is None:
                continue
            created = origin.get(row["vehicle"])
            age = row["crossing_time_s"] - created[0] if created else float("nan")
            same = bool(created and created[1] == row["source_region"])
            src = 100 * float(np.mean([row["source_before"]["class_correct"][c] / row["source_before"]["class_count"][c]
                                       for c in classes]))
            dst = 100 * float(np.mean([row["destination_arrival"]["class_correct"][c]
                                       / row["destination_arrival"]["class_count"][c] for c in classes]))
            out.append((group, row["source_region"], o["arrival_gap"], src, dst, age, same))
    return out


def summarize(rows: list[tuple]) -> dict:
    g = np.array([r[2] for r in rows]) if rows else np.zeros(0)
    return {"n": len(rows), "gap_pp": float(g.mean()) if len(g) else None,
            "source_acc": float(np.mean([r[3] for r in rows])) if rows else None,
            "destination_acc": float(np.mean([r[4] for r in rows])) if rows else None}


def contrast(rows: list[tuple]) -> float | None:
    a = [r[2] for r in rows if r[0] == "res_fog"]
    b = [r[2] for r in rows if r[0] == "city_fog"]
    return float(np.mean(a) - np.mean(b)) if a and b else None


def age_bin(age: float) -> str:
    for lo, hi in zip(AGE_BINS, AGE_BINS[1:]):
        if lo <= age < hi:
            return f"{lo}-{hi}"
    return "unknown"


def analyze(by_city: dict[str, list[tuple]]) -> dict:
    out = {}
    bins = [f"{lo}-{hi}" for lo, hi in zip(AGE_BINS, AGE_BINS[1:])]
    for city, rows in by_city.items():
        ages = np.array([r[5] for r in rows if not math.isnan(r[5])])
        res = {"crossings": len(rows), "contrast_pp": contrast(rows),
               "age_s": {"median": float(np.median(ages)), "share_below_20s": float(np.mean(ages < 20)),
                         "share_below_120s": float(np.mean(ages < 120)), "share_below_600s": float(np.mean(ages < 600))},
               "created_in_source_region_share": float(np.mean([r[6] for r in rows])),
               "by_age": {}, "by_group_direction": {}}
        for b in bins:
            sub = [r for r in rows if age_bin(r[5]) == b]
            res["by_age"][b] = {"share": len(sub) / len(rows), "contrast_pp": contrast(sub),
                                "res_fog": summarize([r for r in sub if r[0] == "res_fog"]),
                                "city_fog": summarize([r for r in sub if r[0] == "city_fog"])}
        for grp in GROUPS:
            for d in REGIONS:
                res["by_group_direction"][f"{grp}|from {d}"] = summarize([r for r in rows if r[0] == grp and r[1] == d])
        for same in (True, False):
            sub = [r for r in rows if r[6] == same]
            res[f"created_in_source_{same}"] = {"share": len(sub) / len(rows), "contrast_pp": contrast(sub)}
        out[city] = res
    # standardization: each city's per-bin group means, weighted by the other city's bin shares per group
    std = {}
    for city, other in (("lust", "most"), ("most", "lust")):
        val = 0.0
        ok = True
        for grp, sign in (("res_fog", 1), ("city_fog", -1)):
            other_rows = [r for r in by_city[other] if r[0] == grp]
            own_rows = [r for r in by_city[city] if r[0] == grp]
            acc = 0.0
            for b in bins:
                w = sum(age_bin(r[5]) == b for r in other_rows) / len(other_rows)
                m = [r[2] for r in own_rows if age_bin(r[5]) == b]
                if w > 0 and not m:
                    ok = False
                acc += w * (float(np.mean(m)) if m else 0.0)
            val += sign * acc
        std[f"{city}_with_{other}_age_mix"] = val if ok else None
    out["standardized_contrast_pp"] = std
    # direction mix: each group's mean gap = sum over directions of share(direction) x mean gap(direction)
    def dir_share(rows, grp, d):
        g = [r for r in rows if r[0] == grp]
        return sum(r[1] == d for r in g) / len(g)

    def dir_gap(rows, grp, d):
        return float(np.mean([r[2] for r in rows if r[0] == grp and r[1] == d]))
    mix = {}
    for city, other in (("lust", "most"), ("most", "lust")):
        val = 0.0
        for grp, sign in (("res_fog", 1), ("city_fog", -1)):
            val += sign * sum(dir_share(by_city[other], grp, d) * dir_gap(by_city[city], grp, d) for d in REGIONS)
        mix[f"{city}_gaps_with_{other}_direction_mix"] = val
    out["direction_standardized_contrast_pp"] = mix
    out["share_from_residential"] = {city: float(np.mean([r[1] == "residential" for r in rows]))
                                     for city, rows in by_city.items()}
    # age within direction
    out["by_direction_age"] = {
        city: {f"{grp}|from {d}|{b}": summarize([r for r in rows if r[0] == grp and r[1] == d and age_bin(r[5]) == b])
               for grp in GROUPS for d in REGIONS for b in bins}
        for city, rows in by_city.items()}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    root = args.root
    classes = json.loads((root / "artifacts/shift/readiness/metadata.json").read_text())["supported_classes"]
    jobs = {city: [] for city in CITIES}
    for city, configs in CITIES.items():
        for rel in configs:
            origin = model_origin(rel, root)
            config, source = load_main_config(root / "configs/vehicular" / f"{rel}.json")
            runs = input_path(source, config["output_dir"]) / "runs"
            for grp, names in GROUPS.items():
                for a in names:
                    for s in (1, 2, 3):
                        jobs[city].append((str(runs / a / f"seed{s}" / "full_nominal" / "transitions.jsonl"),
                                           grp, classes, origin))
    by_city = {}
    with Pool(args.workers) as pool:
        for city, js in jobs.items():
            by_city[city] = [r for part in pool.map(crossings, js) for r in part]
    result = {"note": "EXPLORATORY, post hoc; not part of docs/protocols/lust_freeze.md",
              "horizon_s": HORIZON, "age_bins_s": [str(b) for b in AGE_BINS], **analyze(by_city)}
    save_json(args.out, result)
    print(json.dumps({c: {k: result[c][k] for k in ("crossings", "contrast_pp", "age_s", "created_in_source_region_share")}
                      for c in CITIES} | {"standardized": result["standardized_contrast_pp"]}, indent=1))


if __name__ == "__main__":
    main()
