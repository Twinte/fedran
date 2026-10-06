"""Select intermediate-difference assignments (docs/protocols/ext_weather_freeze.md).

Uses pool metadata and model-independent distances only:
  1. drop new domains whose val or test pool has < 15 examples of a supported class;
  2. candidate assignments = (city-street-side domain, residential domain), at
     least one new, not one of the main-campaign assignments; the city-street
     side may also be a highway domain (amendment A1);
  3. ResNet MMD city side -> residential; bins of [LOW, HIGH]; per bin the
     candidate closest to the centre, no domain in more than MAX_USES
     selections, ties by smaller label TV then name; empty bins stay empty;
     every candidate in [GAP_LOW, GAP_HIGH) is added (amendment A1).

Amendment A1 (2026-10-05, before any extension run, outcome-blind): the
original rule (bins over [0.12, 0.19], MAX_USES 2, no highway) selected only
2 assignments because BDD100K distances are bimodal (night vs. not night).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .config import save_json

SUPPORTED = (0, 2, 3, 8, 9)
MIN_SUPPORT = 15
LOW, HIGH, BINS = 0.10, 0.16, 6
GAP_LOW, GAP_HIGH = 0.16, 0.20
MAX_USES = 3
ORIGINAL = ("city_day", "city_dusk", "city_night", "res_day", "res_dusk", "res_night")
CITY_SIDE = ("city_", "hwy_")


def eligible_new(pool_dir: Path, domains: list[str]) -> tuple[list[str], dict]:
    keep, report = [], {}
    for d in domains:
        counts = {s: np.bincount(np.load(pool_dir / f"{d}_{s}.npz")["labels"], minlength=10)
                  for s in ("val", "test")}
        short = {s: [int(c) for c in SUPPORTED if counts[s][c] < MIN_SUPPORT] for s in counts}
        report[d] = {"min_supported": {s: int(min(counts[s][c] for c in SUPPORTED)) for s in counts},
                     "short_classes": short}
        if not any(short.values()):
            keep.append(d)
    return keep, report


def select(distances: dict, new_domains: list[str], main_assignments: set[tuple[str, str]]) -> dict:
    pairs = {(p["source"][:-6], p["destination"][:-6]): p for p in distances["pairs"]}  # strip "_train"
    city = [d for d in ORIGINAL + tuple(new_domains) if d.startswith(CITY_SIDE)]
    res = [d for d in ORIGINAL + tuple(new_domains) if d.startswith("res_")]
    candidates = []
    for c in city:
        for r in res:
            if (c, r) in main_assignments or (c in ORIGINAL and r in ORIGINAL) or (c, r) not in pairs:
                continue
            p = pairs[(c, r)]
            candidates.append({"city": c, "residential": r, "resnet_mmd": p["resnet_mmd"],
                               "label_tv": p["label_tv"]})
    width = (HIGH - LOW) / BINS
    uses: dict[str, int] = {}
    chosen = []
    for k in range(BINS):
        lo, hi = LOW + k * width, LOW + (k + 1) * width
        centre = (lo + hi) / 2
        inside = [c for c in candidates if lo <= c["resnet_mmd"] < hi or (k == BINS - 1 and c["resnet_mmd"] == hi)]
        inside.sort(key=lambda c: (abs(c["resnet_mmd"] - centre), c["label_tv"], c["city"], c["residential"]))
        pick = next((c for c in inside if uses.get(c["city"], 0) < MAX_USES
                     and uses.get(c["residential"], 0) < MAX_USES), None)
        if pick is not None:
            for d in (pick["city"], pick["residential"]):
                uses[d] = uses.get(d, 0) + 1
            chosen.append({**pick, "bin": [round(lo, 4), round(hi, 4)]})
    for c in sorted(candidates, key=lambda c: c["resnet_mmd"]):
        if GAP_LOW <= c["resnet_mmd"] < GAP_HIGH:
            chosen.append({**c, "bin": [GAP_LOW, GAP_HIGH]})
    for c in chosen:
        c["name"] = f"x_{c['city']}__{c['residential'][4:]}"
    in_range = sum(LOW <= c["resnet_mmd"] < GAP_HIGH for c in candidates)
    return {"candidates": len(candidates), "candidates_in_range": in_range,
            "selected": chosen, "all_candidates": sorted(candidates, key=lambda c: c["resnet_mmd"])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pool-dir", type=Path, required=True)
    parser.add_argument("--distances", type=Path, nargs="+", required=True)
    parser.add_argument("--main-config", type=Path, required=True)
    parser.add_argument("--new", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    keep, support = eligible_new(args.pool_dir, args.new)
    main_cfg = json.loads(args.main_config.read_text())["main"]
    main_pairs = {(a["regions"]["city street"], a["regions"]["residential"]) for a in main_cfg["assignments"]}
    merged = {"pairs": [p for f in args.distances for p in json.loads(f.read_text())["pairs"]]}
    result = {"support_check": support, "eligible_new": keep,
              "rule": {"low": LOW, "high": HIGH, "bins": BINS, "gap": [GAP_LOW, GAP_HIGH], "max_uses": MAX_USES},
              **select(merged, keep, main_pairs)}
    save_json(args.out, result)
    print("eligible new domains:", keep)
    print("candidates:", result["candidates"], "in range:", result["candidates_in_range"])
    for s in result["selected"]:
        print(f"{s['name']:28s} mmd {s['resnet_mmd']:.3f} tv {s['label_tv']:.3f} bin {s['bin']}")


if __name__ == "__main__":
    main()
