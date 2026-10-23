"""Frozen analysis of the corrected VEDRA campaign: parked cars switched off
(docs/protocols/vedra_corrected_freeze.md). Run once, on the complete campaign.

Primary and secondaries 1-4 reuse the replication's analysis function unchanged
(`replication_analysis.analyze`); secondary 4 compares with the shared-initialization
replication. Secondary 5 = parking-threshold sensitivity (traffic 42, 300 s),
6 = impact characterization (impact_analysis logic) with exposure also on driving time,
7 = process counts.

    python -m vehicular.corrected_analysis --out artifacts/vehicular/corrected_analysis.json

Another scenario reuses the same analysis with its own configs (defaults = the MoST campaign):
    --configs <one config per traffic seed> --sensitivity none
    --previous artifacts/vehicular/corrected_analysis.json --previous-key primary  (compare with MoST)
    --protocol docs/protocols/<scenario>_freeze.md
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from . import impact_analysis as impact
from .config import input_path, save_json, sha256
from .freeze_analysis import (CONTROL, DRIFT, PRIMARY_HORIZON, PRIMARY_OUTCOME, TRAINING_SEEDS,
                              assignment_values, block_summary, decide, ols)
from .most import load_main_config
from .readiness import supported_classes
from .replication_analysis import MARGIN_PP, analyze

CONFIGS = ("configs/vehicular/main_most_corrected.json", "configs/vehicular/main_most_traffic43_corrected.json",
           "configs/vehicular/main_most_traffic44_corrected.json")
SENSITIVITY = "configs/vehicular/main_most_corrected_park300.json"
RUN_CONFIGS = (DRIFT, CONTROL, "local")
PROTOCOL = "docs/protocols/vedra_corrected_freeze.md"
PREVIOUS = "artifacts/vehicular/replication_analysis.json"
DEFAULT_REGIONS = ("city street", "residential")


def load(root: Path, configs, run_configs):
    from .review_reanalysis import _accuracy_rows
    blocks, absolute, manifests, problems, classes = {}, {}, {}, [], None
    for rel in configs:
        config, source = load_main_config(root / rel)
        main = config["main"]
        if main["warmup"].get("init") != "shared" or not main.get("parked_inactive"):
            raise SystemExit(f"{rel} is not a corrected (shared-init, parked-off) config")
        out_root = input_path(source, config["output_dir"])
        if classes is None:
            pool_dir = input_path(source, main["data"]["pool_dir"])
            classes = supported_classes(pool_dir, sorted({d for a in main["assignments"] for d in a["regions"].values()}))
        traffic, expected = int(config["traffic"]["seed"]), sha256(source)
        for a in main["assignments"]:
            for s in TRAINING_SEEDS:
                for cfg in run_configs:
                    run = out_root / "runs" / a["name"] / f"seed{s}" / cfg
                    manifest = run / "manifest.json"
                    if not manifest.is_file():
                        problems.append(f"missing {run}")
                        continue
                    m = json.loads(manifest.read_text())
                    if m.get("eval_split") != "test" or m["config_sha256"] != expected:
                        problems.append(f"stale {run}")
                        continue
                    with (run / "transitions.jsonl").open() as stream:
                        blocks[(a["name"], traffic, s, cfg)] = block_summary([json.loads(x) for x in stream], classes)
                    absolute[(a["name"], traffic, s, cfg)] = _accuracy_rows(run / "transitions.jsonl")
                    manifests[(a["name"], traffic, s, cfg)] = m
    if problems:
        raise SystemExit(f"{len(problems)} corrected runs missing or stale, e.g. {problems[:5]}")
    return blocks, absolute, manifests, classes


def primary_fit(blocks: dict, metadata: dict) -> dict:
    names = sorted(metadata)
    mmd = np.array([metadata[a]["mmd"] for a in names])
    diff = np.array([metadata[a]["difficulty"] for a in names])
    v = assignment_values(blocks, PRIMARY_OUTCOME, PRIMARY_HORIZON, DRIFT, CONTROL)
    f = ols(np.array([v[a] for a in names]), {"mmd": mmd, "difficulty": diff})
    return {"assignment_values_pp": v, **decide(f, float(mmd.max() - mmd.min()), margin=MARGIN_PP)}


def driving_seconds(root: Path, configs=CONFIGS) -> dict:
    """Cohort in-region seconds in the window, total and minus parked intervals, per traffic seed."""
    out = {}
    for rel in configs:
        config, source = load_main_config(root / rel)
        main = config["main"]
        regions = tuple(main.get("regions", DEFAULT_REGIONS))
        inputs = input_path(source, config["output_dir"]) / "inputs"
        intervals = json.loads(input_path(source, main["parked_inactive"]["intervals"]).read_text())["intervals"]
        v = pq.read_table(inputs / "visits.parquet").to_pydict()
        cohort = set(json.loads((inputs / "cohort.json").read_text())["vehicles"])
        t0, t1 = float(main["window"]["start_s"]), float(main["window"]["end_s"])
        total = parked = 0.0
        for vid, reg, a0, a1 in zip(v["vehicle_id"], v["region_id"], v["entry_time_s"], v["exit_time_s"]):
            if vid not in cohort or reg not in regions:
                continue
            lo, hi = max(a0, t0), min(a1, t1)
            if hi <= lo:
                continue
            total += hi - lo
            for p0, p1 in intervals.get(vid, ()):
                parked += max(0.0, min(hi, p1 + 1) - max(lo, p0))
        out[int(config["traffic"]["seed"])] = {"in_region_s": total, "parked_s": parked, "driving_s": total - parked}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS), help="one config per traffic seed")
    parser.add_argument("--sensitivity", default=SENSITIVITY, help="parking-threshold config, or 'none'")
    parser.add_argument("--metadata", default="artifacts/vehicular/main_analysis.json",
                        help="JSON whose 'metadata' gives MMD and difficulty per assignment")
    parser.add_argument("--previous", default=PREVIOUS, help="campaign compared in 'vs_original_campaign'")
    parser.add_argument("--previous-key", default="primary")
    parser.add_argument("--protocol", default=PROTOCOL)
    args = parser.parse_args()
    root = args.root
    configs = tuple(args.configs)
    blocks, absolute, manifests, classes = load(root, configs, RUN_CONFIGS)
    main_analysis = json.loads((root / args.metadata).read_text())
    previous = json.loads((root / args.previous).read_text())
    metadata = main_analysis["metadata"]
    result = {"protocol": args.protocol, "supported_classes": classes,
              "blocks": len(blocks), "metadata": metadata,
              **analyze(blocks, absolute, metadata, previous[args.previous_key]["assignment_values_pp"])}
    result["secondary"]["vs_replication_note"] = (
        "secondary 'vs_original_campaign' here compares with the shared-init replication" if args.previous == PREVIOUS
        else f"secondary 'vs_original_campaign' here compares with {args.previous} ({args.previous_key})")
    # 5. sensitivity: traffic 42, 60 s (this campaign) vs 300 s
    if args.sensitivity != "none":
        sens_blocks, _, sens_manifests, _ = load(root, (args.sensitivity,), (DRIFT, CONTROL))
        b42 = {k: v for k, v in blocks.items() if k[1] == 42}
        result["secondary"]["parking_threshold_sensitivity"] = {
            "traffic42_min_stop_60s": primary_fit(b42, metadata),
            "traffic42_min_stop_300s": primary_fit(sens_blocks, metadata)}
    # 6. impact characterization on the corrected runs
    impact.CONFIGS = configs
    jobs, visits = impact.run_paths(root)
    with Pool(args.workers) as pool:
        loaded = pool.map(impact.read_run, [p for _, p in jobs])
    imp = impact.analyze({k: r for (k, _), r in zip(jobs, loaded)}, visits)
    drive = driving_seconds(root, configs)
    factor = float(np.mean([d["in_region_s"] / d["driving_s"] for d in drive.values()]))
    imp["exposure"]["driving_time"] = {"per_traffic": {str(k): v for k, v in drive.items()},
                                       "factor_all_to_driving": factor,
                                       "note": "driving-time shares = all-time shares x factor (factors per traffic seed listed)",
                                       "values": {key: {m: {"mean": d["mean"] * factor}
                                                        for m, d in vals.items() if m.endswith("cohort_time_pct")}
                                                  for key, vals in imp["exposure"]["values"].items()}}
    result["secondary"]["impact"] = imp
    # 7. process counts
    proc = {}
    for cfg in RUN_CONFIGS:
        logs = [m["log"] for k, m in manifests.items() if k[3] == cfg]
        proc[cfg] = {k: float(np.mean([l.get(k, 0) for l in logs])) for k in
                     ("trained_vehicle_rounds", "parked_vehicle_rounds", "uploads_ok", "uploads_failed",
                      "downloads_ok", "downloads_failed")}
    result["secondary"]["process_counts"] = proc
    save_json(args.out, result)
    p, b = result["primary"], result["secondary"]["collaboration_benefit_absolute"]["dest_60"]
    s = result["secondary"].get("parking_threshold_sensitivity")
    print(json.dumps({"decision": p["decision"], "effect_pp_over_span": p["pp_over_span"], "ci95": p["ci95_pp_over_span"],
                      "p": p["p"], "local_decision": result["secondary"]["local_vehicles"]["decision"],
                      "collab_minus_local_dest60": b["mean_diff"], "ci95_collab": b["ci95_assignments"],
                      "vs_replication_mean_change_pp": result["secondary"]["vs_original_campaign"]["mean_change_pp"],
                      "sensitivity_60s": s["traffic42_min_stop_60s"]["pp_over_span"] if s else None,
                      "sensitivity_300s": s["traffic42_min_stop_300s"]["pp_over_span"] if s else None}, indent=1))


if __name__ == "__main__":
    main()
