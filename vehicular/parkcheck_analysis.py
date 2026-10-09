"""Parking check analysis (docs/protocols/work3_parkcheck.md). Run once after all runs.

    python -m vehicular.parkcheck_analysis --out artifacts/work3/parkcheck/parkcheck_analysis.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .config import input_path, save_json
from .freeze_analysis import CONTROL, DRIFT, _metadata, assignment_values, block_summary, decide, ols
from .headroom_analysis import GROUPS, block_means, crossing_candidates, gate, summarize
from .most import load_main_config
from .readiness import supported_classes, supported_macro

TRAFFIC, SEEDS, TAG = 42, (1, 2), "parkcheck"
CONFIGS = {"base": Path("configs/work3/vedra_shared_base.json"),
           "parked": Path("configs/work3/vedra_shared_parked.json")}
BASE_FULL_ROOT = Path("artifacts/vehicular/main_most_shared/runs_headroom")   # reused (same code and simulation)
DAY_NIGHT = GROUPS["day-night"]
MATERIAL = {"M1_pp_over_span": 2.5, "M2_pp": 1.5, "M3_points": 15.0, "M4_pp": 3.0}


def run_dir(variant: str, out_root: Path, a: str, s: int, cfg: str) -> Path:
    if variant == "base" and cfg == DRIFT:
        return BASE_FULL_ROOT / a / f"seed{s}" / cfg
    return out_root / f"runs_{TAG}" / a / f"seed{s}" / cfg


def rows_of(path: Path) -> list[dict]:
    with (path / "transitions.jsonl").open() as stream:
        return [json.loads(line) for line in stream]


def crossing_levels(rows: list[dict], classes: list[int]) -> dict:
    """Day-night style per-crossing levels (pp) used by M3/M4 and the absolute table."""
    out = {k: [] for k in ("before", "arrival", "dest30", "dest60", "src60", "closed30")}
    for r in rows:
        if r["status"] != "evaluated":
            continue
        before = 100 * supported_macro(r["source_before"], classes)
        arrival = 100 * supported_macro(r["destination_arrival"], classes)
        out["before"].append(before)
        out["arrival"].append(arrival)
        h30, h60 = r.get("h30", {}), r.get("h60", {})
        if not h60.get("censored", True):
            out["src60"].append(before - 100 * supported_macro(h60["source_after"], classes))
            if h60["still_in_destination"]:
                out["dest60"].append(100 * supported_macro(h60["destination_after"], classes))
        if not h30.get("censored", True) and h30["still_in_destination"]:
            dest30 = 100 * supported_macro(h30["destination_after"], classes)
            out["dest30"].append(dest30)
            out["closed30"].append((dest30 - arrival, before - arrival))
    return out


def summarize_variant(variant: str, config_file: Path, root: Path) -> dict:
    config, source = load_main_config(root / config_file)
    main = config["main"]
    out_root = input_path(source, config["output_dir"])
    pool_dir = input_path(source, main["data"]["pool_dir"])
    classes = supported_classes(pool_dir, sorted({d for a in main["assignments"] for d in a["regions"].values()}))
    blocks, levels, logs, headroom = {}, {}, {}, {a: {"all": [], "returns": [], "first": []} for a in sum(GROUPS.values(), ())}
    for a in [x["name"] for x in main["assignments"]]:
        for s in SEEDS:
            for cfg in (DRIFT, CONTROL, "local"):
                path = run_dir(variant, out_root, a, s, cfg)
                manifest = json.loads((path / "manifest.json").read_text())
                if manifest["eval_split"] != "val":
                    raise SystemExit(f"{path} is not a validation run")
                rows = rows_of(path)
                blocks[(a, TRAFFIC, s, cfg)] = block_summary(rows, classes)
                levels[(a, s, cfg)] = crossing_levels(rows, classes)
                logs[(a, s, cfg)] = manifest["log"]
                if cfg == DRIFT:
                    items = crossing_candidates(rows)
                    for subset in ("all", "returns", "first"):
                        headroom[a][subset].append(block_means(items, subset))
    metadata = _metadata(root, root / config_file)
    names = sorted(metadata)
    mmd = np.array([metadata[a]["mmd"] for a in names])
    span = float(mmd.max() - mmd.min())
    gaps = assignment_values(blocks, "arrival_gap", 60, DRIFT, CONTROL)
    fit = ols(np.array([gaps[a] for a in names]), {"mmd": mmd})
    m1 = {"assignment_gaps": gaps, **decide(fit, span)}

    def per_assignment(cfg, key):
        return {a: float(np.mean([np.mean(levels[(a, s, cfg)][key]) for s in SEEDS])) for a in names}
    dest60 = {cfg: per_assignment(cfg, "dest60") for cfg in (DRIFT, "local")}
    m2 = float(np.mean([dest60[DRIFT][a] - dest60["local"][a] for a in names]))
    closed = [c for a in DAY_NIGHT for s in SEEDS for c in levels[(a, s, DRIFT)]["closed30"]]
    m3 = 100 * float(np.sum([c[0] for c in closed]) / np.sum([c[1] for c in closed]))
    m4 = float(np.mean([np.mean(levels[(a, s, DRIFT)]["src60"]) for a in DAY_NIGHT for s in SEEDS]))
    hr = summarize(headroom, DAY_NIGHT, "all")
    transfers = {k: float(np.mean([logs[(a, s, DRIFT)][f"{k}s_ok"] /
                                   max(1, logs[(a, s, DRIFT)][f"{k}s_ok"] + logs[(a, s, DRIFT)][f"{k}s_failed"])
                                   for a in names for s in SEEDS])) for k in ("upload", "download")}
    absolute = {cfg: {k: float(np.mean([np.mean(levels[(a, s, cfg)][k]) for a in names for s in SEEDS]))
                      for k in ("before", "arrival", "dest30", "dest60")} for cfg in (DRIFT, "local")}
    return {"M1_severity": m1, "M2_collab_benefit_dest60_pp": m2, "M3_closed_by_30s_pct": m3,
            "M4_retention_loss60_daynight_pp": m4,
            "M5_headroom_daynight": {"gate_label": gate({"gate": hr["gate"]}), **{k: hr["gate"][k] for k in hr["gate"]}},
            "M6_transfer_completion": transfers, "absolute_pp": absolute,
            "trained_vehicle_rounds_full": float(np.mean([logs[(a, s, DRIFT)]["trained_vehicle_rounds"] for a in names for s in SEEDS])),
            "parked_vehicle_rounds_full": float(np.mean([logs[(a, s, DRIFT)].get("parked_vehicle_rounds", 0) for a in names for s in SEEDS]))}


def compare(base: dict, parked: dict) -> dict:
    d1 = parked["M1_severity"]["pp_over_span"] - base["M1_severity"]["pp_over_span"]
    sign1 = np.sign(parked["M1_severity"]["pp_over_span"]) != np.sign(base["M1_severity"]["pp_over_span"])
    d2 = parked["M2_collab_benefit_dest60_pp"] - base["M2_collab_benefit_dest60_pp"]
    sign2 = np.sign(parked["M2_collab_benefit_dest60_pp"]) != np.sign(base["M2_collab_benefit_dest60_pp"])
    d3 = parked["M3_closed_by_30s_pct"] - base["M3_closed_by_30s_pct"]
    d4 = parked["M4_retention_loss60_daynight_pp"] - base["M4_retention_loss60_daynight_pp"]
    material = {"M1": bool(abs(d1) > MATERIAL["M1_pp_over_span"] or sign1),
                "M2": bool(abs(d2) > MATERIAL["M2_pp"] or sign2),
                "M3": bool(abs(d3) > MATERIAL["M3_points"]),
                "M4": bool(abs(d4) > MATERIAL["M4_pp"])}
    return {"delta": {"M1_pp_over_span": d1, "M2_pp": d2, "M3_points": d3, "M4_pp": d4},
            "material": material, "thresholds": MATERIAL,
            "verdict": ("VEDRA depends on the parked-car assumption: corrected confirmatory campaign recommended"
                        if any(material.values()) else "robust: report as robustness check and model choice")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = Path.cwd()
    result = {v: summarize_variant(v, c, root) for v, c in CONFIGS.items()}
    result["comparison"] = compare(result["base"], result["parked"])
    result["protocol"] = "docs/protocols/work3_parkcheck.md"
    save_json(args.out, result)
    print(json.dumps({"comparison": result["comparison"],
                      **{v: {k: result[v][k] for k in ("M2_collab_benefit_dest60_pp", "M3_closed_by_30s_pct",
                                                       "M4_retention_loss60_daynight_pp", "M6_transfer_completion")}
                         | {"M1": {k: result[v]["M1_severity"][k] for k in ("pp_over_span", "p", "decision")},
                            "M5": result[v]["M5_headroom_daynight"]["gate_label"]}
                         for v in CONFIGS}}, indent=1))


if __name__ == "__main__":
    main()
