"""Frozen analysis of the shared-initialization replication
(docs/protocols/replication_shared_init.md). Run once, on the complete replication.

    python -m vehicular.replication_analysis --out artifacts/vehicular/replication_analysis.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

from .config import input_path, save_json, sha256
from .freeze_analysis import (CONTROL, DRIFT, PRIMARY_HORIZON, PRIMARY_OUTCOME, TRAINING_SEEDS,
                              assignment_values, block_summary, decide, ols)
from .most import load_main_config
from .readiness import supported_classes

CONFIGS = ("configs/vehicular/main_most_shared.json", "configs/vehicular/main_most_traffic43_shared.json",
           "configs/vehicular/main_most_traffic44_shared.json")
RUN_CONFIGS = (DRIFT, CONTROL, "local")
MARGIN_PP = 1.5                         # same decision rule as the main campaign


def _ci(values) -> list:
    v = np.asarray(values, dtype=float)
    half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return [float(v.mean() - half), float(v.mean() + half)]


def load(root: Path):
    from .review_reanalysis import _accuracy_rows
    blocks, absolute, problems, classes = {}, {}, [], None
    for rel in CONFIGS:
        config, source = load_main_config(root / rel)
        main = config["main"]
        if main["warmup"].get("init") != "shared":
            raise SystemExit(f"{rel} is not a shared-initialization config")
        out_root = input_path(source, config["output_dir"])
        if classes is None:
            pool_dir = input_path(source, main["data"]["pool_dir"])
            classes = supported_classes(pool_dir, sorted({d for a in main["assignments"] for d in a["regions"].values()}))
        traffic, expected = int(config["traffic"]["seed"]), sha256(source)
        for a in main["assignments"]:
            for s in TRAINING_SEEDS:
                for cfg in RUN_CONFIGS:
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
    if problems:
        raise SystemExit(f"{len(problems)} replication runs missing or stale, e.g. {problems[:5]}")
    return blocks, absolute, classes


def analyze(blocks: dict, absolute: dict, metadata: dict, original_values: dict | None = None) -> dict:
    names = sorted(metadata)
    mmd = np.array([metadata[a]["mmd"] for a in names])
    diff = np.array([metadata[a]["difficulty"] for a in names])
    span = float(mmd.max() - mmd.min())

    def fit(drift, control, group="all"):
        v = assignment_values(blocks, PRIMARY_OUTCOME, PRIMARY_HORIZON, drift, control, group)
        f = ols(np.array([v[a] for a in names]), {"mmd": mmd, "difficulty": diff})
        return v, f

    values, f = fit(DRIFT, CONTROL)
    primary = {"assignment_values_pp": values, "fit": f, **decide(f, span, margin=MARGIN_PP)}
    sec = {}
    lv, lf = fit("local", None)
    sec["local_vehicles"] = {"assignment_values_pp": lv, **decide(lf, span, margin=MARGIN_PP)}
    nf = ols(np.array([values[a] for a in names]), {"mmd": mmd})
    sec["primary_without_difficulty"] = decide(nf, span, margin=MARGIN_PP)
    rho = stats.spearmanr(mmd, [values[a] for a in names])
    sec["primary_spearman"] = {"rho": float(rho.statistic), "p": float(rho.pvalue)}
    for g in ("city street", "residential"):
        gv, gf = fit(DRIFT, CONTROL, g)
        sec[f"primary_from_{g.replace(' ', '_')}"] = {"values": gv, **decide(gf, span, margin=MARGIN_PP)}
    benefit = {}
    for key in ("source_before", "dest_arrival", "dest_30", "dest_60", "dest_120"):
        d = [np.mean([absolute[(a, t, s, DRIFT)][key] - absolute[(a, t, s, "local")][key]
                      for (aa, t, s, c) in absolute if aa == a and c == DRIFT]) for a in names]
        lvl = {c: float(np.mean([absolute[k][key] for k in absolute if k[3] == c])) for c in (DRIFT, "local")}
        benefit[key] = {"full_nominal": lvl[DRIFT], "local": lvl["local"], "mean_diff": float(np.mean(d)),
                        "ci95_assignments": _ci(d), "assignments_positive": int(sum(x > 0 for x in d))}
    sec["collaboration_benefit_absolute"] = benefit
    if original_values:
        delta = [values[a] - original_values[a] for a in names]
        sec["vs_original_campaign"] = {"mean_change_pp": float(np.mean(delta)), "ci95_assignments": _ci(delta),
                                       "per_assignment": dict(zip(names, map(float, delta)))}
    return {"primary": primary, "secondary": sec, "mmd_span": span}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    blocks, absolute, classes = load(args.root)
    main_analysis = json.loads((args.root / "artifacts/vehicular/main_analysis.json").read_text())
    result = {"protocol": "docs/protocols/replication_shared_init.md", "supported_classes": classes,
              "blocks": len(blocks), "metadata": main_analysis["metadata"],
              **analyze(blocks, absolute, main_analysis["metadata"], main_analysis["primary"]["assignment_values_pp"])}
    save_json(args.out, result)
    p, b = result["primary"], result["secondary"]["collaboration_benefit_absolute"]["dest_60"]
    print(json.dumps({"decision": p["decision"], "effect_pp_over_span": p["pp_over_span"], "ci95": p["ci95_pp_over_span"],
                      "p": p["p"], "local_decision": result["secondary"]["local_vehicles"]["decision"],
                      "collab_minus_local_dest60": b["mean_diff"], "ci95": b["ci95_assignments"]}, indent=1))


if __name__ == "__main__":
    main()
