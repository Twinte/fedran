"""Post-hoc connectivity ablation of the final BDD100K campaign in Monaco
(docs/protocols/connectivity_ablation.md). Exploratory: written after the frozen verdicts.

Applies the frozen final-campaign analysis (replication_analysis.analyze) once per link condition,
with full_ideal / full_nominal / full_sparse as the drift configuration; control and local runs are shared.

    python -m vehicular.connectivity_ablation --out artifacts/vehicular/connectivity_ablation.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .config import save_json
from .corrected_analysis import CONFIGS, load
from .freeze_analysis import CONTROL, DRIFT
from .replication_analysis import MARGIN_PP, analyze

LINKS = {"nominal": DRIFT, "ideal": "full_ideal", "sparse": "full_sparse"}
COUNTS = ("uploads_ok", "uploads_failed", "downloads_ok", "downloads_failed")


def relabel(table: dict, cfg: str) -> dict:
    """Keep cfg (renamed to DRIFT), the control and local runs."""
    out = {}
    for k, v in table.items():
        if k[3] == cfg:
            out[k[:3] + (DRIFT,)] = v
        elif k[3] in (CONTROL, "local"):
            out[k] = v
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS))
    parser.add_argument("--metadata", default="artifacts/vehicular/main_analysis.json")
    args = parser.parse_args()
    blocks, absolute, manifests, classes = load(args.root, tuple(args.configs), (*LINKS.values(), CONTROL, "local"))
    metadata = json.loads((args.root / args.metadata).read_text())["metadata"]
    result = {"protocol": "docs/protocols/connectivity_ablation.md", "exploratory": True,
              "supported_classes": classes, "links": {}}
    nominal_values = None
    for link, cfg in LINKS.items():
        res = analyze(relabel(blocks, cfg), relabel(absolute, cfg), metadata, nominal_values)
        logs = [m["log"] for k, m in manifests.items() if k[3] == cfg]
        counts = {c: float(np.mean([l.get(c, 0) for l in logs])) for c in COUNTS}
        p, sec = res["primary"], res["secondary"]
        result["links"][link] = {
            "configuration": cfg,
            "primary": {k: p[k] for k in ("assignment_values_pp", "pp_over_span", "ci95_pp_over_span", "p", "decision")},
            "mean_arrival_gap_pp": float(np.mean(list(p["assignment_values_pp"].values()))),
            "local_vehicles": {k: sec["local_vehicles"][k] for k in ("pp_over_span", "p", "decision")},
            "collaboration_benefit_absolute": {k: sec["collaboration_benefit_absolute"][k]
                                               for k in ("source_before", "dest_arrival", "dest_60", "dest_120")},
            "vs_nominal": sec.get("vs_original_campaign"),
            "transfers_per_run": counts,
            "upload_completion": counts["uploads_ok"] / max(1.0, counts["uploads_ok"] + counts["uploads_failed"]),
            "download_completion": counts["downloads_ok"] / max(1.0, counts["downloads_ok"] + counts["downloads_failed"]),
        }
        if link == "nominal":
            nominal_values = p["assignment_values_pp"]
    rule = {}
    for link in ("ideal", "sparse"):
        v = result["links"][link]["vs_nominal"]
        lo, hi = v["ci95_assignments"]
        rule[link] = {"changes_severity": bool(abs(v["mean_change_pp"]) > MARGIN_PP and (lo > 0 or hi < 0)),
                      "changes_verdict": result["links"][link]["primary"]["decision"]
                      != result["links"]["nominal"]["primary"]["decision"]}
    result["declared_reading"] = rule
    save_json(args.out, result)
    print(json.dumps({link: {"effect": r["primary"]["pp_over_span"], "ci": r["primary"]["ci95_pp_over_span"],
                             "p": r["primary"]["p"], "decision": r["primary"]["decision"],
                             "mean_gap": r["mean_arrival_gap_pp"],
                             "vs_nominal": (r["vs_nominal"] or {}).get("mean_change_pp"),
                             "benefit_dest60": r["collaboration_benefit_absolute"]["dest_60"]["mean_diff"],
                             "up": r["upload_completion"], "down": r["download_completion"]}
                      for link, r in result["links"].items()} | {"reading": rule}, indent=1))


if __name__ == "__main__":
    main()
