"""Frozen analysis of the corrected mitigation study: parked cars switched off
(docs/protocols/mitigation_corrected_freeze.md). Run once, on the complete study.

Same analysis as the original study (`mitigation_analysis.analyze`, unchanged), with
baselines (full_nominal, local) from the corrected campaign and variants from
configs/vehicular/main_most_corrected_mitig.json. Traffic seed 42, training seeds 1-3,
nine assignments, test pools. Secondary: the per-crossing view by lighting group
(`impact_analysis.analyze_mitigation`, unchanged).

    python -m vehicular.mitigation_corrected_analysis --out artifacts/vehicular/mitigation_corrected_analysis.json
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

from . import impact_analysis as impact
from .config import save_json
from .mitigation_analysis import BASELINES, PRIMARY, VARIANTS, _runs, analyze

BASE_CONFIG = "configs/vehicular/main_most_corrected.json"
MITIG_CONFIG = "configs/vehicular/main_most_corrected_mitig.json"
PROTOCOL = "docs/protocols/mitigation_corrected_freeze.md"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--impact-out", type=Path, default=Path("artifacts/vehicular/impact/impact_mitigation_corrected.json"))
    args = parser.parse_args()
    problems: list = []
    base_rows, base_logs, names = _runs(args.root, BASE_CONFIG, BASELINES, problems)
    var_rows, var_logs, _ = _runs(args.root, MITIG_CONFIG, VARIANTS, problems)
    if problems:
        raise SystemExit(f"{len(problems)} runs missing or stale, e.g. {problems[:5]}")
    result = {"protocol": PROTOCOL, "primary_metric": PRIMARY,
              "configs": {"baselines": BASE_CONFIG, "variants": MITIG_CONFIG},
              **analyze({**base_rows, **var_rows}, {**base_logs, **var_logs}, names)}
    save_json(args.out, result)
    impact.CONFIGS = (BASE_CONFIG,) + tuple(impact.CONFIGS[1:])
    impact.MITIG_CONFIG = MITIG_CONFIG
    jobs = impact.mitigation_paths(args.root)
    with Pool(12) as pool:
        loaded = pool.map(impact.read_run, [p for _, p in jobs])
    args.impact_out.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.impact_out, {"note": "exploratory per-crossing view (declared secondary)", "configs": result["configs"],
                                **impact.analyze_mitigation({k: r for (k, _), r in zip(jobs, loaded)})})
    print(json.dumps({v: {"verdict": result["verdict"][v],
                          "dest60_vs_full": result["vs_full_nominal"][v][PRIMARY]["mean_diff"],
                          "ci95": result["vs_full_nominal"][v][PRIMARY]["ci95_assignments"],
                          "dest60_vs_local": result["vs_local"][v][PRIMARY]["mean_diff"]} for v in VARIANTS}, indent=1))


if __name__ == "__main__":
    main()
