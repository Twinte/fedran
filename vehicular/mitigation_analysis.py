"""Frozen analysis of the mitigation proof of concept (docs/protocols/mitigation_poc.md).

Baselines (full_nominal, local) come from the shared-initialization replication;
variants from configs/vehicular/main_most_shared_mitig.json. Traffic seed 42,
training seeds 1-3, all nine assignments, test pools.

    python -m vehicular.mitigation_analysis --out artifacts/vehicular/mitigation_analysis.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

from .config import input_path, save_json, sha256
from .freeze_analysis import TRAINING_SEEDS
from .most import load_main_config

BASE_CONFIG = "configs/vehicular/main_most_shared.json"
MITIG_CONFIG = "configs/vehicular/main_most_shared_mitig.json"
BASELINES = ("full_nominal", "local")
VARIANTS = ("provenance_nominal", "severity_nominal", "partial_nominal", "cache_nominal")
KEYS = ("source_before", "dest_arrival", "dest_30", "dest_60", "dest_120")
PRIMARY = "dest_60"


def _ci(values) -> list:
    v = np.asarray(values, dtype=float)
    half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return [float(v.mean() - half), float(v.mean() + half)]


def _runs(root: Path, rel: str, names, problems: list):
    from .review_reanalysis import _accuracy_rows
    config, source = load_main_config(root / rel)
    out_root, expected = input_path(source, config["output_dir"]), sha256(source)
    rows, logs = {}, {}
    for a in config["main"]["assignments"]:
        for s in TRAINING_SEEDS:
            for c in names:
                run = out_root / "runs" / a["name"] / f"seed{s}" / c
                m = run / "manifest.json"
                if not m.is_file():
                    problems.append(f"missing {run}")
                    continue
                man = json.loads(m.read_text())
                if man.get("eval_split") != "test" or man["config_sha256"] != expected:
                    problems.append(f"stale {run}")
                    continue
                rows[(a["name"], s, c)] = _accuracy_rows(run / "transitions.jsonl")
                logs[(a["name"], s, c)] = man["log"]
    return rows, logs, sorted(a["name"] for a in config["main"]["assignments"])


def compare(rows: dict, names: list[str], variant: str, baseline: str) -> dict:
    out = {}
    for key in KEYS:
        d = [np.mean([rows[(a, s, variant)][key] - rows[(a, s, baseline)][key] for s in TRAINING_SEEDS]) for a in names]
        out[key] = {"mean_diff": float(np.mean(d)), "ci95_assignments": _ci(d),
                    "assignments_positive": int(sum(x > 0 for x in d))}
    return out


def analyze(rows: dict, logs: dict, names: list[str]) -> dict:
    levels = {c: {k: float(np.mean([rows[(a, s, c)][k] for a in names for s in TRAINING_SEEDS])) for k in KEYS}
              for c in BASELINES + VARIANTS}
    result = {"levels_pct": levels, "vs_full_nominal": {}, "vs_local": {}, "verdict": {}, "process": {}}
    for v in VARIANTS:
        result["vs_full_nominal"][v] = compare(rows, names, v, "full_nominal")
        result["vs_local"][v] = compare(rows, names, v, "local")
        lo, hi = result["vs_full_nominal"][v][PRIMARY]["ci95_assignments"]
        result["verdict"][v] = "improves" if lo > 0 else ("worsens" if hi < 0 else "no clear difference")
        keys = {k for (a, s, c), lg in logs.items() if c == v for k in lg}
        result["process"][v] = {k: float(np.mean([lg.get(k, 0) for (a, s, c), lg in logs.items() if c == v]))
                                for k in sorted(keys)}
    result["vs_partial"] = {"severity_nominal": compare(rows, names, "severity_nominal", "partial_nominal")}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    problems: list = []
    base_rows, base_logs, names = _runs(args.root, BASE_CONFIG, BASELINES, problems)
    base_rows = {k: v for k, v in base_rows.items()}
    var_rows, var_logs, _ = _runs(args.root, MITIG_CONFIG, VARIANTS, problems)
    if problems:
        raise SystemExit(f"{len(problems)} runs missing or stale, e.g. {problems[:5]}")
    result = {"protocol": "docs/protocols/mitigation_poc.md", "primary_metric": PRIMARY,
              **analyze({**base_rows, **var_rows}, {**base_logs, **var_logs}, names)}
    save_json(args.out, result)
    print(json.dumps({v: {"verdict": result["verdict"][v],
                          "dest60_vs_full": result["vs_full_nominal"][v][PRIMARY]["mean_diff"],
                          "ci95": result["vs_full_nominal"][v][PRIMARY]["ci95_assignments"],
                          "dest60_vs_local": result["vs_local"][v][PRIMARY]["mean_diff"]} for v in VARIANTS}, indent=1))


if __name__ == "__main__":
    main()
