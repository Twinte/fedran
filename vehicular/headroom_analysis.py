"""Headroom check for anticipatory adaptation (docs/protocols/headroom_check.md).

Reads the full_nominal runs of `runs_headroom/` (validation pools, --diag-candidates)
and scores, per crossing, the destination accuracy of candidate models:

  own     the vehicle's personal model (what full_nominal actually used)
  server  the destination server model published at that time (prefetch oracle)
  cache   on returns, the vehicle's own state when it last left the destination region

Rules: R_cache = cache if available else own; R_ant = cache if available else server;
best = per-crossing maximum (optimistic). Headroom = rule - own, in pp of
supported-class macro accuracy, at 0 / 30 / 60 s (horizons: still in destination).

    python -m vehicular.headroom_analysis --out artifacts/vehicular/headroom/headroom_analysis.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

from .config import input_path, save_json
from .most import load_main_config

CONFIG = "configs/vehicular/main_most_shared.json"
CONFIGURATION, RUN_TAG, SEEDS = "full_nominal", "headroom", (1, 2, 3)
CLASSES = [0, 2, 3, 8, 9]
TIMES = ("0", "30", "60", "120")
GATE_TIMES = ("0", "30", "60")
GROUPS = {"day-night": ("cDay_rNight", "cDusk_rNight", "cNight_rDay", "cNight_rDusk"),
          "adjacent": ("cDay_rDusk", "cDusk_rDay"),
          "same light": ("cDay_rDay", "cDusk_rDusk", "cNight_rNight")}
RULES = ("own", "server", "R_cache", "R_ant", "best")


def supported(result: dict) -> float:
    return 100 * float(np.mean([result["class_correct"][c] / result["class_count"][c] for c in CLASSES]))


def crossing_candidates(rows: list[dict]) -> list[dict]:
    """Per evaluated crossing: candidate accuracies on the destination at each time.

    The cache candidate of a crossing into region R is the departure state of the
    same vehicle's latest earlier crossing out of R (its `source_before`)."""
    rows = sorted((r for r in rows if r["status"] == "evaluated"), key=lambda r: r["crossing_time_s"])
    last_left: dict = {}                  # (vehicle, region) -> accuracy of the state that left it
    out = []
    for r in rows:
        cache = last_left.get((r["vehicle"], r["destination_region"]))
        diag = r["diag_server"]
        item = {"return": cache is not None, "times": {}}
        for t in TIMES:
            if t == "0":
                own, srv = supported(r["destination_arrival"]), supported(diag["departure"]["dst"])
            else:
                h = r.get(f"h{t}", {})
                if h.get("censored", True) or not h["still_in_destination"] or f"h{t}" not in diag:
                    continue
                own, srv = supported(h["destination_after"]), supported(diag[f"h{t}"]["dst"])
            cands = {"own": own, "server": srv}
            if cache is not None:
                cands["cache"] = cache
            item["times"][t] = {"own": own, "server": srv,
                                "R_cache": cache if cache is not None else own,
                                "R_ant": cache if cache is not None else srv,
                                "best": max(cands.values())}
        out.append(item)
        last_left[(r["vehicle"], r["source_region"])] = supported(r["source_before"])
    return out


def block_means(items: list[dict], subset: str = "all") -> dict:
    """Mean headroom (rule - own) and mean levels per time over crossings of one block."""
    pick = [i for i in items if subset == "all" or (subset == "returns") == i["return"]]
    result = {}
    for t in TIMES:
        vals = [i["times"][t] for i in pick if t in i["times"]]
        if not vals:
            continue
        result[t] = {"n": len(vals),
                     "level": {k: float(np.mean([v[k] for v in vals])) for k in RULES},
                     "headroom": {k: float(np.mean([v[k] - v["own"] for v in vals])) for k in RULES if k != "own"}}
    return result


def _ci(values: list[float]) -> dict:
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    if len(values) < 2:
        return {"mean": mean, "ci95": None, "n": len(values)}
    half = float(stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values)))
    return {"mean": mean, "ci95": [mean - half, mean + half], "n": len(values)}


def summarize(per_assignment: dict, assignments: tuple, subset: str) -> dict:
    """Assignment-level (seed-averaged) headroom, then mean and t-interval over assignments."""
    out = {}
    for t in TIMES + ("gate",):
        times = GATE_TIMES if t == "gate" else (t,)
        rows = defaultdict(list)
        for a in assignments:
            blocks = per_assignment[a][subset]
            for rule in RULES[1:]:
                vals = [np.mean([b[tt]["headroom"][rule] for tt in times]) for b in blocks
                        if all(tt in b for tt in times)]
                if vals:
                    rows[rule].append(float(np.mean(vals)))
        out[t] = {rule: _ci(v) for rule, v in rows.items()}
    if "gate" in out and "R_ant" in out["gate"] and "R_cache" in out["gate"]:
        out["gate"]["anticipation_over_cache"] = _ci(
            [a - c for a, c in zip(_assignment_values(per_assignment, assignments, subset, "R_ant"),
                                   _assignment_values(per_assignment, assignments, subset, "R_cache"))])
    return out


def _assignment_values(per_assignment, assignments, subset, rule) -> list[float]:
    return [float(np.mean([np.mean([b[t]["headroom"][rule] for t in GATE_TIMES])
                           for b in per_assignment[a][subset] if all(t in b for t in GATE_TIMES)]))
            for a in assignments]


def gate(day_night: dict) -> str:
    h_ant = day_night["gate"]["R_ant"]["mean"]
    extra = day_night["gate"]["anticipation_over_cache"]["mean"]
    if h_ant < 1.0:
        return "NO-GO"
    if h_ant >= 2.0 and extra >= 1.0:
        return "GO"
    return "GREY"


def analyze(root: Path) -> dict:
    per_assignment = {}
    for group in GROUPS.values():
        for a in group:
            per_assignment[a] = {"all": [], "returns": [], "first": []}
            for seed in SEEDS:
                path = root / f"runs_{RUN_TAG}" / a / f"seed{seed}" / CONFIGURATION / "transitions.jsonl"
                if not path.is_file():
                    raise FileNotFoundError(path)
                items = crossing_candidates([json.loads(line) for line in path.open()])
                for subset in ("all", "returns", "first"):
                    per_assignment[a][subset].append(block_means(items, subset))
    result = {"protocol": "docs/protocols/headroom_check.md", "metric": "supported macro, pp, validation pools",
              "groups": {}, "per_assignment": per_assignment}
    for name, assignments in GROUPS.items():
        result["groups"][name] = {subset: summarize(per_assignment, assignments, subset)
                                  for subset in ("all", "returns", "first")}
    result["gate"] = gate(result["groups"]["day-night"]["all"])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config, source = load_main_config(Path(CONFIG))
    result = analyze(input_path(source, config["output_dir"]))
    save_json(args.out, result)
    dn = result["groups"]["day-night"]["all"]["gate"]
    print(f"GATE: {result['gate']}  H(R_ant)={dn['R_ant']['mean']:.2f}  "
          f"H(R_cache)={dn['R_cache']['mean']:.2f}  anticipation-cache={dn['anticipation_over_cache']['mean']:.2f}  "
          f"best={dn['best']['mean']:.2f}")


if __name__ == "__main__":
    main()
