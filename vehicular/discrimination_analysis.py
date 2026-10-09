"""Work 3 P1/P2 analysis: false alarms under mobility and detection of an injected concept change
(docs/protocols/work3_p12.md). Run once after all P1/P2 runs.

    python -m vehicular.discrimination_analysis --out artifacts/work3/p12/p12_analysis.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .detectors import (BURN_IN, DETECTORS, NATIVE, REGIONS, RunLog, alarms_at, detector_alarms)

BACKGROUNDS = {"B0": ("cDay_rNight", "unchanged_full_nominal"), "B1": ("cDay_rDay", "full_nominal"),
               "B2a": ("cDay_rNight", "full_nominal"), "B2b": ("cNight_rDay", "full_nominal")}
SEEDS, TAG, ROUND_S, T0 = (1, 2, 3), "p12", 10.0, 25200.0
ROOTS = {"nochange": Path("artifacts/work3/p12/runs_p12"), "change": Path("artifacts/work3/p12_change/runs_p12")}
FA_BUDGET = 0.5                      # alarms per region-hour on B0 without change
DETECT_WINDOW = 120                  # rounds (20 min) after the target
CONVERTED_SHARE = 0.10
GATE = {"problem_inflation": 3.0, "remedy_inflation": 1.5, "remedy_detection": 0.80}


def region_hours(log: RunLog) -> float:
    return len(REGIONS) * (log.rounds - BURN_IN) * ROUND_S / 3600


def targets(log: RunLog) -> dict[str, int]:
    """First round at which the region's population is splitting: onset or >= 10 % converted."""
    onset = log.meta["concept_change"]["onset_s"]
    vr, out = log.vr, {}
    for region in REGIONS:
        t = int((float(onset[region]) - T0) / ROUND_S)
        m = vr["region"] == (region == "residential")
        for r in range(BURN_IN, t):
            sel = m & (vr["round"] == r)
            if sel.sum() >= 5 and vr["converted"][sel].mean() >= CONVERTED_SHARE:
                t = r
                break
        out[region] = t
    return out


def grid(detector: str, prepared_b0: list[dict]) -> list[float]:
    if detector == "D1_fedalert":
        return [round(x, 3) for x in np.linspace(0.02, 1.0, 50)]
    if detector == "D2_rsu_ph":
        return [float(x) for x in np.geomspace(1e-3, 50, 60)]
    vals = np.concatenate([np.concatenate([p["stats"][detector][r][BURN_IN:] for r in REGIONS]) for p in prepared_b0])
    vals = vals[~np.isnan(vals)]
    return sorted(set(float(x) for x in np.quantile(vals, np.linspace(0.5, 1.0, 101)))) + [float(vals.max()) + 1e-9] if len(vals) else [np.inf]


def false_alarms(logs, preps, detector, tau) -> float:
    n = sum(len(a) for log, p in zip(logs, preps) for a in alarms_at(log, p, detector, tau).values())
    return n / sum(region_hours(log) for log in logs)


def detection(logs, preps, detector, tau) -> dict:
    hits, delays, early = 0, [], 0
    for log, p in zip(logs, preps):
        tg = targets(log)
        al = alarms_at(log, p, detector, tau)
        for region in REGIONS:
            after = [r for r in al[region] if tg[region] <= r <= tg[region] + DETECT_WINDOW]
            early += sum(1 for r in al[region] if r < tg[region])
            if after:
                hits += 1
                delays.append((after[0] - tg[region]) * ROUND_S)
    n = len(logs) * len(REGIONS)
    return {"rate": hits / n, "n": n, "median_delay_s": float(np.median(delays)) if delays else None,
            "alarms_before_target": early}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    runs = {(kind, b): [RunLog(ROOTS[kind] / a / f"seed{s}" / cfg) for s in SEEDS]
            for kind in ROOTS for b, (a, cfg) in BACKGROUNDS.items()}
    preps = {k: [detector_alarms(log) for log in logs] for k, logs in runs.items()}
    result = {"protocol": "docs/protocols/work3_p12.md", "detectors": {}}
    eps = 1.0 / sum(region_hours(log) for log in runs[("nochange", "B0")])
    for det in DETECTORS:
        b0_logs, b0_p = runs[("nochange", "B0")], preps[("nochange", "B0")]
        taus = grid(det, b0_p)
        tau = next((t for t in taus if false_alarms(b0_logs, b0_p, det, t) <= FA_BUDGET), taus[-1])
        entry = {"tau": tau, "fa_per_region_hour": {}, "inflation": {}, "detection": {}}
        settings = [("calibrated", tau)] + ([("native", NATIVE[det])] if det in NATIVE else [])
        for name, t in settings:
            fa = {b: false_alarms(runs[("nochange", b)], preps[("nochange", b)], det, t) for b in BACKGROUNDS}
            entry["fa_per_region_hour"][name] = fa
            entry["inflation"][name] = {b: (fa[b] + eps) / (fa["B0"] + eps) for b in BACKGROUNDS}
            entry["detection"][name] = {b: detection(runs[("change", b)], preps[("change", b)], det, t) for b in BACKGROUNDS}
        result["detectors"][det] = entry
    cal = {d: result["detectors"][d] for d in DETECTORS}
    b2_infl = {d: (cal[d]["inflation"]["calibrated"]["B2a"] + cal[d]["inflation"]["calibrated"]["B2b"]) / 2 for d in DETECTORS}
    b2_det = {d: (cal[d]["detection"]["calibrated"]["B2a"]["rate"] + cal[d]["detection"]["calibrated"]["B2b"]["rate"]) / 2
              for d in DETECTORS}
    problem = [d for d in ("D1_fedalert", "D2_rsu_ph", "D3_magnitude") if b2_infl[d] >= GATE["problem_inflation"]]
    remedy = [d for d in ("D4_v2v", "D5_v2v_located") if b2_infl[d] <= GATE["remedy_inflation"]
              and b2_det[d] >= GATE["remedy_detection"]]
    if not problem:
        verdict = "NO PROBLEM: location drift does not inflate standard detectors; short negative section, pivot (plan §5)"
    elif not remedy:
        verdict = "PROBLEM, NO REMEDY: V2V statistics also inflate or miss; report and redesign before P3"
    else:
        verdict = "GO: problem exists and a V2V statistic remedies it; proceed to P3"
    result["gate_G1"] = {"b2_inflation": b2_infl, "b2_detection": b2_det, "problem": problem, "remedy": remedy,
                         "thresholds": GATE, "verdict": verdict}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, default=float))
    print(json.dumps(result["gate_G1"], indent=1, default=float))


if __name__ == "__main__":
    main()
