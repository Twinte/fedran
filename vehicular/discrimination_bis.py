"""Work 3 P1/P2-bis analysis: original and context-aware detectors, graded concept change, fresh
replicates (docs/protocols/work3_p12bis.md). Run once after all P1/P2-bis runs.

    python -m vehicular.discrimination_bis --out artifacts/work3/p12bis/p12bis_analysis.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import detectors as D
from . import detectors_ctx as C
from .discrimination_analysis import CONVERTED_SHARE, DETECT_WINDOW, FA_BUDGET, ROUND_S, T0

ROOT = Path("artifacts/work3/p12bis")
REPLICATES = [("t42", 4), ("t42", 5), ("t42", 6), ("t43", 1), ("t43", 2), ("t43", 3)]
BACKGROUNDS = {"B0": ("cDay_rNight", "unchanged_full_nominal"), "B1": ("cDay_rDay", "full_nominal"),
               "B2a": ("cDay_rNight", "full_nominal"), "B2b": ("cNight_rDay", "full_nominal")}
CHANGE_BACKGROUNDS = ("B1", "B2a", "B2b")
STRENGTHS = ("S1", "S2", "S3")
ORIGINAL = list(D.DETECTORS)
CONTEXT = list(C.DETECTORS_CTX)
GATE = {"problem_inflation": 3.0, "remedy_inflation": 1.5, "remedy_detection": 0.80}
STRENGTH_ROUNDS = 6                    # published-model accuracy before vs after the onset (RSU set)


def run_dir(traffic: str, kind: str, background: str, seed: int) -> Path:
    assignment, cfg = BACKGROUNDS[background]
    return ROOT / f"{traffic}_{kind}" / "runs_p12bis" / assignment / f"seed{seed}" / cfg


def load(kind: str, background: str) -> list[D.RunLog]:
    return [D.RunLog(run_dir(t, kind, background, s)) for t, s in REPLICATES]


def prepare(log: D.RunLog) -> dict:
    return {"orig": D.detector_alarms(log), "ctx": C.prepare_ctx(log)}


def alarms(log: D.RunLog, prep: dict, det: str, tau: float) -> dict[str, list[int]]:
    if det in CONTEXT:
        return C.alarms_ctx(log, prep["ctx"], det, tau)
    return D.alarms_at(log, prep["orig"], det, tau)


def region_hours(log: D.RunLog) -> float:
    return len(D.REGIONS) * (log.rounds - D.BURN_IN) * ROUND_S / 3600


def grid(det: str, preps_b0: list[dict]) -> list[float]:
    if det in ("D1_fedalert", "D1c_fedalert"):
        return [round(x, 3) for x in np.linspace(0.02, 1.0, 50)]
    if det == "D2_rsu_ph":
        return [float(x) for x in np.geomspace(1e-3, 50, 60)]
    stats = [p["ctx"]["stats"][det] if det in CONTEXT else p["orig"]["stats"][det] for p in preps_b0]
    vals = np.concatenate([np.concatenate([s[r][D.BURN_IN:] for r in D.REGIONS]) for s in stats])
    vals = vals[~np.isnan(vals)]
    if not len(vals):
        return [np.inf]
    return sorted(set(float(x) for x in np.quantile(vals, np.linspace(0.5, 1.0, 101)))) + [float(vals.max()) + 1e-9]


def false_alarms(logs, preps, det, tau) -> float:
    n = sum(len(a) for log, p in zip(logs, preps) for a in alarms(log, p, det, tau).values())
    return n / sum(region_hours(log) for log in logs)


def targets(log: D.RunLog) -> dict[str, int]:
    onset = log.meta["concept_change"]["onset_s"]
    vr, out = log.vr, {}
    for region in D.REGIONS:
        t = int((float(onset[region]) - T0) / ROUND_S)
        m = vr["region"] == (region == "residential")
        for r in range(D.BURN_IN, t):
            sel = m & (vr["round"] == r)
            if sel.sum() >= 5 and vr["converted"][sel].mean() >= CONVERTED_SHARE:
                t = r
                break
        out[region] = t
    return out


def detection(logs, preps, det, tau) -> dict:
    hits, delays, early = 0, [], 0
    for log, p in zip(logs, preps):
        tg, al = targets(log), alarms(log, p, det, tau)
        for region in D.REGIONS:
            after = [r for r in al[region] if tg[region] <= r <= tg[region] + DETECT_WINDOW]
            early += sum(1 for r in al[region] if r < tg[region])
            if after:
                hits += 1
                delays.append((after[0] - tg[region]) * ROUND_S)
    return {"rate": hits / (len(logs) * len(D.REGIONS)), "n": len(logs) * len(D.REGIONS),
            "median_delay_s": float(np.median(delays)) if delays else None, "alarms_before_target": early}


def measured_strength(logs: list[D.RunLog]) -> dict:
    """Accuracy drop (pp) of each region's published model on its RSU set across the onset, where
    the set is relabelled: mean over STRENGTH_ROUNDS rounds before minus after."""
    out = {region: [] for region in D.REGIONS}
    for log in logs:
        onset = log.meta["concept_change"]["onset_s"]
        for region in D.REGIONS:
            t = int((float(onset[region]) - T0) / ROUND_S)
            m = log.rsu["residential"] == (region == "residential")
            rounds, acc = log.rsu["round"][m], log.rsu["accuracy"][m]
            before = acc[(rounds >= t - STRENGTH_ROUNDS) & (rounds < t)]
            after = acc[(rounds >= t) & (rounds < t + STRENGTH_ROUNDS)]
            out[region].append(100 * float(before.mean() - after.mean()))
    return {region: {"mean_pp": float(np.mean(v)), "values_pp": v} for region, v in out.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    nochange = {b: load("nochange", b) for b in BACKGROUNDS}
    change = {(s, b): load(s, b) for s in STRENGTHS for b in CHANGE_BACKGROUNDS}
    prep_n = {b: [prepare(log) for log in logs] for b, logs in nochange.items()}
    prep_c = {k: [prepare(log) for log in logs] for k, logs in change.items()}
    eps = 1.0 / sum(region_hours(log) for log in nochange["B0"])
    result = {"protocol": "docs/protocols/work3_p12bis.md", "replicates": REPLICATES, "epsilon": eps,
              "strength": {s: {b: measured_strength(change[(s, b)]) for b in CHANGE_BACKGROUNDS} for s in STRENGTHS},
              "detectors": {}}
    for det in ORIGINAL + CONTEXT:
        taus = grid(det, prep_n["B0"])
        tau = next((t for t in taus if false_alarms(nochange["B0"], prep_n["B0"], det, t) <= FA_BUDGET), taus[-1])
        settings = [("calibrated", tau)] + ([("native", D.NATIVE[det])] if det in D.NATIVE else []) \
            + ([("native", 0.10)] if det == "D1c_fedalert" else [])
        entry = {"tau": tau, "fa_per_region_hour": {}, "inflation": {}, "detection": {}}
        for name, t in settings:
            fa = {b: false_alarms(nochange[b], prep_n[b], det, t) for b in BACKGROUNDS}
            entry["fa_per_region_hour"][name] = fa
            entry["inflation"][name] = {b: (fa[b] + eps) / (fa["B0"] + eps) for b in BACKGROUNDS}
            entry["detection"][name] = {s: {b: detection(change[(s, b)], prep_c[(s, b)], det, t)
                                            for b in CHANGE_BACKGROUNDS} for s in STRENGTHS}
        result["detectors"][det] = entry
        print(det, "done", flush=True)
    cal = result["detectors"]
    b2_infl = {d: (cal[d]["inflation"]["calibrated"]["B2a"] + cal[d]["inflation"]["calibrated"]["B2b"]) / 2
               for d in ORIGINAL + CONTEXT}
    b2_det = {d: {s: (cal[d]["detection"]["calibrated"][s]["B2a"]["rate"]
                      + cal[d]["detection"]["calibrated"][s]["B2b"]["rate"]) / 2 for s in STRENGTHS}
              for d in ORIGINAL + CONTEXT}
    problem = [d for d in ("D1_fedalert", "D2_rsu_ph", "D3_magnitude") if b2_infl[d] >= GATE["problem_inflation"]]
    lowest = {}
    for d in CONTEXT:
        ok = [s for s in STRENGTHS if b2_infl[d] <= GATE["remedy_inflation"] and b2_det[d][s] >= GATE["remedy_detection"]]
        lowest[d] = ok[0] if ok else None
    reached = [lowest[d] for d in CONTEXT if lowest[d]]
    best = min(reached, key=STRENGTHS.index) if reached else None
    verdict = {"S1": "GO-STRONG: a context-aware detector separates real changes of the size of location drift",
               "S2": "GO: a context-aware detector separates real changes larger than location drift",
               "S3": "PARTIAL: context-aware detectors separate only gross real changes",
               None: "NO REMEDY: no context-aware detector reaches the detection target at the inflation limit"}[best]
    result["gate_G1bis"] = {"b2_inflation": b2_infl, "b2_detection": b2_det, "problem_replicated": problem,
                            "lowest_strength_detected": lowest, "thresholds": GATE, "verdict": verdict}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, default=float))
    print(json.dumps(result["gate_G1bis"], indent=1, default=float))


if __name__ == "__main__":
    main()
