"""Work 4 path A, step A0: what is Flash's advantage after CARAVAN's alarm made of?
(docs/protocols/work4_a0.md). Offline on the work 3 P4 logs, CPU only, run once.

    python -m vehicular.work4_a0 --out artifacts/work4/a0

For every block, level (S1, S2) and region g, with T_C(g) = CARAVAN's first alarm at or after the region's
exposure (as step 0):
  time profile   contribution (pp of the whole-run gap, as step 0) of Flash - CARAVAN vehicle rows after T_C,
                 by minutes since T_C: [0, 2.5) mitigation, [2.5, 3.5) validation, [3.5, 10), [10, 20), [20, end)
  regional model published-model macro on the region's evaluation subset (region's current rule), per
                 policy (CARAVAN, Flash, frozen, oracle), mean over the same bins
  personal part  vehicle rows minus the published model, per policy and bin (what local training adds)
  ageing         CARAVAN's published-model macro at 3.5-10 min vs >= 20 min after T_C, per region
  episodes       CARAVAN episodes and kept adaptations at or after T_C, per region
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .work4_step0 import END, ORIGIN, ONSETS, REGIONS, P4, first_after, mean_ci, subsets

BINS = [(0, 15, "mitigation"), (15, 21, "validation"), (21, 60, "3.5-10min"), (60, 120, "10-20min"),
        (120, END, "20min+")]
POLICIES = {"caravan": "p4_trig_D1c_val", "flash": "p4_flash", "frozen": "p4_frozen", "oracle": "p4_oracle"}


def load(ds, block, change, policy):
    layout, traffic, assignment, seed = block
    d = ds.root / f"{layout}_t{traffic}_{change}" / "runs" / assignment / f"seed{seed}" / POLICIES[policy]
    return (dict(np.load(d / "p3" / "vehicle_eval.npz")), dict(np.load(d / "p3" / "server_eval.npz")),
            json.loads((d / "manifest.json").read_text()), d)


def exposure_and_alarm(run_path: Path, manifest: dict, regions) -> dict:
    vr = np.load(run_path / "detection" / "vehicle_rounds.npz")
    rnd, reg, conv = vr["round"].astype(int), vr["region"].astype(int), vr["converted"].astype(bool)
    out = {}
    for gi, g in enumerate(regions):
        sel = conv & (reg == gi)
        e = int(rnd[sel].min()) if sel.any() else END
        out[g] = (e, first_after(list(manifest["policy"]["alarms"].get(g, [])), e))
    return out


def analyse_block(ds, block, change) -> dict:
    layout = block[0]
    regions = REGIONS[layout]
    data = {p: load(ds, block, change, p) for p in POLICIES}
    vc = data["caravan"][0]
    for p in ("flash", "frozen", "oracle"):
        assert np.array_equal(vc["round"], data[p][0]["round"]) and np.array_equal(vc["vehicle"], data[p][0]["vehicle"])
    times = exposure_and_alarm(data["caravan"][3], data["caravan"][2], regions)
    w = vc["round"] >= 180
    n = int(w.sum())
    rnd, reg = vc["round"], vc["region"].astype(int)
    diff = data["flash"][0]["macro"] - vc["macro"]
    out = {"profile": {}, "server": {}, "personal": {}, "ageing": {}, "episodes": {}}
    for gi, g in enumerate(regions):
        role = "origin" if g == ORIGIN[layout] else "reached"
        e, tc = times[g]
        if tc >= END:
            continue
        for lo, hi, name in BINS:
            sel = w & (reg == gi) & (rnd >= tc + lo) & (rnd < tc + hi)
            key = f"{role}|{name}"
            out["profile"][key] = out["profile"].get(key, 0.0) + 100 * float(diff[sel].sum()) / n
            for p, (ve, se, _, _) in data.items():
                ss = (se["region"].astype(int) == gi) & (se["round"] >= tc + lo) & (se["round"] < tc + hi)
                vs = w & (reg == gi) & (rnd >= tc + lo) & (rnd < tc + hi)
                if ss.any():
                    out["server"].setdefault(f"{role}|{name}|{p}", []).append(100 * float(se["macro"][ss].mean()))
                    if vs.any():
                        out["personal"].setdefault(f"{role}|{name}|{p}", []).append(
                            100 * float(ve["macro"][vs].mean() - se["macro"][ss].mean()))
        se = data["caravan"][1]
        early = (se["region"].astype(int) == gi) & (se["round"] >= tc + 21) & (se["round"] < tc + 60)
        late = (se["region"].astype(int) == gi) & (se["round"] >= tc + 120)
        if early.any() and late.any():
            out["ageing"].setdefault(role, []).append(100 * float(se["macro"][late].mean() - se["macro"][early].mean()))
        m = data["caravan"][2]["policy"]
        eps = [r for r in m["episodes"].get(g, []) if r >= tc]
        kept = [d["round"] for d in m.get("validation", {}).get(g, []) if d["keep"] and d["round"] >= tc]
        out["episodes"][g] = {"role": role, "episodes_after_alarm": len(eps), "kept_after_alarm": len(kept),
                              "alarm_minus_onset_min": (tc - ONSETS[layout][g]) / 6}
    out["profile"]["total_gap"] = 100 * float(diff[w].sum()) / n
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    ds = P4()
    res = {"protocol": "docs/protocols/work4_a0.md"}
    for change in ("S2", "S1"):
        blocks = [analyse_block(ds, b, change) for b in ds.blocks]
        lv = {}
        for name, idx in subsets(ds).items():
            sel = [blocks[i] for i in idx]
            keys = sorted({k for b in sel for k in b["profile"]})
            lv[name] = {
                "profile_pp": {k: mean_ci([b["profile"].get(k, 0.0) for b in sel]) for k in keys},
                "server_macro_pp": {k: float(np.mean([x for b in sel for x in b["server"].get(k, [])]))
                                    for k in sorted({k for b in sel for k in b["server"]})},
                "personal_minus_server_pp": {k: float(np.mean([x for b in sel for x in b["personal"].get(k, [])]))
                                             for k in sorted({k for b in sel for k in b["personal"]})},
                "ageing_caravan_server_pp": {r: mean_ci([x for b in sel for x in b["ageing"].get(r, [])])
                                             for r in ("origin", "reached")},
                "episodes": {r: {k: float(np.mean([e[k] for b in sel for e in b["episodes"].values() if e["role"] == r]))
                                 for k in ("episodes_after_alarm", "kept_after_alarm")} for r in ("origin", "reached")}}
        res[change] = lv
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "a0_analysis.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res["S2"]["all"]["profile_pp"], indent=1, default=float))


if __name__ == "__main__":
    main()
