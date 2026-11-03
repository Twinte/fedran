"""Work 4 A1 confirmation (docs/protocols/work4_a1c.md): does adapting for as long as the drift spreads
(CARAVAN-A = CARAVAN + trend rule + re-adaptation) close the gap to continuous adaptation, safely and cheaply,
and beyond DareFL? Run once after all confirmation runs.

    python -m vehicular.work4_a1c_analysis --out artifacts/work4/a1c/a1c_analysis.json

Run directories: artifacts/work4/a1c/{layout}_t{traffic}_{change}/runs/{assignment}/seed{s}/{policy}.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path("artifacts/work4/a1c")
BLOCKS = ([("districts", t, a, s) for t in (42, 43, 44) for a in ("dA", "dB") for s in (3, 4)]
          + [("road", 44, a, s) for a in ("cDay_rNight", "cNight_rDay") for s in (4, 5, 6)])
CHANGES = ("nochange", "S1", "S2")
POLICIES = ("a1c_frozen", "a1c_flash", "a1c_caravan", "a1c_caravan_a", "a1c_trend", "a1c_fixed60", "a1c_fixed120",
            "a1c_darefl", "a1c_ddm_a", "a1c_d1c_conv")
REGIONS = {"districts": ("D0", "D1", "D2", "D3"), "road": ("city street", "residential")}
BURN_IN = 180
MARGIN_PP = 0.5                   # C1: no-change cost of CARAVAN-A against CARAVAN
GAP_SHARE = 0.5                   # C2: share of the S2 gap Flash - CARAVAN that CARAVAN-A must close
UPLOAD_RATIO = 0.10               # C3: uploads of CARAVAN-A at most 10 % of Flash's at S2
T975 = {5: 2.570582, 11: 2.200985, 17: 2.109816}


def run_dir(block, change, policy) -> Path:
    layout, traffic, assignment, seed = block
    return ROOT / f"{layout}_t{traffic}_{change}" / "runs" / assignment / f"seed{seed}" / policy


def outcome(block, change, policy) -> dict:
    d = run_dir(block, change, policy)
    m = json.loads((d / "manifest.json").read_text())
    e = dict(np.load(d / "p3" / "vehicle_eval.npz"))
    w = e["round"] >= BURN_IN
    regions = REGIONS[block[0]]
    pol = m["policy"]
    a1 = pol.get("a1", {})
    return {"acc": 100 * float(e["macro"][w].mean()),
            "acc_region": {g: 100 * float(e["macro"][w & (e["region"].astype(int) == k)].mean()) for k, g in enumerate(regions)},
            "uploads": int(m["log"]["uploads_ok"]),
            "episodes": sum(len(v) for v in pol.get("episodes", {}).values()),
            "extensions": sum(1 for v in a1.get("chunks", {}).values() for c in v if c["extend"]),
            "readapts": sum(len(v) for v in a1.get("readapts", {}).values()),
            "rollbacks": int(m["log"].get("rollbacks", 0))}


def paired(d) -> dict:
    d = np.asarray(d, float)
    half = T975[len(d) - 1] * d.std(ddof=1) / np.sqrt(len(d))
    return {"mean": float(d.mean()), "ci95": [float(d.mean() - half), float(d.mean() + half)], "n": len(d),
            "positive": int((d > 0).sum())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    res = {(ch, p): [outcome(b, ch, p) for b in BLOCKS] for ch in CHANGES for p in POLICIES}
    sets = {"all": list(range(len(BLOCKS))),
            "districts": [i for i, b in enumerate(BLOCKS) if b[0] == "districts"],
            "road": [i for i, b in enumerate(BLOCKS) if b[0] == "road"]}
    out = {"protocol": "docs/protocols/work4_a1c.md", "blocks": ["|".join(map(str, b)) for b in BLOCKS],
           "levels": {}, "contrasts": {}, "regions": {}}
    for name, idx in sets.items():
        acc = lambda ch, p: np.array([res[(ch, p)][i]["acc"] for i in idx])
        ups = lambda ch, p: float(np.sum([res[(ch, p)][i]["uploads"] for i in idx]))
        out["levels"][name] = {f"{ch}|{p}": {k: float(np.mean([res[(ch, p)][i][k] for i in idx]))
                                             for k in ("acc", "uploads", "episodes", "extensions", "readapts", "rollbacks")}
                               for ch in CHANGES for p in POLICIES}
        con = {}
        for ch in CHANGES:
            c = {f"{p[4:]}_vs_caravan": paired(acc(ch, p) - acc(ch, "a1c_caravan")) for p in POLICIES if p != "a1c_caravan"}
            c.update({f"{p[4:]}_vs_flash": paired(acc(ch, p) - acc(ch, "a1c_flash")) for p in POLICIES if p != "a1c_flash"})
            c["caravan_a_vs_darefl"] = paired(acc(ch, "a1c_caravan_a") - acc(ch, "a1c_darefl"))
            c["caravan_a_vs_trend"] = paired(acc(ch, "a1c_caravan_a") - acc(ch, "a1c_trend"))     # value of re-adaptation
            # 2 x 2 attribution: detector (D1c + validation vs DDM) x duration package (ours vs DareFL's)
            c["detector_effect_ours_package"] = paired(acc(ch, "a1c_caravan_a") - acc(ch, "a1c_ddm_a"))
            c["detector_effect_darefl_package"] = paired(acc(ch, "a1c_d1c_conv") - acc(ch, "a1c_darefl"))
            c["package_effect_d1c"] = paired(acc(ch, "a1c_caravan_a") - acc(ch, "a1c_d1c_conv"))
            c["package_effect_ddm"] = paired(acc(ch, "a1c_ddm_a") - acc(ch, "a1c_darefl"))
            gap = acc(ch, "a1c_flash") - acc(ch, "a1c_caravan")
            gain = acc(ch, "a1c_caravan_a") - acc(ch, "a1c_caravan")
            c["share_of_gap"] = float(gain.sum() / gap.sum()) if gap.sum() > 0 else None
            c["half_gap_margin"] = paired(gain - GAP_SHARE * gap)
            for p in POLICIES:
                c[f"upload_ratio_{p[4:]}_over_flash"] = ups(ch, p) / max(1.0, ups(ch, "a1c_flash"))
            con[ch] = c
        # combined objective (the DareFL comparison and the patience choice): mean of S2 and no change per block
        both = lambda p: (acc("S2", p) + acc("nochange", p)) / 2
        con["combined"] = {"caravan_a_vs_darefl": paired(both("a1c_caravan_a") - both("a1c_darefl")),
                           "caravan_a_vs_flash": paired(both("a1c_caravan_a") - both("a1c_flash")),
                           "caravan_a_vs_caravan": paired(both("a1c_caravan_a") - both("a1c_caravan"))}
        out["contrasts"][name] = con
    for ch in CHANGES:
        rows = []
        for i, b in enumerate(BLOCKS):
            for g in REGIONS[b[0]]:
                rows.append({"block": "|".join(map(str, b)), "region": g,
                             **{f"{p[4:]}_vs_caravan_pp": res[(ch, p)][i]["acc_region"][g] - res[(ch, "a1c_caravan")][i]["acc_region"][g]
                                for p in POLICIES if p != "a1c_caravan"}})
        out["regions"][ch] = rows
    a = out["contrasts"]["all"]
    crit = {"C1_safe": a["nochange"]["caravan_a_vs_caravan"]["ci95"][0] > -MARGIN_PP,
            "C2_closes_half_gap": a["S2"]["half_gap_margin"]["ci95"][0] > 0,
            "C3_cheap": a["S2"]["upload_ratio_caravan_a_over_flash"] <= UPLOAD_RATIO,
            "C4_beyond_darefl": a["combined"]["caravan_a_vs_darefl"]["ci95"][0] > 0}
    core = crit["C1_safe"] and crit["C2_closes_half_gap"] and crit["C3_cheap"]
    if core and crit["C4_beyond_darefl"]:
        verdict = "CONFIRMED, BEYOND DAREFL: closes at least half the gap to Flash, safe, cheap, and better than DareFL"
    elif core:
        verdict = "CONFIRMED, NOT BEYOND DAREFL: closes at least half the gap, safe and cheap, but not shown better than DareFL"
    elif crit["C2_closes_half_gap"] and not crit["C1_safe"]:
        verdict = "CLOSES THE GAP, NOT SAFE: the no-change cost exceeds the margin"
    elif not crit["C2_closes_half_gap"]:
        verdict = "DOES NOT CLOSE HALF THE GAP"
    else:
        verdict = "OTHER: " + ", ".join(k for k, v in crit.items() if v) + " met"
    out["verdict"] = {"set": "all", "criteria": crit, "margin_pp": MARGIN_PP, "gap_share": GAP_SHARE,
                      "upload_ratio": UPLOAD_RATIO, "verdict": verdict}
    out["runs"] = {f"{ch}|{p}": res[(ch, p)] for ch in CHANGES for p in POLICIES}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({"verdict": out["verdict"], "S2": {k: v for k, v in a["S2"].items() if "vs_caravan" in k}},
                     indent=1, default=float))


if __name__ == "__main__":
    main()
