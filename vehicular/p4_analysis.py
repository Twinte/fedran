"""Work 3 P4 analysis: does validated adaptation (CARAVAN) remove the cost of false adaptation across
regions? (docs/protocols/work3_p4.md). Run once after all P4 runs.

    python -m vehicular.p4_analysis --out artifacts/work3/p4/p4_analysis.json

Run directories: artifacts/work3/p4/{layout}_t{traffic}_{change}/runs/{assignment}/seed{s}/{policy}, with
layout "districts" (assignments dA, dB; traffic 42-44; seeds 1-2) or "road" (B2a, B2b; traffic 44; seeds 1-3).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path("artifacts/work3/p4")
BLOCKS = ([("districts", t, a, s) for t in (42, 43, 44) for a in ("dA", "dB") for s in (1, 2)]
          + [("road", 44, a, s) for a in ("cDay_rNight", "cNight_rDay") for s in (1, 2, 3)])
CHANGES = ("nochange", "S1", "S2")
POLICIES = ("p4_frozen", "p4_flash", "p4_trig_D1", "p4_trig_D1c", "p4_trig_D1c_val", "p4_trig_D1_val",
            "p4_trig_D2", "p4_trig_D8", "p4_oracle")
REGIONS = {"districts": ("D0", "D1", "D2", "D3"), "road": ("city street", "residential")}
ONSETS = {"districts": {"D3": 360, "D2": 420, "D1": 480, "D0": 540}, "road": {"city street": 360, "residential": 480}}
BURN_IN, FIRST_ONSET = 180, 360
MARGIN_PP = 0.5                 # C1 (safe) and C4 (non-inferior to DDM)
UPLOAD_RATIO = 0.10             # C5: CARAVAN uploads at most 10 % of Flash's at S2
T975 = {5: 2.570582, 11: 2.200985, 17: 2.109816}    # Student t 0.975 quantiles by df (no scipy on the host)


def run_dir(block: tuple, change: str, policy: str) -> Path:
    layout, traffic, assignment, seed = block
    return ROOT / f"{layout}_t{traffic}_{change}" / "runs" / assignment / f"seed{seed}" / policy


def outcomes(block: tuple, change: str, policy: str) -> dict:
    path = run_dir(block, change, policy)
    m = json.loads((path / "manifest.json").read_text())
    e = dict(np.load(path / "p3" / "vehicle_eval.npz"))
    whole, post = e["round"] >= BURN_IN, e["round"] >= FIRST_ONSET
    regions = REGIONS[block[0]]
    code = (lambda g: g == "residential") if block[0] == "road" else (lambda g: regions.index(g))
    per_region = {g: 100 * float(e["macro"][whole & (e["region"] == code(g))].mean()) for g in regions}
    decisions = m["policy"].get("validation", {})
    onset = ONSETS[block[0]]
    rb = {"before_onset": 0, "after_onset": 0, "kept_before_onset": 0, "kept_after_onset": 0}
    for g, ds in decisions.items():
        for d in ds:
            when = "after_onset" if change != "nochange" and d["round"] >= onset[g] else "before_onset"
            rb[("kept_" if d["keep"] else "") + when] += 1
    return {"acc_whole_pp": 100 * float(e["macro"][whole].mean()), "acc_post_pp": 100 * float(e["macro"][post].mean()),
            "acc_region_pp": per_region, "uploads": int(m["log"]["uploads_ok"]),
            "episodes": sum(len(v) for v in m["policy"]["episodes"].values()),
            "rollbacks": int(m["log"].get("rollbacks", 0)), "decisions": rb}


def trained_per_round(block: tuple) -> dict:
    """Mean number of training vehicles per round in each region (frozen, no change; descriptive)."""
    vr = np.load(run_dir(block, "nochange", "p4_frozen") / "detection" / "vehicle_rounds.npz")
    rnd, reg = vr["round"], vr["region"]
    n_rounds = int(rnd.max()) + 1
    regions = REGIONS[block[0]]
    code = (lambda g: g == "residential") if block[0] == "road" else (lambda g: regions.index(g))
    return {g: float((reg == code(g)).sum() / n_rounds) for g in regions}


def paired(a: list[float], b: list[float]) -> dict:
    d = np.array(a) - np.array(b)
    half = T975[len(d) - 1] * d.std(ddof=1) / np.sqrt(len(d))
    return {"mean": float(d.mean()), "ci95": [float(d.mean() - half), float(d.mean() + half)], "n": len(d),
            "positive": int((d > 0).sum())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    res = {(ch, p): [outcomes(b, ch, p) for b in BLOCKS]
           for ch in CHANGES for p in POLICIES if not (ch == "nochange" and p == "p4_oracle")}
    sets = {"all": list(range(len(BLOCKS))),
            "districts": [i for i, b in enumerate(BLOCKS) if b[0] == "districts"],
            "road": [i for i, b in enumerate(BLOCKS) if b[0] == "road"]}
    out = {"protocol": "docs/protocols/work3_p4.md", "blocks": ["|".join(map(str, b)) for b in BLOCKS],
           "levels": {}, "contrasts": {}, "regions": {}}
    for name, idx in sets.items():
        lv = {}
        for (ch, p), rows in res.items():
            sel = [rows[i] for i in idx]
            lv[f"{ch}|{p}"] = {k: float(np.mean([r[k] for r in sel]))
                               for k in ("acc_whole_pp", "acc_post_pp", "uploads", "episodes", "rollbacks")}
            lv[f"{ch}|{p}"]["decisions"] = {k: int(sum(r["decisions"][k] for r in sel)) for k in sel[0]["decisions"]}
        out["levels"][name] = lv
        acc = lambda ch, p: [res[(ch, p)][i]["acc_whole_pp"] for i in idx]
        ups = lambda ch, p: float(np.sum([res[(ch, p)][i]["uploads"] for i in idx]))
        con = {}
        for ch in CHANGES:
            pairs = [("trig_D1c_val", "frozen"), ("trig_D1c", "frozen"), ("trig_D1c_val", "trig_D1c"),
                     ("trig_D1c_val", "trig_D8"), ("trig_D1c_val", "trig_D1"), ("trig_D1_val", "trig_D1"),
                     ("trig_D1_val", "frozen"), ("trig_D1", "frozen"), ("trig_D8", "frozen"), ("trig_D2", "frozen"),
                     ("flash", "frozen"), ("trig_D1c_val", "flash"), ("trig_D1c_val", "trig_D2")]
            if ch != "nochange":
                pairs += [("oracle", "frozen"), ("trig_D1c_val", "oracle")]
            c = {f"{a}_vs_{b}": paired(acc(ch, f"p4_{a}"), acc(ch, f"p4_{b}")) for a, b in pairs}
            for p in ("trig_D1c_val", "trig_D1c", "trig_D8", "trig_D1"):
                c[f"upload_ratio_{p}_over_flash"] = ups(ch, f"p4_{p}") / max(1.0, ups(ch, "p4_flash"))
            con[ch] = c
        out["contrasts"][name] = con
    # descriptive: gain or cost per region against the region's training vehicles per round (dose-response)
    tpr = [trained_per_round(b) for b in BLOCKS]
    for ch in CHANGES:
        rows = []
        for i, b in enumerate(BLOCKS):
            for g in REGIONS[b[0]]:
                rows.append({"block": "|".join(map(str, b)), "region": g, "trained_per_round": tpr[i][g],
                             **{f"{p}_vs_frozen_pp": res[(ch, f"p4_{p}")][i]["acc_region_pp"][g]
                                - res[(ch, "p4_frozen")][i]["acc_region_pp"][g]
                                for p in ("trig_D1c_val", "trig_D1c", "trig_D8", "flash")}})
        out["regions"][ch] = rows
    a, s2, nc = "all", out["contrasts"]["all"]["S2"], out["contrasts"]["all"]["nochange"]
    crit = {"C1_safe": nc["trig_D1c_val_vs_frozen"]["ci95"][0] > -MARGIN_PP,
            "C2_pays": s2["trig_D1c_val_vs_frozen"]["ci95"][0] > 0,
            "C3_validation_helps": nc["trig_D1c_val_vs_trig_D1c"]["ci95"][0] > 0,
            "C4_non_inferior_DDM": s2["trig_D1c_val_vs_trig_D8"]["ci95"][0] > -MARGIN_PP,
            "C5_cheap": s2["upload_ratio_trig_D1c_val_over_flash"] <= UPLOAD_RATIO}
    if not crit["C2_pays"]:
        verdict = "NO BENEFIT: CARAVAN does not beat never adapting under the S2 change"
    elif all(crit.values()):
        verdict = "CARAVAN CONFIRMED: pays at S2, safe without change, validation removes the cost, non-inferior to DDM, cheap"
    elif crit["C1_safe"] and crit["C3_validation_helps"] and crit["C5_cheap"] and not crit["C4_non_inferior_DDM"]:
        verdict = "CONFIRMED, NOT BETTER THAN DDM: pays, safe, validation helps and cheap, but loses more than the margin to DDM at S2"
    elif crit["C3_validation_helps"] and not crit["C1_safe"]:
        verdict = "VALIDATION HELPS, COST REMAINS: pays and validation reduces the no-change cost, but not within the margin"
    elif not crit["C3_validation_helps"]:
        verdict = "VALIDATION DOES NOT HELP: CARAVAN pays at S2, but validation does not reduce the no-change cost"
    else:
        verdict = "OTHER: " + ", ".join(k for k, v in crit.items() if v) + " met"
    out["verdict"] = {"set": a, "criteria": crit, "margin_pp": MARGIN_PP, "upload_ratio": UPLOAD_RATIO, "verdict": verdict}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({"levels": out["levels"]["all"], "verdict": out["verdict"]}, indent=1, default=float))


if __name__ == "__main__":
    main()
