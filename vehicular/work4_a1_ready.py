"""Work 4 A1 readiness (exploratory, validation pools): adaptation after the alarm.

    python -m vehicular.work4_a1_ready --out artifacts/work4/a1/a1_ready.json

Run directories: artifacts/work4/a1/{layout}_ready_{kind}/runs_a1/{assignment}/seed{s}/{configuration}.
Identity check: a1_caravan on districts must reproduce work 3's ready5 CARAVAN runs (p3_trig_D1c_m5_val)
exactly (same server hashes, transitions and evaluation), since the A1 keys are absent from its spec.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path("artifacts/work4/a1")
READY5 = Path("artifacts/work3_live/districts")
BLOCKS = ([("districts", a, s) for a in ("dA", "dB") for s in (1, 2)]
          + [("road", a, 1) for a in ("cDay_rNight", "cNight_rDay")])
CONFIGS = {"districts": ("a1_caravan", "a1_fixed60", "a1_settle", "a1_settle_strict", "a1_settle_long",
                         "a1_settle_readapt", "a1_flash", "a1_frozen"),
           "road": ("a1_caravan", "a1_settle", "a1_settle_strict", "a1_settle_readapt", "a1_flash", "a1_frozen")}
REGIONS = {"districts": ("D0", "D1", "D2", "D3"), "road": ("city street", "residential")}


def run_dir(block, kind, config) -> Path:
    layout, a, s = block
    return ROOT / f"{layout}_ready_{kind}" / "runs_a1" / a / f"seed{s}" / config


def outcome(block, kind, config) -> dict | None:
    d = run_dir(block, kind, config)
    if not (d / "manifest.json").exists():
        return None
    m = json.loads((d / "manifest.json").read_text())
    e = dict(np.load(d / "p3" / "vehicle_eval.npz"))
    w = e["round"] >= 180
    regions = REGIONS[block[0]]
    pol = m["policy"]
    a1 = pol.get("a1", {})
    mit = 0
    for g, eps in pol.get("episodes", {}).items():
        ext = sum(1 for c in a1.get("chunks", {}).get(g, []) if c["extend"])
        mit += len(eps) * a1.get("fixed_rounds", 15) + 15 * ext
    val = pol.get("validation", {})
    return {"acc": 100 * float(e["macro"][w].mean()),
            "acc_region": {g: 100 * float(e["macro"][w & (e["region"].astype(int) == k)].mean())
                           for k, g in enumerate(regions)},
            "uploads": int(m["log"]["uploads_ok"]),
            "episodes": sum(len(v) for v in pol.get("episodes", {}).values()),
            "mitigation_rounds": mit,
            "kept": sum(d_["keep"] for v in val.values() for d_ in v),
            "rolled_back": sum(not d_["keep"] for v in val.values() for d_ in v),
            "readapts": sum(len(v) for v in a1.get("readapts", {}).values()),
            "extensions": sum(1 for v in a1.get("chunks", {}).values() for c in v if c["extend"])}


def identity() -> dict:
    out = {}
    for layout, a, s in BLOCKS:
        if layout != "districts":
            continue
        for kind in ("nochange", "S2"):
            new = run_dir((layout, a, s), kind, "a1_caravan")
            old = READY5 / f"ready_{kind}" / "runs_ready5" / a / f"seed{s}" / "p3_trig_D1c_m5_val"
            if not (new / "manifest.json").exists():
                out[f"{kind}|{a}|{s}"] = "missing"
                continue
            mn, mo = (json.loads((x / "manifest.json").read_text()) for x in (new, old))
            en, eo = (np.load(x / "p3" / "vehicle_eval.npz") for x in (new, old))
            same = (mn["server_hashes"] == mo["server_hashes"] and mn["transitions_sha256"] == mo["transitions_sha256"]
                    and np.array_equal(en["macro"], eo["macro"]))
            p4 = Path("artifacts/work3_live/p4") / f"districts_t42_{kind}" / "runs" / a / f"seed{s}" / "p4_trig_D1c_val"
            mp = json.loads((p4 / "manifest.json").read_text())
            out[f"{kind}|{a}|{s}"] = {"vs_ready5": "identical" if same else "DIFFERENT",
                                      "server_hashes_vs_p4_test_eval": "identical" if mn["server_hashes"] == mp["server_hashes"]
                                      else "DIFFERENT"}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    res = {"identity_vs_ready5": identity(), "runs": {}, "summary": {}}
    for b in BLOCKS:
        for kind in ("nochange", "S2"):
            for c in CONFIGS[b[0]]:
                res["runs"]["|".join(map(str, b)) + f"|{kind}|{c}"] = outcome(b, kind, c)
    for layout in ("districts", "road"):
        blocks = [b for b in BLOCKS if b[0] == layout]
        for kind in ("nochange", "S2"):
            base = [res["runs"]["|".join(map(str, b)) + f"|{kind}|a1_caravan"] for b in blocks]
            flash = [res["runs"]["|".join(map(str, b)) + f"|{kind}|a1_flash"] for b in blocks]
            for c in CONFIGS[layout]:
                rows = [res["runs"]["|".join(map(str, b)) + f"|{kind}|{c}"] for b in blocks]
                ok = [i for i, r in enumerate(rows) if r and base[i] and flash[i]]
                if not ok:
                    continue
                d = [rows[i]["acc"] - base[i]["acc"] for i in ok]
                gap = [flash[i]["acc"] - base[i]["acc"] for i in ok]
                res["summary"][f"{layout}|{kind}|{c}"] = {
                    "n": len(ok), "acc": float(np.mean([rows[i]["acc"] for i in ok])),
                    "vs_caravan_pp": float(np.mean(d)), "vs_caravan_blocks": [round(x, 2) for x in d],
                    "share_of_flash_gap": float(np.sum(d) / np.sum(gap)) if kind == "S2" and np.sum(gap) > 0 else None,
                    "uploads_over_flash": float(np.sum([rows[i]["uploads"] for i in ok]) / np.sum([flash[i]["uploads"] for i in ok])),
                    **{k: float(np.mean([rows[i][k] for i in ok])) for k in
                       ("episodes", "mitigation_rounds", "kept", "rolled_back", "readapts", "extensions")}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({"identity": res["identity_vs_ready5"], "summary": res["summary"]}, indent=1, default=float))


if __name__ == "__main__":
    main()
