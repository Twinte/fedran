"""Work 3 P3 analysis: does adapting only on context-aware alarms pay? (docs/protocols/work3_p3.md)
Run once after all P3 runs.

    python -m vehicular.p3_analysis --out artifacts/work3/p3/p3_analysis.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path("artifacts/work3/p3")
REPLICATES = [("t42", 1), ("t42", 2), ("t42", 3), ("t43", 1), ("t43", 2), ("t43", 3)]
BACKGROUNDS = {"B2a": "cDay_rNight", "B2b": "cNight_rDay"}
CHANGES = ("nochange", "S1", "S2")
POLICIES = ("p3_frozen", "p3_continuous", "p3_always", "p3_trig_D1", "p3_trig_D1c", "p3_trig_D2", "p3_oracle", "p3_flash")
BURN_IN, ONSET_CITY = 180, 360
MARGIN_PP = 0.5                 # non-inferiority margin (against D1-triggered at S2; against frozen without change)
UPLOAD_RATIO = 0.5              # D1c-triggered must use at most half the uploads of D1-triggered at S2
T975 = {5: 2.570582, 11: 2.200985, 23: 2.068658}    # Student t 0.975 quantiles by df (no scipy on the host)


def run_dir(traffic: str, change: str, background: str, seed: int, policy: str) -> Path:
    return ROOT / f"{traffic}_{change}" / "runs" / BACKGROUNDS[background] / f"seed{seed}" / policy


def outcomes(path: Path) -> dict:
    m = json.loads((path / "manifest.json").read_text())
    e = dict(np.load(path / "p3" / "vehicle_eval.npz"))
    s = dict(np.load(path / "p3" / "server_eval.npz"))
    whole, post = e["round"] >= BURN_IN, e["round"] >= ONSET_CITY
    s_whole = s["round"] >= BURN_IN
    return {"acc_whole_pp": 100 * float(e["macro"][whole].mean()), "acc_post_pp": 100 * float(e["macro"][post].mean()),
            "server_whole_pp": 100 * float(s["macro"][s_whole].mean()),
            "uploads": int(m["log"]["uploads_ok"]), "upload_mb": m["log"]["uploads_ok"] * m["model_bytes"] / 1e6,
            "episodes": sum(len(v) for v in m["policy"]["episodes"].values())}


def paired(a: list[float], b: list[float]) -> dict:
    d = np.array(a) - np.array(b)
    half = T975[len(d) - 1] * d.std(ddof=1) / np.sqrt(len(d))
    return {"mean": float(d.mean()), "ci95": [float(d.mean() - half), float(d.mean() + half)], "n": len(d),
            "positive": int((d > 0).sum())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    res = {}
    for ch in CHANGES:
        for p in POLICIES:
            if ch == "nochange" and p == "p3_oracle":
                continue
            res[(ch, p)] = [outcomes(run_dir(t, ch, b, s, p)) for b in BACKGROUNDS for t, s in REPLICATES]
    out = {"protocol": "docs/protocols/work3_p3.md", "blocks": [f"{b}|{t}|{s}" for b in BACKGROUNDS for t, s in REPLICATES],
           "levels": {}, "contrasts": {}}
    for (ch, p), rows in res.items():
        out["levels"][f"{ch}|{p}"] = {k: float(np.mean([r[k] for r in rows]))
                                      for k in ("acc_whole_pp", "acc_post_pp", "server_whole_pp", "uploads", "upload_mb", "episodes")}
    acc = lambda ch, p: [r["acc_whole_pp"] for r in res[(ch, p)]]
    ups = lambda ch, p: float(np.sum([r["uploads"] for r in res[(ch, p)]]))
    for ch in CHANGES:
        c = {f"{a}_vs_{b}": paired(acc(ch, f"p3_{a}"), acc(ch, f"p3_{b}"))
             for a, b in (("trig_D1c", "frozen"), ("trig_D1", "frozen"), ("trig_D1c", "trig_D1"),
                          ("trig_D1c", "always"), ("trig_D1c", "continuous"), ("always", "frozen"), ("continuous", "frozen"),
                          ("trig_D2", "frozen"), ("trig_D1c", "trig_D2"), ("flash", "frozen"), ("trig_D1c", "flash"))}
        if ch != "nochange":
            c["oracle_vs_frozen"] = paired(acc(ch, "p3_oracle"), acc(ch, "p3_frozen"))
            c["trig_D1c_vs_oracle"] = paired(acc(ch, "p3_trig_D1c"), acc(ch, "p3_oracle"))
        c["upload_ratio_D1c_over_D1"] = ups(ch, "p3_trig_D1c") / max(1.0, ups(ch, "p3_trig_D1"))
        c["upload_ratio_D1c_over_always"] = ups(ch, "p3_trig_D1c") / max(1.0, ups(ch, "p3_always"))
        c["upload_ratio_D1c_over_flash"] = ups(ch, "p3_trig_D1c") / max(1.0, ups(ch, "p3_flash"))
        c["upload_ratio_D1c_over_D2"] = ups(ch, "p3_trig_D1c") / max(1.0, ups(ch, "p3_trig_D2"))
        out["contrasts"][ch] = c
    s2, nc = out["contrasts"]["S2"], out["contrasts"]["nochange"]
    crit = {"pays_S2": s2["trig_D1c_vs_frozen"]["ci95"][0] > 0,
            "cheaper_S2": s2["upload_ratio_D1c_over_D1"] <= UPLOAD_RATIO,
            "non_inferior_S2": s2["trig_D1c_vs_trig_D1"]["ci95"][0] > -MARGIN_PP,
            "safe_nochange": nc["trig_D1c_vs_frozen"]["ci95"][0] > -MARGIN_PP}
    if not crit["pays_S2"]:
        verdict = "NO BENEFIT: adapting on D1c alarms does not beat never adapting under the S2 change"
    elif not crit["safe_nochange"]:
        verdict = "ADAPTS, BUT FALSE ADAPTATION COSTS: D1c-triggered beats never adapting at S2 but loses more than the margin when nothing changes"
    elif crit["cheaper_S2"] and crit["non_inferior_S2"]:
        verdict = "SELECTIVE ADAPTATION PAYS: D1c-triggered beats never adapting at S2, is not worse than D1-triggered by more than the margin with at most half its uploads, and costs at most the margin when nothing changes"
    elif crit["cheaper_S2"]:
        verdict = "CHEAPER BUT WORSE: D1c-triggered beats never adapting and is safe without change, with at most half the uploads of D1-triggered, but loses more than the margin to it at S2"
    else:
        verdict = "NOT CHEAPER: D1c-triggered beats never adapting and is safe without change, but saves too few uploads against D1-triggered"
    out["verdict"] = {"criteria": crit, "margin_pp": MARGIN_PP, "upload_ratio": UPLOAD_RATIO, "verdict": verdict}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({"levels": out["levels"], "verdict": out["verdict"]}, indent=1, default=float))


if __name__ == "__main__":
    main()
