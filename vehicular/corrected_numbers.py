"""Numbers for the revised VEDRA article from the corrected campaign (exploratory, post hoc;
not part of the frozen plan except where read from corrected_analysis.json).

    python -m vehicular.corrected_numbers --out artifacts/vehicular/corrected_numbers.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

from .corrected_analysis import CONFIGS, RUN_CONFIGS, load
from .freeze_analysis import CONTROL, DRIFT, assignment_values, decide, ols
from .replication_analysis import MARGIN_PP


def _m(d):
    return None if d is None else round(float(d["mean"]), 2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = Path(".")
    cor = json.loads(Path("artifacts/vehicular/corrected_analysis.json").read_text())
    md = cor["metadata"]
    names = sorted(md)
    mmd = np.array([md[a]["mmd"] for a in names])
    diff = np.array([md[a]["difficulty"] for a in names])
    tv = np.array([md[a]["label_tv"] for a in names])
    span = float(mmd.max() - mmd.min())
    y = np.array([cor["primary"]["assignment_values_pp"][a] for a in names])
    out = {"note": "post hoc, exploratory numbers for the revised article", "primary_values": dict(zip(names, y.tolist()))}

    # robustness (post hoc on the corrected assignment values)
    loo = []
    for k in range(len(names)):
        keep = np.arange(len(names)) != k
        f = ols(y[keep], {"mmd": mmd[keep], "difficulty": diff[keep]})
        loo.append((names[k], decide(f, span, margin=MARGIN_PP)["pp_over_span"], f["mmd"]["p"]))
    ts = stats.theilslopes(y, mmd)
    dist = json.loads(Path("artifacts/vehicular/review/distance.json").read_text())
    alt = {}
    for key in ("resnet50_mmd", "pooled_rgb_mmd"):
        x = np.array([dict(zip(dist["assignments"], dist["values"][key]))[a] for a in names])
        f = ols(y, {"mmd": x, "difficulty": diff})
        alt[key] = {**decide(f, float(x.max() - x.min()), margin=MARGIN_PP),
                    "spearman_with_resnet18": float(stats.spearmanr(x, mmd).statistic)}
    ftv = ols(y, {"mmd": tv, "difficulty": diff})
    out["robustness"] = {"leave_one_out": {"min_pp": min(v for _, v, _ in loo), "max_pp": max(v for _, v, _ in loo),
                                           "max_p": max(p for _, _, p in loo), "each": loo},
                         "theil_sen_pp_over_span": [ts.slope * span, ts.low_slope * span, ts.high_slope * span],
                         "alternative_distances": alt, "label_tv_instead_of_mmd_p": ftv["mmd"]["p"]}

    # relative outcomes at 60 s per configuration, integrity and cost
    blocks, absolute, manifests, classes = load(root, CONFIGS, RUN_CONFIGS)
    rel = {}
    for cfg in (DRIFT, "local", CONTROL):
        rel[cfg] = {o: float(np.mean([b["horizons"]["60"]["all"][o] for k, b in blocks.items() if k[3] == cfg]))
                    for o in ("arrival_gap", "retention_loss", "adaptation", "local_updates", "incorporations")}
    ctrl_max = max(abs(b["horizons"][h][g][o]) for k, b in blocks.items() if k[3] == CONTROL
                   for h in ("30", "60", "120") for g in ("city street", "residential") if g in b["horizons"][h]
                   for o in ("retention_loss", "adaptation"))
    out["relative_60s"] = rel
    out["integrity"] = {"crossings_per_block": [min(b["crossings"] for b in blocks.values()), max(b["crossings"] for b in blocks.values())],
                        "not_evaluated_max": max(b["not_evaluated"] for b in blocks.values()),
                        "censored_60_max": max(b["horizons"]["60"]["censored"] for b in blocks.values()),
                        "control_secondary_abs_max_pp": ctrl_max,
                        "runs": len(blocks)}
    out["cost"] = {"wall_clock_min_full_nominal": float(np.mean([m["wall_clock_s"] for k, m in manifests.items() if k[3] == DRIFT])) / 60}

    # impact, from the frozen-campaign impact characterization
    imp = cor["secondary"]["impact"]
    tr = imp["trajectory"]
    out["trajectory"] = {k: {kk: _m(vv) for kk, vv in v.items()} for k, v in tr.items()}
    out["distribution"] = {k: {"mean": round(v["mean_pp"], 2), "p90": round(v["quantiles_pp"]["p90"], 1),
                               "worst_decile": round(v["worst_decile_mean_pp"], 1),
                               "above10": v["share_above_pp"]["10"], "above20": _m(v["share_above_pp"]["20"])}
                           for k, v in imp["distribution"].items()}
    out["recovery"] = imp["recovery"]
    out["still_degraded"] = {k: {kk: _m(vv) for kk, vv in v.items()} for k, v in imp["still_degraded"].items()}
    out["returns"] = imp["returns"]
    out["stays"] = {"quantiles": imp["stay_s_quantiles"], "shorter_than_pct": {k: _m(v) for k, v in imp["stays_shorter_than_pct"].items()}}
    out["exposure"] = imp["exposure"]
    out["class_gaps"] = imp.get("classes", imp.get("class_gaps"))
    args.out.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({"robustness": {k: v for k, v in out["robustness"].items() if k != "leave_one_out"} |
                      {"loo": {k: v for k, v in out["robustness"]["leave_one_out"].items() if k != "each"}},
                      "relative_60s": out["relative_60s"], "integrity": out["integrity"], "cost": out["cost"]}, indent=1, default=float))


if __name__ == "__main__":
    main()
