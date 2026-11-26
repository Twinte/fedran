"""Checks of the predictability model (EXPLORATORY, post hoc; reads only frozen analysis outputs).

Model: for an assignment a in city k, the net value is a flow-weighted mixture of direction costs,
    V_a^k = w^k G_{a,c->r}^k + (1 - w^k) G_{a,r->c}^k,      w^k = share of crossings leaving city streets,
and the direction costs are a property of data + carried model, not of the city:
    G_{a,d}^LuST ~= G_{a,d}^MoST.
Consequences tested:
  T0 mixture identity holds with the observed flow share;
  T1 direction costs agree across cities better than net values do;
  T2 the change of net values between cities follows (w^L - w^M)(G_c->r - G_r->c);
  T3 MoST direction costs + LuST flow predict LuST net values better than MoST net values do;
  T4 ceiling: max |G_{a,d}| / MMD_a is similar across cities (B depends on models, not traffic);
  T5 within narrow MMD bins, |G| ranges from ~0 to near the ceiling (no function of MMD pins it).

    python predictability_checks.py [data_dir]   -> prints and writes predictability_checks.json
"""
import json
import sys
from pathlib import Path

import numpy as np

D = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "data_lust"
load = lambda n: json.loads((D / n).read_text())
share_res = load("lust_direction_age.json")["share_from_residential"]
W = {"most": 1 - share_res["most"], "lust": 1 - share_res["lust"]}          # share leaving city streets

SETS = {
    "shift": {"most": load("shift_analysis.json"), "lust": load("shift_lust_analysis.json"),
              "keys": ("from_city_street", "from_residential"),
              "mmd": {a: m["mmd"] for a, m in load("metadata.json")["assignments"].items()}},
    "bdd": {"most": load("corrected_analysis.json"), "lust": load("lust_corrected_analysis.json"),
            "keys": ("primary_from_city_street", "primary_from_residential"),
            "mmd": {a: m["mmd"] for a, m in load("corrected_analysis.json")["metadata"].items()}},
}


def r2(y, yhat):
    y, yhat = np.asarray(y), np.asarray(yhat)
    return float(1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2))


def rmse(y, yhat):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(yhat)) ** 2)))


out = {"flow_share_leaving_city": W}
for name, s in SETS.items():
    names = sorted(s["most"]["primary"]["assignment_values_pp"])
    V = {k: np.array([s[k]["primary"]["assignment_values_pp"][a] for a in names]) for k in ("most", "lust")}
    Gc = {k: np.array([s[k]["secondary"][s["keys"][0]]["values"][a] for a in names]) for k in ("most", "lust")}
    Gr = {k: np.array([s[k]["secondary"][s["keys"][1]]["values"][a] for a in names]) for k in ("most", "lust")}
    mmd = np.array([s["mmd"][a] for a in names])
    res = {"assignments": len(names)}
    # T0 mixture identity
    res["T0_mixture_identity"] = {
        k: {"max_abs_residual_pp": float(np.max(np.abs(V[k] - (W[k] * Gc[k] + (1 - W[k]) * Gr[k])))),
            "fitted_w": float(np.linalg.lstsq((Gc[k] - Gr[k])[:, None], V[k] - Gr[k], rcond=None)[0][0]),
            "observed_w": W[k]} for k in ("most", "lust")}
    # T1 invariance of direction costs vs net values
    gm, gl = np.r_[Gc["most"], Gr["most"]], np.r_[Gc["lust"], Gr["lust"]]
    res["T1_invariance"] = {
        "direction_costs": {"n": len(gm), "pearson_r": float(np.corrcoef(gm, gl)[0, 1]),
                            "slope_lust_on_most": float(np.polyfit(gm, gl, 1)[0]),
                            "mean_diff_pp": float((gl - gm).mean())},
        "net_values": {"n": len(names), "pearson_r": float(np.corrcoef(V["most"], V["lust"])[0, 1])}}
    # T2 change of net values explained by flow
    dV = V["lust"] - V["most"]
    pred = (W["lust"] - W["most"]) * (Gc["most"] - Gr["most"])
    res["T2_change_from_flow"] = {"pearson_r": float(np.corrcoef(dV, pred)[0, 1]),
                                  "slope_observed_on_predicted": float(np.polyfit(pred, dV, 1)[0]),
                                  "share_of_variance_explained": r2(dV, pred)}
    # T3 predicting LuST net values
    naive = V["most"]
    flow = W["lust"] * Gc["most"] + (1 - W["lust"]) * Gr["most"]
    res["T3_predict_lust"] = {"naive_most_values": {"r2": r2(V["lust"], naive), "rmse_pp": rmse(V["lust"], naive)},
                              "most_direction_costs_with_lust_flow": {"r2": r2(V["lust"], flow), "rmse_pp": rmse(V["lust"], flow)}}
    # T4 ceiling per city
    res["T4_ceiling_B"] = {k: float(np.max(np.abs(np.r_[Gc[k], Gr[k]]) / np.r_[mmd, mmd])) for k in ("most", "lust")}
    # T5 spread within MMD bins (direction costs, both cities)
    bins = [(0.0, 0.15), (0.15, 0.25), (0.25, 0.5)]
    sp = {}
    for lo, hi in bins:
        m = np.r_[mmd, mmd]
        sel = (m >= lo) & (m < hi)
        vals = np.abs(np.r_[Gc["most"], Gr["most"], Gc["lust"], Gr["lust"]])[np.r_[sel, sel]]
        if len(vals):
            sp[f"{lo}-{hi}"] = {"n": int(len(vals)), "min_abs_pp": float(vals.min()), "max_abs_pp": float(vals.max()),
                                "median_abs_pp": float(np.median(vals))}
    res["T5_spread_by_mmd"] = sp
    out[name] = res

(D.parent / "predictability_checks.json").write_text(json.dumps(out, indent=2))
f = lambda x: f"{x:6.2f}"
print("flow share leaving city streets: MoST %.3f, LuST %.3f" % (W["most"], W["lust"]))
for name in SETS:
    r = out[name]
    print(f"\n===== {name.upper()} ({r['assignments']} assignments)")
    for k, v in r["T0_mixture_identity"].items():
        print(f" T0 {k}: max residual {f(v['max_abs_residual_pp'])} pp; fitted w {v['fitted_w']:.3f} vs observed {v['observed_w']:.3f}")
    t1 = r["T1_invariance"]
    print(f" T1 direction costs r {t1['direction_costs']['pearson_r']:.3f} (slope {t1['direction_costs']['slope_lust_on_most']:.2f}, "
          f"mean diff {t1['direction_costs']['mean_diff_pp']:+.2f} pp) vs net values r {t1['net_values']['pearson_r']:.3f}")
    t2 = r["T2_change_from_flow"]
    print(f" T2 change vs flow prediction: r {t2['pearson_r']:.3f}, slope {t2['slope_observed_on_predicted']:.2f}, "
          f"variance explained {t2['share_of_variance_explained']:.2f}")
    t3 = r["T3_predict_lust"]
    print(f" T3 predict LuST: naive R2 {t3['naive_most_values']['r2']:.2f} (RMSE {t3['naive_most_values']['rmse_pp']:.2f}) | "
          f"direction costs + LuST flow R2 {t3['most_direction_costs_with_lust_flow']['r2']:.2f} (RMSE {t3['most_direction_costs_with_lust_flow']['rmse_pp']:.2f})")
    print(f" T4 ceiling B (max |G|/MMD): MoST {r['T4_ceiling_B']['most']:.1f}, LuST {r['T4_ceiling_B']['lust']:.1f} pp per unit")
    for b, v in r["T5_spread_by_mmd"].items():
        print(f" T5 MMD {b:10s}: n {v['n']:3d} |G| from {f(v['min_abs_pp'])} to {f(v['max_abs_pp'])} pp (median {f(v['median_abs_pp'])})")
