"""Checks requested by the P1 peer review (EXPLORATORY, post hoc; reads only frozen analysis outputs).

  R1 frozen models refitted with the class-conditional MMD of Prop. 1 (and the marginal MMD computed with it),
     BDD100K (MMD + difficulty) and SHIFT (MMD + weather fixed effects), both cities;
     the first row of each block refits the frozen MMD and must reproduce the frozen verdict;
  R2 leave-one-assignment-out, BDD100K, both cities;
  R3 per-direction analyses (declared secondary in the frozen plans) and magnitudes per direction vs net values.

    python p1_review_checks.py [data_dir]   -> prints and writes p1_review_checks.json
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

D = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "data_lust"
load = lambda n: json.loads((D / n).read_text())
CMMD = load("class_mmd.json")["C2_class_mmd"]


def t_sf2(t, v, n=40000):
    """Two-sided p of Student t with v degrees of freedom."""
    xs = np.linspace(abs(t), abs(t) + 400, n)
    c = math.gamma((v + 1) / 2) / (math.sqrt(v * math.pi) * math.gamma(v / 2))
    return float(2 * np.trapezoid(c * (1 + xs ** 2 / v) ** (-(v + 1) / 2), xs))


def t_q975(v):
    lo, hi = 1.0, 20.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if t_sf2(mid, v) > 0.05 else (lo, mid)
    return (lo + hi) / 2


def fit(y, x, extra):
    """OLS of y on [1, x, extra...]; effect of x over its range, 95 % CI and p."""
    X = np.column_stack([np.ones(len(y)), x] + extra)
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    dof = len(y) - X.shape[1]
    se = math.sqrt(np.sum((y - X @ b) ** 2) / dof * np.linalg.inv(X.T @ X)[1, 1])
    span = float(x.max() - x.min())
    q = t_q975(dof)
    return {"pp_over_span": float(b[1] * span), "ci95": [float((b[1] - q * se) * span), float((b[1] + q * se) * span)],
            "p": t_sf2(b[1] / se, dof), "span": span, "dof": dof}


BDD_DOM = {"Day": "day", "Dusk": "dusk", "Night": "night"}
SHIFT_DOM = {"Fair": "fair", "Overc": "overcast", "Rain": "rain", "Hrain": "hrain", "Fog": "fog", "Hfog": "hfog"}


def pair(table, d1, d2):
    return table.get(f"{d1}|{d2}") or table[f"{d2}|{d1}"]


def split(a):
    c, r = a[1:].split("_r")
    return c, r


out = {}
# ---------- R1 BDD100K
meta = load("corrected_analysis.json")["metadata"]
names = sorted(meta)
diff = np.array([meta[a]["difficulty"] for a in names])
dist = {"frozen_mmd": np.array([meta[a]["mmd"] for a in names])}
for kind in ("marginal", "class_conditional"):
    dist[f"c2_{kind}"] = np.array([pair(CMMD["bdd"], f"city_{BDD_DOM[split(a)[0]]}", f"res_{BDD_DOM[split(a)[1]]}")[kind]
                                   for a in names])
out["R1_bdd"] = {}
for city, f in (("most", "corrected_analysis.json"), ("lust", "lust_corrected_analysis.json")):
    v = load(f)["primary"]["assignment_values_pp"]
    y = np.array([v[a] for a in names])
    out["R1_bdd"][city] = {k: fit(y, x, [diff]) for k, x in dist.items()}
out["R1_bdd"]["corr_marginal_vs_class_conditional"] = float(np.corrcoef(dist["c2_marginal"], dist["c2_class_conditional"])[0, 1])
out["R1_bdd"]["corr_frozen_vs_class_conditional"] = float(np.corrcoef(dist["frozen_mmd"], dist["c2_class_conditional"])[0, 1])

# ---------- R1 SHIFT (weather fixed effects of each region)
smeta = load("metadata.json")["assignments"]
snames = sorted(smeta)
levels = list(SHIFT_DOM)
fe = []
for side in (0, 1):
    for lev in levels[1:]:
        fe.append(np.array([1.0 if split(a)[side] == lev else 0.0 for a in snames]))
sdist = {"frozen_mmd": np.array([smeta[a]["mmd"] for a in snames])}
for kind in ("marginal", "class_conditional"):
    sdist[f"c2_{kind}"] = np.array([pair(CMMD["shift"], f"s_built_{SHIFT_DOM[split(a)[0]]}",
                                         f"s_open_{SHIFT_DOM[split(a)[1]]}")[kind] for a in snames])
out["R1_shift"] = {}
for city, f in (("most", "shift_analysis.json"), ("lust", "shift_lust_analysis.json")):
    v = load(f)["primary"]["assignment_values_pp"]
    y = np.array([v[a] for a in snames])
    out["R1_shift"][city] = {k: fit(y, x, fe) for k, x in sdist.items()}
out["R1_shift"]["corr_marginal_vs_class_conditional"] = float(np.corrcoef(sdist["c2_marginal"], sdist["c2_class_conditional"])[0, 1])
out["R1_shift"]["corr_frozen_vs_class_conditional"] = float(np.corrcoef(sdist["frozen_mmd"], sdist["c2_class_conditional"])[0, 1])

# ---------- R2 leave-one-assignment-out, BDD100K
out["R2_loao_bdd"] = {}
for city, f in (("most", "corrected_analysis.json"), ("lust", "lust_corrected_analysis.json")):
    v = load(f)["primary"]["assignment_values_pp"]
    y = np.array([v[a] for a in names])
    rows = {}
    for i, a in enumerate(names):
        keep = np.delete(np.arange(len(names)), i)
        r = fit(y[keep], dist["frozen_mmd"][keep], [diff[keep]])
        rows[a] = {"pp_over_span": r["pp_over_span"], "p": r["p"]}
    eff = [r["pp_over_span"] for r in rows.values()]
    ps = [r["p"] for r in rows.values()]
    out["R2_loao_bdd"][city] = {"per_left_out": rows, "effect_range": [min(eff), max(eff)], "max_p": max(ps),
                                "n_p_below_0.05": int(sum(p < 0.05 for p in ps))}

# ---------- R3 directions
out["R3_directions"] = {}
for ds, files, keys in (("bdd", {"most": "corrected_analysis.json", "lust": "lust_corrected_analysis.json"},
                         ("primary_from_city_street", "primary_from_residential")),
                        ("shift", {"most": "shift_analysis.json", "lust": "shift_lust_analysis.json"},
                         ("from_city_street", "from_residential"))):
    for city, f in files.items():
        d = load(f)
        net = d["primary"]["assignment_values_pp"]
        res = {}
        for k in keys:
            s = d["secondary"][k]
            vals = s["values"]
            res[k] = {"pp_over_span": s.get("pp_over_span"), "ci95": s.get("ci95_pp_over_span"), "p": s.get("p"),
                      "decision": s.get("decision"), "mean_abs_pp": float(np.mean(np.abs(list(vals.values()))))}
        res["net_mean_abs_pp"] = float(np.mean(np.abs(list(net.values()))))
        out["R3_directions"][f"{ds}_{city}"] = res

(D.parent / "p1_review_checks.json").write_text(json.dumps(out, indent=2))
pr = lambda r: f"{r['pp_over_span']:6.2f} [{r['ci95'][0]:6.2f}, {r['ci95'][1]:6.2f}] p {r['p']:.4f}"
for ds in ("R1_bdd", "R1_shift"):
    print(f"== {ds}: corr(marginal, class-cond) {out[ds]['corr_marginal_vs_class_conditional']:.3f}; "
          f"corr(frozen, class-cond) {out[ds]['corr_frozen_vs_class_conditional']:.3f}")
    for city in ("most", "lust"):
        for k, r in out[ds][city].items():
            print(f"  {city:4s} {k:22s} {pr(r)}  (span {r['span']:.3f})")
for city, r in out["R2_loao_bdd"].items():
    print(f"== R2 {city}: effect {r['effect_range'][0]:.2f}-{r['effect_range'][1]:.2f} pp, max p {r['max_p']:.3f}, "
          f"{r['n_p_below_0.05']}/9 with p<0.05")
for k, r in out["R3_directions"].items():
    print(f"== R3 {k}: net mean |y| {r['net_mean_abs_pp']:.2f}")
    for kk, rr in r.items():
        if kk != "net_mean_abs_pp":
            print(f"   {kk:26s} {rr['pp_over_span']:7.2f} {rr['ci95']} p {rr['p']:.4g} {rr['decision']}; mean |G| {rr['mean_abs_pp']:.2f}")
