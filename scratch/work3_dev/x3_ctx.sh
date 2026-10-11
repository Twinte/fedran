# EXPLORATORY (development set = P1/P2 logs, traffic 42, seeds 1-3): context-aware detectors vs originals.
CUDA_VISIBLE_DEVICES="" nice -n 19 $PY - <<'P'
import numpy as np, time
import vehicular.detectors as D, vehicular.detectors_ctx as C
import vehicular.discrimination_analysis as A
t0 = time.time()
runs = {(k, b): [D.RunLog(A.ROOTS[k] / a / f"seed{s}" / cfg) for s in A.SEEDS] for k in A.ROOTS for b, (a, cfg) in A.BACKGROUNDS.items()}
prep = {k: [C.prepare_ctx(l) for l in v] for k, v in runs.items()}
print(f"prepared in {time.time()-t0:.0f}s")
def fa(logs, ps, det, tau, per_region=False):
    n = {r: 0 for r in D.REGIONS}
    for l, p in zip(logs, ps):
        for r, a in C.alarms_ctx(l, p, det, tau).items(): n[r] += len(a)
    h = sum(A.region_hours(l) for l in logs)
    return {r: 2 * n[r] / h for r in D.REGIONS} if per_region else sum(n.values()) / h
def detect(logs, ps, det, tau):
    hits = 0; early = 0
    for l, p in zip(logs, ps):
        tg = A.targets(l); al = C.alarms_ctx(l, p, det, tau)
        for r in D.REGIONS:
            hits += any(tg[r] <= x <= tg[r] + A.DETECT_WINDOW for x in al[r]); early += sum(x < tg[r] for x in al[r])
    return hits / (len(logs) * 2), early
eps = 1.0 / sum(A.region_hours(l) for l in runs[("nochange", "B0")])
for det in C.DETECTORS_CTX:
    b0l, b0p = runs[("nochange", "B0")], prep[("nochange", "B0")]
    if det == "D1c_fedalert":
        taus = [round(x, 3) for x in np.linspace(0.02, 1.0, 50)]
    else:
        vals = np.concatenate([np.concatenate([p["stats"][det][r][D.BURN_IN:] for r in D.REGIONS]) for p in b0p]); vals = vals[~np.isnan(vals)]
        taus = sorted(set(float(x) for x in np.quantile(vals, np.linspace(0.5, 1.0, 101)))) + [float(vals.max()) + 1e-9]
    tau = next((t for t in taus if fa(b0l, b0p, det, t) <= A.FA_BUDGET), taus[-1])
    f = {b: fa(runs[("nochange", b)], prep[("nochange", b)], det, tau) for b in A.BACKGROUNDS}
    fr = {b: fa(runs[("nochange", b)], prep[("nochange", b)], det, tau, True) for b in ("B2a", "B2b")}
    infl = {b: (f[b] + eps) / (f["B0"] + eps) for b in A.BACKGROUNDS}
    dt = {b: detect(runs[("change", b)], prep[("change", b)], det, tau) for b in A.BACKGROUNDS}
    print(f"{det:16s} tau {tau:.3f}  FA/rh " + " ".join(f"{b} {f[b]:.2f}" for b in A.BACKGROUNDS)
          + f"  | B2 infl {(infl['B2a']+infl['B2b'])/2:5.1f}  | per region B2a {fr['B2a']} B2b {fr['B2b']}")
    print(f"{'':16s} detection " + " ".join(f"{b} {dt[b][0]:.2f}(early {dt[b][1]})" for b in A.BACKGROUNDS))
    if det == "D1c_fedalert":
        f10 = {b: fa(runs[("nochange", b)], prep[("nochange", b)], det, 0.10) for b in A.BACKGROUNDS}
        print(f"{'':16s} native cm 0.10 FA/rh " + " ".join(f"{b} {f10[b]:.2f}" for b in A.BACKGROUNDS))
print(f"total {time.time()-t0:.0f}s")
P
