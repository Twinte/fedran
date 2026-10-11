# EXPLORATORY development stage: small, pre-listed variant grid for D1c and D4c/D5c.
# Inflation from P1/P2 no-change logs (seeds 1-3), detection from dev_s2 (S2, seeds 1-2).
CUDA_VISIBLE_DEVICES="" nice -n 19 $PY - <<'P'
import numpy as np
from pathlib import Path
import vehicular.detectors as D, vehicular.detectors_ctx as C, vehicular.discrimination_bis as B
import vehicular.discrimination_analysis as A
noc = {b: [D.RunLog(A.ROOTS["nochange"] / a / f"seed{s}" / cfg) for s in (1, 2, 3)] for b, (a, cfg) in A.BACKGROUNDS.items()}
dev = {b: [D.RunLog(Path("artifacts/work3/dev_s2/runs_dev") / B.BACKGROUNDS[b][0] / f"seed{s}" / "full_nominal") for s in (1, 2)] for b in ("B1", "B2a", "B2b")}
eps = 1.0 / sum(B.region_hours(l) for l in noc["B0"])

def evaluate(name, stat_fn=None, d1=False):
    def alarms(log, p, tau):
        if d1: return C.d1c_alarms(log, p, tau)
        return {r: D.alarms(p[r], tau) for r in D.REGIONS}
    prep = lambda log: C.d1c_prepare(log) if d1 else stat_fn(log)
    pn = {b: [prep(l) for l in v] for b, v in noc.items()}; pd = {b: [prep(l) for l in v] for b, v in dev.items()}
    if d1: taus = [round(x, 3) for x in np.linspace(0.02, 1.0, 50)]
    else:
        vals = np.concatenate([np.concatenate([p[r][D.BURN_IN:] for r in D.REGIONS]) for p in pn["B0"]]); vals = vals[~np.isnan(vals)]
        taus = sorted(set(float(x) for x in np.quantile(vals, np.linspace(0.5, 1.0, 101)))) + [float(vals.max()) + 1e-9]
    fa = lambda b, t: sum(len(a) for l, p in zip(noc[b], pn[b]) for a in alarms(l, p, t).values()) / sum(B.region_hours(l) for l in noc[b])
    tau = next((t for t in taus if fa("B0", t) <= B.FA_BUDGET), taus[-1])
    infl = ((fa("B2a", tau) + eps) / (fa("B0", tau) + eps) + (fa("B2b", tau) + eps) / (fa("B0", tau) + eps)) / 2
    det, by_region, delays = {}, {r: [0, 0] for r in D.REGIONS}, []
    for b in dev:
        hits = 0
        for l, p in zip(dev[b], pd[b]):
            tg, al = B.targets(l), alarms(l, p, tau)
            for r in D.REGIONS:
                after = [x for x in al[r] if tg[r] <= x <= tg[r] + B.DETECT_WINDOW]
                hits += bool(after); by_region[r][0] += bool(after); by_region[r][1] += 1
                if after: delays.append((after[0] - tg[r]) * 10)
        det[b] = hits / (2 * len(dev[b]))
    b2 = (det["B2a"] + det["B2b"]) / 2
    print(f"{name:34s} B2 infl {infl:4.1f} | det B1 {det['B1']:.2f} B2 {b2:.2f} | by region " +
          " ".join(f"{r[:4]} {h}/{n}" for r, (h, n) in by_region.items()) + f" | median delay {np.median(delays) if delays else None}")

for calib in (10, 20):
    C.CALIB = calib
    evaluate(f"D1c CALIB={calib}", d1=True)
C.CALIB = 10

def make(stat, n, located):
    def count_stat(log, keep):
        v = log.v2v; order = np.argsort(v["round"][keep], kind="stable")
        rounds, d = v["round"][keep][order], v["cos_sketch"][keep][order].astype(float)
        out = np.full(log.rounds, np.nan); end = np.searchsorted(rounds, np.arange(log.rounds), side="right")
        for r in range(log.rounds):
            e = end[r]
            if e >= n and r - rounds[e - n] < C.GAP:
                w = d[e - n:e]
                out[r] = (np.subtract(*np.quantile(w, [0.75, 0.25])) if stat == "iqr" else np.median(w))
        return out
    def fn(log):
        v = log.v2v; out = {}
        for region in D.REGIONS:
            res = region == "residential"; keep = (v["res_a"] == res) & (v["res_b"] == res)
            if located: keep &= v["synced_a"] & v["synced_b"]
            out[region] = C.rolling_z(count_stat(log, keep))
        return out
    return fn
for stat in ("iqr", "median"):
    for n in (20, 30, 50):
        for located in (False, True):
            evaluate(f"V2V {stat} N={n} {'D5c' if located else 'D4c'}", stat_fn=make(stat, n, located))
P
