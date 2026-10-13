# EXPLORATORY (development set = P1/P2 logs): time profile of raw detector statistics, no-change runs.
CUDA_VISIBLE_DEVICES="" nice -n 19 $PY - <<'P'
import numpy as np
import vehicular.detectors as D
import vehicular.discrimination_analysis as A
BIN = 90  # 15 min
def raw_iqr(log, keep):
    v = log.v2v; rounds, d = v["round"][keep], v["cos_sketch"][keep]
    out = np.full(log.rounds, np.nan)
    for r in range(log.rounds):
        sel = (rounds > r - D.WINDOW) & (rounds <= r)
        if sel.sum() >= D.MIN_CONTACTS:
            q1, q3 = np.quantile(d[sel], [0.25, 0.75]); out[r] = q3 - q1
    return out
for b, (a, cfg) in A.BACKGROUNDS.items():
    logs = [D.RunLog(A.ROOTS["nochange"] / a / f"seed{s}" / cfg) for s in A.SEEDS]
    print(f"=== {b} {a} {cfg}")
    for region in D.REGIONS:
        res = region == "residential"
        prof = {"iqr_D5": [], "n_pairs_D5": [], "upd_var": [], "loss": [], "share_synced": [], "share_recent_cross": []}
        for log in logs:
            v = log.v2v; keep = (v["res_a"] == res) & (v["res_b"] == res) & v["synced_a"] & v["synced_b"]
            iq = raw_iqr(log, keep)
            vr = log.vr; m = vr["region"] == res
            rows = []
            for k in range(log.rounds // BIN):
                lo, hi = k * BIN, (k + 1) * BIN
                sel = m & (vr["round"] >= lo) & (vr["round"] < hi)
                kp = keep & (v["round"] >= lo) & (v["round"] < hi)
                rows.append((np.nanmean(iq[lo:hi]), kp.sum() / BIN, np.var(vr["upd_norm"][sel]) if sel.sum() > 3 else np.nan,
                             vr["ce_loss"][sel].mean() if sel.any() else np.nan, vr["synced_here"][sel].mean() if sel.any() else np.nan))
            for key, col in zip(("iqr_D5", "n_pairs_D5", "upd_var", "loss", "share_synced"), zip(*rows)):
                prof[key].append(col)
        print(f"  {region}")
        for key in ("iqr_D5", "n_pairs_D5", "upd_var", "loss", "share_synced"):
            m = np.nanmean(np.array(prof[key], float), axis=0)
            print(f"    {key:13s} " + " ".join(f"{x:7.3f}" for x in m))
P
