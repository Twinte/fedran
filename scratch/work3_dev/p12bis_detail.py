import json, numpy as np
import vehicular.detectors as D, vehicular.discrimination_bis as B
r = json.load(open("artifacts/work3/p12bis/p12bis_analysis.json"))
DETS = ("D1_fedalert", "D1c_fedalert", "D2_rsu_ph", "D5c_v2v_located")
out = []
for det in DETS:
    fa = r["detectors"][det]["fa_per_region_hour"]["calibrated"]
    out.append(f"== {det} tau {r['detectors'][det]['tau']}  chance of >=1 false alarm in a 20-min window: " + " ".join(f"{b} {1-np.exp(-fa[b]/3):.2f}" for b in fa))
for s in B.STRENGTHS:
    for b in B.CHANGE_BACKGROUNDS:
        logs = B.load(s, b); preps = [B.prepare(l) for l in logs]
        for det in DETS:
            tau = r["detectors"][det]["tau"]
            hit = {g: [] for g in D.REGIONS}; delay = []
            for l, p in zip(logs, preps):
                tg, al = B.targets(l), B.alarms(l, p, det, tau)
                for g in D.REGIONS:
                    after = [x for x in al[g] if tg[g] <= x <= tg[g] + B.DETECT_WINDOW]
                    hit[g].append(int(bool(after)))
                    if after: delay.append((after[0] - tg[g]) * 10)
            c, s_ = hit["city street"], hit["residential"]
            out.append(f"{det:16s} {s} {b:3s} city {sum(c)}/6 resi {sum(s_)}/6 | t42 {sum(c[:3])+sum(s_[:3])}/6 t43 {sum(c[3:])+sum(s_[3:])}/6 | median delay {np.median(delay) if delay else None}s")
        print(s, b, "done", flush=True)
open("artifacts/work3/p12bis/p12bis_detail.txt", "w").write("\n".join(out) + "\n")
print("DETAIL DONE")
