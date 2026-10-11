# EXPLORATORY development stage: detectors on dev_s2 (S2 swap, traffic 42 seeds 1-2); thresholds calibrated
# on the P1/P2 B0 no-change logs (seeds 1-3) as in the frozen procedure.
CUDA_VISIBLE_DEVICES="" nice -n 19 $PY - <<'P'
import numpy as np
from pathlib import Path
import vehicular.detectors as D, vehicular.discrimination_bis as B
import vehicular.discrimination_analysis as A
nochange = {b: [D.RunLog(A.ROOTS["nochange"] / a / f"seed{s}" / cfg) for s in (1, 2, 3)] for b, (a, cfg) in A.BACKGROUNDS.items()}
dev = {b: [D.RunLog(Path("artifacts/work3/dev_s2/runs_dev") / B.BACKGROUNDS[b][0] / f"seed{s}" / "full_nominal") for s in (1, 2)]
       for b in ("B1", "B2a", "B2b")}
pn = {b: [B.prepare(l) for l in v] for b, v in nochange.items()}
pd = {b: [B.prepare(l) for l in v] for b, v in dev.items()}
print("measured strength (pp):", {b: {r: round(x["mean_pp"], 1) for r, x in B.measured_strength(v).items()} for b, v in dev.items()})
for b, v in dev.items():
    print(b, "targets", [B.targets(l) for l in v], "converted share end", [round(float(l.vr["converted"][l.vr["round"] > 600].mean()), 2) for l in v])
eps = 1.0 / sum(B.region_hours(l) for l in nochange["B0"])
for det in B.ORIGINAL + B.CONTEXT:
    taus = B.grid(det, pn["B0"])
    tau = next((t for t in taus if B.false_alarms(nochange["B0"], pn["B0"], det, t) <= B.FA_BUDGET), taus[-1])
    fa = {b: B.false_alarms(nochange[b], pn[b], det, tau) for b in nochange}
    infl = ((fa["B2a"] + eps) / (fa["B0"] + eps) + (fa["B2b"] + eps) / (fa["B0"] + eps)) / 2
    dt = {b: B.detection(dev[b], pd[b], det, tau) for b in dev}
    print(f"{det:16s} tau {tau:8.3f}  B2 infl {infl:5.1f}  detection " +
          "  ".join(f"{b} {d['rate']:.2f} (delay {d['median_delay_s']}, early {d['alarms_before_target']})" for b, d in dt.items()))
P
