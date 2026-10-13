import json, numpy as np
from pathlib import Path
import vehicular.p3_analysis as A
out = []
def row(path):
    m = json.loads((path / "manifest.json").read_text()); e = dict(np.load(path / "p3" / "vehicle_eval.npz"))
    w = e["round"] >= A.BURN_IN
    ep = {g: len(v) for g, v in m["policy"]["episodes"].items()}
    return {"acc": 100 * e["macro"][w].mean(), "city": 100 * e["macro"][w & ~e["region"]].mean(),
            "res": 100 * e["macro"][w & e["region"]].mean(), "up": m["log"]["uploads_ok"],
            "ep_city": ep.get("city street", 0), "ep_res": ep.get("residential", 0)}
R = {}
for ch in A.CHANGES:
    for p in A.POLICIES:
        if ch == "nochange" and p == "p3_oracle": continue
        for b in A.BACKGROUNDS:
            for t, s in A.REPLICATES:
                R[(ch, p, b, t, s)] = row(A.run_dir(t, ch, b, s, p))
def mean(ch, p, key, b=None, t=None):
    v = [r[key] for (c, q, bb, tt, s), r in R.items() if c == ch and q == p and (b is None or bb == b) and (t is None or tt == t)]
    return float(np.mean(v))
def diff(ch, p, q, key="acc", b=None, t=None):
    a = [R[(ch, p, bb, tt, s)][key] - R[(ch, q, bb, tt, s)][key] for bb in A.BACKGROUNDS for tt, s in A.REPLICATES
         if (b is None or bb == b) and (t is None or tt == t)]
    return f"{np.mean(a):+5.2f} ({sum(x > 0 for x in a)}/{len(a)})"
for ch in A.CHANGES:
    out.append(f"===== {ch}")
    out.append(f"{'policy':14s} | {'B2a d->n':>8s} {'B2b n->d':>8s} | {'t42':>6s} {'t43':>6s} | {'city':>6s} {'resid':>6s} | {'ep city':>7s} {'ep res':>6s} | uploads")
    for p in A.POLICIES:
        if ch == "nochange" and p == "p3_oracle": continue
        out.append(f"{p:14s} | {mean(ch,p,'acc','B2a'):8.1f} {mean(ch,p,'acc','B2b'):8.1f} | {mean(ch,p,'acc',t='t42'):6.1f} {mean(ch,p,'acc',t='t43'):6.1f} | "
                   f"{mean(ch,p,'city'):6.1f} {mean(ch,p,'res'):6.1f} | {mean(ch,p,'ep_city'):7.1f} {mean(ch,p,'ep_res'):6.1f} | {mean(ch,p,'up'):8.0f}")
    pairs = [("p3_trig_D1c", "p3_frozen"), ("p3_trig_D1c", "p3_trig_D1"), ("p3_trig_D1c", "p3_flash")] + \
            ([("p3_trig_D1c", "p3_oracle")] if ch != "nochange" else [])
    for p, q in pairs:
        out.append(f"  {p[3:]} - {q[3:]:10s} B2a {diff(ch,p,q,b='B2a')} B2b {diff(ch,p,q,b='B2b')} | t42 {diff(ch,p,q,t='t42')} t43 {diff(ch,p,q,t='t43')}"
                   f" | city {diff(ch,p,q,'city')} resid {diff(ch,p,q,'res')}")
# cost per false episode without change: accuracy loss vs frozen against episodes, triggered policies
x, y = [], []
for p in ("p3_trig_D1", "p3_trig_D1c"):
    for b in A.BACKGROUNDS:
        for t, s in A.REPLICATES:
            r, f = R[("nochange", p, b, t, s)], R[("nochange", "p3_frozen", b, t, s)]
            x.append(r["ep_city"] + r["ep_res"]); y.append(r["acc"] - f["acc"])
x, y = np.array(x), np.array(y)
out.append("===== no change: accuracy vs frozen by number of false episodes (D1 and D1c runs pooled)")
for lo, hi in ((0, 0), (1, 1), (2, 2), (3, 5), (6, 10), (11, 99)):
    sel = (x >= lo) & (x <= hi)
    if sel.any():
        out.append(f"  episodes {lo:2d}-{hi:2d}: n {sel.sum():2d}  mean change {y[sel].mean():+5.2f} pp")
Path("artifacts/work3/p3/p3_breakdown.txt").write_text("\n".join(out) + "\n")
print("\n".join(out))
