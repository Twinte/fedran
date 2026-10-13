"""Offline detectors D1-D7 over work-3 detection logs (run_dir/detection/*).

Every detector yields, per region ("city street", "residential") and round, a
statistic; an alarm fires when it crosses a threshold, after which the region's
detector stays quiet for QUIET rounds (FedAlert: 15 mitigation + 10 cooldown).
Detectors run open loop: their alarms do not act on the simulation (P1/P2).

  D1 fedalert   vehicle side: gradient-norm Z-score > 1.8 or CUSUM(loss; delta 0.05, h 5)
                against the vehicle's first CALIB trained rounds (re-baselined with the next
                RECAL rounds after its region alarms); server: alert rate among the region's
                trained vehicles, counted only when the mean L2 divergence of up to 3 alerted
                vehicles exceeds 0.002. Threshold = critical mass (native 0.10).
  D2 rsu_ph     Page-Hinkley on the published model's loss on the RSU validation set
                (delta = 0.1 x burn-in std); threshold = lambda.
  D3 magnitude  variance of update norms over the region's trained vehicles, Z vs burn-in.
  D4 v2v        IQR of sketch cosine distances over all V2V contacts of the last WINDOW
                rounds (fleet-wide, as Ch. 6), Z vs burn-in; same value for both regions.
  D4r v2v_region  as D4, contacts with both ends in the region.
  D5 v2v_located  as D4r, both ends also last took in this region's model (location-conditioned).
  D6 prototype  FedDAA-style: per vehicle, prototypes (per-class mean softmax of the published
                model, by label) over the last PW rounds and the PW before; k-means (k <= 4,
                silhouette) on the region's current prototypes; a vehicle has real drift when its
                two prototypes fall in different clusters. Statistic = share of flagged vehicles.
  D7 input      per vehicle, change of mean batch brightness between the last WINDOW rounds and
                the WINDOW before, in units of its burn-in SD; statistic = share above 3 SD.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

REGIONS = ("city street", "residential")
BURN_IN, QUIET, WINDOW, PW, CALIB, RECAL, MIN_CONTACTS = 180, 25, 3, 6, 10, 5, 15


class RunLog:
    def __init__(self, run_dir: Path):
        d = run_dir / "detection"
        self.vr = dict(np.load(d / "vehicle_rounds.npz"))
        self.v2v = dict(np.load(d / "v2v.npz"))
        self.rsu = dict(np.load(d / "rsu.npz"))
        self.meta = json.loads((d / "meta.json").read_text())
        self.rounds = int(max(self.rsu["round"])) + 1
        # region codes: bool (True = residential) for VEDRA's two road-class regions, else index into meta["regions"]
        self.regions = tuple(self.meta.get("regions", REGIONS))
        self.default_regions = "regions" not in self.meta

    def code(self, region: str):
        return (region == "residential") if self.default_regions else self.regions.index(region)


def _region_mask(log, region):
    return log.vr["region"] == log.code(region)


def _zseries(x: np.ndarray) -> np.ndarray:
    ref = x[:BURN_IN][~np.isnan(x[:BURN_IN])]
    mu, sd = (ref.mean(), ref.std() + 1e-9) if len(ref) > 2 else (np.nan, np.nan)
    return (x - mu) / sd


def alarms(stat: np.ndarray, tau: float) -> list[int]:
    out, quiet_until = [], -1
    for r in range(BURN_IN, len(stat)):
        if r <= quiet_until or np.isnan(stat[r]):
            continue
        if stat[r] > tau:
            out.append(r)
            quiet_until = r + QUIET
    return out


# ---- D1 ---------------------------------------------------------------------------------
def d1_fedalert(log: RunLog, z_thr=1.8, delta=0.05, h=5.0, div_thr=0.002, critical_mass=0.10) -> dict:
    """Returns {region: (alert_rate series, verified mask)}; alarms with threshold = critical mass
    are computed by d1_alarms because re-baselining depends on earlier alarms."""
    vr = log.vr
    order = np.lexsort((vr["round"], vr["vehicle"]))
    per_vehicle = defaultdict(list)
    for i in order:
        per_vehicle[int(vr["vehicle"][i])].append(i)
    return {"per_vehicle": per_vehicle, "params": (z_thr, delta, h, div_thr)}


def d1_alarms(log: RunLog, d1: dict, critical_mass: float) -> dict[str, list[int]]:
    vr, (z_thr, delta, h, div_thr) = log.vr, d1["params"]
    state = {}                                     # vehicle -> dict(baseline, cusum, calib buffer)
    rows_by_round = defaultdict(list)
    for v, idx in d1["per_vehicle"].items():
        for i in idx:
            rows_by_round[int(vr["round"][i])].append((v, i))
    out = {region: [] for region in log.regions}
    quiet = {region: -1 for region in log.regions}
    for r in range(log.rounds):
        alerts = {region: [] for region in log.regions}
        for v, i in rows_by_round.get(r, ()):
            s = state.setdefault(v, {"buf": [], "need": CALIB, "base": None, "cpos": 0.0, "cneg": 0.0})
            loss, g = float(vr["ce_loss"][i]), float(vr["grad_norm"][i])
            region = log.regions[int(vr["region"][i])]
            if s["base"] is None:
                s["buf"].append((loss, g))
                if len(s["buf"]) >= s["need"]:
                    a = np.array(s["buf"])
                    s["base"] = (a[:, 0].mean(), a[:, 0].std() + 1e-6, a[:, 1].mean(), a[:, 1].std() + 1e-6)
                    s["buf"], s["cpos"], s["cneg"] = [], 0.0, 0.0
                continue
            lm, _, gm, gs = s["base"]
            dev = loss - lm
            s["cpos"] = max(0.0, s["cpos"] + dev - delta)
            s["cneg"] = max(0.0, s["cneg"] - dev - delta)
            alert = (g - gm) / gs > z_thr or max(s["cpos"], s["cneg"]) > h
            alerts[region].append((v, alert, float(vr["div_l2"][i])))
        for region in log.regions:
            a = alerts[region]
            if r < BURN_IN or r <= quiet[region] or not a:
                continue
            rate = np.mean([x[1] for x in a])
            alerted = [x for x in a if x[1]][:3]
            if rate >= critical_mass and alerted and np.mean([x[2] for x in alerted]) > div_thr:
                out[region].append(r)
                quiet[region] = r + QUIET
                for v, _, _ in a:                  # recalibration of the region's vehicles
                    state[v].update({"base": None, "buf": [], "need": RECAL})
    return out


# ---- D2, D3, D4, D5, D6, D7 statistics -------------------------------------------------
def d2_rsu_ph(log: RunLog) -> dict[str, np.ndarray]:
    out = {}
    for region in log.regions:
        m = log.rsu["residential"] == log.code(region)
        loss = np.full(log.rounds, np.nan)
        loss[log.rsu["round"][m]] = log.rsu["loss"][m]
        out[region] = loss
    return out


def ph_alarms(x: np.ndarray, lam: float) -> list[int]:
    ref = x[:BURN_IN]
    delta = 0.1 * (np.nanstd(ref) + 1e-9)
    out, quiet, n, mean, m, mmin = [], -1, 0, 0.0, 0.0, 0.0
    for r in range(len(x)):
        if np.isnan(x[r]):
            continue
        n += 1
        mean += (x[r] - mean) / n
        m += x[r] - mean - delta
        mmin = min(mmin, m)
        if r >= BURN_IN and r > quiet and m - mmin > lam:
            out.append(r)
            quiet, n, mean, m, mmin = r + QUIET, 0, 0.0, 0.0, 0.0
    return out


def d3_magnitude(log: RunLog) -> dict[str, np.ndarray]:
    vr, out = log.vr, {}
    for region in log.regions:
        m = _region_mask(log, region)
        var = np.full(log.rounds, np.nan)
        rounds, norms = vr["round"][m], vr["upd_norm"][m]
        for r in np.unique(rounds):
            v = norms[rounds == r]
            if len(v) >= 3:
                var[r] = v.var()
        out[region] = _zseries(var)
    return out


def _iqr_series(log: RunLog, keep: np.ndarray) -> np.ndarray:
    v = log.v2v
    rounds, d = v["round"][keep], v["cos_sketch"][keep]
    out = np.full(log.rounds, np.nan)
    for r in range(log.rounds):
        sel = (rounds > r - WINDOW) & (rounds <= r)
        if sel.sum() >= MIN_CONTACTS:
            q1, q3 = np.quantile(d[sel], [0.25, 0.75])
            out[r] = q3 - q1
    return _zseries(out)


def d4_v2v(log: RunLog) -> dict[str, np.ndarray]:
    s = _iqr_series(log, np.ones(len(log.v2v["round"]), bool)) if len(log.v2v.get("round", [])) else np.full(log.rounds, np.nan)
    return {region: s for region in log.regions}


def d4r_v2v_region(log: RunLog, located: bool = False) -> dict[str, np.ndarray]:
    v, out = log.v2v, {}
    for region in log.regions:
        res = log.code(region)
        keep = (v["res_a"] == res) & (v["res_b"] == res)
        if located:
            keep &= v["synced_a"] & v["synced_b"]
        out[region] = _iqr_series(log, keep)
    return out


def d5_v2v_located(log: RunLog) -> dict[str, np.ndarray]:
    return d4r_v2v_region(log, located=True)


def _kmeans(x: np.ndarray, k: int, rng: np.random.Generator, iters: int = 30) -> tuple[np.ndarray, np.ndarray]:
    centres = x[rng.choice(len(x), k, replace=False)]
    for _ in range(iters):
        lab = np.argmin(((x[:, None] - centres[None]) ** 2).sum(-1), axis=1)
        new = np.array([x[lab == j].mean(0) if (lab == j).any() else centres[j] for j in range(k)])
        if np.allclose(new, centres):
            break
        centres = new
    return centres, lab


def _silhouette(x: np.ndarray, lab: np.ndarray) -> float:
    d = np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1))
    s = []
    for i in range(len(x)):
        same = lab == lab[i]
        if same.sum() <= 1:
            s.append(0.0)
            continue
        a = d[i, same].sum() / (same.sum() - 1)
        b = min(d[i, lab == j].mean() for j in np.unique(lab) if j != lab[i])
        s.append((b - a) / max(a, b))
    return float(np.mean(s))


def d6_prototype(log: RunLog, seed: int = 0) -> dict[str, np.ndarray]:
    vr = log.vr
    rng = np.random.default_rng(seed)
    out = {region: np.full(log.rounds, np.nan) for region in log.regions}
    by_vehicle = defaultdict(list)
    for i in np.argsort(vr["round"], kind="stable"):
        by_vehicle[int(vr["vehicle"][i])].append(i)

    def proto(idx):
        s = vr["proto_sum"][idx].sum(0)
        n = vr["proto_n"][idx].sum(0).astype(float)
        p = np.where(n[:, None] > 0, s / np.maximum(n, 1)[:, None], 0.0)
        return p.reshape(-1)
    rounds_of = {v: vr["round"][idx] for v, idx in by_vehicle.items()}
    for r in range(BURN_IN, log.rounds):
        for region in log.regions:
            here = (vr["round"] == r) & _region_mask(log, region)
            cur, prev = [], []
            for v in np.unique(vr["vehicle"][here]):
                idx, rr = np.array(by_vehicle[int(v)]), rounds_of[int(v)]
                c, p = idx[(rr > r - PW) & (rr <= r)], idx[(rr > r - 2 * PW) & (rr <= r - PW)]
                if len(c) and len(p):
                    cur.append(proto(c))
                    prev.append(proto(p))
            if len(cur) < 6:
                continue
            cur, prev = np.array(cur), np.array(prev)
            best = (None, -1.0)
            for k in (2, 3, 4):
                if k >= len(cur):
                    break
                centres, lab = _kmeans(cur, k, rng)
                if len(np.unique(lab)) < 2:
                    continue
                sil = _silhouette(cur, lab)
                if sil > best[1]:
                    best = (centres, sil)
            if best[0] is None or best[1] < 0.25:        # one concept: no real drift detectable
                out[region][r] = 0.0
                continue
            c = best[0]
            a_cur = np.argmin(((cur[:, None] - c[None]) ** 2).sum(-1), axis=1)
            a_prev = np.argmin(((prev[:, None] - c[None]) ** 2).sum(-1), axis=1)
            out[region][r] = float(np.mean(a_cur != a_prev))
    return out


def d7_input(log: RunLog) -> dict[str, np.ndarray]:
    vr = log.vr
    out = {region: np.full(log.rounds, np.nan) for region in log.regions}
    flags = defaultdict(list)                        # round -> [(region, flagged)]
    b = vr["bright"].mean(axis=1)
    for v in np.unique(vr["vehicle"]):
        idx = np.where(vr["vehicle"] == v)[0]
        idx = idx[np.argsort(vr["round"][idx])]
        rr, x = vr["round"][idx], b[idx]
        if len(x) < 2 * WINDOW + 3:
            continue
        sd = np.std(x[:max(2 * WINDOW, min(len(x), 12))]) + 1e-6
        for j in range(2 * WINDOW, len(x)):
            change = abs(x[j - WINDOW + 1:j + 1].mean() - x[j - 2 * WINDOW + 1:j - WINDOW + 1].mean()) / sd
            flags[int(rr[j])].append((vr["region"][idx[j]], change > 3.0))
    for r, f in flags.items():
        for region in log.regions:
            sel = [x[1] for x in f if x[0] == log.code(region)]
            if len(sel) >= 3:
                out[region][r] = float(np.mean(sel))
    return out


STAT_DETECTORS = {"D3_magnitude": d3_magnitude, "D4_v2v": d4_v2v, "D4r_v2v_region": d4r_v2v_region,
                  "D5_v2v_located": d5_v2v_located, "D6_prototype": d6_prototype, "D7_input": d7_input}


def detector_alarms(log: RunLog) -> dict:
    """Threshold -> alarms function per detector and region (thresholds chosen later)."""
    stats = {name: f(log) for name, f in STAT_DETECTORS.items()}
    rsu = d2_rsu_ph(log)
    d1 = d1_fedalert(log)
    out = {"stats": stats, "rsu_loss": rsu, "d1": d1}
    if "pub_errors" in log.vr:
        out["d8"] = d8_series(log)
    return out


def alarms_at(log: RunLog, prepared: dict, detector: str, tau: float) -> dict[str, list[int]]:
    if detector == "D1_fedalert":
        return d1_alarms(log, prepared["d1"], tau)
    if detector == "D2_rsu_ph":
        return {region: ph_alarms(prepared["rsu_loss"][region], tau) for region in log.regions}
    if detector == "D8_ddm":
        series = prepared.get("d8") or d8_series(log)
        return {region: ddm_alarms(series[region], tau) for region in log.regions}
    return {region: alarms(prepared["stats"][detector][region], tau) for region in log.regions}


DETECTORS = ["D1_fedalert", "D2_rsu_ph"] + list(STAT_DETECTORS)
NATIVE = {"D1_fedalert": 0.10}                     # published settings, reported alongside calibrated ones


# ---- D8 (added for the strengthened study): DDM on the published model's error rate ----------------
# DareFL (Drainakis et al., IFIP Networking 2024) schedules retraining with the Drift Detection Method
# (Gama et al., 2004). Here each region's stream is the published model's errors on its trained vehicles'
# batches, one block per round: p = errors / examples since the last reset, s = sqrt(p (1 - p) / N);
# (p_min, s_min) are kept at the minimum of p + s once N >= DDM_MIN_N; alarm when p + s >= p_min + lam s_min
# (lam = 3 in the original; calibrated here like every other threshold). After an alarm the test restarts.
DDM_MIN_N = 30


def d8_series(log: RunLog) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    vr, out = log.vr, {}
    if "pub_errors" not in vr:
        raise KeyError("D8 needs the pub_errors signal (logs from the strengthened study onwards)")
    n_ex = vr["proto_n"].sum(axis=1)
    for region in log.regions:
        m = _region_mask(log, region)
        e = np.bincount(vr["round"][m], weights=vr["pub_errors"][m], minlength=log.rounds)
        n = np.bincount(vr["round"][m], weights=n_ex[m], minlength=log.rounds)
        out[region] = (e, n)
    return out


def ddm_alarms(series: tuple[np.ndarray, np.ndarray], lam: float) -> list[int]:
    e_s, n_s = series
    out, quiet = [], -1
    E = N = 0.0
    best = np.inf
    pmin = smin = None
    for r in range(len(e_s)):
        if n_s[r] <= 0:
            continue
        E += e_s[r]
        N += n_s[r]
        p = E / N
        s = np.sqrt(max(p * (1 - p), 1e-12) / N)
        if N >= DDM_MIN_N and p + s < best:
            best, pmin, smin = p + s, p, s
        if r >= BURN_IN and r > quiet and pmin is not None and p + s >= pmin + lam * smin:
            out.append(r)
            quiet = r + QUIET
            E = N = 0.0
            best, pmin, smin = np.inf, None, None
    return out
