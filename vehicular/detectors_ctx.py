"""Context-aware variants of the work-3 detectors (redesign after gate G1 of P1/P2).

P1/P2 showed three sources of false alarms under location drift (docs/STATUS_work3.md):
  1. FedAlert keeps one baseline per vehicle, built in the region where the vehicle started, so
     a crossing into a region with different data looks like drift;
  2. V2V statistics use a fixed time window, so in a region with few contacts they are estimated
     from few pairs and their noise depends on the region's traffic;
  3. statistics are standardised against the first 30 min, while the regional models are still
     settling after warm-up.
The variants below change only these three things.

  D1c fedalert_ctx  FedAlert with one baseline per (vehicle, region), built from the vehicle's first
                    CALIB (20) trained rounds in the region after it took the region's model ("synced");
                    only synced rounds are evaluated; the CUSUM restarts at every new visit. The
                    server rule (critical mass + divergence check) and re-baselining after an alarm
                    are FedAlert's.
  D3c magnitude_ctx update-norm variance over the region's synced trained vehicles, robust rolling Z.
  D4c v2v_region_ctx  IQR of sketch cosine distances over the last N_CONTACTS contacts with both ends
                    in the region (count window), robust rolling Z.
  D5c v2v_located_ctx as D4c, both ends also synced to the region's model.

Robust rolling Z: (x_r - median) / (1.4826 MAD) of the statistic over rounds [r - REF, r - GAP),
so the reference follows slow changes of the regional models but not a change of the last GAP rounds.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .detectors import BURN_IN, QUIET, RECAL, REGIONS, RunLog, alarms

N_CONTACTS, REF, GAP, MIN_REF = 30, 360, 60, 60
CALIB = 20             # D1c baseline rounds (FedAlert native: 10); set in the development stage, see work3_p12bis.md


def rolling_z(x: np.ndarray, ref: int = REF, gap: int = GAP) -> np.ndarray:
    out = np.full(len(x), np.nan)
    for r in range(len(x)):
        w = x[max(0, r - ref):max(0, r - gap)]
        w = w[~np.isnan(w)]
        if len(w) >= MIN_REF and not np.isnan(x[r]):
            med = np.median(w)
            mad = 1.4826 * np.median(np.abs(w - med)) + 1e-9
            out[r] = (x[r] - med) / mad
    return out


# ---- D1c --------------------------------------------------------------------------------
def d1c_prepare(log: RunLog) -> dict:
    vr = log.vr
    rows_by_round = defaultdict(list)
    for i in np.lexsort((vr["vehicle"], vr["round"])):
        rows_by_round[int(vr["round"][i])].append(i)
    return {"rows_by_round": rows_by_round}


def d1c_alarms(log: RunLog, prep: dict, critical_mass: float, z_thr=1.8, delta=0.05, h=5.0,
               div_thr=0.002, min_reporters=0) -> dict[str, list[int]]:
    vr = log.vr
    state, last_region = {}, {}
    out = {region: [] for region in log.regions}
    quiet = {region: -1 for region in log.regions}
    for r in range(log.rounds):
        alerts = {region: [] for region in log.regions}
        for i in prep["rows_by_round"].get(r, ()):
            v = int(vr["vehicle"][i])
            region = log.regions[int(vr["region"][i])]
            new_visit = last_region.get(v) != region
            last_region[v] = region
            if not vr["synced_here"][i]:
                continue
            s = state.setdefault((v, region), {"buf": [], "need": CALIB, "base": None, "cpos": 0.0, "cneg": 0.0})
            if new_visit:
                s["cpos"], s["cneg"] = 0.0, 0.0
            loss, g = float(vr["ce_loss"][i]), float(vr["grad_norm"][i])
            if s["base"] is None:
                s["buf"].append((loss, g))
                if len(s["buf"]) >= s["need"]:
                    a = np.array(s["buf"])
                    s["base"] = (a[:, 0].mean(), a[:, 1].mean(), a[:, 1].std() + 1e-6)
                    s["buf"], s["cpos"], s["cneg"] = [], 0.0, 0.0
                continue
            lm, gm, gs = s["base"]
            dev = loss - lm
            s["cpos"] = max(0.0, s["cpos"] + dev - delta)
            s["cneg"] = max(0.0, s["cneg"] - dev - delta)
            alert = (g - gm) / gs > z_thr or max(s["cpos"], s["cneg"]) > h
            alerts[region].append((v, alert, float(vr["div_l2"][i])))
        for region in log.regions:
            a = alerts[region]
            if r < BURN_IN or r <= quiet[region] or not a or len(a) < min_reporters:
                continue
            rate = np.mean([x[1] for x in a])
            alerted = [x for x in a if x[1]][:3]
            if rate >= critical_mass and alerted and np.mean([x[2] for x in alerted]) > div_thr:
                out[region].append(r)
                quiet[region] = r + QUIET
                for v, _, _ in a:                      # FedAlert re-baselining, in this region's context
                    state[(v, region)].update({"base": None, "buf": [], "need": RECAL})
    return out


# ---- D3c, D4c, D5c ------------------------------------------------------------------------
def d3c_magnitude(log: RunLog) -> dict[str, np.ndarray]:
    vr, out = log.vr, {}
    for region in log.regions:
        m = (vr["region"] == log.code(region)) & vr["synced_here"]
        var = np.full(log.rounds, np.nan)
        rounds, norms = vr["round"][m], vr["upd_norm"][m]
        for r in np.unique(rounds):
            v = norms[rounds == r]
            if len(v) >= 3:
                var[r] = v.var()
        out[region] = rolling_z(var)
    return out


def _count_iqr(log: RunLog, keep: np.ndarray) -> np.ndarray:
    v = log.v2v
    order = np.argsort(v["round"][keep], kind="stable")
    rounds, d = v["round"][keep][order], v["cos_sketch"][keep][order].astype(float)
    out = np.full(log.rounds, np.nan)
    end = np.searchsorted(rounds, np.arange(log.rounds), side="right")
    for r in range(log.rounds):
        e = end[r]
        if e >= N_CONTACTS and r - rounds[e - N_CONTACTS] < GAP:   # the window must be recent
            q1, q3 = np.quantile(d[e - N_CONTACTS:e], [0.25, 0.75])
            out[r] = q3 - q1
    return out


def d4c_v2v_region(log: RunLog, located: bool = False) -> dict[str, np.ndarray]:
    v, out = log.v2v, {}
    for region in log.regions:
        res = log.code(region)
        keep = (v["res_a"] == res) & (v["res_b"] == res)
        if located:
            keep &= v["synced_a"] & v["synced_b"]
        out[region] = rolling_z(_count_iqr(log, keep))
    return out


def d5c_v2v_located(log: RunLog) -> dict[str, np.ndarray]:
    return d4c_v2v_region(log, located=True)


STAT_DETECTORS_CTX = {"D3c_magnitude": d3c_magnitude, "D4c_v2v_region": d4c_v2v_region,
                      "D5c_v2v_located": d5c_v2v_located}
DETECTORS_CTX = ["D1c_fedalert"] + list(STAT_DETECTORS_CTX)


def prepare_ctx(log: RunLog) -> dict:
    return {"stats": {name: f(log) for name, f in STAT_DETECTORS_CTX.items()}, "d1c": d1c_prepare(log)}


def alarms_ctx(log: RunLog, prepared: dict, detector: str, tau: float) -> dict[str, list[int]]:
    if detector == "D1c_fedalert":
        return d1c_alarms(log, prepared["d1c"], tau)
    return {region: alarms(prepared["stats"][detector][region], tau) for region in log.regions}
