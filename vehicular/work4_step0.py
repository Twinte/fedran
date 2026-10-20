"""Work 4 step 0: does drift that travels with vehicles leave an early, label-free signal?
(docs/protocols/work4_step0.md). Offline on the work 3 P4 logs, CPU only, run once.

    python -m vehicular.work4_step0 --out artifacts/work4/step0                 # P4 logs (frozen protocol)
    python -m vehicular.work4_step0 --dev --out artifacts/work4/step0_dev       # readiness logs (validation pools)

All signals are read from CARAVAN's runs (p4_trig_D1c_val): a mechanism added on top of CARAVAN sees exactly
these logs until it first acts. Rounds are 10 s; round 0 = 07:00, the run ends at round 720 (09:00).

Proxies (label-free: the server sees the region of each trained vehicle-round, its synced flag and the values
the vehicle reports; it never sees the conversion flags):
  R0_pop_err     mean error rate of the region's published model on its synced vehicles' batches (population,
                 no cooperation; reference)
  M1_neigh_kept  alarm in g at every adaptation that a neighbour of g keeps after validation (CARAVAN's own
                 decisions; the "precautionary adaptation" form of the neighbour warning)
  M2_err         arrivals vs others: error-rate gap of the published model between g's vehicles that were in
                 region h within the last L rounds and g's other vehicles (max over h)
  M2_loss        as M2_err, on the vehicle's own pre-update training loss (FedAlert's loss signal)
  M2_dir         as M2_err, cosine distance between the two groups' mean update sketches
  M3_v2v         V2V contacts inside g: mean sketch cosine distance of mixed pairs (one recent visitor of h, one
                 not) minus that of pairs with no recent visitor (count windows of N_CONTACTS contacts, max over h)
Rows count only when the vehicle is synced to g and at least SKIP rounds into its visit (crossing transient).
Continuous proxies are robust Z-scores against the fixed reference rounds [180, 360) (07:30-08:00, before any
onset in every condition); alarms (Z > tau, quiet QUIET rounds after an alarm) count from round 360.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .detectors import QUIET, RunLog
from .detectors_ctx import rolling_z

END, REF, EVAL_START = 720, (180, 360), 360
W, L, SKIP, N_CONTACTS, CONTACT_GAP = 12, 60, 3, 30, 60
MIN_GROUP, MIN_REF, MIN_AUC = 3, 30, 5
LEAD_MIN = 30                     # rounds = 5 min
FA_BUDGET = 0.5                   # false alarms per region-hour (work 3 budget)
TAU_GRID = [round(x, 2) for x in np.arange(1.5, 20.01, 0.25)]
PROXIES = ("R0_pop_err", "M1_neigh_kept", "M2_err", "M2_loss", "M2_dir", "M3_v2v")
CONTINUOUS = ("R0_pop_err", "M2_err", "M2_loss", "M2_dir", "M3_v2v")
COOPERATIVE = ("M1_neigh_kept", "M2_err", "M2_loss", "M2_dir", "M3_v2v")
AUC_SIGNALS = ("err", "loss", "grad_norm", "div_l2", "dir")

REGIONS = {"districts": ("D0", "D1", "D2", "D3"), "road": ("city street", "residential")}
ONSETS = {"districts": {"D3": 360, "D2": 420, "D1": 480, "D0": 540}, "road": {"city street": 360, "residential": 480}}
ORIGIN = {"districts": "D3", "road": "city street"}
NEIGHBOURS = {"districts": {"D0": ("D1",), "D1": ("D0", "D2"), "D2": ("D1", "D3"), "D3": ("D2",)},
              "road": {"city street": ("residential",), "residential": ("city street",)}}
T975 = {1: 12.7062, 2: 4.302653, 3: 3.182446, 5: 2.570582, 11: 2.200985, 17: 2.109816}


# ---- data sets ------------------------------------------------------------------------------------------------
class P4:
    root = Path("artifacts/work3_live/p4")
    blocks = ([("districts", t, a, s) for t in (42, 43, 44) for a in ("dA", "dB") for s in (1, 2)]
              + [("road", 44, a, s) for a in ("cDay_rNight", "cNight_rDay") for s in (1, 2, 3)])
    changes = ("nochange", "S1", "S2")
    policy = {"caravan": "p4_trig_D1c_val", "flash": "p4_flash"}

    def path(self, block, change, role):
        layout, traffic, assignment, seed = block
        return self.root / f"{layout}_t{traffic}_{change}" / "runs" / assignment / f"seed{seed}" / self.policy[role]


class Dev:
    """Readiness logs (validation pools, districts, traffic 42): only for developing this code."""
    root = Path("artifacts/work3_live/districts")
    blocks = [("districts", 42, a, s) for a in ("dA", "dB") for s in (1, 2)]
    changes = ("nochange", "S2")
    policy = {"caravan": "p3_trig_D1c_m5_val", "flash": "p3_trig_D1c_m5"}   # no Flash run: pipeline check only

    def path(self, block, change, role):
        return self.root / f"ready_{change}" / "runs_ready5" / block[2] / f"seed{block[3]}" / self.policy[role]


# ---- per-run preparation ----------------------------------------------------------------------------------------
def prepare_rows(log: RunLog) -> dict:
    vr = log.vr
    rnd, veh, reg = vr["round"].astype(int), vr["vehicle"].astype(int), vr["region"].astype(int)
    k, n = len(log.regions), len(rnd)
    order = np.lexsort((rnd, veh))
    visit_age, recent = np.zeros(n, int), np.zeros((n, k), bool)
    last_seen, current = {}, {}
    for i in order:                              # the server's view: the region of each trained vehicle-round
        v, r, g = veh[i], rnd[i], reg[i]
        if current.get(v, (None,))[0] != g:
            current[v] = (g, r)
        visit_age[i] = r - current[v][1]
        seen = last_seen.setdefault(v, np.full(k, -10**9))
        recent[i] = r - seen <= L
        recent[i, g] = False
        seen[g] = r
    sk = vr["sketch"].astype(np.float32)
    return {"rnd": rnd, "veh": veh, "reg": reg, "order": order, "visit_age": visit_age, "recent": recent,
            "ok": vr["synced_here"].astype(bool) & (visit_age >= SKIP), "conv": vr["converted"].astype(bool),
            "err": vr["pub_errors"] / np.maximum(1, vr["proto_n"].sum(1)), "loss": vr["ce_loss"].astype(float),
            "grad_norm": vr["grad_norm"].astype(float), "div_l2": vr["div_l2"].astype(float),
            "sketch": sk / (np.linalg.norm(sk, axis=1, keepdims=True) + 1e-12)}


def _window(mask, values, rnd):
    s = np.zeros((END,) + values.shape[1:])
    c = np.zeros(END)
    np.add.at(s, rnd[mask], values[mask])
    np.add.at(c, rnd[mask], 1)
    cs, cc = np.cumsum(s, axis=0), np.cumsum(c)
    cs[W:] = cs[W:] - cs[:-W].copy()
    cc[W:] = cc[W:] - cc[:-W].copy()
    return cs, cc


def _cos_dist(a, b):
    return 1 - (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)


def group_gap(R: dict, g: int, h: int, signal: str) -> np.ndarray:
    base = R["ok"] & (R["reg"] == g)
    a, b = base & R["recent"][:, h], base & ~R["recent"][:, h]
    vals = R["sketch"] if signal == "dir" else R[signal]
    sa, ca = _window(a, vals, R["rnd"])
    sb, cb = _window(b, vals, R["rnd"])
    out = np.full(END, np.nan)
    m = (ca >= MIN_GROUP) & (cb >= MIN_GROUP)
    if signal == "dir":
        out[m] = _cos_dist(sa[m] / ca[m, None], sb[m] / cb[m, None])
    else:
        out[m] = sa[m] / ca[m] - sb[m] / cb[m]
    return out


def population(R: dict, g: int) -> np.ndarray:
    s, c = _window(R["ok"] & (R["reg"] == g), R["err"], R["rnd"])
    out = np.full(END, np.nan)
    m = c >= MIN_GROUP
    out[m] = s[m] / c[m]
    return out


def _count_mean(rounds: np.ndarray, d: np.ndarray) -> np.ndarray:
    o = np.argsort(rounds, kind="stable")
    rounds, d = rounds[o], d[o]
    out = np.full(END, np.nan)
    end = np.searchsorted(rounds, np.arange(END), side="right")
    cs = np.concatenate([[0.0], np.cumsum(d)])
    for r in range(END):
        e = end[r]
        if e >= N_CONTACTS and r - rounds[e - N_CONTACTS] < CONTACT_GAP:
            out[r] = (cs[e] - cs[e - N_CONTACTS]) / N_CONTACTS
    return out


def v2v_gap(log: RunLog, R: dict, g: int, h: int, latest) -> np.ndarray:
    v = log.v2v
    keep = (v["res_a"].astype(int) == g) & (v["res_b"].astype(int) == g) & v["synced_a"] & v["synced_b"]
    mixed_r, mixed_d, pure_r, pure_d = [], [], [], []
    for r, a, b, d in zip(v["round"][keep], v["a"][keep], v["b"][keep], v["cos_sketch"][keep]):
        ia, ib = latest(int(a), int(r)), latest(int(b), int(r))
        if ia is None or ib is None or R["reg"][ia] != g or R["reg"][ib] != g:
            continue
        if R["visit_age"][ia] + r - R["rnd"][ia] < SKIP or R["visit_age"][ib] + r - R["rnd"][ib] < SKIP:
            continue
        ta, tb = R["recent"][ia, h], R["recent"][ib, h]
        if ta != tb:
            mixed_r.append(r), mixed_d.append(d)
        elif not ta:
            pure_r.append(r), pure_d.append(d)
    if len(mixed_r) < N_CONTACTS or len(pure_r) < N_CONTACTS:
        return np.full(END, np.nan)
    return _count_mean(np.array(mixed_r), np.array(mixed_d, float)) - _count_mean(np.array(pure_r), np.array(pure_d, float))


def latest_row(R: dict):
    by_vehicle = {}
    for i in R["order"]:
        by_vehicle.setdefault(int(R["veh"][i]), []).append(i)
    rounds = {v: R["rnd"][np.array(ix)] for v, ix in by_vehicle.items()}
    idx = {v: np.array(ix) for v, ix in by_vehicle.items()}

    def latest(v: int, r: int):
        if v not in rounds:
            return None
        j = np.searchsorted(rounds[v], r, side="right") - 1
        return int(idx[v][j]) if j >= 0 else None
    return latest


def z_fixed(x: np.ndarray) -> np.ndarray:
    w = x[REF[0]:REF[1]]
    w = w[~np.isnan(w)]
    out = np.full(END, np.nan)
    if len(w) >= MIN_REF:
        med = np.median(w)
        out[EVAL_START:] = (x[EVAL_START:] - med) / (1.4826 * np.median(np.abs(w - med)) + 1e-9)
    return out


def z_rolling(x: np.ndarray) -> np.ndarray:
    out = rolling_z(x)
    out[:EVAL_START] = np.nan
    return out


def fast_alarms(z: np.ndarray, tau: float) -> list[int]:
    out, quiet = [], -1
    for r in np.flatnonzero(np.nan_to_num(z, nan=-np.inf) > tau):
        if r > quiet:
            out.append(int(r))
            quiet = r + QUIET
    return out


def analyse_run(path: Path, layout: str) -> dict:
    log = RunLog(path)
    assert log.rounds == END, (path, log.rounds)
    regions = REGIONS[layout]
    assert tuple(log.regions) == regions, (path, log.regions)
    R = prepare_rows(log)
    latest = latest_row(R)
    m = json.loads((path / "manifest.json").read_text())
    raw = {p: {} for p in CONTINUOUS}
    for gi, g in enumerate(regions):
        others = [hi for hi in range(len(regions)) if hi != gi]
        raw["R0_pop_err"][g] = population(R, gi)
        for p, sig in (("M2_err", "err"), ("M2_loss", "loss"), ("M2_dir", "dir")):
            raw[p][g] = np.fmax.reduce([group_gap(R, gi, h, sig) for h in others])
        raw["M3_v2v"][g] = np.fmax.reduce([v2v_gap(log, R, gi, h, latest) for h in others])
    kept = {g: sorted(d["round"] for d in m["policy"].get("validation", {}).get(g, []) if d["keep"]) for g in regions}
    m1 = {g: sorted({r for h in NEIGHBOURS[layout][g] for r in kept[h] if EVAL_START <= r < END}) for g in regions}
    exposure, auc, carriers = {}, {}, {}
    onsets = ONSETS[layout]
    for gi, g in enumerate(regions):
        conv_rows = np.flatnonzero(R["conv"] & (R["reg"] == gi))
        exposure[g] = int(R["rnd"][conv_rows].min()) if len(conv_rows) else None
        if exposure[g] is None:
            continue
        pre = (R["reg"] == gi) & (R["rnd"] >= exposure[g]) & (R["rnd"] < onsets[g])
        carriers[g] = int(len(np.unique(R["veh"][pre & R["conv"]])))
        sel = pre & R["ok"]
        pos, neg = sel & R["conv"], sel & ~R["conv"]
        if pos.sum() >= MIN_AUC and neg.sum() >= MIN_AUC:
            ref = R["sketch"][neg].mean(0, keepdims=True)
            dir_ = 1 - (R["sketch"] @ ref.T).ravel() / (np.linalg.norm(ref) + 1e-12)
            vals = {s: (dir_ if s == "dir" else R[s]) for s in AUC_SIGNALS}
            auc[g] = {s: _auc(vals[s][pos], vals[s][neg]) for s in AUC_SIGNALS} | {"n_conv": int(pos.sum()),
                                                                                       "n_other": int(neg.sum())}
    return {"raw": raw, "m1": m1, "caravan_alarms": {g: list(m["policy"]["alarms"].get(g, [])) for g in regions},
            "exposure": exposure, "carriers_before_onset": carriers, "auc": auc}


def _auc(pos: np.ndarray, neg: np.ndarray) -> float:
    x = np.concatenate([pos, neg])
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    ranks = (starts + (counts + 1) / 2.0)[inv]
    n1, n0 = len(pos), len(neg)
    return float((ranks[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# ---- gap decomposition ------------------------------------------------------------------------------------------
def gap_cells(ds, block, change: str, run: dict) -> dict:
    layout = block[0]
    regions, onsets = REGIONS[layout], ONSETS[layout]
    c = dict(np.load(ds.path(block, change, "caravan") / "p3" / "vehicle_eval.npz"))
    f = dict(np.load(ds.path(block, change, "flash") / "p3" / "vehicle_eval.npz"))
    assert np.array_equal(c["round"], f["round"]) and np.array_equal(c["vehicle"], f["vehicle"]), block
    w = c["round"] >= 180
    rnd, reg, diff = c["round"][w], c["region"][w].astype(int), (f["macro"] - c["macro"])[w]
    n = len(rnd)
    cells = {}
    for gi, g in enumerate(regions):
        role = "origin" if g == ORIGIN[layout] else "reached"
        e = run["exposure"][g] if run["exposure"][g] is not None else END
        tc = first_after(run["caravan_alarms"][g], e)
        period = np.where(rnd < e, "before_exposure",
                          np.where(rnd >= tc, "after_alarm",
                                   np.where(rnd < onsets[g], "carried_undetected", "own_undetected")))
        for p in ("before_exposure", "carried_undetected", "own_undetected", "after_alarm"):
            sel = (reg == gi) & (period == p)
            cells[f"{role}|{p}"] = cells.get(f"{role}|{p}", 0.0) + 100 * float(diff[sel].sum()) / n
    cells["total"] = 100 * float(diff.sum()) / n
    return cells


def first_after(alarms: list[int], start: int) -> int:
    later = [r for r in alarms if r >= start]
    return min(later) if later else END


def mean_ci(x: list[float]) -> dict:
    x = np.asarray(x, float)
    if len(x) < 2:
        return {"mean": float(x.mean()) if len(x) else None, "n": len(x)}
    half = T975.get(len(x) - 1, 2.0) * x.std(ddof=1) / np.sqrt(len(x))
    return {"mean": float(x.mean()), "ci95": [float(x.mean() - half), float(x.mean() + half)], "n": len(x)}


# ---- main ---------------------------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dev", action="store_true")
    args = ap.parse_args()
    ds = Dev() if args.dev else P4()
    runs = {}
    for b in ds.blocks:
        for ch in ds.changes:
            runs[(b, ch)] = analyse_run(ds.path(b, ch, "caravan"), b[0])
            print("done", b, ch, flush=True)
    out = {"protocol": "docs/protocols/work4_step0.md", "dataset": "dev (readiness)" if args.dev else "P4 test pools",
           "calibration": {}, "detection": {}, "sensitivity_rolling_z": {}, "oracle_auc": {}, "descriptive": {},
           "gap": {}}
    units = []
    for variant, zf in (("fixed", z_fixed), ("rolling", z_rolling)):
        z = {k: {p: {g: zf(x) for g, x in r["raw"][p].items()} for p in CONTINUOUS} for k, r in runs.items()}
        tau = calibrate(ds, runs, z)
        res = detection(ds, runs, z, tau, units if variant == "fixed" else None)
        if variant == "fixed":
            out["calibration"], out["detection"] = tau, res
        else:
            out["sensitivity_rolling_z"] = {"calibration": tau, "detection": res}
    out["oracle_auc"] = oracle_auc(ds, runs)
    out["descriptive"] = descriptive(ds, runs)
    for ch in ds.changes:
        if ch == "nochange":
            continue
        cells = [gap_cells(ds, b, ch, runs[(b, ch)]) for b in ds.blocks]
        out["gap"][ch] = {}
        for name, idx in subsets(ds).items():
            out["gap"][ch][name] = {k: mean_ci([cells[i][k] for i in idx]) for k in cells[0]}
    out["verdict"] = verdict(out["detection"], "S2")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "step0_analysis.json").write_text(json.dumps(out, indent=1, default=float))
    with open(args.out / "step0_units.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(units[0]))
        wr.writeheader()
        wr.writerows(units)
    print(json.dumps({"calibration": out["calibration"], "verdict": out["verdict"]}, indent=1, default=float))


def subsets(ds) -> dict:
    sets = {"all": list(range(len(ds.blocks)))}
    for layout in ("districts", "road"):
        idx = [i for i, b in enumerate(ds.blocks) if b[0] == layout]
        if idx:
            sets[layout] = idx
    return sets


def proxy_alarms(run_key, runs, z, tau, proxy, g) -> list[int]:
    if proxy == "M1_neigh_kept":
        return runs[run_key]["m1"][g]
    t = tau.get(proxy)
    return [] if t is None else fast_alarms(z[run_key][proxy][g], t)


def calibrate(ds, runs, z) -> dict:
    """Per layout: smallest tau on the grid with <= FA_BUDGET alarms per region-hour over the no-change runs."""
    out = {}
    for layout in REGIONS:
        keys = [(b, "nochange") for b in ds.blocks if b[0] == layout]
        if not keys:
            continue
        region_hours = len(keys) * len(REGIONS[layout]) * (END - EVAL_START) / 360
        cal = {}
        for p in CONTINUOUS:
            cal[p] = None
            for t in TAU_GRID:
                n = sum(len(fast_alarms(z[k][p][g], t)) for k in keys for g in REGIONS[layout])
                if n / region_hours <= FA_BUDGET:
                    cal[p] = t
                    break
            cal[f"{p}|fa_per_rh"] = (None if cal[p] is None else
                                     sum(len(fast_alarms(z[k][p][g], cal[p])) for k in keys for g in REGIONS[layout])
                                     / region_hours)
        n1 = sum(len(runs[k]["m1"][g]) for k in keys for g in REGIONS[layout])
        cal["M1_neigh_kept"] = "no threshold"
        cal["M1_neigh_kept|fa_per_rh"] = n1 / region_hours
        cal["M1_neigh_kept|eligible"] = n1 / region_hours <= FA_BUDGET
        cal["region_hours"] = region_hours
        out[layout] = cal
    return out


def eligible(tau: dict, layout: str, p: str) -> bool:
    c = tau[layout]
    return c["M1_neigh_kept|eligible"] if p == "M1_neigh_kept" else c[p] is not None


def detection(ds, runs, z, tau, units) -> dict:
    out = {}
    for ch in ds.changes:
        if ch == "nochange":
            continue
        out[ch] = {}
        for p in PROXIES:
            block_ok, leads, detected, pre_fa, n_units = [], [], 0, 0, 0
            per_layout = {}
            for b in ds.blocks:
                layout = b[0]
                run = runs[(b, ch)]
                ok_layout = eligible(tau, layout, p)
                lt = tau[layout] if p == "M1_neigh_kept" else {p: tau[layout][p]}
                block_leads = []
                for g in REGIONS[layout]:
                    if g == ORIGIN[layout] or run["exposure"][g] is None:
                        continue
                    e = run["exposure"][g]
                    tc = first_after(run["caravan_alarms"][g], e)
                    al = proxy_alarms((b, ch), runs, z, lt, p, g) if ok_layout else []
                    tp = first_after(al, e)
                    lead = (tc - tp) if tp < END else None
                    pre_fa += sum(1 for r in al if EVAL_START <= r < e)
                    n_units += 1
                    detected += tp < END
                    block_leads.append(-np.inf if lead is None else lead)
                    if lead is not None:
                        leads.append(lead)
                    if units is not None:
                        units.append({"change": ch, "proxy": p, "block": "|".join(map(str, b)), "region": g,
                                      "onset": ONSETS[layout][g], "exposure": e, "caravan_first_alarm": tc,
                                      "caravan_detected": tc < END, "proxy_first_alarm": tp if tp < END else "",
                                      "lead_rounds": "" if lead is None else lead,
                                      "pre_exposure_alarms": sum(1 for r in al if EVAL_START <= r < e)})
                success = bool(block_leads) and float(np.median(block_leads)) >= LEAD_MIN
                block_ok.append(success)
                per_layout.setdefault(layout, []).append(success)
            out[ch][p] = {"blocks_success": int(sum(block_ok)), "blocks": len(block_ok),
                          "passes": int(sum(block_ok)) > len(block_ok) / 2,
                          "units": n_units, "units_detected": int(detected),
                          "units_lead_ge_5min": int(sum(1 for x in leads if x >= LEAD_MIN)),
                          "lead_min_median_detected": float(np.median(leads)) / 6 if leads else None,
                          "lead_min_quartiles_detected": [float(np.quantile(leads, q)) / 6 for q in (0.25, 0.75)]
                          if leads else None,
                          "pre_exposure_alarms": int(pre_fa),
                          "blocks_success_by_layout": {k: f"{sum(v)}/{len(v)}" for k, v in per_layout.items()}}
    return out


def verdict(det: dict, ch: str) -> dict:
    if ch not in det:
        return {"verdict": "n/a"}
    passing = [p for p in PROXIES if det[ch][p]["passes"]]
    coop = [p for p in passing if p in COOPERATIVE]
    if coop:
        v = "GO: a cooperative label-free proxy gives >= 5 min lead over CARAVAN in most blocks"
    elif passing:
        v = "GO (POPULATION SIGNAL ONLY): only the non-cooperative population signal R0 gives the lead"
    else:
        v = "NO-GO: no label-free proxy gives >= 5 min lead over CARAVAN in most blocks within the false-alarm budget"
    note = ("the population signal R0 also passes: the lead alone does not show that cooperation is needed; "
            "step 1 must compare every mechanism against R0") if coop and "R0_pop_err" in passing else ""
    return {"level": ch, "passing": passing, "verdict": v, "population_also_passes": "R0_pop_err" in passing,
            "note": note}


def oracle_auc(ds, runs) -> dict:
    out = {}
    for ch in ds.changes:
        if ch == "nochange":
            continue
        vals = {s: [] for s in AUC_SIGNALS}
        n = 0
        for b in ds.blocks:
            for g, a in runs[(b, ch)]["auc"].items():
                if g == ORIGIN[b[0]]:
                    continue
                n += 1
                for s in AUC_SIGNALS:
                    vals[s].append(a[s])
        out[ch] = {"units": n, **{s: {"median": float(np.median(v)), "q25": float(np.quantile(v, 0.25)),
                                      "q75": float(np.quantile(v, 0.75))} if v else None for s, v in vals.items()}}
    return out


def descriptive(ds, runs) -> dict:
    out = {}
    for ch in ds.changes:
        if ch == "nochange":
            continue
        rows = []
        for b in ds.blocks:
            r = runs[(b, ch)]
            for g in REGIONS[b[0]]:
                e = r["exposure"][g]
                tc = first_after(r["caravan_alarms"][g], e if e is not None else EVAL_START)
                rows.append({"layout": b[0], "region": g, "origin": g == ORIGIN[b[0]],
                             "exposure_minus_onset_min": None if e is None else (e - ONSETS[b[0]][g]) / 6,
                             "carriers_before_onset": r["carriers_before_onset"].get(g),
                             "caravan_detected": tc < END,
                             "caravan_alarm_minus_onset_min": (tc - ONSETS[b[0]][g]) / 6 if tc < END else None})
        summ = {}
        for role in ("origin", "reached"):
            sel = [x for x in rows if x["origin"] == (role == "origin")]
            em = [x["exposure_minus_onset_min"] for x in sel if x["exposure_minus_onset_min"] is not None]
            cm = [x["caravan_alarm_minus_onset_min"] for x in sel if x["caravan_alarm_minus_onset_min"] is not None]
            car = [x["carriers_before_onset"] for x in sel if x["carriers_before_onset"] is not None]
            summ[role] = {"units": len(sel), "caravan_detected": sum(x["caravan_detected"] for x in sel),
                          "exposure_minus_onset_min_median": float(np.median(em)) if em else None,
                          "carriers_before_onset_median": float(np.median(car)) if car else None,
                          "caravan_alarm_minus_onset_min_median": float(np.median(cm)) if cm else None}
        out[ch] = {"summary": summ, "rows": rows}
    return out


if __name__ == "__main__":
    main()
