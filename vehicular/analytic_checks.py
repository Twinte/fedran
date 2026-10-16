"""Exploratory, post hoc checks of the analytical propositions
(paper section "Analytical Model of Crossing Drift"). Not part of any frozen plan.

  C1 envelope      Prop. 1: control-adjusted arrival gap per crossing direction
                   against marginal and class-conditional MMD (BDD100K corrected
                   campaign), and warm-model off-domain loss over the 12 domains.
  C2 class MMD     class-conditional MMD (mean over supported classes) for the
                   BDD100K and SHIFT training pools; training-free.
  C3 floors        Prop. 3: gap and retention loss at 120 s of collaborating
                   vehicles against the floors predicted by the shared-init warm
                   models on validation pools: G_inf = S(s,s) - S(d,d),
                   L_inf = S(s,s) - S(d on s).
  C4 recovery      Prop. 3: partial incorporation (alpha = 0.3, corrected
                   mitigation runs) against full incorporation on the same
                   crossings; effective alpha fitted from the logged number of
                   incorporations.

    python -m vehicular.analytic_checks --out artifacts/vehicular/analytic_checks.json
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy import stats

from .corrected_analysis import load
from .domains import rbf_mmd, resnet_features
from .freeze_analysis import CONTROL, DRIFT, assignment_values

BDD_CLASSES = [0, 2, 3, 8, 9]
SHIFT_CLASSES = [0, 2, 3, 4, 6, 7]
CORRECTED = ("configs/vehicular/main_most_corrected.json", "configs/vehicular/main_most_traffic43_corrected.json",
             "configs/vehicular/main_most_traffic44_corrected.json")
MAIN_POOLS = "artifacts/vehicular/main_most/bdd/pools"
ALL_BDD_POOLS = "artifacts/vehicular/main_most/bdd/pools_ext_hwy"
SHIFT_POOLS = "artifacts/shift/pools"
WARM = "artifacts/vehicular/main_most_shared/warm"
WARM_TAG = "685334e7"
PROBE = "artifacts/vehicular/direction_probe/models.json"
MITIG = "artifacts/vehicular/main_most_corrected_mitig/runs"
RUNS = "artifacts/vehicular/main_most_corrected/runs"


def macro(result: dict, classes) -> float:
    return 100 * float(np.mean([result["class_correct"][c] / result["class_count"][c] for c in classes]))


# ---------------------------------------------------------------- C2 class-conditional MMD

def class_mmd(root: Path, pool_dir: str, names: list[str], classes, per_class: int, seed: int,
              device: str) -> dict:
    rng = np.random.default_rng(seed)
    feats = {}
    for name in names:
        data = np.load(root / pool_dir / f"{name}_train.npz")
        images, labels = data["images"], data["labels"]
        pick = rng.choice(len(images), min(3000, len(images)), replace=False)
        feats[(name, "all")] = resnet_features(images[np.sort(pick)], device)
        for k in classes:
            idx = np.flatnonzero(labels == k)
            idx = np.sort(rng.choice(idx, min(per_class, len(idx)), replace=False))
            feats[(name, k)] = resnet_features(images[idx], device)
    sym = lambda a, b: (rbf_mmd(a, b) + rbf_mmd(b, a)) / 2
    out = {}
    for a, b in itertools.combinations(names, 2):
        per = {str(k): sym(feats[(a, k)], feats[(b, k)]) for k in classes}
        out[f"{a}|{b}"] = {"marginal": sym(feats[(a, "all")], feats[(b, "all")]),
                           "class_conditional": float(np.mean(list(per.values()))), "per_class": per}
    return out


def pair(table: dict, a: str, b: str) -> dict:
    return table.get(f"{a}|{b}") or table[f"{b}|{a}"]


# ---------------------------------------------------------------- warm-model matrix

@torch.no_grad()
def warm_matrix(root: Path, domains: list[str], seeds=(1, 2, 3)) -> dict:
    from pilot.core import SmallCNN
    from .main_run import evaluate, load_pool
    model = SmallCNN()
    val = {d: load_pool(root / MAIN_POOLS, f"{d}_val", "cpu") for d in domains}
    out = defaultdict(list)
    for s in seeds:
        for i in domains:
            state = torch.load(root / WARM / f"{i}_seed{s}_{WARM_TAG}.pt", map_location="cpu")
            for j in domains:
                out[(i, j)].append(macro(evaluate(model, state, val[j]), BDD_CLASSES))
    return {k: float(np.mean(v)) for k, v in out.items()}


# ---------------------------------------------------------------- C1 + C3 on the corrected campaign

def campaign_cells(root: Path, W: dict, cmmd: dict, dist: dict) -> dict:
    blocks, _, _, _ = load(root, CORRECTED, (DRIFT, CONTROL))
    config = json.loads((root / CORRECTED[0]).read_text())
    rows = []
    for direction in ("city street", "residential"):
        g0 = assignment_values(blocks, "arrival_gap", 60, DRIFT, CONTROL, direction)
        g0_raw = assignment_values(blocks, "arrival_gap", 120, DRIFT, None, direction)
        u120 = assignment_values(blocks, "adaptation", 120, DRIFT, None, direction)
        l120 = assignment_values(blocks, "retention_loss", 120, DRIFT, None, direction)
        for a in config["main"]["assignments"]:
            c, r = a["regions"]["city street"], a["regions"]["residential"]
            s, d = (c, r) if direction == "city street" else (r, c)
            name = a["name"]
            rows.append({
                "assignment": name, "source": s, "destination": d,
                "gap_arrival_adj": g0[name], "gap_120": g0_raw[name] - u120[name], "retention_120": l120[name],
                "pred_gap_arrival_warm": W[(s, s)] - W[(s, d)],
                "pred_floor_gap": W[(s, s)] - W[(d, d)], "pred_floor_retention": W[(s, s)] - W[(d, s)],
                "mmd_marginal": pair(cmmd, s, d)["marginal"], "mmd_class": pair(cmmd, s, d)["class_conditional"],
                "mmd_campaign": dist[(c, r)]})
    def compare(obs, pred):
        o, p = np.array([x[obs] for x in rows]), np.array([x[pred] for x in rows])
        return {"pearson": float(np.corrcoef(o, p)[0, 1]), "mae_pp": float(np.abs(o - p).mean()),
                "mean_obs": float(o.mean()), "mean_pred": float(p.mean())}
    def envelope(x):
        g, m = np.array([r["gap_arrival_adj"] for r in rows]), np.array([r[x] for r in rows])
        ratio = g / m
        rho = stats.spearmanr(m, g)
        return {"B_hat_pp_per_unit": float(ratio.max()), "argmax": rows[int(ratio.argmax())]["assignment"],
                "spearman": float(rho.statistic), "spearman_p": float(rho.pvalue),
                "share_gap_below_half_envelope": float(np.mean(g <= 0.5 * ratio.max() * m))}
    return {"cells": rows,
            "C3_floors": {"gap_120_vs_floor": compare("gap_120", "pred_floor_gap"),
                          "retention_120_vs_floor": compare("retention_120", "pred_floor_retention"),
                          "arrival_vs_warm_offdomain": compare("gap_arrival_adj", "pred_gap_arrival_warm")},
            "C1_envelope_campaign": {"marginal": envelope("mmd_marginal"), "class_conditional": envelope("mmd_class")}}


def probe_envelope(root: Path, cmmd_all: dict) -> dict:
    """Warm models (direction probe, per-domain seeds 1-3): off-domain loss over ordered pairs."""
    probe = json.loads((root / PROBE).read_text())
    domains = probe["domains"]
    S = defaultdict(list)
    for runs in probe["runs"].values():
        for key, v in runs.items():
            S[tuple(key.split("|"))].append(100 * v["S"])
    S = {k: float(np.mean(v)) for k, v in S.items()}
    rows = []
    for i, j in itertools.permutations(domains, 2):
        if (i, i) not in S or (i, j) not in S:
            continue
        try:
            p = pair(cmmd_all, i, j)
        except KeyError:
            continue
        rows.append({"source": i, "destination": j, "loss": S[(i, i)] - S[(i, j)],
                     "marginal": p["marginal"], "class_conditional": p["class_conditional"],
                     "night_source": "night" in i, "night_destination": "night" in j})
    out = {"pairs": rows}
    loss = np.array([r["loss"] for r in rows])
    for x in ("marginal", "class_conditional"):
        m = np.array([r[x] for r in rows])
        rho = stats.spearmanr(m, loss)
        out[x] = {"spearman": float(rho.statistic), "p": float(rho.pvalue), "pearson": float(np.corrcoef(m, loss)[0, 1]),
                  "B_hat_pp_per_unit": float((loss / m).max())}
    # Prop. 2: same pair, two directions
    diffs = [abs(S[(i, i)] - S[(i, j)] - (S[(j, j)] - S[(j, i)]))
             for i, j in itertools.combinations(domains, 2) if (i, j) in S and (j, i) in S]
    out["direction_difference_pp"] = {"mean": float(np.mean(diffs)), "max": float(np.max(diffs)),
                                      "min_symmetric_error_mean_pp": float(np.mean(diffs) / 2)}
    return out


# ---------------------------------------------------------------- C4 recovery speed

def recovery(root: Path) -> dict:
    def read(path):
        out = {}
        with path.open() as stream:
            for line in stream:
                r = json.loads(line)
                if r.get("status") == "evaluated":
                    out[(r["vehicle"], r["visit_id"])] = r
        return out
    rows = defaultdict(list)
    first = defaultdict(list)
    for a_dir in sorted((root / MITIG).iterdir()):
        for s in (1, 2, 3):
            pp = a_dir / f"seed{s}" / "partial_nominal" / "transitions.jsonl"
            fp = root / RUNS / a_dir.name / f"seed{s}" / "full_nominal" / "transitions.jsonl"
            if not (pp.is_file() and fp.is_file()):
                continue
            part, full = read(pp), read(fp)
            for key, p in part.items():
                f = full.get(key)
                if f is None:
                    continue
                gp0 = macro(p["source_before"], BDD_CLASSES) - macro(p["destination_arrival"], BDD_CLASSES)
                for h in (30, 60, 120):
                    hp, hf = p.get(f"h{h}", {}), f.get(f"h{h}", {})
                    if hp.get("censored", True) or hf.get("censored", True):
                        continue
                    if not (hp["still_in_destination"] and hf["still_in_destination"]):
                        continue
                    gpt = macro(p["source_before"], BDD_CLASSES) - macro(hp["destination_after"], BDD_CLASSES)
                    gft = macro(f["source_before"], BDD_CLASSES) - macro(hf["destination_after"], BDD_CLASSES)
                    rows[h].append((gp0, gpt, gft, int(hp["incorporations"])))
                    if h == 30:
                        gf0 = macro(f["source_before"], BDD_CLASSES) - macro(f["destination_arrival"], BDD_CLASSES)
                        first["full"].append((gf0, gft, int(hf["incorporations"])))
    out = {}
    grid = np.linspace(0, 1, 101)
    for h, data in rows.items():
        d = np.array(data, dtype=float)
        gp0, gpt, gft, n = d.T
        sse = [float(((gpt - (gft + (gp0 - gft) * (1 - a) ** n)) ** 2).sum()) for a in grid]
        best = float(grid[int(np.argmin(sse))])
        # aggregated excess ratio per number of incorporations
        by_n = {}
        for k in sorted(set(n.astype(int))):
            m = n == k
            if m.sum() >= 30:
                by_n[str(k)] = {"crossings": int(m.sum()),
                                "observed_ratio": float((gpt[m] - gft[m]).sum() / (gp0[m] - gft[m]).sum()),
                                "predicted_ratio_alpha_0.3": 0.7 ** k}
        # bootstrap over crossings for the fitted alpha
        rng = np.random.default_rng(0)
        boot = []
        for _ in range(200):
            i = rng.integers(0, len(d), len(d))
            e = [float(((gpt[i] - (gft[i] + (gp0[i] - gft[i]) * (1 - a) ** n[i])) ** 2).sum()) for a in grid]
            boot.append(float(grid[int(np.argmin(e))]))
        out[str(h)] = {"crossings": len(d), "alpha_fitted": best, "alpha_ci95": [float(np.percentile(boot, 2.5)),
                       float(np.percentile(boot, 97.5))], "mean_incorporations": float(n.mean()), "by_n": by_n}
    f = np.array(first["full"], dtype=float)
    g0, g30, n30 = f.T
    out["full_30s_by_incorporation"] = {
        "none": {"crossings": int((n30 == 0).sum()), "recovered_share": float(1 - g30[n30 == 0].sum() / g0[n30 == 0].sum())},
        "one_or_more": {"crossings": int((n30 >= 1).sum()), "recovered_share": float(1 - g30[n30 >= 1].sum() / g0[n30 >= 1].sum())}}
    return out


def envelope_abs(cells: list[dict], bins=(0.0, 0.09, 0.12, 0.20, 0.30)) -> dict:
    """Prop. 1 bounds |G|: maximum |gap| per distance band and rank correlation of |gap|."""
    out = {}
    for x in ("mmd_marginal", "mmd_class"):
        g = np.abs([c["gap_arrival_adj"] for c in cells])
        m = np.array([c[x] for c in cells])
        rho = stats.spearmanr(m, g)
        bands = {}
        for lo, hi in zip(bins[:-1], bins[1:]):
            sel = (m >= lo) & (m < hi)
            if sel.any():
                bands[f"[{lo:.2f},{hi:.2f})"] = {"cells": int(sel.sum()), "max_abs_gap_pp": float(g[sel].max()),
                                                  "median_abs_gap_pp": float(np.median(g[sel]))}
        out[x] = {"spearman_abs": float(rho.statistic), "p": float(rho.pvalue),
                  "B_hat_pp_per_unit": float((g / m).max()), "bands": bands}
    return out


def floors_diag(root: Path, tag: str = "theory", horizons=(30, 60, 120)) -> dict:
    """Prop. 3 with the actual destination server model: for vehicles still in the
    destination, compare G(t) with G_inf(t) = S(theta_c, P_s) - S(server_d(t), P_d) and
    L(t) with L_inf(t) = S(theta_c, P_s) - S(server_d(t), P_s), split by whether any
    incorporation completed (alpha = 1 in full_nominal)."""
    out = {}
    for h in horizons:
        acc = defaultdict(list)
        for path in sorted((root / f"artifacts/vehicular/main_most_corrected/runs_{tag}").glob(
                "*/seed1/full_nominal/transitions.jsonl")):
            for line in path.open():
                r = json.loads(line)
                cell = r.get(f"h{h}", {})
                if r.get("status") != "evaluated" or cell.get("censored", True) or not cell["still_in_destination"]:
                    continue
                srv = r.get("diag_server", {}).get(f"h{h}")
                if srv is None:
                    continue
                s0 = macro(r["source_before"], BDD_CLASSES)
                g0 = s0 - macro(r["destination_arrival"], BDD_CLASSES)
                gt = s0 - macro(cell["destination_after"], BDD_CLASSES)
                lt = s0 - macro(cell["source_after"], BDD_CLASSES)
                g_inf = s0 - macro(srv["dst"], BDD_CLASSES)
                l_inf = s0 - macro(srv["src"], BDD_CLASSES)
                group = "incorporated" if cell["incorporations"] >= 1 else "none"
                acc[group].append((g0, gt, g_inf, lt, l_inf))
        res = {}
        for group, rows in acc.items():
            d = np.array(rows)
            g0, gt, g_inf, lt, l_inf = d.T
            res[group] = {"crossings": len(d),
                          "gap_arrival_mean": float(g0.mean()), "gap_t_mean": float(gt.mean()),
                          "gap_floor_mean": float(g_inf.mean()),
                          "gap_t_minus_floor_mae": float(np.abs(gt - g_inf).mean()),
                          "gap_t_vs_floor_pearson": float(np.corrcoef(gt, g_inf)[0, 1]),
                          "gap_t_vs_arrival_pearson": float(np.corrcoef(gt, g0)[0, 1]),
                          "retention_t_mean": float(lt.mean()), "retention_floor_mean": float(l_inf.mean()),
                          "retention_t_minus_floor_mae": float(np.abs(lt - l_inf).mean()),
                          "retention_t_vs_floor_pearson": float(np.corrcoef(lt, l_inf)[0, 1])}
        out[str(h)] = res
    return out


SHIFT_CONFIGS = ("configs/vehicular/shift_most.json", "configs/vehicular/shift_most_traffic43.json",
                 "configs/vehicular/shift_most_traffic44.json")
SHIFT_TIMES = (0, 10, 30, 60, 120, 300, 600)


def _shift_run(path: str) -> list[tuple]:
    """Per evaluated crossing: direction, G0, gaps and incorporation counts at the horizons
    (NaN when censored or no longer in the destination), and the observed window W."""
    out = []
    with open(path) as stream:
        for line in stream:
            r = json.loads(line)
            if r.get("status") != "evaluated":
                continue
            s0 = macro(r["source_before"], SHIFT_CLASSES)
            stay = float(r["visit_exit_time_s"]) - float(r["crossing_time_s"])
            gaps, ns, window = [s0 - macro(r["destination_arrival"], SHIFT_CLASSES)], [0], min(stay, 600.0)
            for h in SHIFT_TIMES[1:]:
                cell = r.get(f"h{h}", {})
                if cell.get("censored", True):
                    window = min(window, SHIFT_TIMES[len(gaps) - 1])
                    gaps.append(np.nan); ns.append(-1)
                    continue
                inside = cell["still_in_destination"]
                gaps.append(s0 - macro(cell["destination_after"], SHIFT_CLASSES) if inside else np.nan)
                ns.append(int(cell["incorporations"]) if inside else -1)
            out.append((r["source_region"], gaps, ns, window))
    return out


def shift_timecourse(root: Path, workers: int = 16) -> dict:
    from multiprocessing import Pool
    jobs = []
    for rel in SHIFT_CONFIGS:
        config = json.loads((root / rel).read_text())
        out_root = (root / rel).parent / config["output_dir"]
        for a in config["main"]["assignments"]:
            for s in (1, 2, 3):
                p = out_root / "runs" / a["name"] / f"seed{s}" / "full_nominal" / "transitions.jsonl"
                jobs.append(((a["name"], int(config["traffic"]["seed"]), s), str(p.resolve())))
    with Pool(workers) as pool:
        loaded = pool.map(_shift_run, [p for _, p in jobs])
    rows = [(key[0], *x) for (key, _), runs in zip(jobs, loaded) for x in runs]
    T = np.array(SHIFT_TIMES, dtype=float)
    G = np.array([r[2] for r in rows], dtype=float)          # crossings x times
    N = np.array([r[3] for r in rows], dtype=float)
    W = np.array([r[4] for r in rows], dtype=float)
    res = {"crossings": len(rows), "by_time": {},
           "note_counts": "a download started in the source region can complete in the crossing round and is "
                          "logged after the crossing; destination incorporations at h are N(h) - N(10 s)"}
    k10 = SHIFT_TIMES.index(10)
    ok10 = ~np.isnan(G[:, k10])
    res["crossing_round"] = {"share_with_incorporation_by_10s": float((N[ok10, k10] >= 1).mean()),
                             "recovered_share_at_10s": float(1 - G[ok10, k10].sum() / G[ok10, 0].sum())}
    D = N - N[:, [k10]]                                     # destination incorporations after 10 s
    # (a, b) recovery split by destination incorporation, and Poisson check of P(D = 0)
    for k, h in enumerate(SHIFT_TIMES[2:], start=2):
        ok = ~np.isnan(G[:, k]) & ok10
        none, inc = ok & (D[:, k] == 0), ok & (D[:, k] >= 1)
        mean_d = float(D[ok, k].mean())
        res["by_time"][str(h)] = {
            "staying": int(ok.sum()), "share_no_destination_incorporation": float(none.sum() / ok.sum()),
            "poisson_share": float(np.exp(-mean_d)), "mean_destination_incorporations": mean_d,
            "recovered_share_none": float(1 - G[none, k].sum() / G[none, 0].sum()) if none.sum() >= 30 else None,
            "recovered_share_incorporated": float(1 - G[inc, k].sum() / G[inc, 0].sum()),
            "gap_arrival_mean": float(G[ok, 0].mean()), "gap_mean": float(G[ok, k].mean())}
    # destination incorporation rate while staying, between 10 and 60 s
    k60 = SHIFT_TIMES.index(60)
    ok60 = ~np.isnan(G[:, k60]) & ok10
    rho = float(D[ok60, k60].mean() / 50.0)
    res["rho_per_s"], res["time_constant_s"] = rho, 1 / rho
    N = D                                                   # below: destination incorporations
    # (d) cumulative signed gap over the observed window vs Prop. 3 with alpha = 1
    def integral(gaps, window):
        known = ~np.isnan(gaps)
        t, g = T[known], gaps[known]
        if window <= 0:
            return 0.0
        grid = np.arange(0.0, window, 1.0) + 0.5
        return float(np.interp(grid, t, g).sum())
    cells = defaultdict(lambda: {"obs": 0.0, "pred": 0.0, "n": 0, "tobs": 0.0, "tpred": 0.0, "tn": 0})
    floor = {}
    T0 = 10.0                                               # destination downloads start after the crossing round
    for name in {r[0] for r in rows}:
        for direction in ("city street", "residential"):
            sel = np.array([r[0] == name and r[1] == direction for r in rows])
            inc = sel & ok60 & (N[:, k60] >= 1)
            floor[(name, direction)] = float(G[inc, k60].mean()) if inc.any() else float("nan")
    for i, r in enumerate(rows):
        f = floor[(r[0], r[1])]
        if np.isnan(f) or W[i] <= 0:
            continue
        c = cells[(r[0], r[1])]
        w = W[i]
        excess0 = G[i, 0] - f
        transient = excess0 * (min(w, T0) + ((1 - np.exp(-rho * (w - T0))) / rho if w > T0 else 0.0))
        c["obs"] += integral(G[i], w)
        c["pred"] += f * w + transient
        c["n"] += 1
        if w >= 60:                                         # transient alone, first 60 s, floor removed
            c["tobs"] += integral(G[i] - f, 60.0)
            c["tpred"] += excess0 * (T0 + (1 - np.exp(-rho * (60.0 - T0))) / rho)
            c["tn"] += 1
    obs = np.array([c["obs"] / c["n"] for c in cells.values()])
    pred = np.array([c["pred"] / c["n"] for c in cells.values()])
    tc = [c for c in cells.values() if c["tn"] >= 30]
    tobs = np.array([c["tobs"] / c["tn"] for c in tc])
    tpred = np.array([c["tpred"] / c["tn"] for c in tc])
    res["transient_first_60s"] = {
        "cells": len(tc), "pearson": float(np.corrcoef(tobs, tpred)[0, 1]),
        "mean_obs_pp_s": float(tobs.mean()), "mean_pred_pp_s": float(tpred.mean()),
        "mae_pp_s": float(np.abs(tobs - tpred).mean()), "mean_abs_obs_pp_s": float(np.abs(tobs).mean()),
        "slope_obs_on_pred": float(np.polyfit(tpred, tobs, 1)[0])}
    res["cumulative_gap_per_crossing"] = {
        "cells": len(obs), "pearson": float(np.corrcoef(obs, pred)[0, 1]),
        "mean_obs_pp_s": float(obs.mean()), "mean_pred_pp_s": float(pred.mean()),
        "mae_pp_s": float(np.abs(obs - pred).mean()), "mean_abs_obs_pp_s": float(np.abs(obs).mean()),
        "note": "floor = mean gap at 60 s of incorporated crossings in the same assignment and direction; "
                "rho = mean incorporations at 60 s / 60 s; alpha = 1"}
    return res


def shift_floors(root: Path) -> dict:
    """Prop. 3 on SHIFT with the destination server model (runs_theory, validation pools):
    floors for full incorporation, and alpha fitted on partial vs full on the same crossings."""
    base = root / "artifacts/vehicular/shift_most/runs_theory"
    out = {"floor": {}, "alpha": {}}
    full_rows, part_rows = {}, {}
    for cfg, store in (("full_nominal", full_rows), ("partial_nominal", part_rows)):
        for path in sorted(base.glob(f"*/seed1/{cfg}/transitions.jsonl")):
            for line in path.open():
                r = json.loads(line)
                if r.get("status") == "evaluated":
                    store[(path.parts[-4], r["vehicle"], r["visit_id"])] = r
    def n10(r):
        c = r.get("h10", {})
        return None if c.get("censored", True) or not c["still_in_destination"] else int(c["incorporations"])
    for h in (30, 60, 120, 300):
        acc = defaultdict(list)
        for r in full_rows.values():
            cell = r.get(f"h{h}", {})
            srv = r.get("diag_server", {}).get(f"h{h}")
            if cell.get("censored", True) or not cell["still_in_destination"] or srv is None or n10(r) is None:
                continue
            s0 = macro(r["source_before"], SHIFT_CLASSES)
            row = (s0 - macro(r["destination_arrival"], SHIFT_CLASSES), s0 - macro(cell["destination_after"], SHIFT_CLASSES),
                   s0 - macro(srv["dst"], SHIFT_CLASSES), s0 - macro(cell["source_after"], SHIFT_CLASSES),
                   s0 - macro(srv["src"], SHIFT_CLASSES))
            acc["incorporated" if cell["incorporations"] - n10(r) >= 1 else "none"].append(row)
        res = {}
        for group, data in acc.items():
            d = np.array(data)
            g0, gt, gi, lt, li = d.T
            res[group] = {"crossings": len(d), "gap_arrival": float(g0.mean()), "gap_t": float(gt.mean()),
                          "gap_floor": float(gi.mean()), "gap_mae_to_floor": float(np.abs(gt - gi).mean()),
                          "gap_t_vs_arrival_pearson": float(np.corrcoef(gt, g0)[0, 1]) if len(d) > 2 else None,
                          "retention_t": float(lt.mean()), "retention_floor": float(li.mean()),
                          "retention_mae_to_floor": float(np.abs(lt - li).mean())}
        out["floor"][str(h)] = res
    grid = np.linspace(0, 1, 101)
    for h in (30, 60, 120):
        data = []
        for key, p in part_rows.items():
            f = full_rows.get(key)
            if f is None or n10(p) is None:
                continue
            hp, hf = p.get(f"h{h}", {}), f.get(f"h{h}", {})
            if hp.get("censored", True) or hf.get("censored", True):
                continue
            if not (hp["still_in_destination"] and hf["still_in_destination"]):
                continue
            s0p, s0f = macro(p["source_before"], SHIFT_CLASSES), macro(f["source_before"], SHIFT_CLASSES)
            # start from the 10 s state: later incorporations all come from the destination server
            data.append((s0p - macro(p["h10"]["destination_after"], SHIFT_CLASSES),
                         s0p - macro(hp["destination_after"], SHIFT_CLASSES),
                         s0f - macro(hf["destination_after"], SHIFT_CLASSES),
                         int(hp["incorporations"]) - n10(p)))
        d = np.array(data, dtype=float)
        gp0, gpt, gft, n = d.T
        sse = lambda idx, a: float(((gpt[idx] - (gft[idx] + (gp0[idx] - gft[idx]) * (1 - a) ** n[idx])) ** 2).sum())
        allidx = np.arange(len(d))
        best = float(grid[int(np.argmin([sse(allidx, a) for a in grid]))])
        rng = np.random.default_rng(0)
        boot = [float(grid[int(np.argmin([sse(i, a) for a in grid]))])
                for i in (rng.integers(0, len(d), len(d)) for _ in range(200))]
        by_n = {}
        for k in sorted(set(n.astype(int))):
            m = n == k
            if m.sum() >= 30 and abs((gp0[m] - gft[m]).sum()) > 0:
                by_n[str(k)] = {"crossings": int(m.sum()),
                                "observed_ratio": float((gpt[m] - gft[m]).sum() / (gp0[m] - gft[m]).sum()),
                                "predicted_ratio": 0.7 ** k}
        out["alpha"][str(h)] = {"crossings": len(d), "alpha_fitted": best,
                                "alpha_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                                "mean_incorporations": float(n.mean()), "by_n": by_n}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-class", type=int, default=1000)
    parser.add_argument("--shift", choices=("timecourse", "floors"),
                        help="add a Prop. 3 check on SHIFT to an existing --out file")
    parser.add_argument("--update", action="store_true",
                        help="add the |gap| envelope and the server-model floors to an existing --out file")
    args = parser.parse_args()
    root, device = args.root, "cpu"
    if args.shift:
        result = json.loads(args.out.read_text())
        key = f"SHIFT_P3_{args.shift}"
        result[key] = shift_timecourse(root) if args.shift == "timecourse" else shift_floors(root)
        args.out.write_text(json.dumps(result, indent=1))
        print(json.dumps(result[key], indent=1))
        return
    if args.update:
        result = json.loads(args.out.read_text())
        result["C1_envelope_campaign_abs"] = envelope_abs(result["campaign"]["cells"])
        result["C3_floors_server"] = floors_diag(root)
        result["C3_note"] = ("campaign C3_floors used warm models as stand-ins for the regional model: invalid, "
                             "since corrected regional models drift toward generalists; superseded by C3_floors_server")
        args.out.write_text(json.dumps(result, indent=1))
        print(json.dumps({"C1_abs": result["C1_envelope_campaign_abs"], "C3_server": result["C3_floors_server"]},
                         indent=1))
        return
    torch.set_num_threads(16)
    probe_domains = json.loads((root / PROBE).read_text())["domains"]
    main_domains = ["city_day", "city_dusk", "city_night", "res_day", "res_dusk", "res_night"]
    cmmd_bdd = class_mmd(root, ALL_BDD_POOLS, probe_domains, BDD_CLASSES, args.per_class, 20261014, device)
    shift_domains = sorted({p.name[:-10] for p in (root / SHIFT_POOLS).glob("*_train.npz")})
    cmmd_shift = class_mmd(root, SHIFT_POOLS, shift_domains, SHIFT_CLASSES, args.per_class, 20261014, device)
    dist = json.loads((root / "artifacts/vehicular/main_most/bdd/domain_distances.json").read_text())
    dist = {(p["source"][:-6], p["destination"][:-6]): p["resnet_mmd"] for p in dist["pairs"]}
    W = warm_matrix(root, main_domains)
    result = {"note": "exploratory, post hoc; not part of any frozen plan",
              "C2_class_mmd": {"bdd": cmmd_bdd, "shift": cmmd_shift},
              "warm_matrix_val_pp": {f"{i}|{j}": v for (i, j), v in W.items()},
              "campaign": campaign_cells(root, W, cmmd_bdd, dist),
              "C1_envelope_warm_probe": probe_envelope(root, cmmd_bdd),
              "C4_recovery": recovery(root)}
    shift_pairs = [v for k, v in cmmd_shift.items() if k.split("|")[0].startswith("s_built") != k.split("|")[1].startswith("s_built")]
    result["C2_summary"] = {
        "bdd_main_pairs_pearson_marginal_vs_class": float(np.corrcoef(
            [pair(cmmd_bdd, a, b)["marginal"] for a, b in itertools.combinations(main_domains, 2)],
            [pair(cmmd_bdd, a, b)["class_conditional"] for a, b in itertools.combinations(main_domains, 2)])[0, 1]),
        "shift_cross_region_pearson_marginal_vs_class": float(np.corrcoef(
            [v["marginal"] for v in shift_pairs], [v["class_conditional"] for v in shift_pairs])[0, 1])}
    args.out.write_text(json.dumps(result, indent=1))
    c = result["campaign"]
    print(json.dumps({"C1_campaign": c["C1_envelope_campaign"], "C1_probe": {k: v for k, v in result["C1_envelope_warm_probe"].items() if k != "pairs"},
                      "C2": result["C2_summary"], "C3": c["C3_floors"],
                      "C4": result["C4_recovery"]}, indent=1))


if __name__ == "__main__":
    main()
