"""Descriptive characterization of drift impact on the shared-initialization replication
(2026-10-07; exploratory, post hoc, not part of any frozen plan).

The frozen analyses test whether regional difference predicts severity (a slope over
nine assignment means). This module describes the impact itself, per crossing:

  trajectory   accuracy before / at arrival / 30 / 60 / 120 s, in the destination and
               the source, per light change (same / adjacent / day-night) and direction
  distribution per-crossing arrival gap: quantiles, share above 10 / 20 / 30 pp
  classes      per-class arrival gap per ordered light change
  recovery     share of the arrival gap closed while still in the destination;
               how many stays end before 30 / 60 / 120 s
  exposure     time with a gap above 10 pp during the first 120 s of each stay,
               as a share of all cohort time in the two regions (lower bound)
  returns      first entries vs returns to a region visited earlier in the trip

Crossings are identical across configurations (same mobility), so the drift run, the
unchanged-distribution control and the local run are paired crossing by crossing.

    python -m vehicular.impact_analysis --out artifacts/vehicular/impact/impact_analysis.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy import stats

from .config import input_path, save_json
from .freeze_analysis import CONTROL, DRIFT, HORIZONS, TRAINING_SEEDS
from .most import load_main_config

CONFIGS = ("configs/vehicular/main_most_shared.json", "configs/vehicular/main_most_traffic43_shared.json",
           "configs/vehicular/main_most_traffic44_shared.json")
RUN_CONFIGS = (DRIFT, CONTROL, "local")
CLASSES = [0, 2, 3, 8, 9]
CLASS_NAMES = ["pedestrian", "car", "truck", "traffic light", "traffic sign"]
LIGHT = {"day": 0, "dusk": 1, "night": 2}
STEP_NAMES = {0: "same light", 1: "adjacent light", 2: "day-night"}
THRESHOLDS_PP = (10, 20, 30)
EXPOSURE_THRESHOLD_PP, EXPOSURE_HORIZON_S = 10.0, 120
TIMES = (0,) + HORIZONS


def light(domain: str) -> str:
    return domain.split("_")[1]


def _class_acc(result: dict) -> np.ndarray:
    return np.array([result["class_correct"][c] / result["class_count"][c] for c in CLASSES])


def read_run(path: str) -> dict:
    """Compact per-crossing arrays for one run (only evaluated crossings)."""
    keys, cls_before, cls_arrival, dest, src, cens, still, dwell, ret, cross_t = ([] for _ in range(10))
    src_light, dst_light, src_region = [], [], []
    for line in open(path):
        r = json.loads(line)
        if r["status"] != "evaluated":
            continue
        keys.append(f'{r["vehicle"]}#{r["visit_id"]}')
        cb, ca = _class_acc(r["source_before"]), _class_acc(r["destination_arrival"])
        cls_before.append(cb)
        cls_arrival.append(ca)
        d, s, c, st = [ca.mean()], [cb.mean()], [False], [True]
        for h in HORIZONS:
            hh = r.get(f"h{h}", {})
            if hh.get("censored", True):
                d.append(np.nan), s.append(np.nan), c.append(True), st.append(False)
            else:
                d.append(_class_acc(hh["destination_after"]).mean())
                s.append(_class_acc(hh["source_after"]).mean())
                c.append(False), st.append(bool(hh["still_in_destination"]))
        dest.append(d), src.append(s), cens.append(c), still.append(st)
        dwell.append(r["visit_exit_time_s"] - r["crossing_time_s"])
        ret.append(bool(r["return_visit"]))
        cross_t.append(r["crossing_time_s"])
        src_light.append(LIGHT[light(r["source_domain"])])
        dst_light.append(LIGHT[light(r["destination_domain"])])
        src_region.append(r["source_region"])
    return {"keys": np.array(keys), "cls_before": 100 * np.array(cls_before), "cls_arrival": 100 * np.array(cls_arrival),
            "dest": 100 * np.array(dest), "src": 100 * np.array(src), "censored": np.array(cens),
            "still": np.array(still), "dwell": np.array(dwell), "return": np.array(ret), "time": np.array(cross_t),
            "src_light": np.array(src_light), "dst_light": np.array(dst_light), "src_region": np.array(src_region)}


def run_paths(root: Path) -> tuple[list, dict]:
    jobs, visits = [], {}
    for rel in CONFIGS:
        config, source = load_main_config(root / rel)
        main = config["main"]
        out_root = input_path(source, config["output_dir"])
        traffic = int(config["traffic"]["seed"])
        visits[traffic] = (out_root / "inputs", main["window"])
        for a in main["assignments"]:
            for s in TRAINING_SEEDS:
                for cfg in RUN_CONFIGS:
                    path = out_root / "runs" / a["name"] / f"seed{s}" / cfg / "transitions.jsonl"
                    if not path.is_file():
                        raise SystemExit(f"missing {path}")
                    jobs.append(((a["name"], traffic, s, cfg), str(path)))
    return jobs, visits


def _ci(values) -> list:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return [float("nan"), float("nan")]
    half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return [float(v.mean() - half), float(v.mean() + half)]


def _summary(per_block: list) -> dict:
    """Mean over blocks (traffic x seed x assignment) with a t interval over blocks."""
    v = np.asarray(per_block, dtype=float)
    return {"mean": float(np.nanmean(v)), "ci95_blocks": _ci(v), "blocks": int(np.isfinite(v).sum())}


def group_of(a: str) -> int:
    city, res = a[1:].split("_r")
    return abs(LIGHT[city.lower()] - LIGHT[res.lower()])


def deficit_curve(before: np.ndarray, dest: np.ndarray) -> np.ndarray:
    """Gap (pp) on a 1 s grid over [0, EXPOSURE_HORIZON_S], linear between horizons."""
    grid = np.arange(EXPOSURE_HORIZON_S + 1)
    gaps = before[:, None] - dest
    out = np.full((len(before), len(grid)), np.nan)
    ok = np.isfinite(gaps).all(axis=1)
    for i in np.flatnonzero(ok):
        out[i] = np.interp(grid, TIMES, gaps[i])
    return out


def analyze(runs: dict, visits: dict) -> dict:
    assignments = sorted({k[0] for k in runs})
    blocks = sorted({(a, t, s) for a, t, s, _ in runs})
    res: dict = {"groups": {str(g): STEP_NAMES[g] for g in STEP_NAMES}, "class_names": CLASS_NAMES,
                 "assignment_group": {a: group_of(a) for a in assignments}}

    # paired sanity: identical crossings across configurations
    for (a, t, s) in blocks:
        k = runs[(a, t, s, DRIFT)]["keys"]
        for cfg in (CONTROL, "local"):
            if not np.array_equal(k, runs[(a, t, s, cfg)]["keys"]):
                raise SystemExit(f"crossings differ in {(a, t, s, cfg)}")

    # 1. trajectory: block means of accuracy at each time, crossings uncensored at all horizons
    traj = defaultdict(lambda: defaultdict(list))
    for (a, t, s) in blocks:
        g = group_of(a)
        lights = runs[(a, t, s, DRIFT)]    # the control maps both regions to one domain
        for cfg in RUN_CONFIGS:
            r = runs[(a, t, s, cfg)]
            full = ~r["censored"].any(axis=1)
            sets = {"all": full}
            if g == 2:
                sets["leaving night"] = full & (lights["src_light"] == 2)
                sets["entering night"] = full & (lights["dst_light"] == 2)
            for name, m in sets.items():
                traj[(g, name, cfg)]["before"].append(r["src"][m, 0].mean())
                for j, tt in enumerate(TIMES):
                    traj[(g, name, cfg)][f"dest_{tt}"].append(r["dest"][m, j].mean())
                    if tt:
                        traj[(g, name, cfg)][f"src_{tt}"].append(r["src"][m, j].mean())
    res["trajectory"] = {f"{g}|{name}|{cfg}": {k: _summary(v) for k, v in d.items()}
                         for (g, name, cfg), d in sorted(traj.items())}

    # 2. per-crossing arrival gap distribution (drift run; control arrival gap is 0 by construction)
    ctrl_gap = np.concatenate([runs[(a, t, s, CONTROL)]["src"][:, 0] - runs[(a, t, s, CONTROL)]["dest"][:, 0]
                               for (a, t, s) in blocks])
    res["control_arrival_gap_abs_max_pp"] = float(np.abs(ctrl_gap).max())
    dist, hist = {}, {}
    bins = np.arange(-30, 71, 2.5)
    for cfg in (DRIFT, "local"):
        for g in STEP_NAMES:
            gaps, before, block_share = [], [], defaultdict(list)
            for (a, t, s) in blocks:
                if group_of(a) != g:
                    continue
                r = runs[(a, t, s, cfg)]
                gap = r["src"][:, 0] - r["dest"][:, 0]
                gaps.append(gap), before.append(r["src"][:, 0])
                for th in THRESHOLDS_PP:
                    block_share[th].append(100 * np.mean(gap > th))
            gaps, before = np.concatenate(gaps), np.concatenate(before)
            q = np.percentile(gaps, [10, 25, 50, 75, 90, 95, 99])
            dist[f"{g}|{cfg}"] = {
                "n": int(len(gaps)), "mean_pp": float(gaps.mean()),
                "quantiles_pp": dict(zip(["p10", "p25", "p50", "p75", "p90", "p95", "p99"], map(float, q))),
                "relative_mean_pct": float(100 * gaps.mean() / before.mean()),
                "mean_before_pp": float(before.mean()),
                "share_above_pp": {str(th): _summary(v) for th, v in block_share.items()},
                "worst_decile_mean_pp": float(gaps[gaps >= q[4]].mean())}
            hist[f"{g}|{cfg}"] = np.histogram(np.clip(gaps, bins[0], bins[-1] - 1e-9), bins)[0].tolist()
    res["distribution"], res["histogram"] = dist, {"bins_pp": bins.tolist(), "counts": hist}

    # 3. per-class arrival gap per ordered light change (drift run)
    cls = defaultdict(lambda: defaultdict(list))
    for (a, t, s) in blocks:
        r = runs[(a, t, s, DRIFT)]
        for sl in LIGHT.values():
            for dl in LIGHT.values():
                m = (r["src_light"] == sl) & (r["dst_light"] == dl)
                if m.any():
                    gap = (r["cls_before"][m] - r["cls_arrival"][m]).mean(axis=0)
                    for c, v in zip(CLASS_NAMES, gap):
                        cls[(sl, dl)][c].append(v)
                    cls[(sl, dl)]["macro"].append(gap.mean())
    inv = {v: k for k, v in LIGHT.items()}
    res["classes"] = {f"{inv[sl]}->{inv[dl]}": {c: _summary(v) for c, v in d.items()}
                      for (sl, dl), d in sorted(cls.items())}

    # 4. recovery while still in the destination, and stays that end early
    rec, early = defaultdict(lambda: defaultdict(list)), defaultdict(list)
    for (a, t, s) in blocks:
        g = group_of(a)
        for cfg in (DRIFT, "local"):
            r = runs[(a, t, s, cfg)]
            gap = r["src"][:, 0] - r["dest"][:, 0]
            for j, h in enumerate(HORIZONS, start=1):
                m = r["still"][:, j] & ~r["censored"][:, j]
                closed = r["dest"][m, j] - r["dest"][m, 0]
                rec[(g, cfg)][f"closed_pp_{h}"].append(closed.mean())
                rec[(g, cfg)][f"gap_left_pp_{h}"].append((gap[m] - closed).mean())
                rec[(g, cfg)][f"forgetting_pp_{h}"].append((r["src"][m, 0] - r["src"][m, j]).mean())
                rec[(g, cfg)][f"share_closed_pct_{h}"].append(100 * closed.mean() / gap[m].mean() if g else np.nan)
        r = runs[(a, t, s, DRIFT)]
        for h in HORIZONS:
            early[h].append(100 * np.mean(r["dwell"] < h))
    res["recovery"] = {f"{g}|{cfg}": {k: _summary(v) for k, v in d.items()} for (g, cfg), d in sorted(rec.items())}

    # 4b. share of crossings still more than 10 pp below the pre-crossing level, among
    # vehicles still in the destination, per time; and stays that end before 30 s
    surv = defaultdict(lambda: defaultdict(list))
    for (a, t, s) in blocks:
        g = group_of(a)
        lights = runs[(a, t, s, DRIFT)]
        for cfg in (DRIFT, "local"):
            r = runs[(a, t, s, cfg)]
            for name, sel in (("all", np.ones(len(r["dwell"]), bool)), ("leaving night", lights["src_light"] == 2),
                              ("entering night", lights["dst_light"] == 2)):
                if name != "all" and g != 2:
                    continue
                for j, tt in enumerate(TIMES):
                    m = sel & r["still"][:, j] & ~r["censored"][:, j]
                    gap = r["src"][m, 0] - r["dest"][m, j]
                    surv[(g, name, cfg)][f"above10_pct_{tt}"].append(100 * np.mean(gap > EXPOSURE_THRESHOLD_PP))
                    surv[(g, name, cfg)][f"gap_pp_{tt}"].append(gap.mean())
            short = r["dwell"] < HORIZONS[0]
            gap0 = r["src"][:, 0] - r["dest"][:, 0]
            surv[(g, "short stays", cfg)]["arrival_gap_pp"].append(gap0[short].mean())
            surv[(g, "short stays", cfg)]["above10_pct_0"].append(100 * np.mean(gap0[short] > EXPOSURE_THRESHOLD_PP))
    res["still_degraded"] = {f"{g}|{name}|{cfg}": {k: _summary(v) for k, v in d.items()}
                             for (g, name, cfg), d in sorted(surv.items())}
    res["stays_shorter_than_pct"] = {str(h): _summary(v) for h, v in early.items()}
    dw = np.concatenate([runs[(a, t, s, DRIFT)]["dwell"] for (a, t, s) in blocks if s == TRAINING_SEEDS[0]])
    res["stay_s_quantiles"] = dict(zip(["p10", "p25", "p50", "p75", "p90"], map(float, np.percentile(dw, [10, 25, 50, 75, 90]))))
    grid_s = np.unique(np.round(np.logspace(0, np.log10(3600), 60)))
    res["stay_cdf"] = {"s": grid_s.tolist(), "pct_shorter": [float(100 * np.mean(dw < g)) for g in grid_s]}

    # 5. exposure: seconds with gap > threshold during the first 120 s of each stay
    cohort_time = {}
    for traffic, (inputs, window) in visits.items():
        v = pq.read_table(inputs / "visits.parquet").to_pydict()
        cohort = set(json.loads((inputs / "cohort.json").read_text())["vehicles"])
        t0, t1 = float(window["start_s"]), float(window["end_s"])
        total = 0.0
        for vid, reg, a0, a1 in zip(v["vehicle_id"], v["region_id"], v["entry_time_s"], v["exit_time_s"]):
            if vid in cohort and reg in ("city street", "residential"):
                total += max(0.0, min(a1, t1) - max(a0, t0))
        cohort_time[traffic] = total
    exp = defaultdict(lambda: defaultdict(list))
    grid = np.arange(EXPOSURE_HORIZON_S + 1)
    for (a, t, s) in blocks:
        g = group_of(a)
        for cfg in (DRIFT, "local"):
            r = runs[(a, t, s, cfg)]
            curve = deficit_curve(r["src"][:, 0], r["dest"])
            inside = grid[None, :] <= r["dwell"][:, None]
            ok = np.isfinite(curve).all(axis=1)
            degraded = ((curve > EXPOSURE_THRESHOLD_PP) & inside)[ok].sum()
            exp[(g, cfg)]["degraded_share_of_cohort_time_pct"].append(100 * degraded / cohort_time[t])
            exp[(g, cfg)]["transition_share_of_cohort_time_pct"].append(100 * inside[ok].sum() / cohort_time[t])
            exp[(g, cfg)]["degraded_s_per_crossing"].append(((curve > EXPOSURE_THRESHOLD_PP) & inside)[ok].sum(axis=1).mean())
            exp[(g, cfg)]["share_crossings_degraded_pct"].append(
                100 * ((curve > EXPOSURE_THRESHOLD_PP) & inside)[ok].any(axis=1).mean())
            exp[(g, cfg)]["mean_gap_during_stay_pp"].append(
                np.nanmean(np.where(inside[ok], curve[ok], np.nan)))
    res["exposure"] = {"threshold_pp": EXPOSURE_THRESHOLD_PP, "horizon_s": EXPOSURE_HORIZON_S,
                       "cohort_region_time_s": {str(k): v for k, v in cohort_time.items()},
                       "values": {f"{g}|{cfg}": {k: _summary(v) for k, v in d.items()} for (g, cfg), d in sorted(exp.items())}}

    # 6. first entries vs returns
    rt = defaultdict(lambda: defaultdict(list))
    for (a, t, s) in blocks:
        r = runs[(a, t, s, DRIFT)]
        gap = r["src"][:, 0] - r["dest"][:, 0]
        for name, m in (("first", ~r["return"]), ("return", r["return"])):
            rt[group_of(a)][f"{name}_gap_pp"].append(gap[m].mean())
            rt[group_of(a)][f"{name}_share_pct"].append(100 * m.mean())
    res["returns"] = {str(g): {k: _summary(v) for k, v in d.items()} for g, d in sorted(rt.items())}

    # per-assignment arrival gap (drift) for reference
    res["assignment_arrival_gap_pp"] = {
        a: float(np.mean([(runs[(a, t, s, DRIFT)]["src"][:, 0] - runs[(a, t, s, DRIFT)]["dest"][:, 0]).mean()
                          for (aa, t, s) in blocks if aa == a])) for a in assignments}
    return res


MITIG_CONFIG = "configs/vehicular/main_most_shared_mitig.json"
MITIG_VARIANTS = ("cache_nominal", "severity_nominal", "partial_nominal", "provenance_nominal")


def mitigation_paths(root: Path) -> list:
    """Traffic seed 42: baselines from the replication, variants from the mitigation study."""
    jobs = []
    for rel, names in ((CONFIGS[0], (DRIFT, "local")), (MITIG_CONFIG, MITIG_VARIANTS)):
        config, source = load_main_config(root / rel)
        out_root = input_path(source, config["output_dir"])
        for a in config["main"]["assignments"]:
            for s in TRAINING_SEEDS:
                for cfg in names:
                    path = out_root / "runs" / a["name"] / f"seed{s}" / cfg / "transitions.jsonl"
                    if not path.is_file():
                        raise SystemExit(f"missing {path}")
                    jobs.append(((a["name"], s, cfg), str(path)))
    return jobs


def _crossing_metrics(r: dict, sel: np.ndarray, ref_before: np.ndarray) -> dict:
    """Per-block impact metrics over the selected crossings. Gaps relative to the vehicle's own
    pre-crossing accuracy are not comparable across strategies (they change that accuracy), so
    `ref_*` metrics use a common reference: the pre-crossing accuracy under full collaboration."""
    out = {}
    gap0 = r["src"][:, 0] - r["dest"][:, 0]
    out["arrival_gap_pp"] = gap0[sel].mean()
    out["before_acc"] = r["src"][sel, 0].mean()
    for j, tt in enumerate(TIMES):
        m = sel & r["still"][:, j] & ~r["censored"][:, j]
        out[f"ref_above10_pct_{tt}"] = 100 * np.mean(ref_before[m] - r["dest"][m, j] > EXPOSURE_THRESHOLD_PP)
    for j, tt in enumerate(TIMES):
        m = sel & r["still"][:, j] & ~r["censored"][:, j]
        gap = r["src"][m, 0] - r["dest"][m, j]
        out[f"above10_pct_{tt}"] = 100 * np.mean(gap > EXPOSURE_THRESHOLD_PP)
        out[f"gap_pp_{tt}"] = gap.mean()
        out[f"dest_acc_{tt}"] = r["dest"][m, j].mean()
        if tt:
            out[f"forgetting_pp_{tt}"] = (r["src"][m, 0] - r["src"][m, j]).mean()
    inside = np.arange(EXPOSURE_HORIZON_S + 1)[None, :] <= r["dwell"][:, None]
    for name, before in (("", r["src"][:, 0]), ("ref_", ref_before)):
        curve = deficit_curve(before, r["dest"])
        ok = sel & np.isfinite(curve).all(axis=1)
        out[f"{name}degraded_s_per_crossing"] = ((curve > EXPOSURE_THRESHOLD_PP) & inside)[ok].sum(axis=1).mean()
    return out


def analyze_mitigation(runs: dict) -> dict:
    blocks = sorted({(a, s) for a, s, _ in runs})
    configs = (DRIFT, "local") + MITIG_VARIANTS
    for (a, s) in blocks:
        k = runs[(a, s, DRIFT)]["keys"]
        for cfg in configs[1:]:
            if not np.array_equal(k, runs[(a, s, cfg)]["keys"]):
                raise SystemExit(f"crossings differ in {(a, s, cfg)}")
    levels = defaultdict(lambda: defaultdict(list))
    diffs = defaultdict(lambda: defaultdict(list))
    for (a, s) in blocks:
        g = group_of(a)
        lights = runs[(a, s, DRIFT)]
        n = len(lights["keys"])
        subsets = {"all crossings": np.ones(n, bool), f"group {g}": np.ones(n, bool)}
        if g == 2:
            subsets.update({"day-night, leaving night": lights["src_light"] == 2,
                            "day-night, entering night": lights["dst_light"] == 2,
                            "day-night, first entries": ~lights["return"],
                            "day-night, returns": lights["return"]})
        ref = lights["src"][:, 0]
        base = {name: _crossing_metrics(runs[(a, s, DRIFT)], sel, ref) for name, sel in subsets.items()}
        for cfg in configs:
            for name, sel in subsets.items():
                m = base[name] if cfg == DRIFT else _crossing_metrics(runs[(a, s, cfg)], sel, ref)
                for k, v in m.items():
                    levels[(name, cfg)][k].append(v)
                    if cfg != DRIFT:
                        diffs[(name, cfg)][k].append(v - base[name][k])
    return {"note": "exploratory, post hoc; traffic seed 42; differences are variant minus full_nominal "
                    "on the same crossings, t interval over blocks (assignment x training seed)",
            "levels": {f"{n}|{c}": {k: _summary(v) for k, v in d.items()} for (n, c), d in sorted(levels.items())},
            "vs_full": {f"{n}|{c}": {k: _summary(v) for k, v in d.items()} for (n, c), d in sorted(diffs.items())}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--mitigation", action="store_true",
                        help="impact of the mitigation strategies (traffic seed 42) instead of the replication")
    args = parser.parse_args()
    if args.mitigation:
        jobs = mitigation_paths(args.root)
        with Pool(args.workers) as pool:
            loaded = pool.map(read_run, [p for _, p in jobs])
        result = analyze_mitigation({k: r for (k, _), r in zip(jobs, loaded)})
        save_json(args.out, result)
        return
    jobs, visits = run_paths(args.root)
    with Pool(args.workers) as pool:
        loaded = pool.map(read_run, [p for _, p in jobs])
    runs = {k: r for (k, _), r in zip(jobs, loaded)}
    result = {"note": "exploratory, post hoc; shared-initialization replication runs", "runs": len(runs),
              **analyze(runs, visits)}
    save_json(args.out, result)
    d = result["distribution"]
    print(json.dumps({g: {"mean": d[f"{g}|{DRIFT}"]["mean_pp"], "p90": d[f"{g}|{DRIFT}"]["quantiles_pp"]["p90"],
                          ">20pp": d[f"{g}|{DRIFT}"]["share_above_pp"]["20"]["mean"]} for g in STEP_NAMES}, indent=1))


if __name__ == "__main__":
    main()
