"""Frozen analysis of the VEDRA campaign on SHIFT (docs/protocols/shift_freeze.md).

    python -m vehicular.shift_analysis metadata --out artifacts/shift/readiness/metadata.json
    python -m vehicular.shift_analysis analyze --out artifacts/vehicular/shift_analysis.json

`metadata` runs before the freeze on validation pools only (distances,
difficulty, directional transfer loss of warm models). `analyze` runs once,
on the complete campaign.

Design: 6 weather levels of built-up towns (city street) x 6 levels of open
towns (residential) = 36 assignments. Assignments share domains, so the
primary model has fixed effects for the city level and the residential level:
the distance slope is identified only by how far apart the two regions of an
assignment are, not by how hard either domain is.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

from .config import input_path, save_json, sha256
from .corrected_analysis import load
from .freeze_analysis import (ALPHA, CONTROL, DRIFT, PRIMARY_HORIZON, PRIMARY_OUTCOME,
                              assignment_values, decide, ols)
from .most import load_main_config
from .replication_analysis import analyze as bdd_comparable

CONFIGS = ("configs/vehicular/shift_most.json", "configs/vehicular/shift_most_traffic43.json",
           "configs/vehicular/shift_most_traffic44.json")
RUN_CONFIGS = (DRIFT, CONTROL, "local")
LEVELS = ("fair", "overcast", "rain", "hrain", "fog", "hfog")
METADATA = "artifacts/shift/readiness/metadata.json"
MARGIN_PP = 3.0                  # BDD100K margin as a slope (1.5 pp / 0.206) x SHIFT span (0.41)
GRADED_BELOW = 0.20              # BDD100K had no assignment between 0.11 and 0.20
DEFICIT_TIMES = (0, 10, 30, 60, 120, 300, 600)
DEFICIT_WINDOW_S = 600.0
WARM_METADATA_SEED = 101         # readiness seed; campaign training seeds are 1-3


# ---------------------------------------------------------------- metadata (pre-freeze)

def build_metadata(root: Path) -> dict:
    """Training-free distances and validation-only model metadata per assignment."""
    import torch
    from pilot.core import SmallCNN
    from .main_run import evaluate, load_pool, warm_cache, warm_state
    from .readiness import supported_classes, supported_macro
    config, source = load_main_config(root / CONFIGS[0])
    main = config["main"]
    out_root = input_path(source, config["output_dir"])
    pool_dir = input_path(source, main["data"]["pool_dir"])
    domains = sorted({d for a in main["assignments"] for d in a["regions"].values()})
    classes = supported_classes(pool_dir, domains)
    dist = json.loads((out_root / "bdd" / "domain_distances.json").read_text())
    pairs = {(p["source"], p["destination"]): p for p in dist["pairs"]}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    warm = main["warmup"]
    model = SmallCNN().to(device)
    val = {d: load_pool(pool_dir, f"{d}_val", device) for d in domains}
    states = {}
    for d in domains:
        cache = warm_cache(out_root, d, WARM_METADATA_SEED, warm)
        if not cache.is_file():
            raise SystemExit(f"missing readiness warm model {cache}; run readiness adapt-grid first")
        states[d] = warm_state(0, None, steps=0, batch=0, lr=0.0, device=device, cache=cache)  # cached
    acc = {(s, d): supported_macro(evaluate(model, states[s], val[d]), classes)
           for s in domains for d in domains}
    meta = {}
    for a in main["assignments"]:
        c, r = a["regions"]["city street"], a["regions"]["residential"]
        p = pairs.get((c + "_train", r + "_train")) or pairs.get((r + "_train", c + "_train"))
        q = pairs.get((r + "_train", c + "_train")) or p
        meta[a["name"]] = {
            "domains": [c, r], "city_level": c.split("_", 2)[2], "residential_level": r.split("_", 2)[2],
            "mmd": p["resnet_mmd"], "mmd_reverse": q["resnet_mmd"], "label_tv": p["label_tv"],
            "pooled_rgb_mmd": p["pooled_rgb_mmd"],
            "difficulty": 1 - (acc[(c, c)] + acc[(r, r)]) / 2,
            "transfer_city_to_res_pp": 100 * (acc[(c, c)] - acc[(c, r)]),
            "transfer_res_to_city_pp": 100 * (acc[(r, r)] - acc[(r, c)]),
        }
        m = meta[a["name"]]
        m["transfer_pp"] = (m["transfer_city_to_res_pp"] + m["transfer_res_to_city_pp"]) / 2
    return {"schema_version": 1, "supported_classes": classes, "warm_seed": WARM_METADATA_SEED,
            "distances_sha256": sha256(out_root / "bdd" / "domain_distances.json"),
            "in_domain_supported_macro": {d: acc[(d, d)] for d in domains},
            "transfer_matrix": {f"{s}|{d}": v for (s, d), v in acc.items()}, "assignments": meta}


# ---------------------------------------------------------------- models

def level_dummies(meta: dict, names: list[str]) -> dict[str, np.ndarray]:
    out = {}
    for side in ("city_level", "residential_level"):
        for level in LEVELS[1:]:                                   # fair = reference
            out[f"{side}={level}"] = np.array([float(meta[a][side] == level) for a in names])
    return out


def fixed_effects_fit(values: dict, meta: dict, predictor: str = "mmd", margin: float | None = None,
                      names: list[str] | None = None) -> dict:
    names = names or sorted(meta)
    x = np.array([meta[a][predictor] for a in names])
    f = ols(np.array([values[a] for a in names]), {predictor: x, **level_dummies(meta, names)})
    span = float(x.max() - x.min())
    out = {"df": f["df"], "span": span, "beta": f[predictor]["beta"], "se": f[predictor]["se"]}
    if margin is not None:
        out.update(decide(f, span, predictor=predictor, margin=margin))
    else:
        out.update({"pp_over_span": f[predictor]["beta"] * span,
                    "ci95_pp_over_span": [c * span for c in f[predictor]["ci95"]], "p": f[predictor]["p"]})
    return out


def plain_fit(values: dict, meta: dict, names: list[str], predictors: tuple[str, ...]) -> dict:
    f = ols(np.array([values[a] for a in names]), {p: np.array([meta[a][p] for a in names]) for p in predictors})
    x = np.array([meta[a][predictors[0]] for a in names])
    span = float(x.max() - x.min())
    b = f[predictors[0]]
    return {"n": len(names), "df": f["df"], "span": span, "pp_over_span": b["beta"] * span,
            "ci95_pp_over_span": [c * span for c in b["ci95"]], "p": b["p"]}


def leave_one_domain_out(values: dict, meta: dict, predictors: tuple[str, ...]) -> dict:
    """Hold out every assignment that involves one domain, fit OLS on the rest,
    predict the held-out ones. Baseline = mean of the training assignments."""
    names = sorted(meta)
    domains = sorted({d for a in names for d in meta[a]["domains"]})
    y = np.array([values[a] for a in names])
    X = np.column_stack([np.ones(len(names))] + [np.array([meta[a][p] for a in names]) for p in predictors])
    err, base = [], []
    for d in domains:
        test = np.array([d in meta[a]["domains"] for a in names])
        beta, *_ = np.linalg.lstsq(X[~test], y[~test], rcond=None)
        err.extend((y[test] - X[test] @ beta).tolist())
        base.extend((y[test] - y[~test].mean()).tolist())
    err, base = np.array(err), np.array(base)
    return {"predictors": list(predictors), "folds": len(domains), "mae_pp": float(np.abs(err).mean()),
            "rmse_pp": float(np.sqrt((err ** 2).mean())), "baseline_rmse_pp": float(np.sqrt((base ** 2).mean())),
            "r2_out_of_sample": float(1 - (err ** 2).sum() / (base ** 2).sum())}


# ---------------------------------------------------------------- temporal deficit

def crossing_deficit(row: dict, classes: list[int]) -> tuple[float, float] | None:
    """(deficit in pp*s, observed s) over the first DEFICIT_WINDOW_S of the stay.

    Gap g(t) = S(source, before) - S(destination, t), linear between the
    measured times; deficit = integral of max(0, g). The window ends at the
    exit from the destination or at the first censored time."""
    if row.get("status") != "evaluated":
        return None
    macro = lambda r: 100 * float(np.mean([r["class_correct"][c] / r["class_count"][c] for c in classes]))
    s0 = macro(row["source_before"])
    stay = float(row["visit_exit_time_s"]) - float(row["crossing_time_s"])
    window = min(stay, DEFICIT_WINDOW_S)
    times, gaps = [0.0], [s0 - macro(row["destination_arrival"])]
    for h in DEFICIT_TIMES[1:]:
        cell = row.get(f"h{h}")
        if cell is None or cell.get("censored", True):
            window = min(window, times[-1])
            break
        times.append(float(h))
        gaps.append(s0 - macro(cell["destination_after"]))
        if h >= window:
            break
    if window <= 0:
        return 0.0, 0.0
    grid = np.arange(0.0, window, 1.0) + 0.5
    g = np.interp(grid, times, gaps)                      # constant beyond the last measured time
    return float(np.clip(g, 0, None).sum()), float(len(grid))


def deficit_blocks(root: Path, classes: list[int], run_configs=(DRIFT, CONTROL, "local"),
                   configs=CONFIGS) -> dict:
    out = {}
    for rel in configs:
        config, source = load_main_config(root / rel)
        out_root = input_path(source, config["output_dir"])
        traffic = int(config["traffic"]["seed"])
        for a in config["main"]["assignments"]:
            for s in (1, 2, 3):
                for cfg in run_configs:
                    path = out_root / "runs" / a["name"] / f"seed{s}" / cfg / "transitions.jsonl"
                    total = seconds = 0.0
                    first = {"deficit": 0.0, "s": 0.0}
                    with path.open() as stream:
                        for line in stream:
                            row = json.loads(line)
                            d = crossing_deficit(row, classes)
                            if d is None:
                                continue
                            total += d[0]
                            seconds += d[1]
                            if not row.get("return_visit"):
                                first["deficit"] += d[0]
                                first["s"] += d[1]
                    out[(a["name"], traffic, s, cfg)] = {
                        "deficit_rate_pp": total / seconds if seconds else float("nan"),
                        "first_entry_deficit_rate_pp": first["deficit"] / first["s"] if first["s"] else float("nan")}
    return out


def deficit_values(blocks: dict, key: str, drift: str = DRIFT, control: str | None = CONTROL) -> dict:
    by = {}
    for (a, t, s, cfg), v in blocks.items():
        if cfg != drift:
            continue
        value = v[key] - (blocks[(a, t, s, control)][key] if control else 0.0)
        by.setdefault(a, []).append(value)
    return {a: float(np.mean(v)) for a, v in by.items()}


# ---------------------------------------------------------------- analysis

def analyze(blocks: dict, absolute: dict, meta: dict, deficits: dict | None, margin: float) -> dict:
    names = sorted(meta)
    values = assignment_values(blocks, PRIMARY_OUTCOME, PRIMARY_HORIZON, DRIFT, CONTROL)
    primary = {"model": "assignment value ~ MMD + city-level FE + residential-level FE (OLS, 36 assignments)",
               "assignment_values_pp": values,
               **fixed_effects_fit(values, meta, "mmd", margin=margin)}
    sec = {}
    # 1. BDD-comparable set: OLS on MMD + difficulty, local vehicles, Spearman, directions, collaboration benefit
    sec["bdd_comparable"] = bdd_comparable(blocks, absolute, {a: meta[a] for a in names})
    # 2. local vehicles with the primary model
    local = assignment_values(blocks, PRIMARY_OUTCOME, PRIMARY_HORIZON, "local", None)
    sec["local_vehicles_fixed_effects"] = {"assignment_values_pp": local,
                                           **fixed_effects_fit(local, meta, "mmd", margin=margin)}
    # 3. graded relation below the night/day contrast range of BDD100K
    below = [a for a in names if meta[a]["mmd"] < GRADED_BELOW]
    sec["graded_below_0.20"] = {"assignments": below,
                                "mmd_plus_difficulty": plain_fit(values, meta, below, ("mmd", "difficulty")),
                                "mmd_only": plain_fit(values, meta, below, ("mmd",))}
    rho = stats.spearmanr([meta[a]["mmd"] for a in below], [values[a] for a in below])
    sec["graded_below_0.20"]["spearman"] = {"rho": float(rho.statistic), "p": float(rho.pvalue)}
    # 4. out-of-sample prediction, leave one domain out, comparator predictors
    sec["leave_one_domain_out"] = {
        "+".join(p) if p else "mean_only": leave_one_domain_out(values, meta, p)
        for p in (("mmd",), ("mmd", "difficulty"), ("mmd_reverse",), ("label_tv",), ("pooled_rgb_mmd",),
                  ("transfer_pp",), ("difficulty",))}
    # 5. alternative predictors in the primary model
    sec["fixed_effects_other_predictors"] = {p: fixed_effects_fit(values, meta, p)
                                             for p in ("label_tv", "pooled_rgb_mmd", "transfer_pp")}
    # 6. directions, other outcomes and horizons with the primary model
    for group in ("city street", "residential"):
        v = assignment_values(blocks, PRIMARY_OUTCOME, PRIMARY_HORIZON, DRIFT, CONTROL, group)
        sec[f"from_{group.replace(' ', '_')}"] = {"values": v, **fixed_effects_fit(v, meta, "mmd")}
    for outcome in ("arrival_gap", "retention_loss", "adaptation"):
        for h in (30, 60, 120):
            if (outcome, h) == (PRIMARY_OUTCOME, PRIMARY_HORIZON):
                continue
            v = assignment_values(blocks, outcome, h, DRIFT, CONTROL)
            sec[f"{outcome}@{h}"] = fixed_effects_fit(v, meta, "mmd")
    # 7. cumulative deficit over the stay (first 600 s, censoring = end of observation)
    if deficits is not None:
        dv = deficit_values(deficits, "deficit_rate_pp")
        fv = deficit_values(deficits, "first_entry_deficit_rate_pp")
        lv = deficit_values(deficits, "deficit_rate_pp", "local", "unchanged_local") \
            if any(k[3] == "unchanged_local" for k in deficits) else None
        sec["cumulative_deficit"] = {
            "definition": "per block: sum over crossings of the integral of max(0, S_src_before - S_dst(t)) "
                          "over the observed stay (<= 600 s), divided by observed seconds; drift minus control",
            "assignment_values_pp": dv, "fixed_effects": fixed_effects_fit(dv, meta, "mmd"),
            "first_entries": {"assignment_values_pp": fv, "fixed_effects": fixed_effects_fit(fv, meta, "mmd")},
            "local_minus_nothing": lv}
    return {"primary": primary, "secondary": sec}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("metadata", "analyze"))
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--margin", type=float, default=MARGIN_PP)
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS),
                        help="one config per traffic seed (default: the MoST campaign)")
    parser.add_argument("--protocol", default="docs/protocols/shift_freeze.md")
    args = parser.parse_args()
    configs = tuple(args.configs)
    if args.command == "metadata":
        save_json(args.out, build_metadata(args.root))
        return
    if args.margin is None:
        raise SystemExit("--margin (readiness detectable effect) is required")
    meta_file = json.loads((args.root / METADATA).read_text())
    meta = meta_file["assignments"]
    from . import review_reanalysis                     # absolute accuracies use its class list
    review_reanalysis.CLASSES = list(meta_file["supported_classes"])
    blocks, absolute, manifests, classes = load(args.root, configs, RUN_CONFIGS)
    if classes != meta_file["supported_classes"]:
        raise SystemExit(f"supported classes changed: {classes} vs {meta_file['supported_classes']}")
    deficits = deficit_blocks(args.root, classes, configs=configs)
    result = {"protocol": args.protocol, "supported_classes": classes,
              "blocks": len(blocks), "metadata_sha256": sha256(args.root / METADATA), "margin_pp": args.margin,
              **analyze(blocks, absolute, meta, deficits, args.margin)}
    proc = {}
    for cfg in RUN_CONFIGS:
        logs = [m["log"] for k, m in manifests.items() if k[3] == cfg]
        proc[cfg] = {k: float(np.mean([l.get(k, 0) for l in logs])) for k in
                     ("trained_vehicle_rounds", "parked_vehicle_rounds", "uploads_ok", "uploads_failed",
                      "downloads_ok", "downloads_failed")}
    result["secondary"]["process_counts"] = proc
    save_json(args.out, result)
    p = result["primary"]
    print(json.dumps({"decision": p["decision"], "effect_pp_over_span": p["pp_over_span"],
                      "ci95": p["ci95_pp_over_span"], "p": p["p"], "df": p["df"],
                      "local": result["secondary"]["local_vehicles_fixed_effects"]["decision"],
                      "graded_below_0.20": result["secondary"]["graded_below_0.20"]["mmd_plus_difficulty"]},
                     indent=1))


if __name__ == "__main__":
    main()
