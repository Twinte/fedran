"""Sensitivity analyses added after internal review (2026-10-06; post hoc, labelled as such).

  distance   R1: primary model with alternative distances: pooled-RGB MMD (no network)
             and ResNet-50 MMD (same estimator, other encoder)
  accuracy   R3: absolute destination/source accuracy over time per configuration,
             and paired differences against local (same crossings)
  asymmetry  R7: bootstrap CIs for the warm-model asymmetry; class shares per domain
  robust     R8: leave-one-out, Theil-Sen, and a mixed model on the 81 blocks
             (assignment random intercept, traffic fixed effects, REML)
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy import optimize, stats

from .config import input_path, save_json
from .freeze_analysis import CONTROL, DRIFT, TRAINING_SEEDS, decide, load_campaign, ols
from .most import load_main_config
from .readiness import supported_macro

CLASSES = [0, 2, 3, 8, 9]
CONFIGS = ("local", "full_ideal", "full_nominal", "full_sparse", "partial_nominal", "partial_replay_nominal")


def _primary_inputs(root: Path):
    a = json.loads((root / "artifacts/vehicular/main_analysis.json").read_text())
    names = sorted(a["metadata"])
    y = np.array([a["primary"]["assignment_values_pp"][n] for n in names])
    diff = np.array([a["metadata"][n]["difficulty"] for n in names])
    return a, names, y, diff


def _pair_distance(pairs: dict, c: str, r: str, key: str) -> float:
    p = pairs.get((c + "_train", r + "_train")) or pairs[(r + "_train", c + "_train")]
    return p[key]


def resnet50_mmd(root: Path, domains: list[str]) -> dict:
    from torchvision.models import ResNet50_Weights, resnet50
    from .domains import rbf_mmd, subsample
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2).to(device).eval()
    model.fc = torch.nn.Identity()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]
    pool_dir = root / "artifacts/vehicular/main_most/bdd/pools"
    feats = {}
    with torch.no_grad():
        for d in domains:
            images = subsample(np.load(pool_dir / f"{d}_train.npz")["images"], 3000, 20261002)
            out = []
            for s in range(0, len(images), 256):
                x = torch.as_tensor(images[s:s + 256], device=device, dtype=torch.float32) / 255
                x = torch.nn.functional.interpolate(x, size=112, mode="bilinear", align_corners=False)
                out.append(model((x - mean) / std))
            feats[d] = torch.cat(out)
    return feats, rbf_mmd


def distance(root: Path) -> dict:
    a, names, y, diff = _primary_inputs(root)
    cfg = json.loads((root / "configs/vehicular/main_most.json").read_text())["main"]["assignments"]
    regions = {x["name"]: (x["regions"]["city street"], x["regions"]["residential"]) for x in cfg}
    dist = json.loads((root / "artifacts/vehicular/main_most/bdd/domain_distances.json").read_text())
    pairs = {(p["source"], p["destination"]): p for p in dist["pairs"]}
    measures = {"resnet18_mmd (primary)": np.array([a["metadata"][n]["mmd"] for n in names]),
                "pooled_rgb_mmd": np.array([_pair_distance(pairs, *regions[n], "pooled_rgb_mmd") for n in names])}
    feats, rbf = resnet50_mmd(root, sorted({d for n in names for d in regions[n]}))
    measures["resnet50_mmd"] = np.array([rbf(feats[regions[n][0]], feats[regions[n][1]]) for n in names])
    out = {"assignments": names, "values": {k: v.tolist() for k, v in measures.items()}, "fits": {}}
    base = measures["resnet18_mmd (primary)"]
    for k, x in measures.items():
        fit = ols(y, {"mmd": x, "difficulty": diff})
        res = decide(fit, float(x.max() - x.min()))
        rho = stats.spearmanr(x, y)
        out["fits"][k] = {**res, "beta": fit["mmd"]["beta"], "spearman_with_gap": float(rho.statistic),
                          "spearman_p": float(rho.pvalue),
                          "rank_agreement_with_resnet18": float(stats.spearmanr(x, base).statistic)}
    return out


def _accuracy_rows(path: Path, horizons=(30, 60, 120)):
    """Per-block means of absolute supported-class macro accuracies (pp)."""
    sums, n = defaultdict(float), 0
    for line in path.open():
        r = json.loads(line)
        if r["status"] != "evaluated" or r.get("h60", {}).get("censored", True):
            continue
        sums["dest_arrival"] += 100 * supported_macro(r["destination_arrival"], CLASSES)
        sums["source_before"] += 100 * supported_macro(r["source_before"], CLASSES)
        for h in horizons:
            hh = r.get(f"h{h}", {})
            if hh.get("censored", True):
                break
        else:
            for h in horizons:
                sums[f"dest_{h}"] += 100 * supported_macro(r[f"h{h}"]["destination_after"], CLASSES)
                sums[f"source_{h}"] += 100 * supported_macro(r[f"h{h}"]["source_after"], CLASSES)
            sums["n_all_horizons"] += 1
        n += 1
    out = {k: v / n for k, v in sums.items() if not k.startswith(("dest_3", "dest_6", "dest_1", "source_3", "source_6", "source_1")) and k != "n_all_horizons"}
    m = sums["n_all_horizons"]
    out.update({k: v / m for k, v in sums.items() if k.startswith(("dest_3", "dest_6", "dest_1", "source_3", "source_6", "source_1"))})
    out["n"], out["n_all_horizons"] = n, m
    return out


def accuracy(root: Path) -> dict:
    blocks = {}
    for rel in ("main_most", "main_most_traffic43", "main_most_traffic44"):
        config, source = load_main_config(root / f"configs/vehicular/{rel}.json")
        out_root, traffic = input_path(source, config["output_dir"]), int(config["traffic"]["seed"])
        for a in config["main"]["assignments"]:
            for s in TRAINING_SEEDS:
                for c in CONFIGS:
                    blocks[(a["name"], traffic, s, c)] = _accuracy_rows(
                        out_root / "runs" / a["name"] / f"seed{s}" / c / "transitions.jsonl")
    keys = ["source_before", "dest_arrival", "dest_30", "dest_60", "dest_120", "source_30", "source_60", "source_120"]
    assignments = sorted({k[0] for k in blocks})
    summary = {}
    for c in CONFIGS:
        per_a = {k: [np.mean([b[k] for (a, t, s, cc), b in blocks.items() if a == x and cc == c]) for x in assignments]
                 for k in keys}
        summary[c] = {k: {"mean": float(np.mean(v)), "ci95_assignments": _ci(v)} for k, v in per_a.items()}
    paired = {}
    for c in CONFIGS[1:]:
        paired[c] = {}
        for k in keys:
            diffs = [np.mean([blocks[(x, t, s, c)][k] - blocks[(x, t, s, "local")][k]
                              for t in (42, 43, 44) for s in TRAINING_SEEDS]) for x in assignments]
            paired[c][k] = {"mean_diff_vs_local": float(np.mean(diffs)), "ci95_assignments": _ci(diffs),
                            "assignments_positive": int(sum(d > 0 for d in diffs))}
    return {"note": "absolute supported-class macro accuracy (pp); crossings eligible at 60 s; "
                    "horizon trajectories over crossings uncensored at 120 s",
            "summary": summary, "paired_vs_local": paired}


def _ci(values) -> list:
    v = np.asarray(values, dtype=float)
    half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return [float(v.mean() - half), float(v.mean() + half)]


def asymmetry(root: Path, n_boot: int = 10000) -> dict:
    from .direction_probe import direction_type
    m = json.loads((root / "artifacts/vehicular/direction_probe/models.json").read_text())
    runs, domains = m["runs"], m["domains"]
    seeds = sorted(runs)
    cross = [(s, d) for s in domains for d in domains if s != d and s.startswith("res") != d.startswith("res")]

    def gap(seed, s, d, c=None):
        if c is None:
            return 100 * (runs[seed][f"{s}|{s}"]["S"] - runs[seed][f"{s}|{d}"]["S"])
        return 100 * (runs[seed][f"{s}|{s}"]["per_class"][c] - runs[seed][f"{s}|{d}"]["per_class"][c])

    rng = np.random.default_rng(20261006)
    out = {}
    for label, c in (("supported_macro", None), ("traffic_light", 8)):
        g = {kind: np.array([[gap(k, s, d, c) for k in seeds] for (s, d) in cross if direction_type(s, d) == kind])
             for kind in ("leaving_night", "entering_night")}
        boot = []
        for _ in range(n_boot):
            vals = {}
            for kind, arr in g.items():
                rows = arr[rng.integers(0, len(arr), len(arr))]
                cols = rng.integers(0, arr.shape[1], arr.shape[1])
                vals[kind] = rows[:, cols].mean()
            boot.append((vals["leaving_night"], vals["entering_night"], vals["leaving_night"] - vals["entering_night"]))
        boot = np.array(boot)
        out[label] = {"leaving_night": float(g["leaving_night"].mean()), "entering_night": float(g["entering_night"].mean()),
                      "difference": float(g["leaving_night"].mean() - g["entering_night"].mean()),
                      "ci95": {"leaving_night": np.percentile(boot[:, 0], [2.5, 97.5]).tolist(),
                               "entering_night": np.percentile(boot[:, 1], [2.5, 97.5]).tolist(),
                               "difference": np.percentile(boot[:, 2], [2.5, 97.5]).tolist()},
                      "pairs_per_type": {k: len(v) for k, v in g.items()}}
    pool_dir = root / "artifacts/vehicular/main_most/bdd/pools_ext_hwy"
    shares = {}
    for d in domains:
        lab = np.load(pool_dir / f"{d}_train.npz")["labels"]
        counts = np.bincount(lab, minlength=10)
        shares[d] = {n: float(counts[c] / counts.sum()) for n, c in zip(("pedestrian", "car", "truck", "light", "sign"), CLASSES)}
    in_domain_light = {d: float(np.mean([runs[k][f"{d}|{d}"]["per_class"][8] for k in seeds])) for d in domains}
    return {"bootstrap": out, "class_share_train": shares, "in_domain_light_accuracy": in_domain_light,
            "note": "bootstrap resamples cross-region pairs within each direction type and training seeds"}


def _reml_random_intercept(y, X, groups):
    """y = X b + u_g + e; returns b, cov(b), variance components (REML)."""
    labels = sorted(set(groups))
    Z = np.array([[1.0 if g == l else 0.0 for l in labels] for g in groups])
    n, p = X.shape

    def parts(log_ratio):
        lam = np.exp(log_ratio)
        V = np.eye(n) + lam * Z @ Z.T
        Vi = np.linalg.inv(V)
        XtViX = X.T @ Vi @ X
        b = np.linalg.solve(XtViX, X.T @ Vi @ y)
        r = y - X @ b
        s2 = float(r @ Vi @ r) / (n - p)
        nll = 0.5 * ((n - p) * np.log(s2) + np.linalg.slogdet(V)[1] + np.linalg.slogdet(XtViX)[1])
        return nll, b, s2, lam, XtViX

    res = optimize.minimize_scalar(lambda t: parts(t)[0], bounds=(-12, 8), method="bounded")
    _, b, s2, lam, XtViX = parts(res.x)
    return b, s2 * np.linalg.inv(XtViX), {"residual": s2, "assignment": s2 * lam}


def robust(root: Path) -> dict:
    a, names, y, diff = _primary_inputs(root)
    mmd = np.array([a["metadata"][n]["mmd"] for n in names])
    span = float(mmd.max() - mmd.min())
    loo = {}
    for i, n in enumerate(names):
        keep = [j for j in range(len(names)) if j != i]
        fit = ols(y[keep], {"mmd": mmd[keep], "difficulty": diff[keep]})
        loo[n] = {"pp_over_span": fit["mmd"]["beta"] * span, "p": fit["mmd"]["p"],
                  "ci95_pp_over_span": [c * span for c in fit["mmd"]["ci95"]]}
    ts = stats.theilslopes(y, mmd)
    blocks, meta, _ = load_campaign(root)
    rows = [(a_, t, s, blocks[(a_, t, s, DRIFT)]["horizons"]["60"]["all"]["arrival_gap"]
             - blocks[(a_, t, s, CONTROL)]["horizons"]["60"]["all"]["arrival_gap"])
            for (a_, t, s, c) in blocks if c == DRIFT]
    yb = np.array([r[3] for r in rows])
    X = np.column_stack([np.ones(len(rows)), [meta[r[0]]["mmd"] for r in rows], [meta[r[0]]["difficulty"] for r in rows],
                         [1.0 if r[1] == 43 else 0.0 for r in rows], [1.0 if r[1] == 44 else 0.0 for r in rows]])
    b, cov, var = _reml_random_intercept(yb, X, [r[0] for r in rows])
    se = float(np.sqrt(cov[1, 1]))
    df = len(names) - 3
    t = b[1] / se
    return {"leave_one_out": loo,
            "loo_range_pp_over_span": [min(v["pp_over_span"] for v in loo.values()), max(v["pp_over_span"] for v in loo.values())],
            "loo_max_p": max(v["p"] for v in loo.values()),
            "theil_sen": {"pp_over_span": ts.slope * span, "ci95_pp_over_span": [ts.low_slope * span, ts.high_slope * span]},
            "mixed_model": {"blocks": len(rows), "pp_over_span": float(b[1] * span), "se_pp_over_span": se * span,
                            "df_between_assignments": df, "p": float(2 * stats.t.sf(abs(t), df)),
                            "ci95_pp_over_span": [float((b[1] - stats.t.ppf(0.975, df) * se) * span),
                                                  float((b[1] + stats.t.ppf(0.975, df) * se) * span)],
                            "variance_components": var}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("distance", "accuracy", "asymmetry", "robust"))
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = {"distance": distance, "accuracy": accuracy, "asymmetry": asymmetry, "robust": robust}[args.command](args.root)
    save_json(args.out, result)
    print("saved", args.out)


if __name__ == "__main__":
    main()
