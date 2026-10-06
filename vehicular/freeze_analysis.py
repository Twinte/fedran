"""Frozen analysis of the main vehicular campaign (docs/protocols/main_freeze.md).

Run once, on the complete 648-run test-split campaign. Refuses to run on an
incomplete campaign or on runs whose config hash differs from the frozen
configs.

    python -m vehicular.freeze_analysis --out artifacts/vehicular/main_analysis.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

from .config import input_path, save_json, sha256
from .most import load_main_config
from .readiness import supported_classes, supported_macro

CONFIGS = ("configs/vehicular/main_most.json", "configs/vehicular/main_most_traffic43.json",
           "configs/vehicular/main_most_traffic44.json")
TRAINING_SEEDS = (1, 2, 3)
DRIFT, CONTROL = "full_nominal", "unchanged_full_nominal"
PRIMARY_OUTCOME, PRIMARY_HORIZON = "arrival_gap", 60
HORIZONS = (30, 60, 120)
OUTCOMES = ("arrival_gap", "retention_loss", "adaptation")
MARGIN_PP = 1.5                      # readiness detectable effect (variance.json)
ALPHA = 0.05


def transition_outcomes(row: dict, classes: list[int], horizon: int) -> dict | None:
    """Outcomes in pp for one eligible transition (evaluated, horizon not censored)."""
    if row.get("status") != "evaluated":
        return None
    h = row.get(f"h{horizon}", {})
    if h.get("censored", True):
        return None
    before = supported_macro(row["source_before"], classes)
    arrival = supported_macro(row["destination_arrival"], classes)
    return {"arrival_gap": 100 * (before - arrival),
            "retention_loss": 100 * (before - supported_macro(h["source_after"], classes)),
            "adaptation": 100 * (supported_macro(h["destination_after"], classes) - arrival),
            "local_updates": h["local_updates"], "incorporations": h["incorporations"]}


def block_summary(rows, classes: list[int]) -> dict:
    """Per-horizon outcome means, overall and per crossing direction, plus counts."""
    out = {"crossings": 0, "not_evaluated": 0, "horizons": {}}
    sums = {h: defaultdict(lambda: defaultdict(float)) for h in HORIZONS}
    counts = {h: defaultdict(int) for h in HORIZONS}
    censored = defaultdict(int)
    for row in rows:
        out["crossings"] += 1
        if row.get("status") != "evaluated":
            out["not_evaluated"] += 1
            continue
        direction = row["source_region"]
        for h in HORIZONS:
            values = transition_outcomes(row, classes, h)
            if values is None:
                censored[h] += 1
                continue
            for group in ("all", direction):
                counts[h][group] += 1
                for k, v in values.items():
                    sums[h][group][k] += v
    for h in HORIZONS:
        out["horizons"][str(h)] = {
            "censored": censored[h],
            **{group: {"n": n, **{k: v / n for k, v in sums[h][group].items()}}
               for group, n in counts[h].items()}}
    return out


def assignment_values(blocks: dict, outcome: str, horizon: int, drift: str = DRIFT,
                      control: str | None = CONTROL, group: str = "all") -> dict[str, float]:
    """Mean over (traffic, training seed) blocks of drift (minus paired control)."""
    per = defaultdict(list)
    for (a, t, s, cfg), block in blocks.items():
        if cfg != drift:
            continue
        value = block["horizons"][str(horizon)][group][outcome]
        if control is not None:
            value -= blocks[(a, t, s, control)]["horizons"][str(horizon)][group][outcome]
        per[a].append(value)
    return {a: float(np.mean(v)) for a, v in sorted(per.items())}


def ols(y: np.ndarray, predictors: dict[str, np.ndarray]) -> dict:
    names = list(predictors)
    X = np.column_stack([np.ones(len(y))] + [predictors[n] for n in names])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    df = len(y) - X.shape[1]
    sigma2 = float(resid @ resid / df)
    se = np.sqrt(np.diag(sigma2 * np.linalg.inv(X.T @ X)))
    tcrit = stats.t.ppf(1 - ALPHA / 2, df)
    result = {"df": df, "residuals": resid.tolist()}
    for k, name in enumerate(["intercept"] + names):
        t = beta[k] / se[k]
        result[name] = {"beta": float(beta[k]), "se": float(se[k]), "t": float(t),
                        "p": float(2 * stats.t.sf(abs(t), df)),
                        "ci95": [float(beta[k] - tcrit * se[k]), float(beta[k] + tcrit * se[k])]}
    return result


def decide(fit: dict, span: float, predictor: str = "mmd", margin: float = MARGIN_PP) -> dict:
    b = fit[predictor]
    effect = {"pp_over_span": b["beta"] * span, "ci95_pp_over_span": [c * span for c in b["ci95"]]}
    if b["beta"] > 0 and b["p"] < ALPHA:
        verdict = "supported"
    elif effect["ci95_pp_over_span"][1] < margin:
        verdict = "not supported"
    else:
        verdict = "inconclusive"
    return {**effect, "p": b["p"], "decision": verdict}


def analyze(blocks: dict, metadata: dict[str, dict]) -> dict:
    """blocks[(assignment, traffic, seed, config)] = block_summary; metadata[a] = mmd, label_tv, difficulty."""
    names = sorted(metadata)
    mmd = np.array([metadata[a]["mmd"] for a in names])
    tv = np.array([metadata[a]["label_tv"] for a in names])
    difficulty = np.array([metadata[a]["difficulty"] for a in names])
    span = float(mmd.max() - mmd.min())

    def fit(outcome, horizon, predictors, group="all", drift=DRIFT, control=CONTROL):
        values = assignment_values(blocks, outcome, horizon, drift, control, group)
        y = np.array([values[a] for a in names])
        return ols(y, predictors), values

    primary_fit, primary_values = fit(PRIMARY_OUTCOME, PRIMARY_HORIZON, {"mmd": mmd, "difficulty": difficulty})
    result = {"primary": {"outcome": PRIMARY_OUTCOME, "horizon_s": PRIMARY_HORIZON,
                          "assignment_values_pp": primary_values, "fit": primary_fit,
                          **decide(primary_fit, span)},
              "mmd_span": span, "secondary": {}, "descriptive": {}}
    sec = result["secondary"]
    for outcome in OUTCOMES:
        for h in HORIZONS:
            f, v = fit(outcome, h, {"mmd": mmd, "difficulty": difficulty})
            sec[f"{outcome}@{h}"] = {"values": v, **decide(f, span)}
    f, _ = fit(PRIMARY_OUTCOME, PRIMARY_HORIZON, {"label_tv": tv, "difficulty": difficulty})
    sec["primary_with_label_tv"] = {"label_tv": f["label_tv"], "difficulty": f["difficulty"]}
    f, _ = fit(PRIMARY_OUTCOME, PRIMARY_HORIZON, {"mmd": mmd})
    sec["primary_without_difficulty"] = decide(f, span)
    rho = stats.spearmanr(mmd, [primary_values[a] for a in names])
    sec["primary_spearman"] = {"rho": float(rho.statistic), "p": float(rho.pvalue)}
    for group in ("city street", "residential"):
        f, v = fit(PRIMARY_OUTCOME, PRIMARY_HORIZON, {"mmd": mmd, "difficulty": difficulty}, group=group)
        sec[f"primary_from_{group.replace(' ', '_')}"] = {"values": v, **decide(f, span)}
    sec["primary_residuals_pp"] = dict(zip(names, primary_fit["residuals"]))
    # Descriptive: every configuration (no control subtraction) and collaboration contrast.
    configs = sorted({k[3] for k in blocks})
    desc = result["descriptive"]
    for cfg in configs:
        desc[cfg] = {f"{o}@{h}": assignment_values(blocks, o, h, cfg, None)
                     for o in OUTCOMES for h in HORIZONS}
        desc[cfg]["process@60"] = {k: float(np.mean([b["horizons"]["60"]["all"][k] for key, b in blocks.items()
                                                    if key[3] == cfg]))
                                   for k in ("local_updates", "incorporations", "n")}
    if "local" in configs:
        desc["collaboration_contrast_full_nominal_minus_local"] = {
            f"{o}@60": assignment_values(blocks, o, 60, DRIFT, "local") for o in OUTCOMES}
    desc["counts"] = {f"{a}|{t}|{s}|{c}": {"crossings": b["crossings"], "not_evaluated": b["not_evaluated"],
                                            "censored60": b["horizons"]["60"]["censored"]}
                      for (a, t, s, c), b in sorted(blocks.items())}
    return result


def load_campaign(root: Path) -> tuple[dict, dict, list[int]]:
    """Read the frozen campaign; raise if any run is missing or was made with other configs."""
    blocks, problems = {}, []
    classes = None
    metadata = None
    for rel in CONFIGS:
        config_file = root / rel
        config, source = load_main_config(config_file)
        main = config["main"]
        out_root = input_path(source, config["output_dir"])
        pool_dir = input_path(source, main["data"]["pool_dir"])
        if classes is None:
            domains = sorted({d for a in main["assignments"] for d in a["regions"].values()})
            classes = supported_classes(pool_dir, domains)
            metadata = _metadata(root, config_file)
        traffic = int(config["traffic"]["seed"])
        expected_hash = sha256(source)
        for a in main["assignments"]:
            for s in TRAINING_SEEDS:
                for cfg in main["configurations"]:
                    run = out_root / "runs" / a["name"] / f"seed{s}" / cfg["name"]
                    manifest = run / "manifest.json"
                    if not manifest.is_file():
                        problems.append(f"missing {run}")
                        continue
                    m = json.loads(manifest.read_text())
                    if m.get("eval_split") != "test" or m["config_sha256"] != expected_hash:
                        problems.append(f"stale {run}")
                        continue
                    with (run / "transitions.jsonl").open() as stream:
                        rows = [json.loads(line) for line in stream]
                    blocks[(a["name"], traffic, s, cfg["name"])] = block_summary(rows, classes)
    if problems:
        raise SystemExit(f"{len(problems)} campaign runs missing or stale, e.g. {problems[:5]}")
    return blocks, metadata, classes


def _metadata(root: Path, config_file: Path) -> dict:
    from .readiness import _distances
    adapt = json.loads((root / "artifacts/vehicular/readiness/adapt_grid.json").read_text())
    in_domain = adapt["in_domain_supported_macro"]
    return {a: {"mmd": d["resnet_mmd"], "label_tv": d["label_tv"],
                "difficulty": 1 - float(np.mean([in_domain[x] for x in d["domains"]]))}
            for a, d in _distances(config_file).items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    blocks, metadata, classes = load_campaign(args.root)
    result = {"protocol": "docs/protocols/main_freeze.md", "supported_classes": classes,
              "blocks": len(blocks), "metadata": metadata, **analyze(blocks, metadata)}
    save_json(args.out, result)
    p = result["primary"]
    print(json.dumps({"decision": p["decision"], "effect_pp_over_span": p["pp_over_span"],
                      "ci95": p["ci95_pp_over_span"], "p": p["p"]}, indent=1))


if __name__ == "__main__":
    main()
