"""Frozen analysis of the weather extension (docs/protocols/ext_weather_freeze.md, part B).

Run once, after all extension runs exist. Reads the main campaign (648 runs,
checked as in freeze_analysis) and the extension runs (checked against the
extension configs).

    python -m vehicular.ext_analysis --out artifacts/vehicular/ext_analysis.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

from .config import input_path, save_json, sha256
from .freeze_analysis import (CONTROL, DRIFT, PRIMARY_HORIZON, PRIMARY_OUTCOME, TRAINING_SEEDS,
                              assignment_values, block_summary, decide, load_campaign, ols)
from .most import load_main_config
from .readiness import supported_classes

EXT_CONFIGS = ("configs/vehicular/main_most_ext.json", "configs/vehicular/main_most_traffic43_ext.json",
               "configs/vehicular/main_most_traffic44_ext.json")
GRADED_BELOW = 0.20                     # graded test: assignments with MMD below this
MARGIN_PP = 1.8                         # part B: readiness-noise detectable effect (ext_design.json)


def load_extension(root: Path, classes: list[int]) -> tuple[dict, dict]:
    blocks, problems = {}, []
    names = None
    for rel in EXT_CONFIGS:
        config, source = load_main_config(root / rel)
        main = config["main"]
        out_root = input_path(source, config["output_dir"])
        traffic, expected = int(config["traffic"]["seed"]), sha256(source)
        names = [a["name"] for a in main["assignments"]]
        for a in names:
            for s in TRAINING_SEEDS:
                for cfg in (DRIFT, CONTROL):
                    run = out_root / "runs" / a / f"seed{s}" / cfg
                    manifest = run / "manifest.json"
                    if not manifest.is_file():
                        problems.append(f"missing {run}")
                        continue
                    m = json.loads(manifest.read_text())
                    if m.get("eval_split") != "test" or m["config_sha256"] != expected:
                        problems.append(f"stale {run}")
                        continue
                    with (run / "transitions.jsonl").open() as stream:
                        blocks[(a, traffic, s, cfg)] = block_summary([json.loads(x) for x in stream], classes)
    if problems:
        raise SystemExit(f"{len(problems)} extension runs missing or stale, e.g. {problems[:5]}")
    selection = json.loads((root / "artifacts/vehicular/main_most/bdd/ext_selection.json").read_text())
    difficulty = json.loads((root / "artifacts/vehicular/main_most/bdd/ext_difficulty.json").read_text())
    metadata = {}
    for item in selection["selected"]:
        d = [difficulty["in_domain_supported_macro"][x] for x in (item["city"], item["residential"])]
        metadata[item["name"]] = {"mmd": item["resnet_mmd"], "label_tv": item["label_tv"],
                                  "difficulty": 1 - float(np.mean(d))}
    assert sorted(metadata) == sorted(names), "extension configs and selection disagree"
    return blocks, metadata


def prediction(main_fit_meta: dict, main_values: dict, new_meta: dict, new_values: dict) -> dict:
    """Out-of-sample prediction of the new assignments by the frozen main-campaign model."""
    names = sorted(main_fit_meta)
    X = np.column_stack([np.ones(len(names)), [main_fit_meta[a]["mmd"] for a in names],
                         [main_fit_meta[a]["difficulty"] for a in names]])
    y = np.array([main_values[a] for a in names])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    df = len(y) - X.shape[1]
    resid = y - X @ beta
    sigma2 = float(resid @ resid / df)
    inv = np.linalg.inv(X.T @ X)
    tcrit = stats.t.ppf(0.975, df)
    rows, inside = {}, 0
    for a, m in sorted(new_meta.items()):
        x0 = np.array([1.0, m["mmd"], m["difficulty"]])
        pred = float(x0 @ beta)
        half = float(tcrit * np.sqrt(sigma2 * (1 + x0 @ inv @ x0)))
        ok = abs(new_values[a] - pred) <= half
        inside += ok
        rows[a] = {"observed": new_values[a], "predicted": pred, "pi95": [pred - half, pred + half],
                   "error": new_values[a] - pred, "inside_pi95": bool(ok)}
    errors = np.array([r["error"] for r in rows.values()])
    return {"assignments": rows, "inside_pi95": int(inside), "n": len(rows),
            "mean_error": float(errors.mean()), "mean_abs_error": float(np.abs(errors).mean())}


def analyze(main_blocks: dict, main_meta: dict, ext_blocks: dict, ext_meta: dict) -> dict:
    blocks = {**main_blocks, **ext_blocks}
    meta = {**main_meta, **ext_meta}
    values = assignment_values(blocks, PRIMARY_OUTCOME, PRIMARY_HORIZON, DRIFT, CONTROL)
    graded = sorted(a for a in meta if meta[a]["mmd"] < GRADED_BELOW)
    mmd = np.array([meta[a]["mmd"] for a in graded])
    fit = ols(np.array([values[a] for a in graded]),
              {"mmd": mmd, "difficulty": np.array([meta[a]["difficulty"] for a in graded])})
    span = float(mmd.max() - mmd.min())
    if MARGIN_PP is None:
        raise SystemExit("MARGIN_PP must be fixed in part B before the analysis runs")
    primary = decide(fit, span, margin=MARGIN_PP)
    everyone = sorted(meta)
    all_mmd = np.array([meta[a]["mmd"] for a in everyone])
    combined = ols(np.array([values[a] for a in everyone]),
                   {"mmd": all_mmd, "difficulty": np.array([meta[a]["difficulty"] for a in everyone])})
    rho = stats.spearmanr(mmd, [values[a] for a in graded])
    direction = {g: assignment_values(blocks, PRIMARY_OUTCOME, PRIMARY_HORIZON, DRIFT, CONTROL, group=g)
                 for g in ("city street", "residential")}
    return {
        "graded": {"assignments": graded, "values_pp": {a: values[a] for a in graded}, "fit": fit,
                   "mmd_span": span, "spearman": {"rho": float(rho.statistic), "p": float(rho.pvalue)},
                   **primary},
        "prediction": prediction(main_meta, {a: values[a] for a in main_meta}, ext_meta,
                                 {a: values[a] for a in ext_meta}),
        "combined": {"fit": combined, **decide(combined, float(all_mmd.max() - all_mmd.min()))},
        "per_direction_pp": {g: {a: v[a] for a in ext_meta} for g, v in direction.items()},
        "metadata": meta,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    main_blocks, main_meta, classes = load_campaign(args.root)
    main_blocks = {k: v for k, v in main_blocks.items() if k[3] in (DRIFT, CONTROL)}
    ext_blocks, ext_meta = load_extension(args.root, classes)
    result = {"protocol": "docs/protocols/ext_weather_freeze.md", "supported_classes": classes,
              **analyze(main_blocks, main_meta, ext_blocks, ext_meta)}
    save_json(args.out, result)
    g, p = result["graded"], result["prediction"]
    print(json.dumps({"graded_decision": g["decision"], "effect_pp_over_span": g["pp_over_span"],
                      "ci95": g["ci95_pp_over_span"], "p": g["p"],
                      "prediction_inside_pi95": f"{p['inside_pi95']}/{p['n']}",
                      "prediction_mean_error": p["mean_error"]}, indent=1))


if __name__ == "__main__":
    main()
