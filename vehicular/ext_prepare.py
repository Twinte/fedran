"""Prepare the weather/highway extension after selection (no learning outcomes used).

  difficulty  in-domain supported macro of seed-101 warm models on validation pools
              (same frozen warm-up as the main campaign) for every selected domain
  configs     extension configs: main configs with pool_dir -> extension pools and
              assignments -> selected pairs (all other settings unchanged)
  design      detectable effect of the graded test from the readiness noise, and
              with the main campaign's residual SD as a realistic alternative
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy import stats

from pilot.core import SmallCNN

from .config import input_path, save_json
from .main_run import evaluate, load_pool, warm_cache, warm_state
from .most import load_main_config
from .readiness import supported_macro
from .schedule import keyed_seed

MAIN_CONFIGS = ("main_most", "main_most_traffic43", "main_most_traffic44")
POOL_DIR = "../../artifacts/vehicular/main_most/bdd/pools_ext_hwy"
CLASSES = [0, 2, 3, 8, 9]


def difficulty(root: Path, selection: dict, seed: int = 101) -> dict:
    config, source = load_main_config(root / "configs/vehicular/main_most.json")
    main, out_root = config["main"], input_path(source, config["output_dir"])
    pool_dir = root / "artifacts/vehicular/main_most/bdd/pools_ext_hwy"
    warm = main["warmup"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    domains = sorted({d for s in selection["selected"] for d in (s["city"], s["residential"])})
    result = {}
    for d in domains:
        train, val = load_pool(pool_dir, f"{d}_train", device), load_pool(pool_dir, f"{d}_val", device)
        state = warm_state(keyed_seed(seed, "warm", d) % 2**31, train, steps=int(warm["steps"]),
                           batch=int(warm["batch_size"]), lr=float(warm["learning_rate"]), device=device,
                           cache=warm_cache(out_root, d, seed, warm), sampler=warm.get("sampler", "uniform"))
        result[d] = supported_macro(evaluate(SmallCNN().to(device), state, val), CLASSES)
    return {"seed": seed, "classes": CLASSES, "in_domain_supported_macro": result}


def write_configs(root: Path, selection: dict) -> list[str]:
    assignments = [{"name": s["name"], "regions": {"city street": s["city"], "residential": s["residential"]}}
                   for s in selection["selected"]]
    written = []
    for name in MAIN_CONFIGS:
        config = json.loads((root / f"configs/vehicular/{name}.json").read_text())
        config["status"] = ("Extension (docs/protocols/ext_weather_freeze.md): frozen main settings; "
                            "only pool_dir and assignments differ from " + name + ".json")
        config["main"]["data"]["pool_dir"] = POOL_DIR
        config["main"]["assignments"] = assignments
        target = root / f"configs/vehicular/{name}_ext.json"
        target.write_text(json.dumps(config, indent=1) + "\n")
        written.append(str(target))
    return written


def design(root: Path, selection: dict, ext_difficulty: dict) -> dict:
    analysis = json.loads((root / "artifacts/vehicular/main_analysis.json").read_text())
    variance = json.loads((root / "artifacts/vehicular/readiness/variance.json").read_text())
    main_meta = analysis["metadata"]
    x = [m["mmd"] for m in main_meta.values() if m["mmd"] < 0.20] + [s["resnet_mmd"] for s in selection["selected"]]
    x = np.array(x)
    sxx, span = float(((x - x.mean()) ** 2).sum()), float(x.max() - x.min())
    df = len(x) - 3
    tsum = float(stats.t.ppf(0.975, df) + stats.t.ppf(0.8, df))    # alpha 0.05 two-sided, power 0.8
    seed_sd = variance["components"]["drift_minus_control:arrival_gap"]["sd_training_seed"]
    noise_only = math.sqrt(seed_sd ** 2 / 9)
    resid = np.array(analysis["primary"]["fit"]["residuals"])
    realistic = math.sqrt(float(resid @ resid) / analysis["primary"]["fit"]["df"])
    out = {"assignments_in_test": len(x), "df": df, "mmd_span": span, "sxx": sxx}
    for label, sd in (("readiness_noise", noise_only), ("main_residual_sd", realistic)):
        out[label] = {"sd_assignment_mean": sd, "mde_pp_over_span": tsum * sd / math.sqrt(sxx) * span}
    slope = analysis["primary"]["fit"]["mmd"]["beta"]
    out["main_slope_over_this_span_pp"] = slope * span
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    bdd = args.root / "artifacts/vehicular/main_most/bdd"
    selection = json.loads((bdd / "ext_selection.json").read_text())
    diff = difficulty(args.root, selection)
    save_json(bdd / "ext_difficulty.json", diff)
    print("configs:", write_configs(args.root, selection))
    plan = design(args.root, selection, diff)
    save_json(bdd / "ext_design.json", plan)
    print(json.dumps({"difficulty": diff["in_domain_supported_macro"], "design": plan}, indent=1))


if __name__ == "__main__":
    main()
