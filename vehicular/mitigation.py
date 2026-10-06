"""Mitigation proof of concept: helpers (validation pools only).

  table   predicted arrival gap per (source, destination) domain pair, from
          shared-initialization warm models (seed 101) on validation pools:
          gap(s, d) = S(warm_s on s) - S(warm_s on d), in pp. Used by the
          severity-aware incorporation policy (configuration key "incorporation").
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from pilot.core import SmallCNN

from .config import input_path, save_json
from .main_run import evaluate, load_pool, warm_cache, warm_seed, warm_state
from .most import load_main_config
from .readiness import supported_macro

CLASSES = [0, 2, 3, 8, 9]


def table(config_file: Path, seed: int = 101) -> dict:
    config, source = load_main_config(config_file)
    main = config["main"]
    warm = main["warmup"]
    out_root = input_path(source, config["output_dir"])
    pool_dir = input_path(source, main["data"]["pool_dir"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    domains = sorted({d for a in main["assignments"] for d in a["regions"].values()})
    model = SmallCNN().to(device)
    val = {d: load_pool(pool_dir, f"{d}_val", device) for d in domains}
    states = {}
    for d in domains:
        cache = warm_cache(out_root, d, seed, warm)
        train = None if cache.is_file() else load_pool(pool_dir, f"{d}_train", device)
        states[d] = warm_state(warm_seed(seed, d, warm), train, steps=int(warm["steps"]),
                               batch=int(warm["batch_size"]), lr=float(warm["learning_rate"]),
                               device=device, cache=cache, sampler=warm.get("sampler", "uniform"))
    S = {(s, d): supported_macro(evaluate(model, states[s], val[d]), CLASSES) for s in domains for d in domains}
    gap = {f"{s}|{d}": 100 * (S[(s, s)] - S[(s, d)]) for s in domains for d in domains if s != d}
    return {"seed": seed, "warmup": warm, "split": "val", "gap_pp": gap}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("table",))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = table(args.config)
    save_json(args.out, result)
    for k, v in sorted(result["gap_pp"].items(), key=lambda kv: -kv[1]):
        print(f"{k:24s} {v:6.2f}")


if __name__ == "__main__":
    main()
