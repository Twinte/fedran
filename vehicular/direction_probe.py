"""Exploratory direction probe (docs/protocols/direction_probe.md).

  models   P1 cross-domain matrix, P2 per-class accuracy, P3 photometric matching:
           warm models (seeds 1-3) of 12 domains on validation pools
  campaign P4 arrival gap per configuration x direction type from the finished
           main campaign (no new runs)
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from pilot.core import SmallCNN, normalise

from .config import input_path, save_json
from .main_run import evaluate, load_pool, warm_cache, warm_state
from .most import load_main_config
from .readiness import supported_macro
from .schedule import keyed_seed

CLASSES = [0, 2, 3, 8, 9]
DOMAINS = ["city_day", "city_dusk", "city_night", "res_day", "res_dusk", "res_night",
           "city_day_clear", "city_dusk_clear", "city_night_rainy", "hwy_dusk", "res_day_clear", "res_day_snowy"]
SEEDS = (1, 2, 3)
POOLS = "artifacts/vehicular/main_most/bdd/pools_ext_hwy"


def is_night(domain: str) -> bool:
    return "night" in domain


def direction_type(src: str, dst: str) -> str:
    a, b = is_night(src), is_night(dst)
    return {(True, False): "leaving_night", (False, True): "entering_night",
            (True, True): "night_night", (False, False): "no_night"}[(a, b)]


def _raw(pool_dir: Path, name: str):
    z = np.load(pool_dir / f"{name}.npz")
    return z["images"], z["labels"].astype(np.int64)


def _pool(images: np.ndarray, labels: np.ndarray, device: str) -> dict:
    return {"x": normalise(torch.as_tensor(images, device=device, dtype=torch.float32) / 255),
            "y": torch.as_tensor(labels, device=device), "size": len(labels)}


def _per_class(result: dict) -> list:
    return [result["class_correct"][c] / result["class_count"][c] if result["class_count"][c] else None
            for c in range(10)]


def models(root: Path) -> dict:
    config, source = load_main_config(root / "configs/vehicular/main_most.json")
    warm, out_root = config["main"]["warmup"], input_path(source, config["output_dir"])
    pool_dir = root / POOLS
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SmallCNN().to(device)
    stats, val = {}, {}
    for d in DOMAINS:
        train_images, _ = _raw(pool_dir, f"{d}_train")
        x = train_images.astype(np.float32) / 255
        stats[d] = (x.mean(axis=(0, 2, 3)), x.std(axis=(0, 2, 3)))
        val[d] = _raw(pool_dir, f"{d}_val")
    result = {"domains": DOMAINS, "seeds": list(SEEDS), "classes": CLASSES, "stats": {
        d: {"mean": stats[d][0].tolist(), "std": stats[d][1].tolist()} for d in DOMAINS}, "runs": {}}
    for seed in SEEDS:
        states = {}
        for d in DOMAINS:
            cache = warm_cache(out_root, d, seed, warm)
            train = load_pool(pool_dir, f"{d}_train", device) if not cache.is_file() else None
            states[d] = warm_state(keyed_seed(seed, "warm", d) % 2**31, train, steps=int(warm["steps"]),
                                   batch=int(warm["batch_size"]), lr=float(warm["learning_rate"]),
                                   device=device, cache=cache, sampler=warm.get("sampler", "uniform"))
        plain = {d: _pool(*val[d], device) for d in DOMAINS}
        rows = {}
        for s in DOMAINS:
            for d in DOMAINS:
                r = evaluate(model, states[s], plain[d])
                row = {"S": supported_macro(r, CLASSES), "accuracy": r["accuracy"], "per_class": _per_class(r)}
                if s != d:
                    images, labels = val[d]
                    x = images.astype(np.float32) / 255
                    (ms, ss), (md, sd) = stats[s], stats[d]
                    x = ((x - md[None, :, None, None]) / sd[None, :, None, None]) * ss[None, :, None, None] \
                        + ms[None, :, None, None]
                    matched = _pool(np.clip(x * 255, 0, 255), labels, device)
                    row["S_matched"] = supported_macro(evaluate(model, states[s], matched), CLASSES)
                rows[f"{s}|{d}"] = row
        result["runs"][str(seed)] = rows
        print("seed", seed, "done", flush=True)
    return result


def campaign(root: Path) -> dict:
    from .freeze_analysis import load_campaign
    blocks, _, _ = load_campaign(root)
    config = json.loads((root / "configs/vehicular/main_most.json").read_text())
    regions = {a["name"]: a["regions"] for a in config["main"]["assignments"]}
    other = {"city street": "residential", "residential": "city street"}
    acc = defaultdict(lambda: defaultdict(list))
    for (a, t, s, cfg), block in blocks.items():
        if cfg.startswith("unchanged"):
            continue
        for src_region in ("city street", "residential"):
            g = block["horizons"]["60"].get(src_region)
            if not g:
                continue
            kind = direction_type(regions[a][src_region], regions[a][other[src_region]])
            for outcome in ("arrival_gap", "retention_loss", "adaptation"):
                acc[(cfg, kind)][outcome].append(g[outcome])
    out = defaultdict(dict)
    for (cfg, kind), values in acc.items():
        out[cfg][kind] = {o: {"mean": float(np.mean(v)), "sd_blocks": float(np.std(v, ddof=1)), "n_blocks": len(v)}
                          for o, v in values.items()}
    return dict(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("models", "campaign"))
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = models(args.root) if args.command == "models" else campaign(args.root)
    save_json(args.out, result)
    print("saved", args.out)


if __name__ == "__main__":
    main()
