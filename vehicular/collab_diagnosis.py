"""Why do collaborating vehicles underperform local ones? (diagnostic, validation pools only)

  offline    emulate a regional server: from each domain's warm model, centralized
             large-batch SGD on the domain's training pool (one step per 10 s round,
             720 rounds = 2 h), with the campaign's logit-adjusted loss and with plain
             cross entropy, at the campaign learning rate and 10x lower
  snapshots  evaluate regional server models saved during diagnostic runs
             (main_run --snapshot-every) on validation pools

Reported per checkpoint: supported-class macro accuracy, plain accuracy, and the
share of predictions falling on the five unsupported classes (rider, bus, train,
motorcycle, bicycle).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pilot.core import SmallCNN

from .config import input_path, save_json
from .main_run import evaluate, load_pool, prior_logit_bias, warm_cache, warm_state
from .most import load_main_config
from .readiness import supported_macro
from .schedule import keyed_seed

SUPPORTED = [0, 2, 3, 8, 9]
UNSUPPORTED = [1, 4, 5, 6, 7]
DOMAINS = ["city_day", "city_dusk", "city_night", "res_day", "res_dusk", "res_night"]


@torch.no_grad()
def describe(model, state, pool) -> dict:
    r = evaluate(model, state, pool)
    logits = torch.func.functional_call(model, state, (pool["x"],))
    pred = logits.argmax(1)
    unsupported = torch.isin(pred, torch.tensor(UNSUPPORTED, device=pred.device)).float().mean()
    return {"S": supported_macro(r, SUPPORTED), "accuracy": r["accuracy"],
            "unsupported_prediction_share": float(unsupported),
            "per_class": [r["class_correct"][c] / r["class_count"][c] if r["class_count"][c] else None
                          for c in range(10)]}


def _setup(root: Path):
    config, source = load_main_config(root / "configs/vehicular/main_most.json")
    main = config["main"]
    out_root = input_path(source, config["output_dir"])
    pool_dir = input_path(source, main["data"]["pool_dir"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return main, out_root, pool_dir, device


def offline(root: Path, seed: int = 1, rounds: int = 720, batch: int = 1024, every: int = 60) -> dict:
    main, out_root, pool_dir, device = _setup(root)
    warm = main["warmup"]
    bias = prior_logit_bias(pool_dir, DOMAINS, device)
    model = SmallCNN().to(device)
    out = {"seed": seed, "rounds": rounds, "batch": batch, "runs": {}}
    for d in DOMAINS:
        train, val = load_pool(pool_dir, f"{d}_train", device), load_pool(pool_dir, f"{d}_val", device)
        start = warm_state(keyed_seed(seed, "warm", d) % 2**31, train, steps=int(warm["steps"]),
                           batch=int(warm["batch_size"]), lr=float(warm["learning_rate"]), device=device,
                           cache=warm_cache(out_root, d, seed, warm), sampler=warm.get("sampler", "uniform"))
        for loss in ("logit_adjusted", "ce"):
            for lr in (1e-3, 1e-4):
                net = SmallCNN().to(device)
                net.load_state_dict(start)
                opt = torch.optim.SGD(net.parameters(), lr=lr)
                rng = np.random.default_rng(keyed_seed(seed, "diag", d, loss, lr) % 2**63)
                curve = [{"round": 0, **describe(model, {k: v.detach() for k, v in net.state_dict().items()}, val)}]
                for r in range(1, rounds + 1):
                    ids = torch.as_tensor(rng.choice(train["size"], batch, replace=True), device=device)
                    logits = net(train["x"][ids])
                    if loss == "logit_adjusted":
                        logits = logits + bias
                    opt.zero_grad(set_to_none=True)
                    torch.nn.functional.cross_entropy(logits, train["y"][ids]).backward()
                    opt.step()
                    if r % every == 0:
                        curve.append({"round": r, **describe(model, {k: v.detach() for k, v in net.state_dict().items()}, val)})
                out["runs"][f"{d}|{loss}|{lr}"] = curve
                print(d, loss, lr, f"S {curve[0]['S']:.3f} -> {curve[-1]['S']:.3f}",
                      f"unsupported {curve[0]['unsupported_prediction_share']:.3f} -> {curve[-1]['unsupported_prediction_share']:.3f}",
                      flush=True)
    return out


def snapshots(root: Path, tags: list[str]) -> dict:
    main, out_root, pool_dir, device = _setup(root)
    regions = {a["name"]: a["regions"] for a in main["assignments"]}
    model = SmallCNN().to(device)
    val = {d: load_pool(pool_dir, f"{d}_val", device) for d in DOMAINS}
    warm = main["warmup"]
    out = {}
    for tag in tags:
        for run in sorted((out_root / f"runs_{tag}").glob("*/seed*/*/server_snapshots")):
            assignment, seed, cfg = run.parts[-4], int(run.parts[-3][4:]), run.parts[-2]
            curve = []
            starts = {}
            for region, domain in regions[assignment].items():
                cache = warm_cache(out_root, domain, seed, warm)
                starts[region] = {k: v.to(device) for k, v in torch.load(cache, map_location=device).items()}
            curve.append({"round": 0, **{region: {"own": describe(model, starts[region], val[domain]),
                                                  "other": describe(model, starts[region], val[regions[assignment][o]])}
                                         for region, domain in regions[assignment].items()
                                         for o in [k for k in regions[assignment] if k != region]}})
            for f in sorted(run.glob("round_*.pt")):
                states = torch.load(f, map_location=device)
                row = {"round": int(f.stem.split("_")[1])}
                for region, domain in regions[assignment].items():
                    other = regions[assignment][[k for k in regions[assignment] if k != region][0]]
                    row[region] = {"own": describe(model, states[region], val[domain]),
                                   "other": describe(model, states[region], val[other])}
                curve.append(row)
            out[f"{tag}|{assignment}|{seed}|{cfg}"] = curve
            print(tag, assignment, cfg, " ".join(f"{region}: {curve[0][region]['own']['S']:.3f}->{curve[-1][region]['own']['S']:.3f}"
                                                 for region in regions[assignment]), flush=True)
    return out


def interpolate(root: Path, seed: int = 1) -> dict:
    """Weight-space mixing of two regions' warm models: (1-t) * own + t * other, scored on own.

    'separate_init' uses the campaign warm models (initialization seeded per domain);
    'shared_init' retrains every domain's warm model from one common initialization."""
    from .main_run import train_warm
    from pilot.core import clone_state
    main, out_root, pool_dir, device = _setup(root)
    warm = main["warmup"]
    model = SmallCNN().to(device)
    train = {d: load_pool(pool_dir, f"{d}_train", device) for d in DOMAINS}
    val = {d: load_pool(pool_dir, f"{d}_val", device) for d in DOMAINS}
    separate = {d: warm_state(keyed_seed(seed, "warm", d) % 2**31, train[d], steps=int(warm["steps"]),
                              batch=int(warm["batch_size"]), lr=float(warm["learning_rate"]), device=device,
                              cache=warm_cache(out_root, d, seed, warm), sampler=warm.get("sampler", "uniform"))
                for d in DOMAINS}
    common = keyed_seed(seed, "warm", "shared-init") % 2**31
    shared = {d: clone_state(train_warm(common, train[d], steps=int(warm["steps"]), batch=int(warm["batch_size"]),
                                        lr=float(warm["learning_rate"]), device=device,
                                        sampler=warm.get("sampler", "uniform")))
              for d in DOMAINS}
    ts = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]
    pairs = [(c, r) for c in DOMAINS[:3] for r in DOMAINS[3:]]
    out = {"t": ts, "pairs": [f"{a}|{b}" for a, b in pairs], "curves": {}}
    for label, states in (("separate_init", separate), ("shared_init", shared)):
        rows = []
        for a, b in pairs:
            for own, other in ((a, b), (b, a)):
                rows.append([describe(model, {k: (1 - t) * states[own][k] + t * states[other][k] for k in states[own]},
                                      val[own])["S"] for t in ts])
        rows = np.array(rows)
        out["curves"][label] = {"mean": rows.mean(0).tolist(), "min": rows.min(0).tolist(), "max": rows.max(0).tolist()}
        print(label, " ".join(f"t={t}:{m:.3f}" for t, m in zip(ts, rows.mean(0))), flush=True)
    out["own_domain_S"] = {label: {d: describe(model, s[d], val[d])["S"] for d in DOMAINS}
                           for label, s in (("separate_init", separate), ("shared_init", shared))}
    return out


def compare(root: Path, tags: list[str]) -> dict:
    """Absolute supported-class macro accuracy of crossing vehicles in diagnostic runs."""
    from .review_reanalysis import _accuracy_rows
    _, out_root, _, _ = _setup(root)
    out = {}
    for tag in tags:
        for path in sorted((out_root / f"runs_{tag}").glob("*/seed*/*/transitions.jsonl")):
            key = f"{tag}|{path.parts[-4]}|{path.parts[-2]}"
            out[key] = _accuracy_rows(path)
            r = out[key]
            print(f"{key:48s} source_before {r['source_before']:.1f} dest_arrival {r['dest_arrival']:.1f} "
                  f"dest_60 {r['dest_60']:.1f} dest_120 {r['dest_120']:.1f}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("offline", "snapshots", "interpolate", "compare"))
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--tags", nargs="*", default=[])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = {"offline": lambda: offline(args.root), "snapshots": lambda: snapshots(args.root, args.tags),
              "interpolate": lambda: interpolate(args.root),
              "compare": lambda: compare(args.root, args.tags)}[args.command]()
    save_json(args.out, result)
    print("saved", args.out)


if __name__ == "__main__":
    main()
