"""Readiness checks before the main-campaign freeze (validation pools only).

Nothing here reads a test pool, and nothing prints a drift-effect mean.

  warm-grid   warmup steps x learning rate x sampler, scored by the mean
              supported-class macro accuracy over the six validation pools
  adapt-grid  local learning rate: destination adaptation of a warm source
              model fed the destination stream (one SGD step of `budget`
              examples per round, as in main_run); averages over all pairs only
  design      distance vs destination difficulty collinearity (metadata only)
  variance    between-seed and assignment x traffic variance of block outcomes
              in runs_<tag>/ (validation-split runs) and the minimum detectable
              distance slope for candidate seed counts; prints no means

Selection rules (declared before running):
  warm: highest mean supported macro; candidates within 0.005 of the best are
        tied and resolved by fewer steps, then uniform sampler, then lower lr.
  adapt: highest mean destination gain after 6 rounds (60 s) over local loss
        (plain or logit-adjusted cross-entropy) x learning rate with finite
        losses; a best gain below 2 pp flags the 60 s horizon as unable to
        show local adaptation. (First run, 2026-10-03, plain CE with lr
        0.01-0.3: every setting lost 12-45 pp -> majority-class collapse.)
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from pilot.core import SmallCNN, clone_state, local_updates

from .config import input_path, save_json
from .main_run import (evaluate, load_pool, prior_logit_bias, train_warm, warm_cache,
                       warm_state)
from .most import load_main_config
from .schedule import keyed_seed

MIN_SUPPORT = 15                        # examples per class in every val and test pool
WARM_STEPS = (3000, 6000, 12000)
WARM_LR = (0.01, 0.03, 0.1)
WARM_SAMPLER = ("uniform", "sqrt")
WARM_TIE = 0.005
ADAPT_LR = (0.001, 0.003, 0.01, 0.03, 0.1)
ADAPT_LOSS = ("ce", "logit_adjusted")
ADAPT_ROUNDS = (3, 6, 12)
ADAPT_STREAMS = 5
ADAPT_FLAG_PP = 2.0
# two-sided alpha 0.05, power 0.8, t quantiles for the 9-point slope (df 7; df 6 with a covariate)
T_SUM = {7: 2.365 + 0.896, 6: 2.447 + 0.906}


def _setup(config_file: Path):
    config, source = load_main_config(config_file)
    main = config["main"]
    pool_dir = input_path(source, main["data"]["pool_dir"])
    domains = sorted({d for a in main["assignments"] for d in a["regions"].values()})
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return config, source, main, pool_dir, domains, device


def supported_classes(pool_dir: Path, domains: list[str], minimum: int = MIN_SUPPORT) -> list[int]:
    """Classes with at least `minimum` examples in every validation and test pool."""
    keep = set(range(10))
    for domain in domains:
        for split in ("val", "test"):
            labels = np.load(pool_dir / f"{domain}_{split}.npz")["labels"]
            counts = np.bincount(labels, minlength=10)
            keep &= {c for c in range(10) if counts[c] >= minimum}
    return sorted(keep)


def supported_macro(result: dict, classes: list[int]) -> float:
    return float(np.mean([result["class_correct"][c] / result["class_count"][c] for c in classes]))


def warm_grid(config_file: Path, seed: int) -> dict:
    config, source, main, pool_dir, domains, device = _setup(config_file)
    classes = supported_classes(pool_dir, domains)
    batch = int(main["warmup"]["batch_size"])
    probe = SmallCNN().to(device)
    rows = []
    for domain in domains:
        pool = load_pool(pool_dir, f"{domain}_train", device)
        val = load_pool(pool_dir, f"{domain}_val", device)
        for lr in WARM_LR:
            for sampler in WARM_SAMPLER:
                def record(step, state, lr=lr, sampler=sampler):
                    result = evaluate(probe, dict(state), val)
                    rows.append({"domain": domain, "steps": step, "lr": lr, "sampler": sampler,
                                 "supported_macro": supported_macro(result, classes),
                                 "accuracy": result["accuracy"]})
                train_warm(keyed_seed(seed, "warm", domain) % 2**31, pool, steps=max(WARM_STEPS),
                           batch=batch, lr=lr, device=device, sampler=sampler,
                           checkpoints=set(WARM_STEPS), on_checkpoint=record)
                print(domain, lr, sampler, [round(r["supported_macro"], 3) for r in rows[-3:]], flush=True)
    table = defaultdict(list)
    for r in rows:
        table[(r["steps"], r["lr"], r["sampler"])].append(r["supported_macro"])
    scores = {k: float(np.mean(v)) for k, v in table.items()}
    best = max(scores.values())
    tied = [k for k, v in scores.items() if v >= best - WARM_TIE]
    chosen = min(tied, key=lambda k: (k[0], k[2] != "uniform", k[1]))
    return {"seed": seed, "supported_classes": classes, "rows": rows,
            "mean_by_setting": [{"steps": k[0], "lr": k[1], "sampler": k[2], "mean_supported_macro": v}
                                for k, v in sorted(scores.items(), key=lambda kv: -kv[1])],
            "selected": {"steps": chosen[0], "learning_rate": chosen[1], "sampler": chosen[2],
                         "mean_supported_macro": scores[chosen]}}


@torch.no_grad()
def car_share(model, state, pool: dict, car: int = 2) -> float:
    """Share of validation crops predicted as car (diagnoses majority-class collapse)."""
    logits = torch.func.functional_call(model, state, (pool["x"],))
    return float((logits.argmax(1) == car).float().mean())


def _pairs(main: dict) -> list[tuple[str, str]]:
    pairs = sorted({(a["regions"]["city street"], a["regions"]["residential"]) for a in main["assignments"]})
    return pairs + [(d, s) for s, d in pairs]


def adapt_grid(config_file: Path, seed: int) -> dict:
    config, source, main, pool_dir, domains, device = _setup(config_file)
    classes = supported_classes(pool_dir, domains)
    out_root = input_path(source, config["output_dir"])
    warm, learn = main["warmup"], main["learning"]
    budget, batch = int(learn["max_current_examples_per_round"]), int(learn["batch_size"])
    train = {d: load_pool(pool_dir, f"{d}_train", device) for d in domains}
    val = {d: load_pool(pool_dir, f"{d}_val", device) for d in domains}
    warm_states = {d: warm_state(keyed_seed(seed, "warm", d) % 2**31, train[d], steps=int(warm["steps"]),
                                 batch=int(warm["batch_size"]), lr=float(warm["learning_rate"]),
                                 device=device, cache=warm_cache(out_root, d, seed, warm),
                                 sampler=warm.get("sampler", "uniform")) for d in domains}
    model = SmallCNN().to(device)
    in_domain = {d: supported_macro(evaluate(model, warm_states[d], val[d]), classes) for d in domains}
    pairs = _pairs(main)
    start = {(s, d): supported_macro(evaluate(model, warm_states[s], val[d]), classes) for s, d in pairs}
    car_start = float(np.mean([car_share(model, warm_states[s], val[d]) for s, d in pairs]))
    prior_bias = prior_logit_bias(pool_dir, domains, device)
    report = {}
    for loss_kind in ADAPT_LOSS:
        bias = prior_bias if loss_kind == "logit_adjusted" else None
        for lr in ADAPT_LR:
            gains = {r: [] for r in ADAPT_ROUNDS}
            stream_sd = {r: [] for r in ADAPT_ROUNDS}
            cars, finite = [], True
            for src, dst in pairs:
                states = [clone_state(warm_states[src]) for _ in range(ADAPT_STREAMS)]
                for r in range(1, max(ADAPT_ROUNDS) + 1):
                    ids = [np.random.default_rng(keyed_seed(seed, "adapt", src, dst, s, r) % 2**63)
                           .choice(train[dst]["size"], budget, replace=False) for s in range(ADAPT_STREAMS)]
                    ids = torch.as_tensor(np.stack(ids), device=device)
                    states = [clone_state(s) for s in
                              local_updates(model, states, train[dst]["x"][ids], train[dst]["y"][ids],
                                            batch, lr, logit_bias=bias)]
                    if r in ADAPT_ROUNDS:
                        results = [evaluate(model, s, val[dst]) for s in states]
                        finite &= all(math.isfinite(x["loss"]) for x in results)
                        values = [100 * (supported_macro(x, classes) - start[(src, dst)]) for x in results]
                        gains[r].extend(values)
                        stream_sd[r].append(float(np.std(values, ddof=1)))
                        if r == 6:
                            cars.extend(car_share(model, s, val[dst]) for s in states)
            key = f"{loss_kind}:{lr}"
            report[key] = {"loss": loss_kind, "lr": lr, "finite": bool(finite),
                           "mean_gain_pp": {str(r): float(np.mean(v)) for r, v in gains.items()},
                           "within_pair_stream_sd_pp": {str(r): float(np.mean(v)) for r, v in stream_sd.items()},
                           "car_prediction_share_round6": float(np.mean(cars))}
            print(key, report[key], flush=True)
    usable = [k for k, v in report.items() if v["finite"]]
    chosen = max(usable, key=lambda k: report[k]["mean_gain_pp"]["6"])
    gap = float(np.mean([100 * (in_domain[d] - start[(s, d)]) for s, d in pairs]))
    return {"seed": seed, "supported_classes": classes, "pairs": len(pairs), "streams": ADAPT_STREAMS,
            "by_setting": report, "selected_loss": report[chosen]["loss"],
            "selected_learning_rate": report[chosen]["lr"],
            "mean_gap_to_in_domain_pp": gap, "car_prediction_share_start": car_start,
            "flag_60s_local_adaptation_negligible": report[chosen]["mean_gain_pp"]["6"] < ADAPT_FLAG_PP,
            "in_domain_supported_macro": in_domain}


def _distances(config_file: Path) -> dict:
    config, source, main, *_ = _setup(config_file)
    out_root = input_path(source, config["output_dir"])
    data = json.loads((out_root / "bdd" / "domain_distances.json").read_text())
    pairs = {(p["source"], p["destination"]): p for p in data["pairs"]}
    result = {}
    for a in main["assignments"]:
        c, r = a["regions"]["city street"] + "_train", a["regions"]["residential"] + "_train"
        p = pairs.get((c, r)) or pairs.get((r, c))
        result[a["name"]] = {"resnet_mmd": p["resnet_mmd"], "label_tv": p["label_tv"],
                             "domains": [a["regions"]["city street"], a["regions"]["residential"]]}
    return result


def design(config_file: Path, adapt_file: Path) -> dict:
    """Metadata-only collinearity: distance vs label TV vs mean in-domain difficulty."""
    in_domain = json.loads(adapt_file.read_text())["in_domain_supported_macro"]
    dist = _distances(config_file)
    names = sorted(dist)
    x = np.array([dist[n]["resnet_mmd"] for n in names])
    tv = np.array([dist[n]["label_tv"] for n in names])
    difficulty = np.array([1 - np.mean([in_domain[d] for d in dist[n]["domains"]]) for n in names])
    r_difficulty = float(np.corrcoef(x, difficulty)[0, 1])
    return {"assignments": {n: {**dist[n], "difficulty": float(v)} for n, v in zip(names, difficulty)},
            "corr_mmd_difficulty": r_difficulty, "corr_mmd_label_tv": float(np.corrcoef(x, tv)[0, 1]),
            "vif_with_difficulty": 1 / (1 - r_difficulty ** 2)}


def _block_metrics(path: Path, classes: list[int], horizon: int) -> dict | None:
    sums, n, censored = defaultdict(float), 0, 0
    for line in path.open():
        row = json.loads(line)
        if row["status"] != "evaluated":
            continue
        h = row.get(f"h{horizon}", {})
        if h.get("censored", True):
            censored += 1
            continue
        b_src = supported_macro(row["source_before"], classes)
        arrival = supported_macro(row["destination_arrival"], classes)
        sums["retention_loss"] += 100 * (b_src - supported_macro(h["source_after"], classes))
        sums["arrival_gap"] += 100 * (b_src - arrival)
        sums["adaptation"] += 100 * (supported_macro(h["destination_after"], classes) - arrival)
        sums["local_updates"] += h["local_updates"]
        sums["incorporations"] += h["incorporations"]
        n += 1
    if not n:
        return None
    return {**{k: v / n for k, v in sums.items()}, "n": n, "censored": censored}


def _components(values: dict) -> dict:
    """values[(assignment, traffic)] -> list over training seeds."""
    cells = {k: np.array(v) for k, v in values.items() if len(v) >= 2}
    seeds = min(len(v) for v in cells.values())
    within = float(np.mean([v.var(ddof=1) for v in cells.values()]))
    assigns = sorted({a for a, _ in cells})
    traffics = sorted({t for _, t in cells})
    m = np.array([[cells[(a, t)].mean() for t in traffics] for a in assigns])
    resid = m - m.mean(1, keepdims=True) - m.mean(0, keepdims=True) + m.mean()
    df = (len(assigns) - 1) * (len(traffics) - 1)
    interaction = max(0.0, float((resid ** 2).sum() / df) - within / seeds) if df else float("nan")
    return {"sd_training_seed": math.sqrt(within), "sd_assignment_x_traffic": math.sqrt(interaction),
            "cells": len(cells), "seeds_per_cell": seeds}


def variance(config_files: list[Path], tag: str, drift: str, control: str, horizon: int,
             adapt_file: Path | None) -> dict:
    config, source, main, pool_dir, domains, _ = _setup(config_files[0])
    classes = supported_classes(pool_dir, domains)
    blocks = {}
    for config_file in config_files:
        cfg, src = load_main_config(config_file)
        root = input_path(src, cfg["output_dir"]) / f"runs_{tag}"
        traffic = int(cfg["traffic"]["seed"])
        for path in glob.glob(str(root / "*" / "seed*" / "*" / "transitions.jsonl")):
            p = Path(path)
            metrics = _block_metrics(p, classes, horizon)
            if metrics is not None:
                blocks[(p.parts[-4], traffic, int(p.parts[-3][4:]), p.parts[-2])] = metrics
    names = ("retention_loss", "arrival_gap", "adaptation")
    out = {"supported_classes": classes, "horizon_s": horizon, "blocks": len(blocks), "components": {}}
    for label in ("drift", "drift_minus_control"):
        for name in names:
            values = defaultdict(list)
            for (a, t, s, c) in blocks:
                if c != drift:
                    continue
                d = blocks[(a, t, s, drift)]
                if label == "drift":
                    values[(a, t)].append(d[name])
                elif (a, t, s, control) in blocks:
                    values[(a, t)].append(d[name] - blocks[(a, t, s, control)][name])
            if values:
                out["components"][f"{label}:{name}"] = _components(values)
    out["process"] = {c: {k: float(np.mean([b[k] for key, b in blocks.items() if key[3] == c]))
                          for k in ("local_updates", "incorporations", "n", "censored")}
                      for c in (drift, control) if any(key[3] == c for key in blocks)}
    # Minimum detectable slope for the 9-assignment campaign (3 traffic seeds).
    dist = _distances(config_files[0])
    x = np.array([v["resnet_mmd"] for v in dist.values()])
    sxx = float(((x - x.mean()) ** 2).sum())
    span = float(x.max() - x.min())
    vif = 1.0
    if adapt_file is not None:
        vif = design(config_files[0], adapt_file)["vif_with_difficulty"]
    mde = {}
    for key, comp in out["components"].items():
        if not key.startswith("drift_minus_control"):
            continue
        row = {}
        for seeds in (3, 5, 8):
            var_mean = comp["sd_assignment_x_traffic"] ** 2 / 3 + comp["sd_training_seed"] ** 2 / (3 * seeds)
            se = math.sqrt(var_mean / sxx)
            row[f"seeds{seeds}"] = {"mde_pp_over_mmd_span": T_SUM[7] * se * span,
                                    "mde_pp_over_mmd_span_with_difficulty": T_SUM[6] * se * math.sqrt(vif) * span}
        mde[key] = row
    out["mde"] = mde
    out["mmd_span"] = span
    out["note"] = ("MDE ignores assignment-level lack of fit (other domain differences); "
                   "it is a lower bound on the detectable effect.")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("warm-grid", "adapt-grid", "design", "variance"))
    parser.add_argument("--config", type=Path, nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--adapt", type=Path, help="adapt-grid output (difficulty metadata)")
    parser.add_argument("--tag", default="readiness")
    parser.add_argument("--drift", default="full_nominal")
    parser.add_argument("--control", default="unchanged_full_nominal")
    parser.add_argument("--horizon", type=int, default=60)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "warm-grid":
        result = warm_grid(args.config[0], args.seed)
    elif args.command == "adapt-grid":
        result = adapt_grid(args.config[0], args.seed)
    elif args.command == "design":
        result = design(args.config[0], args.adapt)
    else:
        result = variance(args.config, args.tag, args.drift, args.control, args.horizon, args.adapt)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.out, result)
    summary = {k: v for k, v in result.items() if k not in ("rows", "assignments", "in_domain_supported_macro")}
    print(json.dumps(summary, indent=1)[:6000])


if __name__ == "__main__":
    main()
