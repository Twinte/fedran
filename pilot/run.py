"""Run the pilot. All outputs are isolated by a configuration/source fingerprint."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from .core import (SmallCNN, aggregate_regions, class_pools, clone_state, conditions,
                   destination_prior, evaluate, fixed_test_indices, image_domains,
                   load_cifar, local_updates, pooled_mmd, regions_at, sample_indices,
                   seed_for, split_train)


ROOT = Path(__file__).resolve().parents[1]


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def validate_config(c):
    for key in ["clients_per_region", "samples_per_client_round", "batch_size", "warmup_rounds",
                "destination_rounds", "return_rounds", "test_per_class", "calibration_size"]:
        if c[key] < 1:
            raise ValueError(f"{key} must be positive")
    if c["samples_per_client_round"] % c["batch_size"]:
        raise ValueError("Round sample count must be divisible by batch size")
    q = np.array(c["label_target"])
    if q.shape != (10,) or np.any(q <= 0) or not np.isclose(q.sum(), 1):
        raise ValueError("label_target must be a positive probability vector of length 10")
    if len(set(c["seeds"])) != len(c["seeds"]):
        raise ValueError("Seeds must be distinct")


def setup(c, checksums):
    source = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted((ROOT / "pilot").glob("*.py"))}
    identity = {"config": c, "source": source, "data": checksums,
                "torch": torch.__version__, "numpy": np.__version__}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
    output = Path(c["output_dir"]) / fingerprint
    output.mkdir(parents=True, exist_ok=True)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                         stderr=subprocess.DEVNULL, text=True).strip()
    except subprocess.CalledProcessError:
        commit = None
    save_json(output / "manifest.json", {**identity, "fingerprint": fingerprint,
              "git_commit": commit, "python": platform.python_version(),
              "device": torch.cuda.get_device_name() if c["device"] == "cuda" else "cpu",
              "cuda": torch.version.cuda, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "test_selection_seed": 73193, "optimizer": "SGD, momentum=0, weight_decay=0",
              "architecture": "SmallCNN: 16/32/64 channels, GroupNorm, 128-unit head",
              "scope": "Pilot only; shared regional warmup before local/regional adaptation branches"})
    return output


def make_batches(c, pools, ys, domains, priors, regions, ids, seed, phase, round_number):
    xs, labels = [], []
    n = c["clients_per_region"]
    for client in ids:
        region = int(regions[client])
        index = sample_indices(pools[client % n], priors[region], c["samples_per_client_round"],
                               seed_for(seed, "training", phase, round_number, client % n))
        idx = torch.as_tensor(index, device=ys.device)
        xs.append(domains[region][idx])
        labels.append(ys[idx])
    return torch.stack(xs), torch.stack(labels)


def warmup(c, model, initial, domain, prior, pools, labels, seed, checkpoint):
    if checkpoint.exists():
        return torch.load(checkpoint, map_location=c["device"], weights_only=True)
    n = c["clients_per_region"]
    states = [initial] * n
    for r in range(c["warmup_rounds"]):
        xs, ys = make_batches(c, pools, labels, [domain, domain], [prior, prior], np.zeros(n, dtype=int),
                              list(range(n)), seed, "warmup", r)
        states = aggregate_regions(local_updates(model, states, xs, ys, c["batch_size"], c["learning_rate"]),
                                   np.zeros(n, dtype=int))
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    temporary = checkpoint.with_suffix(".tmp")
    torch.save(clone_state(states[0], "cpu"), temporary)
    temporary.replace(checkpoint)
    return states[0]


FIELDS = ["seed", "condition", "family", "level", "amount", "mode", "phase", "round", "stage",
          "vehicle", "current_region", "test_region", "accuracy", "macro_accuracy", "loss"]


def run_branch(c, model, initial_a, initial_b, domains, train_y, pools, tests, test_y,
               priors, seed, condition, mode, directory, calibration):
    if (directory / "complete.json").exists():
        print(f"SKIP {seed} {condition['name']} {mode}", flush=True)
        return
    started = time.monotonic()
    directory.mkdir(parents=True, exist_ok=True)
    n = c["clients_per_region"]
    states = [initial_a] * n + [initial_b] * n
    moving = condition["name"] != "stay"
    focal = [0, n]
    reference = {}
    for origin, state in enumerate([initial_a, initial_b]):
        for region in [0, 1]:
            reference[f"origin_{origin}_test_{region}"] = evaluate(
                model, state, tests[region], test_y, priors[region], c["eval_batch_size"])
    save_json(directory / "reference.json", {"warmup": reference, "calibration": calibration})
    temporary = directory / "metrics.csv.tmp"
    with temporary.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()

        def measure(phase, r, stage, regions, cached=None):
            values = {} if cached is None else cached
            for vehicle in focal:
                for region in [0, 1]:
                    if cached is None:
                        values[(vehicle, region)] = evaluate(model, states[vehicle], tests[region], test_y,
                                                            priors[region], c["eval_batch_size"])
                    writer.writerow({"seed": seed, "condition": condition["name"], "family": condition["family"],
                                     "level": condition["level"], "amount": condition["amount"], "mode": mode,
                                     "phase": phase, "round": r, "stage": stage, "vehicle": vehicle,
                                     "current_region": int(regions[vehicle]), "test_region": region,
                                     **values[(vehicle, region)]})
            return values

        for phase, rounds in [("destination", c["destination_rounds"]), ("return", c["return_rounds"])]:
            regions = regions_at(n, phase, moving)
            previous = measure(phase, 0, "arrival", regions)
            ids = list(range(2 * n)) if mode == "regional" else focal
            for r in range(1, rounds + 1):
                measure(phase, r, "pre", regions, previous)
                xs, ys = make_batches(c, pools, train_y, domains, priors, regions, ids, seed, phase, r)
                updated = local_updates(model, [states[i] for i in ids], xs, ys,
                                        c["batch_size"], c["learning_rate"])
                for client, state in zip(ids, updated):
                    states[client] = state
                after_local = measure(phase, r, "local", regions)
                if mode == "regional":
                    states = aggregate_regions(states, regions, np.arange(2 * n) % n)
                    previous = measure(phase, r, "post", regions)
                else:
                    previous = measure(phase, r, "post", regions, after_local)
            file.flush()
    temporary.replace(directory / "metrics.csv")
    torch.save({str(i): clone_state(states[i], "cpu") for i in focal}, directory / "final_models.pt")
    save_json(directory / "complete.json", {"seed": seed, "condition": condition, "mode": mode,
              "seconds": time.monotonic() - started, "destination_rounds": c["destination_rounds"],
              "return_rounds": c["return_rounds"], "focal_vehicles": focal,
              "background_local_clients_omitted": mode == "local"})
    print(f"DONE {seed} {condition['name']} {mode} {time.monotonic()-started:.1f}s", flush=True)


def execute(c, selected_seeds=None, selected_conditions=None, selected_modes=None):
    validate_config(c)
    if c["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; explicitly choose CPU if intended")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(c["threads"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    images, labels, test_images, test_labels, checksums = load_cifar(c["data_dir"])
    output = setup(c, checksums)
    print(f"OUTPUT {output.resolve()}", flush=True)
    model = SmallCNN().to(c["device"])
    model.eval()  # GroupNorm has identical train/eval behaviour.
    y = torch.as_tensor(labels, device=c["device"])
    test_idx = fixed_test_indices(test_labels, c["test_per_class"])
    test_y = torch.as_tensor(test_labels[test_idx], device=c["device"])
    chosen = [x for x in conditions(c) if selected_conditions is None or x["name"] in selected_conditions]
    for seed in (selected_seeds if selected_seeds is not None else c["seeds"]):
        training, validation = split_train(labels, c["validation_per_class"], seed)
        pools = class_pools(labels, training, c["clients_per_region"], seed)
        seed_dir = output / f"seed_{seed}"
        seed_dir.mkdir(exist_ok=True)
        np.savez(seed_dir / "split_indices.npz", train=training, validation=validation, test=test_idx)
        torch.manual_seed(seed_for(seed, "initialization"))
        initial = clone_state(dict(SmallCNN().to(c["device"]).named_parameters()))
        source, _ = image_domains(images, 0, seed, c["device"])
        initial_a = warmup(c, model, initial, source, np.full(10, .1), pools, y, seed,
                           seed_dir / "warmup_A.pt")
        calibration_idx = np.random.default_rng(seed_for(seed, "calibration")).choice(
            validation, min(c["calibration_size"], len(validation)), replace=False)
        for condition in chosen:
            noise = condition["amount"] if condition["family"] == "noise" else 0
            if noise:
                _, destination = image_domains(images, noise, seed_for(seed, "train_noise"), c["device"])
            else:
                destination = source
            tests = image_domains(test_images[test_idx], noise, seed_for(seed, "test_noise"), c["device"])
            priors = [np.full(10, .1), destination_prior(condition, c)]
            calibrated = image_domains(images[calibration_idx], noise, seed_for(seed, "calibration_noise"), c["device"])
            calibration = {"noise_std": noise, "label_tv": float(.5 * np.abs(priors[1]-priors[0]).sum()),
                           "prior_A": priors[0].tolist(), "prior_B": priors[1].tolist(),
                           "calibration_samples": len(calibration_idx), **pooled_mmd(*calibrated)}
            del calibrated
            initial_b = initial_a if condition["family"] == "control" else warmup(
                c, model, initial, destination, priors[1], pools, y, seed,
                seed_dir / f"warmup_B_{condition['name']}.pt")
            for mode in (selected_modes or ["local", "regional"]):
                run_branch(c, model, initial_a, initial_b, [source, destination], y, pools, tests,
                           test_y, priors, seed, condition, mode, seed_dir / condition["name"] / mode, calibration)
            del destination, tests, initial_b
        del source, initial_a
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="pilot_config.json")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--conditions", nargs="+")
    parser.add_argument("--modes", nargs="+", choices=["local", "regional"])
    parser.add_argument("--smoke", action="store_true", help="Short real-data wiring check; not research evidence")
    args = parser.parse_args()
    c = json.loads(Path(args.config).read_text())
    if args.smoke:
        c.update(name="smoke-only", seeds=[c["seeds"][0]], warmup_rounds=2, destination_rounds=2, return_rounds=2,
                 test_per_class=10, calibration_size=50, output_dir="artifacts/smoke")
        args.seeds = [c["seeds"][0]]
        args.conditions = ["stay", "move_unchanged", "noise_high", "label_high"]
    if args.seeds and not set(args.seeds).issubset(c["seeds"]):
        parser.error("Selected seeds must be declared in config")
    if args.conditions and not set(args.conditions).issubset({x["name"] for x in conditions(c)}):
        parser.error("Unknown condition")
    output = execute(c, args.seeds, args.conditions, args.modes)
    print(f"Analyze saved artifacts with: python -m pilot.analyze {output}", flush=True)


if __name__ == "__main__":
    main()
