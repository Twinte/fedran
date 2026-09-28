"""Execute a validation-selected, explicitly bounded robustness campaign."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch

from pilot.core import (SmallCNN, aggregate_regions, class_pools, clone_state, evaluate,
                        fixed_test_indices, image_domains, local_updates, pooled_mmd,
                        regions_at, sample_indices, seed_for, split_train)
from pilot.run import save_json, warmup
from .core import (Reservoir, combine_visits, gaussian_blur, mix_coefficient,
                   mix_states, regional_indices, select_learning_rate)

ROOT = Path(__file__).resolve().parents[1]
MODES = ["fixed", "adaptive", "fixed_replay", "adaptive_replay"]


def all_conditions(c):
    return {"stay": ("control", 0.), "move_unchanged": ("control", 0.),
            "noise_high": ("noise", c["noise_high"]), "label_high": ("label", 1.),
            **{f"blur_{key}": ("blur", value) for key, value in c["blur_sigma"].items()}}


def jobs(c, selected_rate=None):
    result = []
    cal_conditions = ["stay", "noise_high"] if c.get("smoke") else ["stay", "noise_high", "label_high"]
    eval_conditions = ["stay", "move_unchanged", "blur_high", "label_high"] if c.get("smoke") else list(all_conditions(c))
    mechanism = ["stay", "blur_high"] if c.get("smoke") else ["stay", "noise_high", "label_high", "blur_high"]
    for seed in c["calibration_seeds"]:
        for condition in cal_conditions:
            for rate in c["learning_rates"]:
                for mode in ["local", "regional"]:
                    result.append(dict(stage="calibration", split="validation", seed=seed, layout="shared",
                                       condition=condition, mode=mode, learning_rate=rate))
    for seed in c["evaluation_seeds"]:
        for layout in ["shared", "disjoint"]:
            for condition in eval_conditions:
                for mode in ["local", "regional"]:
                    result.append(dict(stage="construction", split="test", seed=seed, layout=layout,
                                       condition=condition, mode=mode, learning_rate=selected_rate))
        for condition in mechanism:
            for mode in MODES:
                result.append(dict(stage="mechanism", split="test", seed=seed, layout="disjoint",
                                   condition=condition, mode=mode, learning_rate=selected_rate))
    return result


def run_key(job):
    return "_".join(str(job[k]) for k in ["stage", "seed", "layout", "condition", "mode"]) + f"_lr{job['learning_rate']:.3g}"


def create_output(c, checksums):
    paths = sorted(list((ROOT / "pilot").glob("*.py")) + list((ROOT / "robustness").glob("*.py")))
    source = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    identity = dict(config=c, source=source, data=checksums, torch=torch.__version__, numpy=np.__version__)
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
    root = Path(c["output_dir"]) / fingerprint
    root.mkdir(parents=True, exist_ok=True)
    if not (root / "manifest.json").exists():
        save_json(root / "manifest.json", {**identity, "fingerprint": fingerprint,
                  "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  "python": platform.python_version(), "cuda": torch.version.cuda,
                  "device": torch.cuda.get_device_name() if c["device"] == "cuda" else "cpu"})
        for p in paths:
            dest = root / "source" / p.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(p.read_bytes())
        save_json(root / "source" / "robustness_config.json", c)
        save_json(root / "plan.json", jobs(c))
    return root


def new_test_indices(labels, per_class):
    original = fixed_test_indices(labels, 100)
    rng = np.random.default_rng(83193)
    return np.concatenate([rng.choice(np.setdiff1d(np.flatnonzero(labels == cls), original),
                                      per_class, replace=False) for cls in range(10)])


def validation_indices(labels, allowed, per_class, seed):
    rng = np.random.default_rng(seed_for(seed, "validation_evaluation"))
    return np.concatenate([rng.choice(allowed[labels[allowed] == cls], per_class, replace=False)
                           for cls in range(10)])


def destination_images(images, clean, condition, c, seed, split):
    family, amount = all_conditions(c)[condition]
    if family == "noise":
        return image_domains(images, amount, seed_for(seed, split, "noise"), c["device"])[1]
    if family == "blur":
        return gaussian_blur(clean, amount)
    return clean


def warmup_history(c, pools, prior, seed, region):
    memory = Reservoir(c["memory_capacity"], seed_for(seed, "warmup_memory", region))
    for r in range(c["warmup_rounds"]):
        ids = sample_indices(pools[0], prior, c["samples_per_client_round"],
                             seed_for(seed, "training", "warmup", r, 0))
        memory.observe(ids, region)
    return memory.items


def training_batch(c, job, pools, domains, labels, priors, region, client,
                   phase, r, history, visit):
    n = c["clients_per_region"]
    ids = sample_indices(pools[region][client % n], priors[region], c["samples_per_client_round"],
                         seed_for(job["seed"], "training", phase, r, client % n))
    use_replay = job["mode"].endswith("_replay") and bool(history)
    replay_count = round(c["samples_per_client_round"] * c["replay_fraction"]) if use_replay else 0
    current = ids[:len(ids)-replay_count]
    if visit is not None:
        visit.observe(current, region)
    indices = torch.as_tensor(current, device=labels.device)
    xs, ys = domains[region][indices], labels[indices]
    if replay_count:
        rng = np.random.default_rng(seed_for(job["seed"], "replay", phase, r, client))
        selected = [history[i] for i in rng.integers(len(history), size=replay_count)]
        old_x = torch.stack([domains[reg][index] for index, reg in selected])
        old_y = labels[torch.as_tensor([index for index, _ in selected], device=labels.device)]
        xs, ys = torch.cat([xs, old_x]), torch.cat([ys, old_y])
        order = torch.as_tensor(rng.permutation(len(ys)), device=labels.device)
        xs, ys = xs[order], ys[order]
    return xs, ys, replay_count


def summarize(rows, job, c):
    index = {(r["phase"], r["round"], r["stage"], r["test_region"]): r for r in rows}
    get = lambda phase, r, stage, region, key="accuracy": index[phase, r, stage, region][key]
    h = c["destination_rounds"]
    pre = get("destination", 0, "arrival", 0)
    result = {**job, "source_pre_accuracy_pct": pre*100,
              "arrival_accuracy_pct": 100*get("destination", 0, "arrival", 1),
              "first_local_loss_pp": 100*(pre-get("destination", 1, "local", 0)),
              "first_mixing_loss_pp": 100*(get("destination", 1, "local", 0)-get("destination", 1, "post", 0)),
              "retention_loss_pp": 100*(pre-get("destination", h, "post", 0)),
              "destination_end_accuracy_pct": 100*get("destination", h, "post", 1),
              "destination_mean_accuracy_pct": float(np.mean([100*get("destination", r, "post", 1) for r in range(1,h+1)])),
              "selection_loss": float(np.mean([get("destination", r, "post", 0, "loss") for r in range(max(1,h-9),h+1)]))}
    if job["stage"] != "calibration":
        result["return_end_accuracy_pct"] = 100*get("return", c["return_rounds"], "post", 0)
    return result


def execute_branch(c, job, root, model, initial, pools, domains, labels, priors,
                   evaluation, evaluation_y, memories, calibration):
    directory = root / "runs" / run_key(job)
    if (directory / "complete.json").exists():
        print("SKIP", run_key(job), flush=True)
        return json.loads((directory / "summary.json").read_text())
    started = time.monotonic()
    directory.mkdir(parents=True, exist_ok=True)
    n = c["clients_per_region"]
    states = [initial[0]]*n + [initial[1]]*n
    moved = job["condition"] != "stay"
    focal = [0,n]
    replaying = job["mode"].endswith("_replay")
    visits = {client: [memories[client//n]] if moved and replaying else [] for client in focal}
    rows, budget, archives = [], [], {}
    references = {str(region): evaluate(model, initial[region], evaluation[region], evaluation_y,
                                        priors[region], c["eval_batch_size"]) for region in [0,1]}
    save_json(directory / "reference.json", {"warmup": references, "calibration": calibration})

    def record(phase, r, stage, regions, cached=None):
        result = {} if cached is None else cached
        for region in [0,1]:
            if cached is None:
                result[region] = evaluate(model, states[0], evaluation[region], evaluation_y,
                                          priors[region], c["eval_batch_size"])
            rows.append(dict(phase=phase, round=r, stage=stage, current_region=int(regions[0]),
                             test_region=region, **result[region]))
        return result

    phases = [("destination", c["destination_rounds"])]
    if job["stage"] != "calibration":
        phases.append(("return", c["return_rounds"]))
    for phase, rounds in phases:
        regions = regions_at(n, phase, moved)
        history = {client: combine_visits(visits[client], c["memory_capacity"],
                   seed_for(job["seed"], "archive", phase, client)) if visits[client] else [] for client in focal}
        archives[phase] = {str(client): history[client] for client in focal}
        current_visit = ({client: Reservoir(c["memory_capacity"], seed_for(job["seed"], "visit", phase, client)) for client in focal} if moved and replaying else {})
        previous = record(phase, 0, "arrival", regions)
        ids = focal if job["mode"] == "local" else list(range(2*n))
        for r in range(1, rounds+1):
            record(phase, r, "pre", regions, previous)
            batches = [training_batch(c, job, pools, domains, labels, priors, int(regions[i]), i,
                       phase, r, history.get(i, []), current_visit.get(i)) for i in ids]
            xs, ys = torch.stack([b[0] for b in batches]), torch.stack([b[1] for b in batches])
            local = local_updates(model, [states[i] for i in ids], xs, ys, c["batch_size"], job["learning_rate"])
            for i, state in zip(ids, local):
                states[i] = state
            after_local = record(phase, r, "local", regions)
            if job["mode"] != "local":
                consensus = aggregate_regions(states, regions, np.arange(2*n)%n)
                states = [mix_states(state, consensus[i], mix_coefficient(job["mode"], r, moved and i in focal, c))
                          for i,state in enumerate(states)]
                previous = record(phase, r, "post", regions)
            else:
                previous = record(phase, r, "post", regions, after_local)
            budget.append(dict(phase=phase, round=r, client_count=len(ids), samples_per_client=int(xs.shape[1]),
                               replay_examples=sum(b[2] for b in batches),
                               focal_replay_examples=batches[0][2],
                               focal_alpha=mix_coefficient(job["mode"], r, moved, c),
                               max_active_archive=max(len(x) for x in history.values())))
        if moved and replaying:
            for client in focal:
                # Compact history instead of accumulating completed visits.
                visits[client] = [combine_visits([history[client], current_visit[client].items],
                                  c["memory_capacity"], seed_for(job["seed"], "compact", phase, client))]
    for name, data in [("metrics.csv", rows), ("budget.csv", budget)]:
        temporary = directory / (name+".tmp")
        with temporary.open("w", newline="") as f:
            writer=csv.DictWriter(f, fieldnames=list(data[0])); writer.writeheader(); writer.writerows(data)
        temporary.replace(directory / name)
    save_json(directory / "replay_archives.json", archives)
    summary = summarize(rows, job, c)
    summary["seconds"] = time.monotonic()-started
    save_json(directory / "summary.json", summary)
    torch.save(clone_state(states[0], "cpu"), directory / "final_vehicle.pt")
    save_json(directory / "complete.json", dict(job=job, rows=len(rows), seconds=summary["seconds"]))
    print(f"DONE {run_key(job)} {summary['seconds']:.1f}s loss={summary['retention_loss_pp']:.2f}pp", flush=True)
    return summary


def run_stage(c, root, stage_jobs, data):
    images, labels, test_images, test_labels, _ = data
    model = SmallCNN().to(c["device"]).eval()
    y = torch.as_tensor(labels, device=c["device"])
    clean = image_domains(images, 0, 0, c["device"])[0]
    results = []
    for seed in sorted({job["seed"] for job in stage_jobs}):
        train, validation = split_train(labels, c["validation_per_class"], seed)
        half_a, half_b = regional_indices(labels, train, seed)
        seed_jobs = [job for job in stage_jobs if job["seed"] == seed]
        on_validation = seed_jobs[0]["split"] == "validation"
        eval_idx = (validation_indices(labels, validation, c["evaluation_per_class"], seed) if on_validation
                    else new_test_indices(test_labels, c["evaluation_per_class"]))
        eval_images = images[eval_idx] if on_validation else test_images[eval_idx]
        eval_labels = labels[eval_idx] if on_validation else test_labels[eval_idx]
        eval_y = torch.as_tensor(eval_labels, device=c["device"])
        eval_clean = image_domains(eval_images, 0, 0, c["device"])[0]
        split_dir = root / "splits"; split_dir.mkdir(exist_ok=True)
        np.savez(split_dir / f"seed_{seed}.npz", train=train, validation=validation,
                 region_A=half_a, region_B_disjoint=half_b, evaluation=eval_idx)
        pools_a = class_pools(labels, half_a, c["clients_per_region"], seed)
        pools_disjoint = class_pools(labels, half_b, c["clients_per_region"], seed)
        torch.manual_seed(seed_for(seed, "initialization"))
        initial = clone_state(dict(SmallCNN().to(c["device"]).named_parameters()))
        wc = {**c, "learning_rate": c["warmup_learning_rate"]}
        checkpoint = root / "warmup" / f"seed_{seed}"
        state_a = warmup(wc, model, initial, clean, np.full(10,.1), pools_a, y, seed, checkpoint / "A.pt")
        memory_a = warmup_history(c, pools_a, np.full(10,.1), seed, 0)
        calibration_idx = np.random.default_rng(seed_for(seed,"calibration")).choice(validation, c["calibration_size"], replace=False)
        for condition in dict.fromkeys(job["condition"] for job in seed_jobs):
            destination = destination_images(images, clean, condition, c, seed, "train")
            eval_destination = destination_images(eval_images, eval_clean, condition, c, seed, "evaluation")
            prior_b = np.asarray(c["label_target"]) if condition == "label_high" else np.full(10,.1)
            priors = [np.full(10,.1), prior_b]
            calibration = {"family": all_conditions(c)[condition][0], "amount": all_conditions(c)[condition][1],
                           "label_tv": float(.5*np.abs(prior_b-.1).sum()),
                           **pooled_mmd(clean[calibration_idx], destination[calibration_idx])}
            condition_jobs = [j for j in seed_jobs if j["condition"] == condition]
            for layout in dict.fromkeys(j["layout"] for j in condition_jobs):
                pools_b = pools_a if layout == "shared" else pools_disjoint
                state_b = state_a if layout == "shared" and condition in ["stay","move_unchanged"] else warmup(
                    wc, model, initial, destination, prior_b, pools_b, y, seed, checkpoint / f"B_{layout}_{condition}.pt")
                memory_b = warmup_history(c, pools_b, prior_b, seed, 1)
                for job in [j for j in condition_jobs if j["layout"] == layout]:
                    results.append(execute_branch(c, job, root, model, [state_a,state_b], [pools_a,pools_b],
                                   [clean,destination], y, priors, [eval_clean,eval_destination], eval_y,
                                   [memory_a,memory_b], calibration))
                del state_b
            del destination, eval_destination
        del state_a, initial, eval_clean
    return results


def main():
    from pilot.core import load_cifar
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="robustness_config.json")
    parser.add_argument("--smoke", action="store_true")
    args=parser.parse_args()
    c=json.loads(Path(args.config).read_text())
    if args.smoke:
        c.update(smoke=True, name="robustness-smoke", output_dir="artifacts/robustness-smoke",
                 calibration_seeds=[11], evaluation_seeds=[44], learning_rates=[.003,.03],
                 warmup_rounds=2, destination_rounds=2, return_rounds=2,
                 samples_per_client_round=20, batch_size=10, evaluation_per_class=10, calibration_size=50)
    assert not set(c["calibration_seeds"]) & set(c["evaluation_seeds"])
    assert c["samples_per_client_round"] % c["batch_size"] == 0
    assert 0 <= c["replay_fraction"] < 1
    assert 0 <= c["mixing_cap"] <= 1 and c["mixing_horizon"] > 0
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(c["threads"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    data=load_cifar(c["data_dir"])
    root=create_output(c,data[-1])
    print("OUTPUT",root.resolve(),flush=True)
    calibration=run_stage(c,root,[j for j in jobs(c) if j["stage"]=="calibration"],data)
    selection={**select_learning_rate(calibration,c["learning_rates"],c["calibration_seeds"]), "rule":c["selection_rule"]}
    selection_path=root/"selection.json"
    if selection_path.exists() and json.loads(selection_path.read_text()) != selection:
        raise RuntimeError("Previously frozen rate selection changed")
    save_json(selection_path,selection)
    print("FROZEN SELECTION",json.dumps(selection),flush=True)
    plan=jobs(c,selection["selected_learning_rate"])
    save_json(root/"resolved_plan.json",plan)
    run_stage(c,root,[j for j in plan if j["stage"]!="calibration"],data)
    print("FINISHED",root.resolve(),flush=True)


if __name__=="__main__":
    main()
