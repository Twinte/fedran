"""Run the fixed-broadcast diagnostic; reuse existing robustness warmups."""
from __future__ import annotations
import argparse
import csv
import fcntl
import hashlib
import json
import os
import platform
import time
from pathlib import Path
import numpy as np
import torch

from pilot.core import (SmallCNN, load_cifar, image_domains, class_pools, clone_state,
                        evaluate, pooled_mmd, seed_for, split_train)
from pilot.run import save_json
from robustness.core import regional_indices, mix_states
from robustness.run import destination_images, new_test_indices
from .core import (validate_config, sampled_schedule, resident_step, intervene,
                   state_digest, probe_gradient, vector_geometry, interaction)

ROOT = Path(__file__).resolve().parents[1]
DEPENDENCIES = ("pilot/core.py", "pilot/run.py", "robustness/core.py", "robustness/run.py")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def csv_write(path, rows):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def pt_write(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temp)
    temp.replace(path)


def npz_write(path, **arrays):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temp.replace(path)


def checked_complete(directory, marker="complete.json"):
    path = directory / marker
    if not path.exists():
        return False
    record = json.loads(path.read_text())
    for name, expected in record["files"].items():
        if not (directory / name).is_file() or sha(directory / name) != expected:
            raise RuntimeError(f"Completed artifact changed: {directory / name}")
    return True


def mark_complete(directory, names, marker="complete.json", **metadata):
    save_json(directory / marker, {**metadata, "files": {n: sha(directory / n) for n in names}})


def validate_checkpoint(model, state):
    expected = dict(model.named_parameters())
    if set(state) != set(expected):
        raise ValueError("Checkpoint parameter names do not match SmallCNN")
    for name, value in state.items():
        if value.shape != expected[name].shape or value.dtype != expected[name].dtype:
            raise ValueError(f"Checkpoint shape/dtype mismatch: {name}")
        if not torch.isfinite(value).all():
            raise ValueError(f"Nonfinite checkpoint parameter: {name}")


def group_key(seed, condition):
    return f"seed_{seed}_{condition}"


def preflight(c):
    upstream = Path(c["upstream_artifact"])
    manifest = json.loads((upstream / "manifest.json").read_text())
    old = manifest["config"]
    if not set(c["seeds"]) <= set(old["evaluation_seeds"]):
        raise ValueError("Requested seeds lack evaluation warmups in the upstream campaign")
    if old["clients_per_region"] != 10:
        raise ValueError("This protocol requires ten original client slots")
    if c["probe_per_class"] > old["validation_per_class"]:
        raise ValueError("Probe exceeds available validation examples per class")
    selection = json.loads((upstream / "selection.json").read_text())
    if c["learning_rate"] != selection["selected_learning_rate"]:
        raise ValueError("Diagnostic must reuse the validation-selected adaptation rate")
    for rel in DEPENDENCIES:
        if sha(ROOT / rel) != manifest["source"][rel]:
            raise RuntimeError(f"Shared implementation differs from upstream snapshot: {rel}")
    names = {"manifest.json", "selection.json"}
    for seed in c["seeds"]:
        names.update({f"splits/seed_{seed}.npz", f"warmup/seed_{seed}/A.pt"})
        for condition in c["conditions"]:
            if condition != "stay":
                names.add(f"warmup/seed_{seed}/B_disjoint_{condition}.pt")
    # The old manifest does not certify historical checkpoint hashes. Pin the
    # current reused checkpoints/splits here, without claiming such certification.
    reused = {name: sha(upstream / name) for name in sorted(names)}
    data_dir = Path(old["data_dir"])
    for name, expected in manifest["data"].items():
        if sha(data_dir / name) != expected:
            raise RuntimeError(f"Dataset does not match upstream: {name}")
    return manifest, reused


def create_output(c, upstream, reused):
    paths = [ROOT / p for p in DEPENDENCIES] + sorted((ROOT / "diagnostic").glob("*.py"))
    sources = {str(p.relative_to(ROOT)): sha(p) for p in paths}
    identity = {"config": c, "source": sources, "upstream_files": reused,
                "data": upstream["data"], "torch": torch.__version__, "numpy": np.__version__,
                "python": platform.python_version(), "cuda": torch.version.cuda,
                "device_name": torch.cuda.get_device_name() if c["device"] == "cuda" else "cpu"}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
    output = Path(c["output_dir"]) / fingerprint
    output.mkdir(parents=True, exist_ok=True)
    # Acquire the lock before any experiment artifacts are modified.
    lock = (output / ".lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError(f"Another process is using {output}") from None
    if not (output / "manifest.json").exists():
        save_json(output / "manifest.json", {**identity, "fingerprint": fingerprint,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "scope": "exploratory fixed resident stream; focal vehicle excluded from feedback",
            "probe_access": "privileged balanced validation probes; not a deployed memory buffer",
            "upstream_config": upstream["config"],
            "checkpoint_hash_policy": "newly pin existing files; no prior hash certification"})
        save_json(output / "config.json", c)
        save_json(output / "plan.json", [
            {"seed": seed, "condition": condition, "alpha": a}
            for seed in c["seeds"] for condition in c["conditions"] for a in c["alphas"]])
        for path in paths:
            dest = output / "source" / path.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(path.read_bytes())
    return output, lock


def broadcast_stream(c, directory, model, initial, domain, labels, schedule, tests, test_y, priors):
    if checked_complete(directory, "residents_complete.json"):
        return torch.load(directory / "broadcasts.pt", map_location="cpu", weights_only=True)
    current = clone_state(initial)
    broadcasts, metrics = [], []
    for index, ids in enumerate(schedule):
        idx = torch.as_tensor(ids, device=labels.device)
        current = resident_step(model, current, domain[idx], labels[idx],
                                c["batch_size"], c["learning_rate"])
        broadcasts.append(clone_state(current, "cpu"))
        for region in (0, 1):
            metrics.append({"round": index + 1, "test_region": region,
                **evaluate(model, current, tests[region], test_y, priors[region], c["eval_batch_size"])})
    pt_write(directory / "broadcasts.pt", broadcasts)
    csv_write(directory / "broadcast_metrics.csv", metrics)
    mark_complete(directory, ["broadcasts.pt", "broadcast_metrics.csv"], "residents_complete.json",
                  resident_slots=list(range(1, 10)), focal_feedback=False,
                  rounds=c["rounds"], examples_per_round=9*c["samples_per_round"],
                  optimizer_steps_per_round=9*c["samples_per_round"]//c["batch_size"])
    return broadcasts


def execute_group(c, output, seed, condition, upstream, data, model):
    directory = output / "groups" / group_key(seed, condition)
    directory.mkdir(parents=True, exist_ok=True)
    if checked_complete(directory):
        print("SKIP", directory.name, flush=True)
        return
    started = time.monotonic()
    images, labels_np, test_images, test_labels, _ = data
    old = {**upstream["config"], "device": c["device"]}
    origin = Path(c["upstream_artifact"])
    with np.load(origin / "splits" / f"seed_{seed}.npz") as z:
        split = {k: z[k].copy() for k in z.files}
    train, validation = split_train(labels_np, old["validation_per_class"], seed)
    a, b = regional_indices(labels_np, train, seed)
    for key, expected in (("train", train), ("validation", validation),
                          ("region_A", a), ("region_B_disjoint", b),
                          ("evaluation", new_test_indices(test_labels, old["evaluation_per_class"]))):
        if not np.array_equal(split[key], expected):
            raise RuntimeError(f"Upstream split construction mismatch: {key}")
    evaluation_ids = split["evaluation"]
    if c.get("smoke"):
        evaluation_ids = np.concatenate([evaluation_ids[test_labels[evaluation_ids] == k][:10] for k in range(10)])
    probe_ids = np.concatenate([
        np.random.default_rng(seed_for(seed, "diagnostic", "probe", k)).choice(
            validation[labels_np[validation] == k], c["probe_per_class"], replace=False)
        for k in range(10)])
    if set(probe_ids) & set(train):
        raise RuntimeError("Probe/training overlap")
    source = torch.load(origin / "warmup" / f"seed_{seed}" / "A.pt",
                        map_location=c["device"], weights_only=True)
    resident_initial = source if condition == "stay" else torch.load(
        origin / "warmup" / f"seed_{seed}" / f"B_disjoint_{condition}.pt",
        map_location=c["device"], weights_only=True)
    validate_checkpoint(model, source)
    validate_checkpoint(model, resident_initial)
    clean = image_domains(images, 0, 0, c["device"])[0]
    destination = destination_images(images, clean, condition, old, seed, "train")
    test_clean = image_domains(test_images[evaluation_ids], 0, 0, c["device"])[0]
    test_dest = destination_images(test_images[evaluation_ids], test_clean, condition, old, seed, "evaluation")
    priors = [np.full(10, .1), np.asarray(old["label_target"]) if condition == "label_high" else np.full(10, .1)]
    active_pool = a if condition == "stay" else b
    pools = class_pools(labels_np, active_pool, 10, seed)
    resident_ids = sampled_schedule(pools, priors[1], seed, c["rounds"], c["samples_per_round"], range(1, 10))
    focal_ids = sampled_schedule(pools, priors[1], seed, c["rounds"], c["samples_per_round"], [0])[:, 0]
    if set(focal_ids.ravel()) & set(resident_ids.ravel()):
        raise RuntimeError("Focal and resident client slots overlap")
    npz_write(directory / "samples.npz", resident=resident_ids, focal=focal_ids,
              probe=probe_ids, evaluation=evaluation_ids)
    labels = torch.as_tensor(labels_np, device=c["device"])
    test_y = torch.as_tensor(test_labels[evaluation_ids], device=c["device"])
    tests = [test_clean, test_dest]
    broadcasts = broadcast_stream(c, directory, model, resident_initial, destination,
                                  labels, resident_ids, tests, test_y, priors)
    initial_hash = state_digest(source)
    broadcast_hashes = [state_digest(s) for s in broadcasts]
    alphas = c["alphas"]
    states = [clone_state(source) for _ in alphas]
    rows, checks, budget, factorial = [], [], [], []
    def score(state):
        return [evaluate(model, state, tests[reg], test_y, priors[reg], c["eval_batch_size"])
                for reg in (0, 1)]
    def record(scores, r, stage, alpha):
        for reg in (0, 1):
            rows.append({"seed": seed, "condition": condition, "alpha": alpha,
                         "round": r, "stage": stage, "test_region": reg, **scores[reg]})
    initial_scores = score(source)
    previous = [initial_scores for _ in alphas]
    for alpha in alphas:
        record(initial_scores, 0, "arrival", alpha)
    probe_index = torch.as_tensor(probe_ids, device=c["device"])
    probe_y = labels[probe_index]
    probe_a, probe_b = clean[probe_index], destination[probe_index]
    first_broadcast = clone_state(broadcasts[0], c["device"])
    ga = probe_gradient(model, source, probe_a, probe_y, priors[0])
    gb = probe_gradient(model, source, probe_b, probe_y, priors[1])
    delta = {k: first_broadcast[k] - source[k] for k in source}
    features = {"access": "privileged held-out validation probes; destination labels required",
        "source_checkpoint_sha256": initial_hash,
        "label_tv": float(.5*np.abs(priors[1]-priors[0]).sum()),
        **pooled_mmd(probe_a, probe_b),
        "source_destination_gradients": vector_geometry(ga, gb),
        "broadcast_delta_source_gradient": vector_geometry(delta, ga),
        "broadcast_delta_destination_gradient": vector_geometry(delta, gb),
        "source_probe": evaluate(model, source, probe_a, probe_y, priors[0], c["eval_batch_size"]),
        "destination_probe": evaluate(model, source, probe_b, probe_y, priors[1], c["eval_batch_size"]),
        "mixing_probe": []}
    for alpha in alphas:
        temporary = mix_states(source, first_broadcast, alpha)
        features["mixing_probe"].append({"alpha": alpha,
            **evaluate(model, temporary, probe_a, probe_y, priors[0], c["eval_batch_size"])})
    del ga, gb, delta
    for r in range(1, c["rounds"] + 1):
        broadcast = clone_state(broadcasts[r-1], c["device"])
        for alpha, scores in zip(alphas, previous):
            record(scores, r, "pre", alpha)
        idx = torch.as_tensor(focal_ids[r-1], device=c["device"])
        x, y = destination[idx], labels[idx]
        local, states = intervene(model, states, torch.stack([x]*len(alphas)),
                                  torch.stack([y]*len(alphas)), broadcast, alphas,
                                  c["batch_size"], c["learning_rate"])
        current_scores = []
        for i, alpha in enumerate(alphas):
            local_score, post_score = score(local[i]), score(states[i])
            record(local_score, r, "local", alpha)
            record(post_score, r, "post", alpha)
            current_scores.append(post_score)
            if alpha in (0, 1):
                target = local[i] if alpha == 0 else broadcast
                ok = all(torch.equal(states[i][k], target[k]) for k in target)
                checks.append({"round": r, "alpha": alpha, "endpoint_exact": ok})
                if not ok:
                    raise RuntimeError("Mixing endpoint invariant failed")
            if r == 1:
                mixing_score = score(mix_states(source, broadcast, alpha))
                for reg in (0, 1):
                    values = [initial_scores[reg]["loss"], local_score[reg]["loss"],
                              mixing_score[reg]["loss"], post_score[reg]["loss"]]
                    factorial.append({"alpha": alpha, "test_region": reg,
                        "neither_loss": values[0], "local_only_loss": values[1],
                        "mixing_only_loss": values[2], "both_loss": values[3],
                        "interaction_loss": interaction(*values)})
            budget.append({"round": r, "alpha": alpha, "examples": len(idx),
                           "optimizer_steps": len(idx)//c["batch_size"],
                           "sample_sha256": hashlib.sha256(focal_ids[r-1].tobytes()).hexdigest(),
                           "broadcast_sha256": broadcast_hashes[r-1]})
        previous = current_scores
    if initial_hash != state_digest(source) or broadcast_hashes != [state_digest(s) for s in broadcasts]:
        raise RuntimeError("Focal intervention mutated a source or broadcast checkpoint")
    csv_write(directory / "metrics.csv", rows)
    csv_write(directory / "budget.csv", budget)
    csv_write(directory / "first_round_factorial.csv", factorial)
    save_json(directory / "features.json", features)
    save_json(directory / "checks.json", {"endpoints": checks, "source_unchanged": True,
        "broadcasts_unchanged": True, "resident_focal_ids_disjoint": True, "probe_training_disjoint": True})
    pt_write(directory / "final_vehicles.pt", {str(alpha): clone_state(s, "cpu") for alpha, s in zip(alphas, states)})
    elapsed = time.monotonic() - started
    mark_complete(directory, ["samples.npz", "broadcasts.pt", "broadcast_metrics.csv",
        "residents_complete.json", "metrics.csv", "budget.csv", "first_round_factorial.csv",
        "features.json", "checks.json", "final_vehicles.pt"],
        seed=seed, condition=condition, alphas=alphas, seconds=elapsed)
    print(f"DONE {directory.name}: {len(alphas)} focal trajectories, {elapsed:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "diagnostic_config.json"))
    parser.add_argument("--smoke", action="store_true", help="one existing seed, two rounds, all conditions; separate outputs")
    parser.add_argument("--dry-run", action="store_true", help="verify inputs and print plan without training or creating outputs")
    parser.add_argument("--analyze", action="store_true", help="audit artifacts and generate the report after training")
    parser.add_argument("--output-dir", help="override output parent; the run fingerprint is appended")
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    c = json.loads(config_path.read_text())
    for key in ("upstream_artifact", "output_dir"):
        path = Path(c[key])
        c[key] = str((config_path.parent / path).resolve() if not path.is_absolute() else path)
    if args.output_dir:
        c["output_dir"] = str(Path(args.output_dir).resolve())
    if args.smoke:
        c.update(smoke=True, rounds=2, seeds=c["seeds"][:1],
                 output_dir=c["output_dir"] + "-smoke")
    validate_config(c)
    upstream, reused = preflight(c)
    group_count = len(c["seeds"])*len(c["conditions"])
    print(f"PLAN: {group_count} resident streams; {group_count*len(c['alphas'])} focal trajectories; "
          f"{c['rounds']} rounds; smoke={bool(c.get('smoke'))}", flush=True)
    if args.dry_run:
        print("PREFLIGHT PASSED: data, shared source, checkpoints and split files found/pinned. No training.")
        return
    if c["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; select cpu explicitly in a separate config if desired")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(c["threads"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    output, lock = create_output(c, upstream, reused)
    try:
        print("OUTPUT", output, flush=True)
        data = load_cifar(upstream["config"]["data_dir"])
        if data[-1] != upstream["data"]:
            raise RuntimeError("Data changed after preflight")
        model = SmallCNN().to(c["device"]).eval()
        for seed in c["seeds"]:
            for condition in c["conditions"]:
                execute_group(c, output, seed, condition, upstream, data, model)
        save_json(output / "complete.json", {"groups": group_count,
            "focal_trajectories": group_count*len(c["alphas"]), "smoke": bool(c.get("smoke"))})
        print("FINISHED", output, flush=True)
        print(f"ANALYZE: python -m diagnostic.analyze {output}", flush=True)
        if args.analyze:
            from .analyze import analyze
            analyze(output)
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


if __name__ == "__main__":
    main()
