"""Bounded CIFAR/SUMO trace integration replay; not a main-paper runner."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from pilot.core import SmallCNN, fixed_test_indices, load_cifar
from robustness.core import Reservoir

from .config import input_path, load_config, save_json, sha256
from .events import Contact, Transfer, replay_transfers
from .learning import aggregate, initial_state, mix_personal, payload_bytes, train_examples
from .data import keyed_seed


def state_hash(state: dict) -> str:
    digest = hashlib.sha256()
    for key in sorted(state):
        digest.update(key.encode())
        digest.update(state[key].detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True) + "\n")


@torch.no_grad()
def accuracy(state: dict, images, labels, indices) -> float:
    model = SmallCNN().cpu()
    model.load_state_dict(state)
    model.eval()
    correct = count = 0
    for start in range(0, len(indices), 64):
        ids = indices[start:start + 64]
        x = torch.as_tensor(images[ids].copy(), dtype=torch.float32) / 255.0
        y = torch.as_tensor(labels[ids].copy(), dtype=torch.long)
        correct += int((model(x).argmax(1) == y).sum())
        count += len(ids)
    return correct / count


def run_fixture(config_file: Path, verify: bool = False, *,
                resume: bool = False, stop_after_round: int | None = None) -> dict:
    config, source = load_config(config_file)
    fixture = config["fixture"]
    output = input_path(source, fixture["output_dir"])
    learn = fixture["learning"]
    data = fixture["data"]
    observations_file = output / "data" / "observations.parquet"
    contacts_file = output / "connectivity" / "contacts.parquet"
    visits_file = output / "regions" / "visits.parquet"
    for path in (observations_file, contacts_file, visits_file):
        if not path.is_file():
            raise FileNotFoundError(f"Run prepare and data first: {path}")
    observations = pq.read_table(observations_file).to_pylist()
    contacts = [Contact(row["vehicle_id"], row["rsu_id"],
                        row["region_server"], row["start_s"], row["end_s"],
                        row["link_bps"])
                for row in pq.read_table(contacts_file).to_pylist()]
    visits = pq.read_table(visits_file).to_pylist()
    train_images, train_labels, test_images, test_labels, data_checksums = load_cifar(
        input_path(source, data["cifar_data_dir"]))
    torch.set_num_threads(2)
    vehicles = sorted(data["vehicle_ids"])
    regions = sorted({fixture["region_boundary"]["lower"],
                      fixture["region_boundary"]["upper"]})
    initial = initial_state(int(learn["initialization_seed"]))
    model_bytes = payload_bytes(initial)
    test_ids = fixed_test_indices(test_labels, 20)
    test_by_region = {
        fixture["region_boundary"]["lower"]:
            test_ids[np.isin(test_labels[test_ids], list(range(5)))],
        fixture["region_boundary"]["upper"]:
            test_ids[np.isin(test_labels[test_ids], list(range(5, 10)))],
    }
    round_s = float(learn["round_s"])
    compute_s = float(learn["compute_latency_s"])
    if round_s <= 0 or not 0 <= compute_s < round_s:
        raise ValueError("Invalid round or compute latency")
    if stop_after_round is not None and stop_after_round <= 0:
        raise ValueError("stop_after_round must be positive")
    horizon = max(row["time_s"] for row in observations)
    round_count = math.ceil((horizon + float(data["slot_s"])) / round_s)
    observations_by_vehicle = defaultdict(list)
    for row in observations:
        observations_by_vehicle[row["vehicle_id"]].append(row)
    visits_by_vehicle = defaultdict(list)
    for row in visits:
        visits_by_vehicle[row["vehicle_id"]].append(row)

    def region_at(vehicle: str, time_s: float) -> str | None:
        for visit in visits_by_vehicle[vehicle]:
            if visit["entry_time_s"] <= time_s <= visit["exit_time_s"]:
                return visit["region_id"]
        return None

    def cancel_at(vehicle: str, region: str, after_s: float) -> float | None:
        candidates = [visit["entry_time_s"] for visit in visits_by_vehicle[vehicle]
                      if visit["entry_time_s"] > after_s
                      and visit["region_id"] != region]
        return min(candidates) if candidates else None

    capacity = {rsu: float(fixture["connectivity"]["rsu_shared_capacity_bps"])
                for rsu in {contact.rsu for contact in contacts}}
    method_results = {}
    for name, alpha_value in learn["methods"].items():
        method_dir = output / "runs" / name
        method_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = method_dir / "checkpoint.pt"
        alpha = float(alpha_value)
        uses_replay = name.endswith("_replay")
        archives = ({vehicle: Reservoir(int(learn["replay_capacity"]),
                                       keyed_seed(data["seed"], name, vehicle))
                     for vehicle in vehicles} if uses_replay else {})
        personal = {vehicle: mix_personal(initial, initial, 0) for vehicle in vehicles}
        servers = {region: mix_personal(initial, initial, 0) for region in regions}
        versions = {region: 0 for region in regions}
        last_incorporated = {vehicle: None for vehicle in vehicles}
        history = {vehicle: [(-1.0, mix_personal(initial, initial, 0))]
                   for vehicle in vehicles}
        transfer_log, learning_log, aggregation_log = [], [], []
        successful_uploads = successful_downloads = 0
        next_round = 0
        if resume and checkpoint_path.is_file():
            # This is a local checkpoint written by this runner, not an
            # untrusted external pickle.
            saved = torch.load(checkpoint_path, map_location="cpu",
                               weights_only=False)
            expected_inputs = (sha256(source), sha256(observations_file),
                               sha256(contacts_file), sha256(visits_file))
            if saved["input_hashes"] != expected_inputs or saved["method"] != name:
                raise ValueError(f"Checkpoint inputs changed for {name}")
            next_round = saved["next_round"]
            personal, servers, versions = (
                saved["personal"], saved["servers"], saved["versions"])
            last_incorporated, history = (
                saved["last_incorporated"], saved["history"])
            archives = saved["archives"]
            transfer_log, learning_log, aggregation_log = (
                saved["transfer_log"], saved["learning_log"],
                saved["aggregation_log"])
            successful_uploads, successful_downloads = (
                saved["successful_uploads"], saved["successful_downloads"])
        for round_index in range(next_round, round_count):
            start_s = round_index * round_s
            deadline_s = start_s + round_s
            transfers = []
            uploads = {}
            downloads = {}
            for vehicle in vehicles:
                region = region_at(vehicle, start_s)
                if region is None:
                    continue
                available = [row for row in observations_by_vehicle[vehicle]
                             if start_s - round_s < row["time_s"] <= start_s]
                available_ids = [row["sample_id"] for row in available]
                replay_ids = []
                budget = int(learn["max_current_examples_per_round"])
                if uses_replay:
                    other_region = 0 if region == fixture["region_boundary"]["upper"] else 1
                    candidates = [item[0] for item in archives[vehicle].items
                                  if item[1] == other_region]
                    replay_count = min(int(learn["replay_examples_per_round"]),
                                       len(candidates), max(0, budget - 1),
                                       max(0, len(available_ids) - 1))
                    if replay_count:
                        rng = np.random.default_rng(
                            keyed_seed(data["seed"], name, vehicle, round_index))
                        replay_ids = [int(item) for item in rng.choice(
                            candidates, replay_count, replace=False)]
                current_ids = available_ids[:budget - len(replay_ids)]
                sample_ids = current_ids + replay_ids
                personal[vehicle] = train_examples(
                    personal[vehicle], train_images, train_labels, sample_ids,
                    learning_rate=float(learn["learning_rate"]),
                    batch_size=int(learn["batch_size"]))
                if sample_ids:
                    history[vehicle].append((start_s + compute_s,
                                             mix_personal(personal[vehicle],
                                                          personal[vehicle], 0)))
                learning_log.append({
                    "round": round_index, "vehicle": vehicle, "region": region,
                    "available_observations": len(available),
                    "available_sample_ids": available_ids,
                    "current_examples_trained": len(current_ids),
                    "current_sample_ids": current_ids,
                    "replay_examples_trained": len(replay_ids),
                    "replay_sample_ids": replay_ids,
                    "sample_ids": sample_ids,
                    "last_incorporated_version": last_incorporated[vehicle],
                    "pre_incorporation_hash": state_hash(personal[vehicle]),
                })
                if uses_replay:
                    for observed in available:
                        archives[vehicle].observe(
                            [observed["sample_id"]],
                            0 if observed["region_id"] ==
                            fixture["region_boundary"]["lower"] else 1)
                if alpha == 0:
                    continue
                if sample_ids:
                    transfer_id = f"{name}:{round_index}:{vehicle}:upload"
                    transfers.append(Transfer(
                        transfer_id, vehicle, region, "upload", model_bytes,
                        start_s + compute_s, deadline_s,
                        cancel_at(vehicle, region, start_s + compute_s)))
                    uploads[transfer_id] = (vehicle, region, len(set(current_ids)),
                                            personal[vehicle])
                if round_index > 0:
                    transfer_id = f"{name}:{round_index}:{vehicle}:download"
                    transfers.append(Transfer(
                        transfer_id, vehicle, region, "download", model_bytes,
                        start_s, deadline_s, cancel_at(vehicle, region, start_s)))
                    downloads[transfer_id] = (vehicle, region, versions[region],
                                              servers[region])
            results = replay_transfers(contacts, transfers, capacity)
            completed = {row.transfer_id for row in results if row.status == "complete"}
            for row in results:
                transfer_log.append({
                    "round": round_index, "transfer_id": row.transfer_id,
                    "bytes_completed": row.bytes_completed,
                    "bytes_requested": model_bytes,
                    "completed_at_s": row.completed_at_s, "status": row.status,
                })
            # Incorporate a snapshot only after its download; uploaded models
            # remain the local pre-incorporation checkpoints from this round.
            for transfer_id, (vehicle, region, version, snapshot) in downloads.items():
                if transfer_id in completed:
                    personal[vehicle] = mix_personal(personal[vehicle], snapshot, alpha)
                    history[vehicle].append((deadline_s,
                                             mix_personal(personal[vehicle],
                                                          personal[vehicle], 0)))
                    last_incorporated[vehicle] = f"{region}:{version}"
                    successful_downloads += 1
            for region in regions:
                received = [(transfer_id, *uploads[transfer_id])
                            for transfer_id in sorted(uploads)
                            if transfer_id in completed and uploads[transfer_id][1] == region]
                if received:
                    servers[region] = aggregate(
                        [(snapshot, weight) for _, _, _, weight, snapshot in received],
                        servers[region])
                    versions[region] += 1
                    successful_uploads += len(received)
                aggregation_log.append({
                    "round": round_index, "region": region,
                    "deadline_s": deadline_s,
                    "input_upload_ids": [item[0] for item in received],
                    "weights": [item[3] for item in received],
                    "server_version": versions[region],
                    "zero_participants": not bool(received),
                    "server_hash": state_hash(servers[region]),
                })
            checkpoint = {
                "method": name, "next_round": round_index + 1,
                "input_hashes": (sha256(source), sha256(observations_file),
                                 sha256(contacts_file), sha256(visits_file)),
                "personal": personal, "servers": servers, "versions": versions,
                "last_incorporated": last_incorporated, "history": history,
                "archives": archives,
                "transfer_log": transfer_log, "learning_log": learning_log,
                "aggregation_log": aggregation_log,
                "successful_uploads": successful_uploads,
                "successful_downloads": successful_downloads,
            }
            temporary = checkpoint_path.with_suffix(".tmp")
            torch.save(checkpoint, temporary)
            temporary.replace(checkpoint_path)
            if stop_after_round is not None and round_index + 1 >= stop_after_round:
                break
        if stop_after_round is not None and stop_after_round < round_count:
            method_results[name] = {
                "method": name, "status": "partial",
                "next_round": min(stop_after_round, round_count),
                "checkpoint": str(checkpoint_path),
            }
            continue
        write_rows(method_dir / "transfers.jsonl", transfer_log)
        write_rows(method_dir / "learning.jsonl", learning_log)
        write_rows(method_dir / "aggregations.jsonl", aggregation_log)
        transition_metrics = []
        for vehicle in vehicles:
            for visit in visits_by_vehicle[vehicle]:
                source_region = visit["previous_region"]
                if source_region is None:
                    continue
                crossing_s = visit["entry_time_s"]
                if crossing_s + round_s > horizon:
                    later_state = None
                else:
                    later_state = next(
                        state for time, state in reversed(history[vehicle])
                        if time < crossing_s + round_s)
                before_state = next(
                    state for time, state in reversed(history[vehicle])
                    if time < crossing_s)
                source_before = accuracy(before_state, test_images, test_labels,
                                         test_by_region[source_region])
                destination_before = accuracy(before_state, test_images, test_labels,
                                              test_by_region[visit["region_id"]])
                transition_metrics.append({
                    "vehicle": vehicle, "visit_id": visit["visit_id"],
                    "crossing_time_s": crossing_s,
                    "source_region": source_region,
                    "destination_region": visit["region_id"],
                    "return_visit": visit["return_to_prior_region"],
                    "source_accuracy_before": source_before,
                    "destination_accuracy_before": destination_before,
                    "source_retention_loss_10s_pp": None if later_state is None else
                        100 * (source_before - accuracy(
                            later_state, test_images, test_labels,
                            test_by_region[source_region])),
                    "destination_adaptation_10s_pp": None if later_state is None else
                        100 * (accuracy(later_state, test_images, test_labels,
                                        test_by_region[visit["region_id"]])
                               - destination_before),
                })
        write_rows(method_dir / "transitions.jsonl", transition_metrics)
        torch.save({"personal": personal, "servers": servers,
                    "versions": versions, "last_incorporated": last_incorporated},
                   method_dir / "final.pt")
        result = {
            "method": name, "alpha": alpha, "rounds": round_count,
            "replay": uses_replay,
            "model_bytes": model_bytes,
            "successful_uploads": successful_uploads,
            "successful_downloads": successful_downloads,
            "server_versions": versions,
            "transition_metrics": len(transition_metrics),
            "censored_10s_transitions": sum(
                row["source_retention_loss_10s_pp"] is None
                for row in transition_metrics),
            "personal_hashes": {vehicle: state_hash(state)
                                for vehicle, state in personal.items()},
            "server_hashes": {region: state_hash(state)
                              for region, state in servers.items()},
            "logs_sha256": {path.name: sha256(path) for path in
                            (method_dir / "transfers.jsonl",
                             method_dir / "learning.jsonl",
                             method_dir / "aggregations.jsonl",
                             method_dir / "transitions.jsonl")},
        }
        if verify:
            assert sum(len(row["input_upload_ids"]) for row in aggregation_log) == successful_uploads
            assert sum(row["status"] == "complete" for row in transfer_log) == (
                successful_uploads + successful_downloads)
            assert all(row["bytes_completed"] <= model_bytes + 1e-6
                       for row in transfer_log)
        save_json(method_dir / "manifest.json", result)
        method_results[name] = result
    summary = {"schema_version": 1, "purpose": "bounded CIFAR integration fixture",
               "status": ("partial" if any(item.get("status") == "partial"
                                         for item in method_results.values())
                          else "complete"),
               "config_sha256": sha256(source),
               "observations_sha256": sha256(observations_file),
               "contacts_sha256": sha256(contacts_file),
               "visits_sha256": sha256(visits_file),
               "cifar_file_sha256": data_checksums,
               "methods": method_results,
               "limitations": ["No real driving-data pixel adapter or main-scenario traffic yet",
                               "Fixed-rate coverage fixture is not packet-validated",
                               "No regional warmup in this integration run",
                               "Transition scores verify event ordering only; the random initial model is not a research baseline"]}
    save_json(output / "runs" / "manifest.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after-round", type=int)
    args = parser.parse_args()
    result = run_fixture(Path(args.config), verify=args.verify,
                         resume=args.resume,
                         stop_after_round=args.stop_after_round)
    if result["status"] == "partial":
        print({name: item["next_round"] for name, item
               in result["methods"].items()})
    else:
        print({name: (item["successful_uploads"], item["successful_downloads"])
               for name, item in result["methods"].items()})


if __name__ == "__main__":
    main()
