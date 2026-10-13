"""Main vehicular replay: MoST traces + V2I contacts + BDD regional pools (M3).

One run = one block (pool assignment x training seed) x one configuration.
Order inside a round of `round_s` seconds starting at s:
  1. vehicles present at s join (first time) with the warm model of their
     region (paired across configurations);
  2. each present vehicle trains its personal model at s + compute on the
     observations scheduled in (s - round_s, s] (budget, optional replay);
  3. uploads of the pre-incorporation model start at s + compute and downloads
     of the server version published before s start at s; both need a
     declared contact, end by the deadline s + round_s and are cancelled at
     the vehicle's next region change (ideal links: always complete);
  4. at the deadline completed downloads are mixed with alpha and completed
     uploads are aggregated per region (weight = distinct current examples).
State at time t is the state after the last round ending at or before t.
Transition outcomes are evaluated for every cohort crossing.
"""

from __future__ import annotations

import os

# Per-round groups have varying shapes; without expandable segments the CUDA
# caching allocator fragments and reserves tens of GiB while ~1 GiB is in use.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.func import functional_call

from pilot.core import SmallCNN, clone_state, local_updates, normalise
from robustness.core import Reservoir

from .config import input_path, save_json, sha256
from .events import Contact, Transfer, replay_transfers_indexed
from .learning import aggregate, mix_personal, payload_bytes
from .most import load_main_config
from .schedule import build_schedule, keyed_seed, region_lookup

REGIONS = DEFAULT_REGIONS = ("city street", "residential")


def state_hash(state: dict) -> str:
    digest = hashlib.sha256()
    for key in sorted(state):
        digest.update(key.encode())
        digest.update(state[key].detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def load_pool(pool_dir: Path, name: str, device: str) -> dict:
    data = np.load(pool_dir / f"{name}.npz")
    return {"x": normalise(torch.as_tensor(data["images"], device=device, dtype=torch.float32) / 255),
            "y": torch.as_tensor(data["labels"].astype(np.int64), device=device),
            "size": len(data["labels"]), "sha256": sha256(pool_dir / f"{name}.npz")}


@torch.no_grad()
def evaluate(model, state, pool: dict, batch: int = 4096) -> dict:
    correct = torch.zeros(10, device=pool["y"].device)
    count = torch.zeros(10, device=pool["y"].device)
    loss = 0.0
    for start in range(0, len(pool["y"]), batch):
        x, y = pool["x"][start:start + batch], pool["y"][start:start + batch]
        logits = torch.func.functional_call(model, state, (x,))
        loss += float(torch.nn.functional.cross_entropy(logits, y, reduction="sum"))
        correct.scatter_add_(0, y, (logits.argmax(1) == y).float())
        count.scatter_add_(0, y, torch.ones_like(y, dtype=torch.float32))
    present = count > 0
    # Per-class counts let the analysis use a declared class subset: several
    # BDD classes have 0-3 examples in a 3,000-crop pool.
    return {"accuracy": float(correct.sum() / count.sum()),
            "macro_accuracy": float((correct[present] / count[present]).mean()),
            "loss": loss / float(count.sum()),
            "class_correct": [int(c) for c in correct.tolist()],
            "class_count": [int(c) for c in count.tolist()]}


def prior_logit_bias(pool_dir: Path, domains, device: str) -> torch.Tensor:
    """Log class prior of the pooled training pools (+1 smoothing); a campaign constant."""
    counts = sum(np.bincount(np.load(pool_dir / f"{d}_train.npz")["labels"], minlength=10)
                 for d in sorted(domains)) + 1
    return torch.as_tensor(np.log(counts / counts.sum()), dtype=torch.float32, device=device)


def local_logit_bias(main: dict, pool_dir: Path, device: str):
    """None for plain cross-entropy; the prior bias for learning.loss = logit_adjusted."""
    kind = main["learning"].get("loss", "ce")
    if kind == "ce":
        return None
    if kind != "logit_adjusted":
        raise ValueError(f"unknown local loss {kind}")
    return prior_logit_bias(pool_dir, {d for a in main["assignments"] for d in a["regions"].values()}, device)


def warm_cache(out_root: Path, domain: str, seed: int, warm: dict) -> Path:
    """Warm-model cache keyed by every warmup hyperparameter, not only the seed."""
    parts = [int(warm["steps"]), int(warm["batch_size"]), float(warm["learning_rate"]),
             warm.get("sampler", "uniform")]
    if warm.get("init", "per_domain") != "per_domain":          # keeps existing cache names unchanged
        parts.append(warm["init"])
    tag = keyed_seed(*parts) % 16**8
    return out_root / "warm" / f"{domain}_seed{seed}_{tag:08x}.pt"


def warm_seed(training_seed: int, domain: str, warm: dict) -> int:
    """Initialization/sampling seed of a warm model: per domain (campaign default) or
    shared by all domains (warmup.init = "shared", the usual FL common initialization)."""
    key = "shared-init" if warm.get("init", "per_domain") == "shared" else domain
    return keyed_seed(training_seed, "warm", key) % 2**31


def draw_batch(rng, pool: dict, batch: int, sampler: str) -> np.ndarray:
    """uniform: the original draw; sqrt: class probability proportional to sqrt(count)."""
    if sampler == "uniform":
        return rng.choice(pool["size"], batch, replace=False)
    if sampler == "sqrt":
        if "sqrt_p" not in pool:
            labels = pool["y"].cpu().numpy()
            weight = 1.0 / np.sqrt(np.bincount(labels, minlength=10)[labels])
            pool["sqrt_p"] = weight / weight.sum()
        return rng.choice(pool["size"], batch, replace=True, p=pool["sqrt_p"])
    raise ValueError(f"unknown sampler {sampler}")


def train_warm(model_seed: int, pool: dict, *, steps: int, batch: int, lr: float, device: str,
               sampler: str = "uniform", checkpoints=(), on_checkpoint=None) -> dict:
    """Centralized seeded warmup; a shorter run equals a checkpoint of a longer one."""
    torch.manual_seed(model_seed)
    model = SmallCNN().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    rng = np.random.default_rng(model_seed)
    model.train()
    for step in range(1, steps + 1):
        ids = torch.as_tensor(draw_batch(rng, pool, batch, sampler), device=device)
        optimizer.zero_grad(set_to_none=True)
        torch.nn.functional.cross_entropy(model(pool["x"][ids]), pool["y"][ids]).backward()
        optimizer.step()
        if step in checkpoints and on_checkpoint is not None:
            on_checkpoint(step, model.state_dict())
    return model.state_dict()


def warm_state(model_seed: int, pool: dict, *, steps: int, batch: int, lr: float,
               device: str, cache: Path, sampler: str = "uniform") -> dict:
    """Centralized warmup of a regional model on its training pool (seeded)."""
    if cache.is_file():
        return {k: v.to(device) for k, v in torch.load(cache, map_location=device).items()}
    state = clone_state(train_warm(model_seed, pool, steps=steps, batch=batch, lr=lr,
                                   device=device, sampler=sampler), device="cpu")
    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_suffix(f".tmp{np.random.default_rng().integers(1 << 30)}")
    torch.save(state, temporary)
    temporary.replace(cache)                      # atomic for concurrent runs
    return {k: v.to(device) for k, v in state.items()}


def prepare_warm(config_file: Path, seeds: list[int]) -> dict:
    """Create every warm regional model of the campaign before parallel runs."""
    config, source = load_main_config(config_file)
    main = config["main"]
    out_root = input_path(source, config["output_dir"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pool_dir = input_path(source, main["data"]["pool_dir"])
    domains = sorted({d for a in main["assignments"] for d in a["regions"].values()})
    warm = main["warmup"]
    report = {}
    for domain in domains:
        pool = load_pool(pool_dir, f"{domain}_train", device)
        val = load_pool(pool_dir, f"{domain}_val", device)
        for seed in seeds:
            cache = warm_cache(out_root, domain, seed, warm)
            state = warm_state(warm_seed(seed, domain, warm), pool,
                               steps=int(warm["steps"]), batch=int(warm["batch_size"]),
                               lr=float(warm["learning_rate"]), device=device, cache=cache,
                               sampler=warm.get("sampler", "uniform"))
            # Validation-split accuracy only (never the held-out test pools).
            report[f"{domain}_seed{seed}"] = {"validation": evaluate(SmallCNN().to(device), state, val),
                                              "sha256": sha256(cache)}
    manifest_file = out_root / "warm" / "manifest.json"
    previous = json.loads(manifest_file.read_text()) if manifest_file.is_file() else {}
    tag = warm_cache(out_root, "", 0, warm).stem.rsplit("_", 1)[1]
    previous[tag] = {"warmup": warm, "models": report}
    save_json(manifest_file, previous)
    return report


def run_block(config_file: Path, assignment_name: str, training_seed: int,
              configuration_name: str, *, max_rounds: int | None = None,
              eval_split: str = "test", run_tag: str | None = None,
              snapshot_every: int | None = None, diag_candidates: bool = False,
              log_detection: bool = False) -> dict:
    """eval_split="val" with a run_tag gives readiness runs that never touch test pools.

    snapshot_every saves the regional server models every that many rounds
    (diagnostics only; it does not change the simulation).
    diag_candidates also scores, at every evaluation time of a crossing, the
    destination server model published at that time (headroom check; it does
    not change the simulation, rows get a "diag_server" field)."""
    config, source = load_main_config(config_file)
    main = config["main"]
    # Region map: VEDRA's two road-class regions unless the config declares others (work 3 districts).
    REGIONS = tuple(main.get("regions", DEFAULT_REGIONS))
    learn, data = main["learning"], main["data"]
    out_root = input_path(source, config["output_dir"])
    inputs = out_root / "inputs"
    assignment = next(a for a in main["assignments"] if a["name"] == assignment_name)
    cfg = next(c for c in main["configurations"] if c["name"] == configuration_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Many runs share the host; unbounded intra-op threads oversubscribe CPUs.
    torch.set_num_threads(int(os.environ.get("FEDRAN_THREADS", "4")))
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    # Regional pools: an unchanged-distribution configuration maps both regions
    # to the city-street domain of the assignment.
    region_domain = dict(assignment["regions"])
    if cfg.get("unchanged_distribution"):
        region_domain = {region: assignment["regions"][REGIONS[0]] for region in REGIONS}
    pool_dir = input_path(source, data["pool_dir"])
    train_pools = {d: load_pool(pool_dir, f"{d}_train", device) for d in set(region_domain.values())}
    test_domains = sorted(set(region_domain.values()))
    if eval_split not in ("test", "val") or (eval_split == "val") != (run_tag is not None):
        raise ValueError("validation-split runs need a run_tag, test-split runs must not have one")
    test_pools = {d: load_pool(pool_dir, f"{d}_{eval_split}", device) for d in test_domains}

    visits = [v for v in pq.read_table(inputs / "visits.parquet").to_pylist()
              if v["region_id"] in REGIONS]
    cohort = json.loads((inputs / "cohort.json").read_text())["vehicles"]
    cohort_set = set(cohort)
    visits = [v for v in visits if v["vehicle_id"] in cohort_set]
    region_at, visits_by_vehicle = region_lookup(visits)
    block_seed = keyed_seed(assignment_name, training_seed,
                            "unchanged" if cfg.get("unchanged_distribution") else "assigned")
    sched = build_schedule(visits, cohort, {d: p["size"] for d, p in train_pools.items()},
                           region_domain, slot_s=float(data["slot_s"]),
                           samples_per_slot=int(data["samples_per_slot"]),
                           block_seed=block_seed)
    schedule = sched["schedule"]

    model = SmallCNN().to(device)
    warm = main["warmup"]
    warm_states = {region: warm_state(
        warm_seed(training_seed, region_domain[region], warm),
        train_pools[region_domain[region]], steps=int(warm["steps"]), batch=int(warm["batch_size"]),
        lr=float(warm["learning_rate"]), device=device,
        cache=warm_cache(out_root, region_domain[region], training_seed, warm),
        sampler=warm.get("sampler", "uniform"))
        for region in REGIONS}
    servers = {region: clone_state(warm_states[region]) for region in REGIONS}
    versions = {region: 0 for region in REGIONS}
    published = {region: (0, clone_state(servers[region])) for region in REGIONS}
    model_bytes = payload_bytes(servers[REGIONS[0]])

    alpha = float(cfg["alpha"])
    link = cfg["links"]                                    # "ideal" | deployment name
    contacts_by_start = defaultdict(list)
    capacity = {}
    if alpha > 0 and link != "ideal":
        table = pq.read_table(inputs / f"contacts_{link}.parquet").to_pylist()
        for row in table:
            contacts_by_start[math.floor(row["start_s"])].append(
                Contact(row["vehicle_id"], row["rsu_id"], row["region_server"],
                        row["start_s"], row["end_s"], row["link_bps"]))
        capacity = {rsu: float(main["radio"]["rsu_capacity_bps"])
                    for rsu in {c.rsu for group in contacts_by_start.values() for c in group}}

    uses_replay = bool(cfg.get("replay"))
    region_code = {region: k for k, region in enumerate(REGIONS)}
    pool_code = {d: k for k, d in enumerate(sorted(train_pools))}
    pool_name = {k: d for d, k in pool_code.items()}
    archives = {}

    # Evaluation times per cohort crossing: departure (crossing) and horizons.
    horizons = [float(h) for h in main["horizons_s"]]
    crossings = []
    eval_times = defaultdict(list)                         # vehicle -> [(t, key)]
    for v in visits:
        if v["previous_region"] in REGIONS:
            key = (v["vehicle_id"], v["visit_id"])
            crossings.append(v)
            eval_times[v["vehicle_id"]].append((v["entry_time_s"], (key, "departure")))
            for h in horizons:
                eval_times[v["vehicle_id"]].append((v["entry_time_s"] + h, (key, h)))
    for times in eval_times.values():
        times.sort(key=lambda item: item[0])
    snapshots: dict = {}
    crossing_dst = {(v["vehicle_id"], v["visit_id"]): v["region_id"] for v in crossings}
    server_at: dict = {}                                   # eval key -> (region, version)
    server_store: dict = {}                                # (region, version) -> CPU state
    counters = defaultdict(lambda: {"local_updates": 0, "incorporations": 0})
    update_log: dict = defaultdict(list)                   # vehicle -> [(time, kind)]

    window = main["window"]
    t0, t1 = float(window["start_s"]), float(window["end_s"])
    round_s, compute_s = float(learn["round_s"]), float(learn["compute_latency_s"])
    rounds = int(math.ceil((t1 - t0) / round_s))
    if max_rounds is not None:
        rounds = min(rounds, max_rounds)
    personal: dict[str, dict] = {}
    lr, batch = float(learn["learning_rate"]), int(learn["batch_size"])
    logit_bias = local_logit_bias(main, pool_dir, device)
    budget = int(learn["max_current_examples_per_round"])
    log = {"uploads_ok": 0, "uploads_failed": 0, "downloads_ok": 0, "downloads_failed": 0,
           "zero_participant_aggregations": 0, "trained_vehicle_rounds": 0}
    # --- work 3 parking check: parked cars are switched off (no data, training or transfers)
    parked = None
    if main.get("parked_inactive"):
        from .parking import load as load_parked
        parked = load_parked(source, main["parked_inactive"])
        log["parked_vehicle_rounds"] = 0
    # --- work 3: concept change (key main.concept_change) and detection logging (--log-detection)
    from .detection_log import ConceptChange
    concept = ConceptChange(main.get("concept_change"))
    dlog = None
    if log_detection:
        from .detection_log import DetectionLogger
        spec = main["detection"]
        rsu_pools = {}
        for region in REGIONS:
            pool = load_pool(pool_dir, f"{region_domain[region]}_val", device)
            order = np.random.default_rng(keyed_seed("work3-rsu-set", region_domain[region]) % 2**63).permutation(pool["size"])
            pick = torch.as_tensor(order[:int(spec["rsu_set_size"])], device=device)
            rsu_pools[region] = {"x": pool["x"][pick], "y": pool["y"][pick]}
        dlog = DetectionLogger(model, device, keys=list(model.state_dict().keys()), cohort=cohort,
                               contacts_file=input_path(source, spec["contacts"]), rsu_pools=rsu_pools,
                               seed=keyed_seed("work3-sketch"), sketch_dim=int(spec.get("sketch_dim", 256)),
                               regions=REGIONS)
    # --- optional mitigations (configuration keys; all off by default)
    provenance = cfg.get("aggregation", "all") == "provenance"     # A: withhold uploads of foreign lineage
    region_cache = bool(cfg.get("region_cache"))                   # C: per-region model cache on vehicles
    severity = cfg.get("incorporation")                            # B: severity-aware incorporation strength
    gap_table = None
    if severity:
        gap_table = json.loads(input_path(source, severity["table"]).read_text())["gap_pp"]
    synced: dict[str, str] = {}             # vehicle -> region whose model it last took in
    last_region: dict[str, str] = {}        # vehicle -> region at the previous round
    entered: dict[str, tuple[int, str | None]] = {}   # vehicle -> (round of entry, source region)
    caches: dict[str, dict[str, dict]] = defaultdict(dict)
    if provenance or region_cache or severity:
        log.update({"uploads_withheld": 0, "cache_hits": 0, "severity_full_incorporations": 0})
    # --- work 3 P3: alarm-triggered adaptation (configuration key "policy", else main.policy;
    # absent = continuous FedAvg without P3 evaluation, unchanged)
    policy = p3eval = None
    policy_spec = cfg.get("policy", main.get("policy"))
    if policy_spec is not None:
        from .adaptation import P3Evaluator, Policy
        if dlog is None:
            raise ValueError("main.policy needs --log-detection (the online detectors read the logged signals)")
        onset = (main.get("concept_change") or {}).get("onset_s", {})
        policy = Policy(policy_spec, {g: int((float(s) - t0) / round_s) for g, s in onset.items()}, regions=REGIONS)
        p3eval = P3Evaluator(model, test_pools, region_domain, concept, keyed_seed("work3-p3-eval"), regions=REGIONS)
        log["uploads_gated"] = 0
        dlog_cursor = 0
        val_snapshot: dict[str, dict] = {}
    started = time.time()

    def next_change(vehicle: str, region: str, after: float) -> float | None:
        for visit in visits_by_vehicle.get(vehicle, ()):
            if visit["entry_time_s"] > after and visit["region_id"] != region:
                return visit["entry_time_s"]
        return None

    for r in range(rounds):
        start, deadline = t0 + r * round_s, t0 + (r + 1) * round_s
        present = {}
        for vehicle in cohort:
            region = region_at(vehicle, start)
            if region in REGIONS and parked is not None and parked(vehicle, start):
                log["parked_vehicle_rounds"] += 1
                continue
            if region in REGIONS:
                present[vehicle] = region
                if concept:
                    concept.observe(vehicle, region, start)
                if vehicle not in personal:
                    personal[vehicle] = clone_state(warm_states[region])
                    synced[vehicle] = region
                    entered[vehicle] = (r, None)
                elif last_region.get(vehicle) not in (None, region):
                    previous = last_region[vehicle]
                    entered[vehicle] = (r, previous)
                    if region_cache:
                        caches[vehicle][previous] = personal[vehicle]
                        if region in caches[vehicle]:
                            personal[vehicle] = caches[vehicle][region]
                            synced[vehicle] = region
                            log["cache_hits"] += 1
                last_region[vehicle] = region
        # --- local training (grouped by example count for vectorization)
        groups = defaultdict(list)
        pre_upload = {}
        for vehicle, region in present.items():
            s = schedule.get(vehicle)
            if s is None:
                continue
            lo, hi = np.searchsorted(s["time_s"], [start - round_s, start], side="right")
            available = [(s["pool"][k], int(s["index"][k]), s["region"][k]) for k in range(lo, hi)]
            replay = []
            if uses_replay:
                archive = archives.setdefault(vehicle, Reservoir(
                    int(learn["replay_capacity"]), keyed_seed(block_seed, "archive", vehicle) % 2**63))
                candidates = [item for item in archive.items if item[1] != region_code[region]]
                count = min(int(learn["replay_examples_per_round"]), len(candidates),
                            max(0, budget - 1), max(0, len(available) - 1))
                if count:
                    rng = np.random.default_rng(keyed_seed(block_seed, "replay", vehicle, r))
                    picks = rng.choice(len(candidates), count, replace=False)
                    replay = [candidates[int(p)][0] for p in picks]
            current = available[:budget - len(replay)]
            examples = ([(pool, idx) for pool, idx, _ in current]
                        + [(pool_name[code // 10**7], code % 10**7) for code in replay])
            if uses_replay:
                for pool, idx, obs_region in available:
                    archive.observe([pool_code[pool] * 10**7 + idx], region_code[obs_region])
            if examples:
                strong = policy is not None and policy.mitigating(r, region)      # P3 mitigation training
                groups[(len(examples), strong)].append((vehicle, examples, len({(p, i) for p, i, _ in current})))
        for (n, strong), members in groups.items():
            xs = torch.stack([torch.stack([train_pools[p]["x"][i] for p, i in ex]) for _, ex, _ in members])
            ys = torch.stack([torch.stack([train_pools[p]["y"][i] for p, i in ex]) for _, ex, _ in members])
            if concept:
                conv = torch.tensor([v in concept.converted for v, _, _ in members], device=ys.device)
                if bool(conv.any()):
                    ys = torch.where(conv[:, None], concept.remap(ys), ys)
            pre_states = [personal[v] for v, _, _ in members]
            if strong:
                m_lr = float(policy.mitigation_lr if policy.mitigation_lr is not None else lr)
                if policy.mode == "flash":
                    from .adaptation import flash_local
                    updated = flash_local(model, pre_states, xs, ys, batch, m_lr, policy.mitigation_epochs,
                                          float(policy.spec.get("gamma", 0.04)), logit_bias=logit_bias)
                else:
                    updated = local_updates(model, pre_states, xs, ys, batch, m_lr, logit_bias=logit_bias)
                    for _ in range(policy.mitigation_epochs - 1):
                        updated = local_updates(model, updated, xs, ys, batch, m_lr, logit_bias=logit_bias)
            else:
                updated = local_updates(model, pre_states, xs, ys, batch, lr, logit_bias=logit_bias)
            for (vehicle, _, distinct), state in zip(members, updated):
                # local_updates returns views into one stacked tensor; copying
                # releases the stack instead of keeping it alive per vehicle.
                state = clone_state(state)
                personal[vehicle] = state
                counters[vehicle]["local_updates"] += 1
                update_log[vehicle].append((start + compute_s, "local"))
                pre_upload[vehicle] = (state, distinct)
                log["trained_vehicle_rounds"] += 1
            if dlog is not None:
                dlog.after_training(r, [v for v, _, _ in members], pre_states,
                                    [personal[v] for v, _, _ in members], xs, ys, present, synced,
                                    published, concept.converted)
            if policy is not None and policy.validate:
                # validated retraining: vehicles score the pre-mitigation and the new regional model on their
                # fresh batch (own current labels); only two losses per vehicle are reported
                with torch.no_grad():
                    for i, (vehicle, _, _) in enumerate(members):
                        g = present[vehicle]
                        if g in val_snapshot and policy.validating(r, g):
                            old = torch.nn.functional.cross_entropy(functional_call(model, val_snapshot[g], (xs[i],)), ys[i])
                            new = torch.nn.functional.cross_entropy(functional_call(model, published[g][1], (xs[i],)), ys[i])
                            policy.record_validation(g, float(old), float(new))
        # --- communication
        completed_downloads, completed_uploads = [], defaultdict(list)
        if alpha > 0:
            transfers, meta = [], {}
            for vehicle, region in present.items():
                cancel = next_change(vehicle, region, start)
                if provenance and vehicle in pre_upload and synced.get(vehicle) != region:
                    log["uploads_withheld"] += 1               # model descends from another region
                elif policy is not None and vehicle in pre_upload and not policy.allows_upload(r, region):
                    log["uploads_gated"] += 1                  # P3: region not in mitigation
                elif vehicle in pre_upload and pre_upload[vehicle][1] > 0:
                    tid = f"{r}:{vehicle}:up"
                    transfers.append(Transfer(tid, vehicle, region, "upload", model_bytes,
                                              start + compute_s, deadline, cancel))
                    meta[tid] = ("up", vehicle, region)
                if r > 0:
                    tid = f"{r}:{vehicle}:down"
                    transfers.append(Transfer(tid, vehicle, region, "download", model_bytes,
                                              start, deadline, cancel))
                    meta[tid] = ("down", vehicle, region)
            if link == "ideal":
                done = set(meta)
            else:
                window_contacts = [c for second in range(int(math.floor(start)) - 1, int(math.ceil(deadline)) + 1)
                                   for c in contacts_by_start.get(second, ())]
                results = replay_transfers_indexed(window_contacts, transfers, capacity)
                done = {res.transfer_id for res in results if res.status == "complete"}
            for tid, (kind, vehicle, region) in meta.items():
                ok = tid in done
                log[f"{'uploads' if kind == 'up' else 'downloads'}_{'ok' if ok else 'failed'}"] += 1
                if ok and kind == "down":
                    completed_downloads.append((vehicle, region))
                if ok and kind == "up":
                    completed_uploads[region].append(pre_upload[vehicle])
            for vehicle, region in completed_downloads:
                a = alpha
                if severity:
                    since, source_region = entered.get(vehicle, (r, None))
                    if source_region is not None and r - since < int(severity["rounds"]):
                        key = f"{region_domain[source_region]}|{region_domain[region]}"
                        if gap_table.get(key, 0.0) >= float(severity["threshold_pp"]):
                            a = 1.0
                            log["severity_full_incorporations"] += 1
                personal[vehicle] = mix_personal(personal[vehicle], published[region][1], a)
                synced[vehicle] = region
                counters[vehicle]["incorporations"] += 1
                update_log[vehicle].append((deadline, "incorporation"))
            for region in REGIONS:
                received = completed_uploads.get(region, [])
                if received:
                    averaged = aggregate([(s, w) for s, w in received], servers[region])
                    servers[region] = (policy.flash[region].step(servers[region], averaged)
                                       if policy is not None and policy.flash else averaged)
                    versions[region] += 1
                else:
                    log["zero_participant_aggregations"] += 1
                published[region] = (versions[region], clone_state(servers[region]))
        if policy is not None and policy.validate:
            for g in policy.validation_ends(r):
                if not policy.decide(r, g) and g in val_snapshot:     # roll back to the pre-mitigation model
                    servers[g] = clone_state(val_snapshot[g])
                    versions[g] += 1
                    published[g] = (versions[g], clone_state(servers[g]))
                    log["rollbacks"] = log.get("rollbacks", 0) + 1
        if dlog is not None:
            dlog.after_round(r, present, synced, published, concept.converted, concept, start, evaluate)
        if policy is not None:
            rw, n = dlog.rows, len(dlog.rows["round"])
            rows = [{"vehicle": rw["vehicle"][i], "region": REGIONS[int(rw["region"][i])],
                     "synced_here": rw["synced_here"][i], "ce_loss": rw["ce_loss"][i], "grad_norm": rw["grad_norm"][i],
                     "div_l2": rw["div_l2"][i], "converted": rw["converted"][i], "errors": rw["pub_errors"][i],
                     "n": int(rw["proto_n"][i].sum())} for i in range(dlog_cursor, n)]
            dlog_cursor = n
            trained_converted = {g: (sum(x["region"] == g for x in rows),
                                     sum(x["region"] == g and x["converted"] for x in rows)) for g in REGIONS}
            k = len(REGIONS)
            rsu_losses = {REGIONS[int(code)]: loss for rr, code, loss
                          in zip(dlog.rsu["round"][-k:], dlog.rsu["residential"][-k:], dlog.rsu["loss"][-k:]) if rr == r}
            policy.end_of_round(r, rows, trained_converted, rsu_losses)
            for g in policy.new_starts:                              # pre-mitigation model, for validation
                if policy.validate:
                    val_snapshot[g] = clone_state(servers[g])
            p3eval.maybe_evaluate(r, start, present, personal, published, dlog.index)
        if snapshot_every and (r + 1) % snapshot_every == 0:
            snap_dir = (out_root / ("runs" if run_tag is None else f"runs_{run_tag}") / assignment_name
                        / f"seed{training_seed}" / configuration_name / "server_snapshots")
            snap_dir.mkdir(parents=True, exist_ok=True)
            torch.save({region: clone_state(servers[region], device="cpu") for region in REGIONS},
                       snap_dir / f"round_{r + 1:04d}.pt")
        if device == "cuda" and r % 50 == 49:
            torch.cuda.empty_cache()
        # --- snapshots for evaluation times in [deadline, next deadline)
        for vehicle in personal:
            for t, key in eval_times.get(vehicle, ()):
                if deadline <= t < deadline + round_s and key not in snapshots:
                    snapshots[key] = clone_state(personal[vehicle], device="cpu")
                    if diag_candidates:
                        dst = crossing_dst[key[0]]
                        version, state = published[dst]
                        server_at[key] = (dst, version)
                        if (dst, version) not in server_store:
                            server_store[(dst, version)] = clone_state(state, device="cpu")
                elif r == 0 and t < deadline and key not in snapshots:
                    snapshots[key] = None                  # before the first state: censored
    # --- transition outcomes
    server_evals: dict = {}

    def server_eval(key, domain: str) -> dict:
        region, version = server_at[key]
        if (region, version, domain) not in server_evals:
            state = {k: t.to(device) for k, t in server_store[(region, version)].items()}
            server_evals[(region, version, domain)] = evaluate(model, state, test_pools[domain])
        return server_evals[(region, version, domain)]

    rows = []
    for v in crossings:
        key = (v["vehicle_id"], v["visit_id"])
        src_region, dst_region = v["previous_region"], v["region_id"]
        # Evaluate on the domains the vehicle actually observes (an unchanged-
        # distribution control maps both regions to one domain).
        src_pool = test_pools[region_domain[src_region]]
        dst_pool = test_pools[region_domain[dst_region]]
        before = snapshots.get((key, "departure"))
        row = {"vehicle": v["vehicle_id"], "visit_id": v["visit_id"],
               "crossing_time_s": v["entry_time_s"], "visit_exit_time_s": v["exit_time_s"],
               "source_region": src_region, "destination_region": dst_region,
               "source_domain": region_domain[src_region],
               "destination_domain": region_domain[dst_region],
               "return_visit": v["return_to_prior_region"], "visit_end_reason": v["end_reason"]}
        if before is None:
            row["status"] = "censored_no_departure_state"
            rows.append(row)
            continue
        state = {k: t.to(device) for k, t in before.items()}
        b_src, b_dst = evaluate(model, state, src_pool), evaluate(model, state, dst_pool)
        row.update({"status": "evaluated", "source_before": b_src, "destination_arrival": b_dst})
        for h in horizons:
            later = snapshots.get((key, h))
            end_time = v["entry_time_s"] + h
            log_v = update_log.get(v["vehicle_id"], [])
            if later is None:
                row[f"h{int(h)}"] = {"censored": True}
                continue
            state = {k: t.to(device) for k, t in later.items()}
            a_src, a_dst = evaluate(model, state, src_pool), evaluate(model, state, dst_pool)
            row[f"h{int(h)}"] = {
                "censored": False,
                "still_in_destination": end_time <= v["exit_time_s"],
                "source_retention_loss_pp": 100 * (b_src["accuracy"] - a_src["accuracy"]),
                "destination_adaptation_pp": 100 * (a_dst["accuracy"] - b_dst["accuracy"]),
                "source_after": a_src, "destination_after": a_dst,
                "local_updates": sum(1 for t, k in log_v if v["entry_time_s"] < t <= end_time and k == "local"),
                "incorporations": sum(1 for t, k in log_v if v["entry_time_s"] < t <= end_time and k == "incorporation"),
            }
        if diag_candidates:
            src_domain, dst_domain = region_domain[src_region], region_domain[dst_region]
            row["diag_server"] = {
                tag: {"version": server_at[(key, h)][1],
                      "src": server_eval((key, h), src_domain), "dst": server_eval((key, h), dst_domain)}
                for tag, h in [("departure", "departure")] + [(f"h{int(h)}", h) for h in horizons]
                if (key, h) in server_at}
        rows.append(row)
    run_dir = out_root / ("runs" if run_tag is None else f"runs_{run_tag}") / assignment_name / f"seed{training_seed}" / configuration_name
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "transitions.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    manifest = {
        "schema_version": 1, "assignment": assignment, "configuration": cfg,
        "training_seed": training_seed, "block_seed": block_seed, "rounds": rounds,
        "eval_split": eval_split,
        "config_sha256": sha256(source),
        "inputs_sha256": {name: sha256(inputs / name) for name in ("visits.parquet", "cohort.json")},
        "pool_sha256": {d: p["sha256"] for d, p in {**train_pools, **{f"{k}_test": v for k, v in test_pools.items()}}.items()},
        "schedule_counts": sched["counts"], "model_bytes": model_bytes, "log": log,
        "server_versions": versions, "crossings": len(crossings),
        "evaluated": sum(r["status"] == "evaluated" for r in rows),
        "server_hashes": {region: state_hash(s) for region, s in servers.items()},
        "wall_clock_s": round(time.time() - started, 1),
        "transitions_sha256": sha256(run_dir / "transitions.jsonl"),
    }
    if diag_candidates:
        manifest["diag_candidates"] = {"server_versions_scored": len(server_store)}
    if concept:
        manifest["concept_change"] = {"spec": main["concept_change"], "converted": len(concept.converted)}
        save_json(run_dir / "converted.json", concept.converted)
    if dlog is not None:
        meta = {"spec": main["detection"], "cohort": cohort, "concept_change": main.get("concept_change"),
                "converted_s": concept.converted, "round_s": round_s, "t0": t0}
        if REGIONS != DEFAULT_REGIONS:
            meta["regions"] = list(REGIONS)          # region codes in the logs are indices into this list
        dlog.save(run_dir, meta)
        manifest["detection_logged"] = True
    if policy is not None:
        p3eval.save(run_dir / "p3")
        manifest["policy"] = policy.summary()
    save_json(run_dir / "manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--assignment")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--configuration")
    parser.add_argument("--max-rounds", type=int)
    parser.add_argument("--eval-split", choices=("test", "val"), default="test")
    parser.add_argument("--run-tag", help="required with --eval-split val; writes runs_<tag>/")
    parser.add_argument("--snapshot-every", type=int, help="save regional server models every N rounds")
    parser.add_argument("--diag-candidates", action="store_true",
                        help="also score the destination server model at each crossing evaluation time")
    parser.add_argument("--log-detection", action="store_true",
                        help="work 3: log detector signals (needs main.detection in the config)")
    parser.add_argument("--prepare-warm", type=int, nargs="+", metavar="SEED",
                        help="only build warm regional models for these seeds")
    args = parser.parse_args()
    if args.prepare_warm:
        report = prepare_warm(args.config, args.prepare_warm)
        for key, item in sorted(report.items()):
            print(f"{key:24s} val acc={item['validation']['accuracy']:.3f} "
                  f"macro={item['validation']['macro_accuracy']:.3f}")
        return
    if args.assignment is None or args.seed is None or args.configuration is None:
        parser.error("--assignment, --seed and --configuration are required for a run")
    manifest = run_block(args.config, args.assignment, args.seed, args.configuration,
                         max_rounds=args.max_rounds, eval_split=args.eval_split,
                         run_tag=args.run_tag, snapshot_every=args.snapshot_every,
                         diag_candidates=args.diag_candidates, log_detection=args.log_detection)
    print(json.dumps({k: manifest[k] for k in ("rounds", "crossings", "evaluated", "log",
                                               "server_versions", "wall_clock_s")}, indent=1))


if __name__ == "__main__":
    main()
