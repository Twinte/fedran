"""Paired potential-observation schedule for the main arm (M3).

Fixed simulated-time slots, independent of connectivity and method. At each
slot a present vehicle receives `samples_per_slot` indices into the pool of
its current region, drawn without replacement per (block, vehicle, pool) by a
keyed permutation; exhausted streams wrap and are flagged as reuse.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict

import numpy as np


def keyed_seed(*parts: object) -> int:
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "little")


def region_lookup(visits: list[dict]):
    by_vehicle = defaultdict(list)
    for visit in visits:
        by_vehicle[visit["vehicle_id"]].append(visit)
    for rows in by_vehicle.values():
        rows.sort(key=lambda v: v["entry_time_s"])

    def region_at(vehicle: str, t: float) -> str | None:
        for visit in by_vehicle.get(vehicle, ()):
            if visit["entry_time_s"] <= t <= visit["exit_time_s"]:
                return visit["region_id"]
            if visit["entry_time_s"] > t:
                break
        return None
    return region_at, by_vehicle


def build_schedule(visits: list[dict], vehicles: list[str], pool_sizes: dict[str, int],
                   region_pool: dict[str, str], *, slot_s: float, samples_per_slot: int,
                   block_seed: int) -> dict:
    """Return per-vehicle arrays: time_s, region, pool, index, reused."""
    if slot_s <= 0 or samples_per_slot <= 0:
        raise ValueError("slot_s and samples_per_slot must be positive")
    region_at, by_vehicle = region_lookup(visits)
    schedule = {}
    counts = Counter()
    for vehicle in vehicles:
        rows = by_vehicle.get(vehicle)
        if not rows:
            continue
        start = rows[0]["entry_time_s"]
        end = max(v["exit_time_s"] for v in rows)
        cursors: Counter = Counter()
        orders: dict[str, np.ndarray] = {}
        times, regions, pools, indices, reused = [], [], [], [], []
        for slot in range(int(math.floor((end - start) / slot_s)) + 1):
            t = start + slot * slot_s
            region = region_at(vehicle, t)
            if region is None or region not in region_pool:
                counts["slots_without_region"] += 1
                continue
            pool = region_pool[region]
            if pool not in orders:
                orders[pool] = np.random.default_rng(
                    keyed_seed(block_seed, vehicle, pool)).permutation(pool_sizes[pool])
            for _ in range(samples_per_slot):
                k = cursors[pool]
                cursors[pool] += 1
                times.append(t); regions.append(region); pools.append(pool)
                indices.append(int(orders[pool][k % len(orders[pool])]))
                reused.append(k >= len(orders[pool]))
        schedule[vehicle] = {"time_s": np.asarray(times), "region": np.asarray(regions),
                             "pool": np.asarray(pools), "index": np.asarray(indices, dtype=np.int64),
                             "reused": np.asarray(reused, dtype=bool)}
        counts["observations"] += len(times)
        counts["reused"] += int(np.sum(reused))
    return {"schedule": schedule, "counts": dict(counts)}
