"""Materialize SHIFT regional pools for VEDRA from the step-0 crop bank.

A domain is a town group (place) x a weather level, in daylight. Sequences are
re-split once (keyed hash of the sequence id) into train/val/test, merging the
official train and val sets. Within a pool, at most `per_track` crops per
object track are kept (consecutive seconds show the same object) and boxes
below `min_visibility` are dropped. Labels are written as BDD100K class ids,
so `main_run` and the analyses are used unchanged. Selection uses only
metadata and keyed hashes, never learning outcomes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .bdd import CATEGORIES as BDD_CATEGORIES
from .config import save_json, sha256
from .crops import keyed_rank


def resplit(seed: int, video: str, fractions: dict) -> str:
    value = int.from_bytes(hashlib.sha256(f"{seed}|resplit|{video}".encode()).digest()[:8],
                           "big") / 2**64
    edge = 0.0
    for split, fraction in fractions.items():
        edge += fraction
        if value < edge:
            return split
    return split


def materialize(spec: dict, base: Path) -> dict:
    index_file = (base / spec["index"]).resolve()
    bank_file = (base / spec["bank"]).resolve()
    out = (base / spec["output_dir"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows = pq.read_table(index_file, columns=[
        "sample_id", "video_id", "track_id", "category", "timeofday", "weather", "town"]).to_pylist()
    visible = np.load(bank_file.with_suffix(".visibility.npy"))
    bank = np.load(bank_file, mmap_mode="r")
    seed, fractions = int(spec["seed"]), spec["split_fractions"]
    if abs(sum(fractions.values()) - 1) > 1e-9:
        raise ValueError("split fractions must sum to 1")
    town_group = {town: group for group, towns in spec["town_groups"].items() for town in towns}
    level = {weather: name for name, members in spec["weather_levels"].items() for weather in members}
    split_of = {video: resplit(seed, video, fractions) for video in {row["video_id"] for row in rows}}
    eligible = [i for i, row in enumerate(rows)
                if row["timeofday"] in spec["timeofday"] and row["town"] in town_group
                and row["weather"] in level and visible[i] >= float(spec["min_visibility"])]
    report = {"schema_version": 1, "index_sha256": sha256(index_file),
              "bank_sha256": sha256(bank_file), "spec": spec,
              "sequences_by_split": dict(Counter(split_of.values())), "pools": {}}
    for group in spec["town_groups"]:
        for weather_level in spec["weather_levels"]:
            domain = f"{spec['prefix']}{group}_{weather_level}"
            members = [i for i in eligible if town_group[rows[i]["town"]] == group
                       and level[rows[i]["weather"]] == weather_level]
            for split, cap in spec["max_crops"].items():
                name = f"{domain}_{split}"
                chosen = [i for i in members if split_of[rows[i]["video_id"]] == split]
                chosen.sort(key=lambda i: keyed_rank(seed, name, rows[i]["sample_id"]))
                kept, per_track = [], Counter()
                for i in chosen:
                    if per_track[rows[i]["track_id"]] < int(spec["per_track"]):
                        per_track[rows[i]["track_id"]] += 1
                        kept.append(i)
                kept = np.sort(np.array(kept[:int(cap)], dtype=np.int64))
                if len(kept) == 0:
                    raise ValueError(f"Pool {name} is empty")
                target = out / f"{name}.npz"
                np.savez(target, images=bank[kept],
                         labels=np.array([BDD_CATEGORIES.index(rows[i]["category"]) for i in kept],
                                         dtype=np.int16),
                         sample_ids=np.array([rows[i]["sample_id"] for i in kept]),
                         videos=np.array([rows[i]["video_id"] for i in kept]))
                report["pools"][name] = {
                    "crops": int(len(kept)),
                    "sequences": len({rows[i]["video_id"] for i in kept}),
                    "tracks": len({rows[i]["track_id"] for i in kept}),
                    "towns": dict(Counter(rows[i]["town"] for i in kept)),
                    "class_counts": dict(Counter(rows[i]["category"] for i in kept)),
                    "file": target.name, "sha256": sha256(target)}
    save_json(out / "manifest.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    report = materialize(spec, args.spec.resolve().parent)
    for name, item in report["pools"].items():
        print(f"{name:<28s} {item['crops']:6d} crops {item['sequences']:4d} seq "
              f"min class {min(item['class_counts'].values()):5d}")


if __name__ == "__main__":
    main()
