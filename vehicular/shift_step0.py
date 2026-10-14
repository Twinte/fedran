"""SHIFT step 0: are there enough crops per candidate domain, and do
training-free distances between domains cover the intermediate range that
BDD100K lacked (MMD 0.10-0.20)?

Exploratory and outcome-free: uses the crop index, the crop bank and the frozen
ImageNet ResNet-18 of `domains.py` (same features, kernel, bandwidth rule and
3,000-crop subsample as the BDD100K distances). No model is trained.
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from .config import save_json, sha256
from .domains import label_tv, rbf_mmd, resnet_features
from .shift import CATEGORIES, select

TIMEOFDAY = ("noon", "morning/afternoon", "sunrise/sunset", "dawn/dusk", "night", "dark night")
WEATHER = ("clear", "slight cloudy", "partial cloudy", "overcast", "small rain", "mid rain",
           "heavy rain", "small fog", "heavy fog")
BENIGN = ["clear", "slight cloudy", "partial cloudy"]
DAYLIGHT = ["noon", "morning/afternoon"]


WEATHER_GROUPS = {"fair": BENIGN, "overcast": ["overcast"],
                  "rain": ["small rain", "mid rain", "heavy rain"],
                  "fog": ["small fog", "heavy fog"]}


def candidates(towns: list[str]) -> dict[str, dict]:
    domains = {f"{t}|{w}": {"timeofday": t, "weather": w} for t in TIMEOFDAY for w in WEATHER}
    for t in TIMEOFDAY:  # coarser weather, larger pools
        for group, members in WEATHER_GROUPS.items():
            domains[f"{t}|[{group}]"] = {"timeofday": t, "weather": members}
    for town in towns:  # scene factor at benign daylight conditions
        domains[f"town {town}"] = {"town": town, "timeofday": DAYLIGHT, "weather": BENIGN}
    return domains


def run(index_file: Path, bank_file: Path, output: Path, *, seed: int, per_track: int,
        sample: int, min_crops: int, min_visibility: float, device: str) -> dict:
    rows = pq.read_table(index_file, columns=[
        "sample_id", "video_id", "track_id", "split", "category", "class_id",
        "timeofday", "weather", "town"]).to_pylist()
    bank = np.load(bank_file, mmap_mode="r")
    visible = np.load(bank_file.with_suffix(".visibility.npy"))
    towns = sorted({row["town"] for row in rows})
    report = {"schema_version": 1, "index_sha256": sha256(index_file), "seed": seed,
              "per_track": per_track, "sample": sample, "min_crops": min_crops,
              "min_visibility": min_visibility,
              "encoder": "torchvision resnet18 IMAGENET1K_V1, frozen, 112 px",
              "availability": {}, "pairs": [], "split_half_noise": {}}
    by_split = {split: [i for i, row in enumerate(rows) if row["split"] == split]
                for split in ("train", "validation", "test")}
    pools, labels, videos = {}, {}, {}
    for name, where in candidates(towns).items():
        entry = {}
        for split, members in by_split.items():
            subset = [rows[i] for i in members]
            positions = [members[j] for j in select(
                subset, name=name, split=split, where=where, seed=seed, per_track=per_track,
                max_crops=10**9, visible=visible[members], min_visibility=min_visibility)]
            entry[split] = {"crops": len(positions),
                            "tracks": len({rows[i]["track_id"] for i in positions}),
                            "sequences": len({rows[i]["video_id"] for i in positions}),
                            "classes": dict(Counter(rows[i]["category"] for i in positions))}
            if split == "train" and len(positions) >= min_crops:
                chosen = np.sort(np.array(positions[:sample]))
                pools[name] = bank[chosen]
                labels[name] = np.array([rows[i]["class_id"] for i in chosen])
                videos[name] = np.array([rows[i]["video_id"] for i in chosen])
        report["availability"][name] = entry
    features = {name: resnet_features(np.ascontiguousarray(images), device)
                for name, images in pools.items()}
    rng = np.random.default_rng(seed)
    for name, feats in features.items():
        # Random halves (estimator noise) and sequence-disjoint halves (noise plus
        # between-sequence spread inside a domain: towns, routes, traffic).
        order = torch.as_tensor(rng.permutation(len(feats)), device=feats.device)
        half = len(feats) // 2
        unique = np.unique(videos[name])
        first = np.isin(videos[name], rng.permutation(unique)[: len(unique) // 2])
        mask = torch.as_tensor(first, device=feats.device)
        report["split_half_noise"][name] = {
            "random": rbf_mmd(feats[order[:half]], feats[order[half:]]),
            "by_sequence": rbf_mmd(feats[mask], feats[~mask]),
            "sequences": len(unique), "crops": len(feats)}
    for a, b in itertools.combinations(sorted(features), 2):
        ab, ba = rbf_mmd(features[a], features[b]), rbf_mmd(features[b], features[a])
        report["pairs"].append({"a": a, "b": b, "resnet_mmd_ab": ab, "resnet_mmd_ba": ba,
                                "resnet_mmd": (ab + ba) / 2,
                                "label_tv": label_tv(labels[a], labels[b], len(CATEGORIES))})
    save_json(output, report)
    return report


def summarize(report: dict) -> str:
    lines = []
    cells = {p: v["train"]["crops"] for p, v in report["availability"].items()}
    lines.append("train crops per candidate (per-track cap applied):")
    for name, count in cells.items():
        test = report["availability"][name]["test"]["crops"]
        lines.append(f"  {name:<34s} train {count:>7d}  test {test:>6d}")
    for kind in ("random", "by_sequence"):
        noise = [v[kind] for v in report["split_half_noise"].values()]
        lines.append(f"split-half noise ({kind}): {min(noise):.3f}-{max(noise):.3f}, "
                     f"median {np.median(noise):.3f}")
    kind = lambda name: "town" if name.startswith("town") else "coarse" if "[" in name else "fine"
    for level in ("fine", "coarse"):
        cond = [p for p in report["pairs"] if kind(p["a"]) == level == kind(p["b"])]
        if not cond:
            continue
        values = np.array([p["resnet_mmd"] for p in cond])
        hist, edges = np.histogram(values, bins=np.arange(0, max(0.5, values.max()) + 0.02, 0.02))
        lines.append(f"{level} condition pairs: {len(values)}; MMD {values.min():.3f}-{values.max():.3f}")
        for count, low in zip(hist, edges):
            lines.append(f"  [{low:.2f},{low + 0.02:.2f}) {'#' * int(np.ceil(count / 5))} {count}")
        mid = ((values >= 0.10) & (values < 0.20)).sum()
        lines.append(f"  pairs in [0.10, 0.20): {mid} of {len(values)}  (BDD100K: 2 of 103 in [0.14, 0.20))")
    lookup = {(p["a"], p["b"]): p["resnet_mmd"] for p in report["pairs"]}
    dist = lambda a, b: lookup.get((a, b), lookup.get((b, a), float("nan")))
    ref = "noon|clear"
    lines.append("time-of-day ladder (weather clear), MMD from noon|clear:")
    lines.append("  " + "  ".join(f"{t}: {dist(ref, f'{t}|clear'):.3f}" for t in TIMEOFDAY[1:]))
    lines.append("weather ladder (noon), MMD from noon|clear:")
    lines.append("  " + "  ".join(f"{w}: {dist(ref, f'noon|{w}'):.3f}" for w in WEATHER[1:]))
    lines.append("coarse time-of-day ladder, MMD from noon|[fair]:")
    lines.append("  " + "  ".join(f"{t}: {dist('noon|[fair]', f'{t}|[fair]'):.3f}" for t in TIMEOFDAY[1:]))
    lines.append("coarse weather ladder (noon), MMD from noon|[fair]:")
    lines.append("  " + "  ".join(f"{g}: {dist('noon|[fair]', f'noon|[{g}]'):.3f}"
                                  for g in list(WEATHER_GROUPS)[1:]))
    towns = [p["resnet_mmd"] for p in report["pairs"] if p["a"].startswith("town") and p["b"].startswith("town")]
    if towns:
        lines.append(f"town pairs (benign daylight): {min(towns):.3f}-{max(towns):.3f}, median {np.median(towns):.3f}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True, type=Path)
    parser.add_argument("--bank", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20261013)
    parser.add_argument("--per-track", type=int, default=3)
    parser.add_argument("--sample", type=int, default=3000)
    parser.add_argument("--min-crops", type=int, default=1000)
    parser.add_argument("--min-visibility", type=float, default=0.2)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    report = run(args.index, args.bank, args.output, seed=args.seed, per_track=args.per_track,
                 sample=args.sample, min_crops=args.min_crops,
                 min_visibility=args.min_visibility, device=device)
    text = summarize(report)
    args.output.with_suffix(".txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
