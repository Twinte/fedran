"""Model-independent shift descriptors between BDD regional pools.

Computed once from the pools, before any vehicular learning run:
* label_tv: total variation between pool class priors (exact for the pools);
* pooled_rgb_mmd: the pilot's 8x8 pooled-RGB RBF MMD (reference = first pool);
* resnet_mmd: RBF MMD on frozen ImageNet ResNet-18 penultimate features
  (inputs upsampled to 112 px), bandwidth = median within the reference pool.
None of these is trained on the regional data; none uses learning outcomes.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from .config import save_json, sha256


def label_tv(a: np.ndarray, b: np.ndarray, classes: int) -> float:
    pa = np.bincount(a, minlength=classes) / len(a)
    pb = np.bincount(b, minlength=classes) / len(b)
    return float(0.5 * np.abs(pa - pb).sum())


@torch.no_grad()
def rbf_mmd(a: torch.Tensor, b: torch.Tensor) -> float:
    aa = torch.cdist(a, a).square()
    bandwidth = aa[torch.triu(torch.ones_like(aa, dtype=torch.bool), 1)].median().clamp_min(1e-8)
    bb, ab = torch.cdist(b, b).square(), torch.cdist(a, b).square()
    value = (torch.exp(-aa / (2 * bandwidth)).mean() + torch.exp(-bb / (2 * bandwidth)).mean()
             - 2 * torch.exp(-ab / (2 * bandwidth)).mean())
    return float(value.clamp_min(0).sqrt())


def subsample(images: np.ndarray, count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return images[rng.choice(len(images), min(count, len(images)), replace=False)]


@torch.no_grad()
def resnet_features(images: np.ndarray, device: str) -> torch.Tensor:
    from torchvision.models import ResNet18_Weights, resnet18
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).to(device).eval()
    model.fc = torch.nn.Identity()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]
    out = []
    for start in range(0, len(images), 512):
        x = torch.as_tensor(images[start:start + 512], device=device, dtype=torch.float32) / 255
        x = torch.nn.functional.interpolate(x, size=112, mode="bilinear", align_corners=False)
        out.append(model((x - mean) / std))
    return torch.cat(out)


def pairwise(pool_dir: Path, names: list[str], *, sample: int, seed: int,
             device: str, classes: int) -> dict:
    data = {name: np.load(pool_dir / f"{name}.npz") for name in names}
    images = {name: subsample(data[name]["images"], sample, seed) for name in names}
    pooled = {name: torch.nn.functional.adaptive_avg_pool2d(
        torch.as_tensor(images[name], device=device, dtype=torch.float32) / 255, (8, 8)).flatten(1)
        for name in names}
    features = {name: resnet_features(images[name], device) for name in names}
    rows = []
    for a, b in itertools.permutations(names, 2):
        rows.append({"source": a, "destination": b,
                     "label_tv": label_tv(data[a]["labels"], data[b]["labels"], classes),
                     "pooled_rgb_mmd": rbf_mmd(pooled[a], pooled[b]),
                     "resnet_mmd": rbf_mmd(features[a], features[b])})
    # Same-pool split-half reference: estimator noise floor per pool.
    noise = {}
    for name in names:
        half = len(images[name]) // 2
        noise[name] = {"pooled_rgb_mmd": rbf_mmd(pooled[name][:half], pooled[name][half:]),
                       "resnet_mmd": rbf_mmd(features[name][:half], features[name][half:])}
    return {"pairs": rows, "split_half_noise": noise,
            "pool_sha256": {name: sha256(pool_dir / f"{name}.npz") for name in names}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool-dir", required=True, type=Path)
    parser.add_argument("--pools", required=True, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sample", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=20261002)
    parser.add_argument("--classes", type=int, default=10)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    report = {"schema_version": 1, "sample": args.sample, "seed": args.seed,
              "encoder": "torchvision resnet18 IMAGENET1K_V1, frozen, 112 px",
              **pairwise(args.pool_dir, args.pools, sample=args.sample,
                         seed=args.seed, device=device, classes=args.classes)}
    save_json(args.output, report)
    for row in report["pairs"]:
        print(f"{row['source']:>17s} -> {row['destination']:<17s} "
              f"TV={row['label_tv']:.3f}  rgbMMD={row['pooled_rgb_mmd']:.3f}  "
              f"resnetMMD={row['resnet_mmd']:.3f}")
    print("split-half noise:", json.dumps(report["split_half_noise"]))


if __name__ == "__main__":
    main()
