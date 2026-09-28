from __future__ import annotations

import math
import numpy as np
import torch
from torch.nn import functional as F

from pilot.core import seed_for


def regional_indices(labels, training, seed):
    rng = np.random.default_rng(seed_for(seed, "regional_halves"))
    first, second = [], []
    for cls in range(10):
        indices = rng.permutation(training[labels[training] == cls])
        n = len(indices) // 2
        first.extend(indices[:n])
        second.extend(indices[n:2*n])
    return np.asarray(first), np.asarray(second)


@torch.no_grad()
def gaussian_blur(images, sigma, chunk=512):
    if sigma == 0:
        return images
    if sigma < 0:
        raise ValueError("sigma must be nonnegative")
    radius = math.ceil(3 * sigma)
    x = torch.arange(-radius, radius + 1, device=images.device, dtype=images.dtype)
    kernel = torch.exp(-x.square() / (2*sigma*sigma))
    kernel /= kernel.sum()
    horizontal = kernel.view(1, 1, 1, -1).repeat(3, 1, 1, 1)
    vertical = kernel.view(1, 1, -1, 1).repeat(3, 1, 1, 1)
    result = torch.empty_like(images)
    for start in range(0, len(images), chunk):
        batch = images[start:start+chunk]
        batch = F.conv2d(F.pad(batch, (radius, radius, 0, 0), mode="reflect"), horizontal, groups=3)
        result[start:start+chunk] = F.conv2d(F.pad(batch, (0, 0, radius, radius), mode="reflect"), vertical, groups=3)
    return result


class Reservoir:
    """Uniform reservoir of actually observed (image ID, originating region) pairs."""
    def __init__(self, capacity, seed):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.items = []
        self.seen = 0

    def observe(self, ids, region):
        for index in ids:
            self.seen += 1
            item = (int(index), int(region))
            if len(self.items) < self.capacity:
                self.items.append(item)
            else:
                slot = int(self.rng.integers(self.seen))
                if slot < self.capacity:
                    self.items[slot] = item


def combine_visits(visits, capacity, seed):
    """Equal shares of a fixed total budget for completed visits, not unlimited replay."""
    rng = np.random.default_rng(seed)
    result = []
    for i, visit in enumerate(visits):
        quota = capacity // len(visits) + (i < capacity % len(visits))
        chosen = rng.choice(len(visit), min(quota, len(visit)), replace=False)
        result.extend([visit[j] for j in chosen])
    return result


def mix_coefficient(mode, round_number, moved, config):
    if mode == "local":
        return 0.0
    if mode == "regional":
        return 1.0
    if mode.startswith("adaptive"):
        dwell = round_number if moved else config["warmup_rounds"] + round_number
        return min(config["mixing_cap"], dwell / config["mixing_horizon"])
    return config["mixing_cap"]


def mix_states(local, regional, coefficient):
    if not 0 <= coefficient <= 1:
        raise ValueError("Mixing coefficient must be in [0,1]")
    return {k: ((1-coefficient)*v + coefficient*regional[k]).detach() for k,v in local.items()}


def select_learning_rate(rows, rates, seeds):
    """Uses only stationary validation loss; rejects missing calibration replicates."""
    scored = []
    for rate in rates:
        selected = [r for r in rows if r["condition"] == "stay" and r["split"] == "validation"
                    and float(r["learning_rate"]) == rate]
        expected = {(seed, mode) for seed in seeds for mode in ["local", "regional"]}
        if {(int(r["seed"]),r["mode"]) for r in selected} != expected or len(selected) != len(expected):
            raise ValueError("Calibration must contain exactly one stationary result per seed and mode")
        scored.append({"learning_rate": rate, "stationary_validation_loss": float(np.mean(
            [float(r["selection_loss"]) for r in selected]))})
    best = min(scored, key=lambda r: (r["stationary_validation_loss"], r["learning_rate"]))
    return {"selected_learning_rate": best["learning_rate"], "scores": scored}
