"""Explicit distributions, schedules and stateless SGD for a controlled pilot."""
from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.func import functional_call, grad, vmap


def seed_for(*parts):
    return int.from_bytes(hashlib.sha256(repr(parts).encode()).digest()[:4], "little")


def conditions(config):
    return ([{"name": "stay", "family": "control", "level": "unchanged", "amount": 0.0},
             {"name": "move_unchanged", "family": "control", "level": "unchanged", "amount": 0.0}]
            + [{"name": f"{family}_{level}", "family": family, "level": level, "amount": value}
               for family, key in [("noise", "noise_std"), ("label", "label_mix")]
               for level, value in config[key].items()])


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        incoming = 3
        for outgoing in (16, 32, 64):
            layers += [nn.Conv2d(incoming, outgoing, 3, padding=1),
                       nn.GroupNorm(4, outgoing), nn.ReLU(), nn.MaxPool2d(2)]
            incoming = outgoing
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * 4 * 4, 128),
                                  nn.ReLU(), nn.Linear(128, 10))

    def forward(self, x):
        return self.head(self.features(x))


def load_cifar(directory):
    directory = Path(directory)
    arrays, labels, checksums = [], [], {}
    for name in [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]:
        path = directory / name
        raw = path.read_bytes()
        checksums[name] = hashlib.sha256(raw).hexdigest()
        # These are existing, trusted local CIFAR distribution files.
        item = pickle.loads(raw, encoding="bytes")
        arrays.append(item[b"data"].reshape(-1, 3, 32, 32))
        labels.append(np.asarray(item[b"labels"], dtype=np.int64))
    return (np.concatenate(arrays[:5]), np.concatenate(labels[:5]),
            arrays[5], labels[5], checksums)


def split_train(labels, validation_per_class, seed):
    rng = np.random.default_rng(seed_for(seed, "train_validation_split"))
    training, validation = [], []
    for cls in range(10):
        indices = rng.permutation(np.flatnonzero(labels == cls))
        if len(indices) <= validation_per_class:
            raise ValueError("Not enough training examples per class")
        validation.extend(indices[:validation_per_class])
        training.extend(indices[validation_per_class:])
    return np.asarray(training), np.asarray(validation)


def fixed_test_indices(labels, per_class):
    rng = np.random.default_rng(73193)
    return np.concatenate([rng.choice(np.flatnonzero(labels == cls), per_class, replace=False)
                           for cls in range(10)])


def class_pools(labels, allowed, clients, seed):
    """Disjoint within a region; the same partition is used in both regions.

    Regions represent alternative distributions over the same training population.
    Train identities can recur across regions, but never enter validation or test.
    """
    rng = np.random.default_rng(seed_for(seed, "client_partition"))
    pools = [[] for _ in range(clients)]
    for cls in range(10):
        indices = rng.permutation(allowed[labels[allowed] == cls])
        for client, chunk in enumerate(np.array_split(indices, clients)):
            if not len(chunk):
                raise ValueError("Each client needs examples of every class")
            pools[client].append(chunk)
    return pools


def destination_prior(condition, config):
    q = np.full(10, 0.1)
    if condition["family"] == "label":
        q = (1 - condition["amount"]) * q + condition["amount"] * np.array(config["label_target"])
    return q


def sample_indices(pools, prior, count, seed):
    rng = np.random.default_rng(seed)
    classes = np.searchsorted(np.cumsum(prior), rng.random(count), side="right").clip(0, 9)
    result = np.empty(count, dtype=np.int64)
    # Matched uniform class draws and within-class draws across branches.
    for cls in range(10):
        mask = classes == cls
        result[mask] = rng.choice(pools[cls], int(mask.sum()), replace=True)
    return result


def regions_at(clients_per_region, phase, move=True):
    result = np.repeat([0, 1], clients_per_region)
    if phase == "destination" and move:
        result[0], result[clients_per_region] = 1, 0
    return result


def normalise(images):
    mean = images.new_tensor([0.4914, 0.4822, 0.4465])[None, :, None, None]
    std = images.new_tensor([0.2470, 0.2435, 0.2616])[None, :, None, None]
    return (images - mean) / std


def image_domains(images, noise_std, seed, device):
    clean = torch.as_tensor(images, device=device, dtype=torch.float32) / 255
    if noise_std == 0:
        result = normalise(clean)
        return result, result
    generator = torch.Generator(device=device).manual_seed(seed)
    noisy = (clean + noise_std * torch.randn(clean.shape, device=device, generator=generator)).clamp(0, 1)
    return normalise(clean), normalise(noisy)


def clone_state(state, device=None):
    return {key: value.detach().clone().to(device or value.device) for key, value in state.items()}


def stack_states(states):
    return {key: torch.stack([state[key] for state in states]) for key in states[0]}


def unstack_states(state):
    return [{key: value[i].detach() for key, value in state.items()}
            for i in range(len(next(iter(state.values()))))]


def mean_state(states):
    return {key: torch.stack([state[key] for state in states]).mean(0) for key in states[0]}


def local_updates(model, states, xs, ys, batch_size, learning_rate, logit_bias=None):
    """Vectorized independent clients, exactly ordinary SGD with no momentum.

    No persistent optimizer state, dropout or BatchNorm buffers are hidden in a
    region crossing. Each client takes the same number of minibatch updates.
    `logit_bias` (log class prior) gives the logit-adjusted loss; prediction
    still uses the raw logits.
    """
    params = stack_states(states)

    def loss(p, x, y):
        logits = functional_call(model, p, (x,))
        if logit_bias is not None:
            logits = logits + logit_bias
        return nn.functional.cross_entropy(logits, y)

    gradient = vmap(grad(loss), in_dims=(0, 0, 0))
    for start in range(0, xs.shape[1], batch_size):
        gradients = gradient(params, xs[:, start:start + batch_size], ys[:, start:start + batch_size])
        params = {key: (value - learning_rate * gradients[key]).detach() for key, value in params.items()}
    return unstack_states(params)


def aggregate_regions(states, regions, slots=None):
    # Keep summation order fixed for the matched unchanged-region control.
    regional = {}
    for r in sorted(set(regions)):
        indices = [i for i, region in enumerate(regions) if region == r]
        if slots is not None:
            indices.sort(key=lambda i: slots[i])
        regional[r] = mean_state([states[i] for i in indices])
    return [regional[int(region)] for region in regions]


@torch.no_grad()
def evaluate(model, state, xs, ys, prior, batch_size):
    correct = torch.zeros(10, device=xs.device)
    losses = torch.zeros_like(correct)
    count = torch.zeros_like(correct)
    for start in range(0, len(ys), batch_size):
        y = ys[start:start + batch_size]
        logits = functional_call(model, state, (xs[start:start + batch_size],))
        loss = nn.functional.cross_entropy(logits, y, reduction="none")
        correct.scatter_add_(0, y, (logits.argmax(1) == y).float())
        losses.scatter_add_(0, y, loss)
        count.scatter_add_(0, y, torch.ones_like(loss))
    q = xs.new_tensor(prior)
    return {"accuracy": float((q * correct / count).sum()),
            "loss": float((q * losses / count).sum()),
            "macro_accuracy": float((correct / count).mean())}


@torch.no_grad()
def pooled_mmd(clean, noisy):
    """Biased empirical RBF MMD on fixed 8x8 RGB averages, not learned features.

    Bandwidth is the clean calibration median and is unchanged by severity.
    This is an appearance proxy, not exact TV or a universal drift scale.
    """
    a = nn.functional.adaptive_avg_pool2d(clean, (8, 8)).flatten(1)
    b = nn.functional.adaptive_avg_pool2d(noisy, (8, 8)).flatten(1)
    aa = torch.cdist(a, a).square()
    bandwidth = aa[torch.triu(torch.ones_like(aa, dtype=torch.bool), diagonal=1)].median().clamp_min(1e-8)
    bb = torch.cdist(b, b).square()
    ab = torch.cdist(a, b).square()
    mmd2 = (torch.exp(-aa / (2 * bandwidth)).mean()
            + torch.exp(-bb / (2 * bandwidth)).mean()
            - 2 * torch.exp(-ab / (2 * bandwidth)).mean())
    return {"pooled_rgb_mmd": float(mmd2.clamp_min(0).sqrt()),
            "rbf_bandwidth_squared": float(bandwidth)}
