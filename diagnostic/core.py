"""Pure helpers for the fixed-broadcast intervention."""
from __future__ import annotations
import hashlib
import numpy as np
import torch
from torch.func import functional_call, grad
from pilot.core import sample_indices, seed_for, local_updates, mean_state
from robustness.core import mix_states

CONDITIONS = ("stay", "move_unchanged", "noise_high", "label_high",
              "blur_low", "blur_medium", "blur_high")


def validate_config(c):
    if not c["seeds"] or len(set(c["seeds"])) != len(c["seeds"]):
        raise ValueError("Seeds must be nonempty and distinct")
    if not c["conditions"] or len(set(c["conditions"])) != len(c["conditions"]):
        raise ValueError("Conditions must be nonempty and distinct")
    if not set(c["conditions"]) <= set(CONDITIONS) or "stay" not in c["conditions"]:
        raise ValueError("Use supported conditions including the stationary control")
    alphas = c["alphas"]
    if len(set(alphas)) != len(alphas) or not {0., 1.} <= set(alphas):
        raise ValueError("Distinct alphas must include 0 and 1")
    if any(not np.isfinite(a) or not 0 <= a <= 1 for a in alphas):
        raise ValueError("Alphas must be finite and in [0,1]")
    for key in ("rounds", "samples_per_round", "batch_size", "probe_per_class",
                "eval_batch_size", "threads"):
        if not isinstance(c[key], int) or c[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if c["samples_per_round"] % c["batch_size"]:
        raise ValueError("Sample count must be divisible by batch size")
    if c["learning_rate"] <= 0 or not np.isfinite(c["learning_rate"]):
        raise ValueError("Learning rate must be positive and finite")
    if c["device"] not in ("cpu", "cuda"):
        raise ValueError("Use cpu or cuda")


def sampled_schedule(pools, prior, seed, rounds, count, slots):
    # No alpha, model state or branch identifier can enter the sampling key.
    return np.stack([
        np.stack([sample_indices(pools[slot], prior, count,
                    seed_for(seed, "diagnostic", "training", r, slot)) for slot in slots])
        for r in range(1, rounds + 1)])


def resident_step(model, state, xs, ys, batch_size, learning_rate):
    """Only resident tensors enter: the focal model cannot influence the broadcast."""
    states = local_updates(model, [state] * len(xs), xs, ys, batch_size, learning_rate)
    return mean_state(states)


def intervene(model, states, xs, ys, broadcast, alphas, batch_size, learning_rate):
    local = local_updates(model, states, xs, ys, batch_size, learning_rate)
    post = [mix_states(s, broadcast, a) for s, a in zip(local, alphas)]
    return local, post


def interaction(neither, local, mixing, both):
    return both - local - mixing + neither


def paired_effect(retention, destination, local_retention, local_destination):
    return retention - local_retention, destination - local_destination


def state_digest(state):
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        v = value.detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str((tuple(v.shape), v.dtype)).encode())
        h.update(v.numpy().tobytes())
    return h.hexdigest()


def probe_gradient(model, state, xs, ys, prior):
    # Probe samples are balanced by class; weights restore the region's prior.
    weights = xs.new_tensor(prior) * 10
    def loss(p):
        logits = functional_call(model, p, (xs,))
        losses = torch.nn.functional.cross_entropy(logits, ys, reduction="none")
        return (weights[ys] * losses).mean()
    return grad(loss)(state)


def vector_geometry(a, b, tolerance=1e-10):
    dot = sum((a[k].double() * b[k].double()).sum() for k in a)
    an = sum(a[k].double().square().sum() for k in a).sqrt()
    bn = sum(b[k].double().square().sum() for k in b).sqrt()
    valid = float(an) > tolerance and float(bn) > tolerance
    return {"first_norm": float(an), "second_norm": float(bn),
            "cosine": float(dot / (an * bn)) if valid else None,
            "low_norm": not valid}
