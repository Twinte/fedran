"""Condition construction and independently auditable sampling."""
from __future__ import annotations
import numpy as np
import torch
from pilot.core import fixed_test_indices, image_domains, sample_indices, seed_for
from robustness.core import gaussian_blur
from robustness.run import new_test_indices

FAMILIES = ("noise", "blur", "label")


def conditions(levels):
    rows = [{"name": "stay", "family": "control", "amount": 0.},
            {"name": "move_unchanged", "family": "control", "amount": 0.}]
    for family in FAMILIES:
        rows.extend({"name": f"{family}_{value:g}", "family": family, "amount": float(value)}
                    for value in levels[family])
    return rows


def prior(condition, target):
    q = np.full(10, .1)
    return (1-condition["amount"])*q + condition["amount"]*np.asarray(target) if condition["family"]=="label" else q


def transform(images, clean, condition, seed, split, device):
    if condition["family"] == "noise":
        return image_domains(images, condition["amount"], seed_for(seed,"prediction_noise",split), device)[1]
    if condition["family"] == "blur":
        return gaussian_blur(clean, condition["amount"])
    return clean


def schedule(pools, q, seed, rounds, count, slots, phase):
    return np.stack([np.stack([sample_indices(pools[slot], q, count,
        seed_for(seed, "prediction_training", phase, r, slot)) for slot in slots])
        for r in range(rounds)])


def archive_from_encounters(encounters, capacity, seed):
    """Return observation IDs, stream positions and every reservoir decision."""
    stream = np.asarray(encounters).reshape(-1)
    rng = np.random.default_rng(seed_for(seed, "source_archive"))
    positions, decisions = [], np.full(len(stream), -1, dtype=np.int64)
    for position in range(len(stream)):
        if position < capacity:
            positions.append(position)
            decisions[position] = position
        else:
            slot = int(rng.integers(position+1))
            if slot < capacity:
                positions[slot] = position
                decisions[position] = slot
    positions = np.asarray(positions, dtype=np.int64)
    return stream[positions], positions, decisions


def evaluation_indices(labels, per_class, selection_seed):
    old = np.union1d(fixed_test_indices(labels,100), new_test_indices(labels,100))
    rng=np.random.default_rng(selection_seed)
    return np.concatenate([rng.choice(np.setdiff1d(np.flatnonzero(labels==k),old),
                                       per_class,replace=False) for k in range(10)])


def validate_config(c):
    for key in ("warmup_rounds","rounds","samples_per_round","batch_size","archive_capacity",
                "validation_per_class","evaluation_per_class","eval_batch_size","threads"):
        if not isinstance(c[key],int) or isinstance(c[key],bool) or c[key]<1:
            raise ValueError(f"{key} must be a positive integer")
    if c["clients_per_region"]!=10 or c["samples_per_round"]%c["batch_size"]:
        raise ValueError("Require ten slots and whole minibatches")
    seeds=c["development_seeds"]
    if len(set(seeds))!=len(seeds) or len(seeds)<4 or set(seeds)&{11,22,33,44,55,66}:
        raise ValueError("Need at least four distinct new development seeds")
    if set(seeds)&set(range(c["evaluation_seed_start"], c["evaluation_seed_start"]+c["precision"]["max_seeds"])):
        raise ValueError("Development and evaluation seeds overlap")
    if len(set(c["alphas"]))!=len(c["alphas"]) or not {0,1}<=set(c["alphas"]):
        raise ValueError("Distinct alphas must include 0 and 1")
    if any(not np.isfinite(a) or a<0 or a>1 for a in c["alphas"]):
        raise ValueError("Invalid incorporation strength")
    if not c["horizons"] or max(c["horizons"])>c["rounds"] or min(c["horizons"])<1:
        raise ValueError("Horizons must be within the training stream")
    if len(set(c["horizons"]))!=len(c["horizons"]):
        raise ValueError("Duplicate horizons")
    for phase in ("development_levels","evaluation_levels"):
        for family in FAMILIES:
            values=c[phase][family]
            if not values or len(set(values))!=len(values) or any(not np.isfinite(v) or v<=0 for v in values):
                raise ValueError("Invalid condition levels")
            if family=="label" and max(values)>1:
                raise ValueError("Label mixture must be at most one")
    if any(set(c["development_levels"][f]) & set(c["evaluation_levels"][f]) for f in FAMILIES):
        raise ValueError("Evaluation severities must be unseen")
    q=np.asarray(c["label_target"])
    if q.shape!=(10,) or (q<=0).any() or not np.isclose(q.sum(),1):
        raise ValueError("Invalid label prior")
    if c["models"]!=["P0","P1","P2","P3","SPOT"]:
        raise ValueError("Keep the declared model comparison set")
    if any(v<=0 or not np.isfinite(v) for v in c["ridge_penalties"]):
        raise ValueError("Ridge penalties must be positive")
    for key in ("learning_rate","warmup_learning_rate"):
        if c[key]<=0 or not np.isfinite(c[key]):
            raise ValueError("Learning rates must be positive")
    p=c["precision"]
    if not 2<=p["min_seeds"]<=p["max_seeds"] or p["half_width_pp"]<=0 or p["sd_multiplier"]<1:
        raise ValueError("Invalid precision rule")
    if c["device"] not in ("cuda","cpu"):
        raise ValueError("Use cpu or cuda")
