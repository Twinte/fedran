"""Persistent personal models and weighted regional consensus."""

from __future__ import annotations

from collections.abc import Mapping

import torch

from pilot.core import SmallCNN, clone_state


State = dict[str, torch.Tensor]


def initial_state(seed: int) -> State:
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        model = SmallCNN()
    return clone_state(model.state_dict(), device="cpu")


def payload_bytes(state: Mapping[str, torch.Tensor]) -> int:
    return sum(value.numel() * value.element_size() for value in state.values())


def mix_personal(local: State, regional: State, alpha: float) -> State:
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0,1]")
    if local.keys() != regional.keys():
        raise ValueError("Model states have different keys")
    if alpha == 0:
        return clone_state(local)
    if alpha == 1:
        return clone_state(regional)
    return {key: ((1 - alpha) * value + alpha * regional[key]).detach().clone()
            for key, value in local.items()}


def aggregate(updates: list[tuple[State, int]], previous: State) -> State:
    """Only positive fresh-observation weights contribute to consensus."""
    if not updates:
        return clone_state(previous)
    if any(weight <= 0 for _, weight in updates):
        raise ValueError("Aggregate weight must be positive")
    total = sum(weight for _, weight in updates)
    keys = previous.keys()
    if any(state.keys() != keys for state, _ in updates):
        raise ValueError("Model states have different keys")
    return {key: sum((state[key].to(torch.float64) * (weight / total)
                      for state, weight in updates),
                     torch.zeros_like(previous[key], dtype=torch.float64))
            .to(previous[key].dtype).detach().clone()
            for key in keys}


def train_examples(state: State, images, labels, sample_ids: list[int],
                   *, learning_rate: float, batch_size: int = 8) -> State:
    if not sample_ids:
        return clone_state(state)
    model = SmallCNN().cpu()
    model.load_state_dict(state)
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    for start in range(0, len(sample_ids), batch_size):
        ids = sample_ids[start:start + batch_size]
        x = torch.as_tensor(images[ids].copy(), dtype=torch.float32) / 255.0
        y = torch.as_tensor(labels[ids].copy(), dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(model(x), y)
        loss.backward()
        optimizer.step()
    return clone_state(model.state_dict(), device="cpu")
