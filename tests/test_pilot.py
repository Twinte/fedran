import numpy as np
import torch

from pilot.core import (SmallCNN, aggregate_regions, class_pools, clone_state,
                        destination_prior, local_updates, regions_at, sample_indices,
                        split_train)
from pilot.analyze import first_recovery


def test_vectorized_clients_match_independent_sgd():
    torch.set_num_threads(2)
    torch.manual_seed(7)
    model = SmallCNN()
    states = [clone_state(dict(model.named_parameters())) for _ in range(2)]
    # Include different starting states, as at a region crossing.
    states[1] = {k: v + .01 for k, v in states[1].items()}
    x = torch.randn(2, 4, 3, 32, 32)
    y = torch.randint(10, (2, 4))
    actual = local_updates(model, states, x, y, 2, .01)
    for i in range(2):
        reference = SmallCNN()
        reference.load_state_dict(states[i])
        optimizer = torch.optim.SGD(reference.parameters(), lr=.01)
        for j in range(0, 4, 2):
            optimizer.zero_grad()
            torch.nn.functional.cross_entropy(reference(x[i, j:j+2]), y[i, j:j+2]).backward()
            optimizer.step()
        for name, value in reference.named_parameters():
            torch.testing.assert_close(actual[i][name], value, atol=2e-6, rtol=2e-5)


def test_swap_preserves_counts_and_aggregation_follows_destination():
    regions = regions_at(2, "destination")
    assert regions.tolist() == [1, 0, 0, 1]
    states = [{"w": torch.tensor([float(i)])} for i in [0, 2, 4, 10]]
    averaged = aggregate_regions(states, regions)
    assert [s["w"].item() for s in averaged] == [5, 3, 3, 5]
    assert regions_at(2, "return").tolist() == [0, 0, 1, 1]


def test_train_validation_and_client_partitions_are_disjoint():
    labels = np.repeat(np.arange(10), 30)
    train, validation = split_train(labels, 5, 11)
    assert not set(train) & set(validation)
    pools = class_pools(labels, train, 5, 11)
    flattened = [np.concatenate(p) for p in pools]
    assert len(set(np.concatenate(flattened))) == len(train)
    sampled = sample_indices(pools[0], np.full(10, .1), 200, 31)
    assert set(sampled).issubset(set(flattened[0]))
    np.testing.assert_array_equal(sampled, sample_indices(pools[0], np.full(10, .1), 200, 31))


def test_label_severity_is_exact_and_no_support_disappears():
    config = {"label_target": [.18]*5 + [.02]*5}
    for amount in [0, .25, .5, 1]:
        q = destination_prior({"family": "label", "amount": amount}, config)
        assert np.isclose(.5 * np.abs(q-.1).sum(), amount * .4)
        assert np.all(q > 0)


def test_recovery_requires_sustained_threshold_and_is_censored():
    assert first_recovery([.5, .8, .5, .79, .8, .81], .8, .02, 3) == 3
    assert first_recovery([.5, .8, .5, .79], .8, .02, 3) is None
