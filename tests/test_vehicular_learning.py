import torch

from vehicular.learning import aggregate, mix_personal


def test_weighted_aggregation_and_alpha_endpoints():
    a = {"w": torch.tensor([1.0])}
    b = {"w": torch.tensor([5.0])}
    average = aggregate([(a, 1), (b, 3)], a)
    assert average["w"].item() == 4.0
    assert mix_personal(a, b, 0)["w"].item() == 1.0
    assert mix_personal(a, b, 1)["w"].item() == 5.0
    assert mix_personal(a, b, 0.25)["w"].item() == 2.0
    assert aggregate([], a)["w"].item() == 1.0
