from pathlib import Path

import numpy as np
import torch

from vehicular.main_run import draw_batch, train_warm, warm_cache
from vehicular.readiness import _components, supported_macro


def _pool(n=64):
    g = torch.Generator().manual_seed(0)
    return {"x": torch.randn(n, 3, 32, 32, generator=g), "y": torch.arange(n) % 10, "size": n}


def test_uniform_draw_matches_original_call():
    a, b = np.random.default_rng(5), np.random.default_rng(5)
    assert (draw_batch(a, _pool(), 8, "uniform") == b.choice(64, 8, replace=False)).all()


def test_sqrt_sampler_favours_rare_classes_less_than_balanced():
    pool = _pool(110)
    pool["y"] = torch.tensor([0] * 100 + [1] * 10)
    draws = draw_batch(np.random.default_rng(0), pool, 20000, "sqrt")
    share = (pool["y"][torch.as_tensor(draws)] == 1).float().mean().item()
    expected = np.sqrt(10) / (np.sqrt(10) + np.sqrt(100))          # 0.24, between 0.09 and 0.5
    assert abs(share - expected) < 0.02


def test_checkpoint_equals_shorter_run():
    pool, seen = _pool(), {}
    train_warm(3, pool, steps=4, batch=8, lr=0.1, device="cpu", checkpoints={2},
               on_checkpoint=lambda step, state: seen.update({k: v.clone() for k, v in state.items()}))
    short = train_warm(3, pool, steps=2, batch=8, lr=0.1, device="cpu")
    assert all(torch.equal(seen[k], short[k]) for k in short)


def test_warm_cache_depends_on_hyperparameters():
    base = {"steps": 3000, "batch_size": 64, "learning_rate": 0.03}
    root = Path("r")
    assert warm_cache(root, "d", 1, base) == warm_cache(root, "d", 1, dict(base, sampler="uniform"))
    assert warm_cache(root, "d", 1, base) != warm_cache(root, "d", 1, dict(base, learning_rate=0.1))
    assert warm_cache(root, "d", 1, base) != warm_cache(root, "d", 2, base)


def test_logit_adjusted_local_update():
    from pilot.core import SmallCNN, local_updates
    torch.manual_seed(0)
    model = SmallCNN()
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    pool = _pool(16)
    xs, ys = pool["x"][None, :8], pool["y"][None, :8]
    plain = local_updates(model, [state], xs, ys, 8, 0.1)[0]
    zero = local_updates(model, [state], xs, ys, 8, 0.1, logit_bias=torch.zeros(10))[0]
    skew = local_updates(model, [state], xs, ys, 8, 0.1, logit_bias=torch.linspace(-3, 0, 10))[0]
    assert all(torch.allclose(plain[k], zero[k]) for k in plain)
    assert any(not torch.allclose(plain[k], skew[k]) for k in plain)


def test_prior_logit_bias_is_log_distribution(tmp_path):
    from vehicular.main_run import prior_logit_bias
    np.savez(tmp_path / "a_train.npz", labels=np.array([2, 2, 2, 0]))
    np.savez(tmp_path / "b_train.npz", labels=np.array([2, 9]))
    bias = prior_logit_bias(tmp_path, {"a", "b"}, "cpu")
    assert abs(float(bias.exp().sum()) - 1) < 1e-6
    assert int(bias.argmax()) == 2


def test_default_warm_init_is_unchanged_and_shared_is_common():
    from vehicular.main_run import warm_seed
    from vehicular.schedule import keyed_seed
    base = {"steps": 3000, "batch_size": 64, "learning_rate": 0.03, "sampler": "sqrt"}
    assert warm_seed(1, "city_day", base) == keyed_seed(1, "warm", "city_day") % 2**31
    shared = dict(base, init="shared")
    assert warm_seed(1, "city_day", shared) == warm_seed(1, "res_night", shared)
    assert warm_cache(Path("r"), "d", 1, base) == warm_cache(Path("r"), "d", 1, dict(base, init="per_domain"))
    assert warm_cache(Path("r"), "d", 1, base) != warm_cache(Path("r"), "d", 1, shared)


def test_supported_macro_uses_declared_classes_only():
    result = {"class_correct": [1, 0, 50, 0], "class_count": [2, 1, 100, 0]}
    assert supported_macro(result, [0, 2]) == 0.5


def test_components_recover_seed_and_interaction_sd():
    rng = np.random.default_rng(0)
    values = {}
    for a in range(30):
        for t in range(3):
            cell = rng.normal(0, 2.0) + a + t                      # interaction sd 2 + main effects
            values[(a, t)] = list(cell + rng.normal(0, 1.0, 8))    # seed sd 1
    comp = _components(values)
    assert abs(comp["sd_training_seed"] - 1.0) < 0.15
    assert abs(comp["sd_assignment_x_traffic"] - 2.0) < 0.5
