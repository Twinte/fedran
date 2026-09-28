import json
from pathlib import Path
import numpy as np
import pytest
import torch
from pilot.core import clone_state, local_updates
from diagnostic.core import (validate_config, sampled_schedule, resident_step,
    intervene, interaction, paired_effect, state_digest, vector_geometry, probe_gradient)
from diagnostic.run import checked_complete, mark_complete, validate_checkpoint

ROOT = Path(__file__).resolve().parents[1]


def tiny_model():
    torch.manual_seed(123)
    model = torch.nn.Linear(3, 10)
    return model, clone_state(dict(model.named_parameters()))


def test_configuration_rejects_missing_controls_and_invalid_doses():
    c = json.loads((ROOT / "diagnostic_config.json").read_text())
    validate_config(c)
    for update in ({"alphas": [0, .3]}, {"alphas": [0, 1, 2]},
                   {"conditions": ["noise_high"]}, {"seeds": [44, 44]},
                   {"batch_size": 31}, {"rounds": 0}):
        with pytest.raises(ValueError):
            validate_config({**c, **update})


def test_resident_and_focal_sampling_are_repeatable_and_disjoint():
    pools = [[np.arange(slot*1000 + cls*100, slot*1000 + cls*100+20)
              for cls in range(10)] for slot in range(10)]
    resident = sampled_schedule(pools, np.full(10, .1), 44, 3, 20, range(1, 10))
    focal = sampled_schedule(pools, np.full(10, .1), 44, 3, 20, [0])
    np.testing.assert_array_equal(focal, sampled_schedule(pools, np.full(10, .1), 44, 3, 20, [0]))
    assert not set(resident.ravel()) & set(focal.ravel())
    assert not np.array_equal(focal[0], focal[1])


def test_intervention_endpoints_local_reference_and_no_broadcast_mutation():
    model, source = tiny_model()
    broadcast = {k: v + .5 for k, v in source.items()}
    before = state_digest(broadcast)
    x, y = torch.randn(6, 3), torch.arange(6)
    local, post = intervene(model, [source]*3, torch.stack([x]*3), torch.stack([y]*3),
                           broadcast, [0, .3, 1], 2, .01)
    reference = local_updates(model, [source], x[None], y[None], 2, .01)[0]
    for k in source:
        torch.testing.assert_close(post[0][k], reference[k])
        assert torch.equal(post[0][k], local[0][k])
        assert torch.equal(post[2][k], broadcast[k])
        torch.testing.assert_close(post[1][k], .7*local[1][k]+.3*broadcast[k])
    assert state_digest(broadcast) == before
    # A changed focal state cannot change the resident stream.
    rx, ry = torch.randn(9, 6, 3), torch.arange(6).repeat(9, 1)
    expected = resident_step(model, source, rx, ry, 2, .01)
    altered = {k: v-2 for k, v in source.items()}
    intervene(model, [altered], x[None], y[None], broadcast, [1], 2, .01)
    actual = resident_step(model, source, rx, ry, 2, .01)
    for k in source:
        assert torch.equal(actual[k], expected[k])


def test_contrast_signs_and_interaction_have_independent_expected_values():
    assert paired_effect(8, 60, 3, 58) == (5, 2)
    assert paired_effect(-2, 50, 1, 54) == (-3, -4)
    assert interaction(1, 2, 3, 5) == 1
    assert interaction(1, 2, 1, 2) == 0


def test_probe_gradient_respects_label_prior_and_low_norm_flag():
    model, state = tiny_model()
    x, y = torch.randn(10, 3), torch.arange(10)
    uniform = probe_gradient(model, state, x, y, np.full(10, .1))
    q = np.zeros(10); q[0] = 1
    weighted = probe_gradient(model, state, x, y, q)
    assert any(not torch.allclose(uniform[k], weighted[k]) for k in state)
    zero = {k: torch.zeros_like(v) for k, v in state.items()}
    geometry = vector_geometry(zero, weighted)
    assert geometry["low_norm"] and geometry["cosine"] is None
    assert vector_geometry(weighted, weighted)["cosine"] == pytest.approx(1)


def test_resume_rejects_tampered_completed_artifacts(tmp_path):
    (tmp_path / "data.txt").write_text("original")
    mark_complete(tmp_path, ["data.txt"])
    assert checked_complete(tmp_path)
    (tmp_path / "data.txt").write_text("changed")
    with pytest.raises(RuntimeError, match="changed"):
        checked_complete(tmp_path)


def test_checkpoint_validation_rejects_silent_partial_loading():
    model, state = tiny_model()
    validate_checkpoint(model, state)
    with pytest.raises(ValueError, match="names"):
        validate_checkpoint(model, {"weight": state["weight"]})
    bad = clone_state(state)
    bad["bias"][0] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite"):
        validate_checkpoint(model, bad)
