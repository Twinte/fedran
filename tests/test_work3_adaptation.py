"""Work 3 P3: the online detectors replay the offline definitions exactly (open loop)."""

from pathlib import Path

import numpy as np
import pytest

import vehicular.detectors as D
import vehicular.detectors_ctx as C
from vehicular.adaptation import OnlineFedAlert

RUNS = [Path("artifacts/work3/p12bis/t42_S2/runs_p12bis/cDay_rNight/seed4/full_nominal"),
        Path("artifacts/work3/p12bis/t43_nochange/runs_p12bis/cNight_rDay/seed2/full_nominal"),
        Path("artifacts/work3/p12bis/t42_nochange/runs_p12bis/cDay_rNight/seed5/unchanged_full_nominal")]


def online_alarms(log: D.RunLog, tau: float, context: bool) -> dict:
    det = OnlineFedAlert(tau, context=context, rebaseline="at_alarm")
    vr = log.vr
    by_round = {}
    for i in range(len(vr["round"])):
        by_round.setdefault(int(vr["round"][i]), []).append(
            {"vehicle": int(vr["vehicle"][i]), "region": "residential" if vr["region"][i] else "city street",
             "synced_here": bool(vr["synced_here"][i]), "ce_loss": float(vr["ce_loss"][i]),
             "grad_norm": float(vr["grad_norm"][i]), "div_l2": float(vr["div_l2"][i])})
    for r in range(log.rounds):
        det.step(r, by_round.get(r, []))
    return det.alarms


@pytest.mark.parametrize("run", RUNS, ids=lambda p: p.parts[3] + "/" + p.parts[5])
@pytest.mark.parametrize("tau", [0.10, 0.58, 0.68])
def test_online_matches_offline(run, tau):
    if not run.is_dir():
        pytest.skip("P1/P2-bis logs not present")
    log = D.RunLog(run)
    assert online_alarms(log, tau, context=False) == D.d1_alarms(log, D.d1_fedalert(log), tau)
    assert online_alarms(log, tau, context=True) == C.d1c_alarms(log, C.d1c_prepare(log), tau)


@pytest.mark.parametrize("run", RUNS, ids=lambda p: p.parts[3] + "/" + p.parts[5])
@pytest.mark.parametrize("lam", [0.01, 0.5, 19.987])
def test_online_page_hinkley_matches_offline(run, lam):
    from vehicular.adaptation import OnlinePageHinkley
    if not run.is_dir():
        pytest.skip("P1/P2-bis logs not present")
    log = D.RunLog(run)
    loss = D.d2_rsu_ph(log)
    det = OnlinePageHinkley(lam, rebaseline="at_alarm")
    for r in range(log.rounds):
        det.step(r, {g: float(loss[g][r]) for g in D.REGIONS if not np.isnan(loss[g][r])})
    assert det.alarms == {g: D.ph_alarms(loss[g], lam) for g in D.REGIONS}


def test_flash_server_matches_algorithm():
    import torch
    from vehicular.adaptation import FlashServer
    rng = np.random.default_rng(0)
    eta, b1, b2, tau = 0.01, 0.9, 0.99, 1e-3
    w = rng.normal(size=50)
    srv = FlashServer(eta, b1, b2, tau)
    state = {"p": torch.tensor(w)}
    m, v, d = np.zeros(50), np.full(50, tau ** 2), np.zeros(50)
    for step in range(6):
        delta = rng.normal(scale=10 ** -(2 + step % 3), size=50)
        state = srv.step(state, {"p": state["p"] + torch.tensor(delta)})
        v_prev = v
        m = b1 * m + (1 - b1) * delta
        v = b2 * v_prev + (1 - b2) * delta ** 2
        b3 = v_prev ** 2 / ((delta ** 2 - v) ** 2 + v_prev ** 2 + 1e-30)
        d = b3 * d + (1 - b3) * (delta ** 2 - v)
        w = w + eta * m / np.maximum(np.sqrt(v) - d + tau, tau)
        assert np.allclose(state["p"].numpy(), w, rtol=1e-10, atol=1e-12)


def test_flash_local_early_stopping_limits():
    import torch
    from pilot.core import SmallCNN, clone_state, local_updates
    from vehicular.adaptation import flash_local
    torch.manual_seed(0)
    model = SmallCNN()
    states = [clone_state({k: v.detach() for k, v in SmallCNN().state_dict().items()}) for _ in range(3)]
    xs, ys = torch.randn(3, 8, 3, 32, 32), torch.randint(0, 10, (3, 8))
    once = local_updates(model, states, xs, ys, 8, 0.03)
    stop = flash_local(model, states, xs, ys, 8, 0.03, 5, gamma=1e9)      # nobody improves by 1e9: one pass
    full = flash_local(model, states, xs, ys, 8, 0.03, 3, gamma=-1e9)     # always continue: three passes
    ref = once
    for _ in range(2):
        ref = local_updates(model, ref, xs, ys, 8, 0.03)
    for a, b in zip(stop, once):
        assert all(torch.equal(a[k], b[k]) for k in a)
    for a, b in zip(full, ref):
        assert all(torch.allclose(a[k], b[k]) for k in a)
