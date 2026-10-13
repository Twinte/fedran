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


def online_alarms(log: D.RunLog, tau: float, context: bool, min_reporters: int = 0) -> dict:
    det = OnlineFedAlert(tau, context=context, rebaseline="at_alarm", min_reporters=min_reporters)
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


@pytest.mark.parametrize("lam", [2.0, 3.0, 6.0])
def test_online_ddm_matches_offline(lam):
    from vehicular.adaptation import OnlineDDM
    rng = np.random.default_rng(1)
    regions = ("D0", "D1")
    rows_by_round, series = {}, {g: (np.zeros(500), np.zeros(500)) for g in regions}
    for r in range(500):
        rows = []
        for k, g in enumerate(regions):
            p = 0.25 if r < 300 + 50 * k else 0.45                 # a real change at round 300 / 350
            for v in range(rng.integers(0, 6)):
                n = int(rng.integers(1, 9))
                e = int(rng.binomial(n, p))
                rows.append({"vehicle": 10 * k + v, "region": g, "errors": e, "n": n})
                series[g][0][r] += e
                series[g][1][r] += n
        rows_by_round[r] = rows
    det = OnlineDDM(lam, rebaseline="at_alarm", regions=regions)
    for r in range(500):
        det.step(r, rows_by_round[r])
    assert det.alarms == {g: D.ddm_alarms(series[g], lam) for g in regions}
    assert any(det.alarms[g] for g in regions) if lam <= 3 else True


def test_validated_retraining_window_and_decision():
    from vehicular.adaptation import MITIGATION, Policy
    pol = Policy({"mode": "oracle", "validate_rounds": 6}, {"D0": 400, "D1": 10_000}, regions=("D0", "D1"))
    for r in range(398):
        pol.end_of_round(r, [], {"D0": (0, 0), "D1": (0, 0)})
    pol.end_of_round(399, [], {"D0": (0, 0), "D1": (0, 0)})     # onset reached: mitigation 400 .. 400 + M - 1
    assert pol.new_starts == ["D0"] and pol.allows_upload(400, "D0") and not pol.allows_upload(400 + MITIGATION, "D0")
    first, last = 399 + MITIGATION + 1, 399 + MITIGATION + 6
    assert not pol.validating(first - 1, "D0") and pol.validating(first, "D0") and pol.validating(last, "D0")
    assert not pol.validating(last + 1, "D0") and pol.validation_ends(last) == ["D0"]
    pol.record_validation("D0", old_loss=1.0, new_loss=1.2)
    assert pol.decide(last, "D0") is False                         # new model worse: roll back
    pol.record_validation("D0", old_loss=1.0, new_loss=0.8)
    assert pol.decide(last, "D0") is True


@pytest.mark.parametrize("run", RUNS, ids=lambda p: p.parts[3] + "/" + p.parts[5])
def test_online_matches_offline_min_reporters(run):
    if not run.is_dir():
        pytest.skip("P1/P2-bis logs not present")
    log = D.RunLog(run)
    for tau in (0.68, 1.0):
        assert online_alarms(log, tau, context=True, min_reporters=5) == \
            C.d1c_alarms(log, C.d1c_prepare(log), tau, min_reporters=5)


def test_rollback_backoff():
    from vehicular.adaptation import Policy
    from vehicular.detectors import QUIET
    p = Policy({"mode": "triggered", "detector": "D1c", "tau": 0.68, "validate_rounds": 6,
                "rollback_backoff": True, "min_reporters": 5})
    g = "residential"
    p.record_validation(g, 0.2, 0.3)                       # new model worse -> rollback, backoff 1
    assert not p.decide(400, g) and p.detector.quiet[g] == 400 + 2 * QUIET
    p.record_validation(g, 0.2, 0.3)                       # second consecutive rollback, backoff 2
    assert not p.decide(500, g) and p.detector.quiet[g] == 500 + 4 * QUIET
    p.record_validation(g, 0.9, 0.3)                       # kept -> backoff resets, quiet unchanged
    assert p.decide(700, g) and p.backoff[g] == 0 and p.detector.quiet[g] == 500 + 4 * QUIET
    q = Policy({"mode": "triggered", "detector": "D1c", "tau": 0.68, "validate_rounds": 6})
    q.record_validation(g, 0.2, 0.3)                       # without the option nothing changes
    assert not q.decide(400, g) and q.detector.quiet[g] == -1
