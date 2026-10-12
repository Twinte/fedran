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
