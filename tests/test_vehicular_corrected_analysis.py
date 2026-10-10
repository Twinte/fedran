import numpy as np

from vehicular.corrected_analysis import primary_fit
from vehicular.freeze_analysis import CONTROL, DRIFT


def _block(gap):
    return {"horizons": {"60": {"all": {"arrival_gap": gap}}}}


def _blocks(slope, rng):
    names = [f"a{i}" for i in range(9)]
    mmd = np.linspace(0.05, 0.26, 9)
    meta = {a: {"mmd": float(m), "difficulty": float(d), "label_tv": 0.2}
            for a, m, d in zip(names, mmd, rng.uniform(0.2, 0.4, 9))}
    blocks = {}
    for a, m in zip(names, mmd):
        for s in (1, 2, 3):
            blocks[(a, 42, s, DRIFT)] = _block(1.0 + slope * m + rng.normal(0, 0.3))
            blocks[(a, 42, s, CONTROL)] = _block(rng.normal(0, 0.3))
    return blocks, meta


def test_primary_fit_supported_and_not_supported():
    rng = np.random.default_rng(0)
    blocks, meta = _blocks(40.0, rng)
    fit = primary_fit(blocks, meta)
    assert fit["decision"] == "supported" and 6 < fit["pp_over_span"] < 11
    blocks, meta = _blocks(0.0, np.random.default_rng(1))
    assert primary_fit(blocks, meta)["decision"] in ("not supported", "inconclusive")
