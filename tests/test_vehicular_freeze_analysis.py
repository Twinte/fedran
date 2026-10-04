"""Synthetic-data checks of the frozen analysis (no campaign outcome is read)."""

import numpy as np

from vehicular.freeze_analysis import (HORIZONS, analyze, block_summary, decide, ols,
                                       transition_outcomes)

CLASSES = [0, 2]


def _eval(acc0, acc2):
    # 100 examples of class 0 and of class 2; supported macro = mean(acc0, acc2)
    return {"class_correct": [round(100 * acc0), 0, round(100 * acc2)] + [0] * 7,
            "class_count": [100, 0, 100] + [0] * 7}


def _row(src_acc, arrival_acc, after_src, after_dst, direction="city street", censored=False):
    row = {"status": "evaluated", "source_region": direction,
           "source_before": _eval(src_acc, src_acc), "destination_arrival": _eval(arrival_acc, arrival_acc)}
    for h in HORIZONS:
        row[f"h{h}"] = {"censored": True} if censored else {
            "censored": False, "source_after": _eval(after_src, after_src),
            "destination_after": _eval(after_dst, after_dst), "local_updates": 6, "incorporations": 4}
    return row


def test_transition_outcomes_in_pp():
    out = transition_outcomes(_row(0.8, 0.7, 0.75, 0.72), CLASSES, 60)
    assert np.isclose(out["arrival_gap"], 10) and np.isclose(out["retention_loss"], 5)
    assert np.isclose(out["adaptation"], 2)
    assert transition_outcomes(_row(0.8, 0.7, 0.75, 0.72, censored=True), CLASSES, 60) is None
    assert transition_outcomes({"status": "censored_no_departure_state"}, CLASSES, 60) is None


def test_block_summary_counts_and_directions():
    rows = [_row(0.8, 0.7, 0.8, 0.7), _row(0.8, 0.6, 0.8, 0.6, direction="residential"),
            _row(0.8, 0.7, 0.8, 0.7, censored=True), {"status": "censored_no_departure_state"}]
    b = block_summary(rows, CLASSES)
    assert b["crossings"] == 4 and b["not_evaluated"] == 1
    h = b["horizons"]["60"]
    assert h["censored"] == 1 and h["all"]["n"] == 2
    assert np.isclose(h["all"]["arrival_gap"], 15) and np.isclose(h["residential"]["arrival_gap"], 20)


def test_ols_recovers_known_line():
    x = np.linspace(0, 1, 9)
    fit = ols(3 + 2 * x + np.array([0.01, -0.01] * 4 + [0.0]), {"mmd": x})
    assert abs(fit["mmd"]["beta"] - 2) < 0.05 and fit["df"] == 7 and fit["mmd"]["p"] < 1e-6


def test_decision_rule():
    base = {"df": 6}
    assert decide({**base, "mmd": {"beta": 20, "p": 0.01, "ci95": [5, 35]}}, 0.2)["decision"] == "supported"
    assert decide({**base, "mmd": {"beta": 1, "p": 0.5, "ci95": [-4, 5]}}, 0.2)["decision"] == "not supported"
    assert decide({**base, "mmd": {"beta": 5, "p": 0.3, "ci95": [-5, 15]}}, 0.2)["decision"] == "inconclusive"


def _campaign(slope_pp_per_mmd, seed=0):
    rng = np.random.default_rng(seed)
    names = [f"A{k}" for k in range(9)]
    mmd = np.linspace(0.05, 0.26, 9)
    meta = {a: {"mmd": float(m), "label_tv": 0.2 + 0.01 * k, "difficulty": float(rng.uniform(0.2, 0.4))}
            for k, (a, m) in enumerate(zip(names, mmd))}
    blocks = {}
    for a, m in zip(names, mmd):
        for t in (42, 43, 44):
            for s in (1, 2, 3):
                gap = 0.05 + slope_pp_per_mmd / 100 * m + rng.normal(0, 0.01)
                for cfg, g in (("full_nominal", gap), ("unchanged_full_nominal", 0.0), ("local", gap / 2)):
                    rows = [_row(0.8, 0.8 - g, 0.79, 0.81 - g, direction=d)
                            for d in ("city street", "residential") for _ in range(5)]
                    blocks[(a, t, s, cfg)] = block_summary(rows, CLASSES)
    return blocks, meta


def test_planted_effect_is_supported_and_null_is_not():
    blocks, meta = _campaign(slope_pp_per_mmd=40)
    result = analyze(blocks, meta)
    assert result["primary"]["decision"] == "supported"
    assert abs(result["primary"]["fit"]["mmd"]["beta"] - 40) < 8
    assert "collaboration_contrast_full_nominal_minus_local" in result["descriptive"]
    null_blocks, null_meta = _campaign(slope_pp_per_mmd=0, seed=1)
    assert analyze(null_blocks, null_meta)["primary"]["decision"] != "supported"
