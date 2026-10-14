"""Synthetic-data checks of the SHIFT analysis (no campaign outcome is read)."""

import numpy as np

from vehicular.freeze_analysis import block_summary
from vehicular.shift_analysis import (LEVELS, analyze, crossing_deficit, fixed_effects_fit,
                                      leave_one_domain_out)

from test_vehicular_freeze_analysis import CLASSES, _eval, _row

STEP = {level: k for k, level in enumerate(LEVELS)}


def _meta(rng):
    meta = {}
    for c in LEVELS:
        for r in LEVELS:
            mmd = 0.06 + 0.07 * abs(STEP[c] - STEP[r]) + rng.normal(0, 0.01)
            meta[f"c{c}_r{r}"] = {"domains": [f"s_built_{c}", f"s_open_{r}"], "city_level": c,
                                 "residential_level": r, "mmd": float(mmd), "mmd_reverse": float(mmd),
                                 "label_tv": float(rng.uniform(0.01, 0.13)),
                                 "pooled_rgb_mmd": float(mmd + rng.normal(0, 0.03)),
                                 "difficulty": 0.2 + 0.02 * STEP[c] + 0.01 * STEP[r],
                                 "transfer_pp": float(100 * mmd / 4)}
    return meta


def _campaign(slope_pp_per_mmd, seed=0, hard_domain_pp=3.0):
    """Arrival gap = slope * MMD + a level main effect (hfog harder) + noise."""
    rng = np.random.default_rng(seed)
    meta = _meta(rng)
    blocks, absolute = {}, {}
    for a, m in meta.items():
        main = hard_domain_pp * ((m["city_level"] == "hfog") + (m["residential_level"] == "hfog"))
        for t in (42, 43, 44):
            for s in (1, 2, 3):
                gap = (slope_pp_per_mmd * m["mmd"] + main) / 100 + rng.normal(0, 0.003)
                for cfg, g in (("full_nominal", gap), ("unchanged_full_nominal", 0.0), ("local", gap)):
                    rows = [_row(0.8, 0.8 - g, 0.79, 0.81 - g, direction=d)
                            for d in ("city street", "residential") for _ in range(4)]
                    blocks[(a, t, s, cfg)] = block_summary(rows, CLASSES)
                    absolute[(a, t, s, cfg)] = {k: 70.0 + (2.0 if cfg == "full_nominal" else 0.0)
                                                for k in ("source_before", "dest_arrival", "dest_30",
                                                          "dest_60", "dest_120")}
    return blocks, absolute, meta


def test_fixed_effects_recover_slope_despite_domain_main_effects():
    blocks, absolute, meta = _campaign(slope_pp_per_mmd=30, hard_domain_pp=5.0)
    result = analyze(blocks, absolute, meta, None, margin=1.0)
    p = result["primary"]
    assert p["decision"] == "supported" and p["df"] == 36 - 12
    assert abs(p["beta"] - 30) < 6
    assert result["secondary"]["local_vehicles_fixed_effects"]["decision"] == "supported"
    assert result["secondary"]["bdd_comparable"]["secondary"]["collaboration_benefit_absolute"][
        "dest_60"]["assignments_positive"] == 36
    loo = result["secondary"]["leave_one_domain_out"]
    assert loo["mmd"]["folds"] == 12 and loo["mmd"]["r2_out_of_sample"] > 0.5
    assert loo["label_tv"]["r2_out_of_sample"] < loo["mmd"]["r2_out_of_sample"]


def test_null_effect_is_not_supported():
    blocks, absolute, meta = _campaign(slope_pp_per_mmd=0, seed=3)
    assert analyze(blocks, absolute, meta, None, margin=1.0)["primary"]["decision"] != "supported"


def test_domain_main_effect_alone_does_not_create_slope():
    """A hard domain raises MMD and gaps of its row and column; fixed effects absorb it."""
    rng = np.random.default_rng(5)
    meta = _meta(rng)
    for m in meta.values():           # MMD tied to hfog presence plus pair noise
        m["mmd"] = 0.1 + 0.2 * ((m["city_level"] == "hfog") + (m["residential_level"] == "hfog")) \
            + rng.normal(0, 0.02)
    values = {a: 6.0 * ((m["city_level"] == "hfog") + (m["residential_level"] == "hfog")) + rng.normal(0, 0.3)
              for a, m in meta.items()}
    fe = fixed_effects_fit(values, meta, "mmd", margin=1.0)
    assert fe["decision"] != "supported"


def test_leave_one_domain_out_holds_out_rows_and_columns():
    rng = np.random.default_rng(1)
    meta = _meta(rng)
    values = {a: 20 * m["mmd"] for a, m in meta.items()}
    out = leave_one_domain_out(values, meta, ("mmd",))
    assert out["folds"] == 12 and out["mae_pp"] < 1e-9 and out["r2_out_of_sample"] > 0.999


def test_crossing_deficit_integrates_gap_until_exit():
    row = {"status": "evaluated", "source_region": "city street", "crossing_time_s": 0.0,
           "visit_exit_time_s": 60.0, "source_before": _eval(0.8, 0.8),
           "destination_arrival": _eval(0.6, 0.6)}
    for h, acc in ((10, 0.6), (30, 0.7), (60, 0.8), (120, 0.8), (300, 0.8), (600, 0.8)):
        row[f"h{h}"] = {"censored": False, "destination_after": _eval(acc, acc)}
    deficit, seconds = crossing_deficit(row, CLASSES)
    # gap 20 pp for 10 s, 20 -> 10 over 20 s, 10 -> 0 over 30 s: 200 + 300 + 150 = 650 pp*s
    assert seconds == 60 and abs(deficit - 650) < 1.0
    row["h30"] = {"censored": True}
    deficit, seconds = crossing_deficit(row, CLASSES)
    assert seconds == 10 and abs(deficit - 200) < 1e-6
