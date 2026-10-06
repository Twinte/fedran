"""Synthetic-data checks of the replication analysis (no campaign outcome is read)."""

import numpy as np

from vehicular.replication_analysis import analyze

from test_vehicular_freeze_analysis import _campaign


def test_replication_analysis_recovers_effect_and_benefit():
    blocks, meta = _campaign(slope_pp_per_mmd=40)
    keys = {k[:3] for k in blocks}
    rng = np.random.default_rng(0)
    absolute = {}
    for a, t, s in keys:
        base = 65 + rng.normal(0, 0.5)
        for cfg, shift in (("full_nominal", 2.0), ("local", 0.0), ("unchanged_full_nominal", 2.0)):
            absolute[(a, t, s, cfg)] = {k: base + shift for k in
                                        ("source_before", "dest_arrival", "dest_30", "dest_60", "dest_120")}
    original = {a: 0.0 for a in meta}
    result = analyze(blocks, absolute, meta, original)
    assert result["primary"]["decision"] == "supported"
    assert result["secondary"]["local_vehicles"]["decision"] == "supported"   # local gap = half the drift gap
    b = result["secondary"]["collaboration_benefit_absolute"]["dest_60"]
    assert abs(b["mean_diff"] - 2.0) < 1e-6 and b["assignments_positive"] == 9
    assert result["secondary"]["vs_original_campaign"]["mean_change_pp"] > 0
