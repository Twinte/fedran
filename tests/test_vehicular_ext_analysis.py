"""Synthetic-data checks of the extension analysis (no campaign outcome is read)."""

import numpy as np

import vehicular.ext_analysis as ext
from vehicular.freeze_analysis import block_summary

from test_vehicular_freeze_analysis import CLASSES, _row


def _blocks(meta, slope, rng, step_at=None):
    blocks = {}
    for a, m in meta.items():
        for t in (42, 43, 44):
            for s in (1, 2, 3):
                level = slope / 100 * m["mmd"] if step_at is None else (0.1 if m["mmd"] >= step_at else 0.02)
                gap = 0.02 + level + rng.normal(0, 0.005)
                for cfg, g in (("full_nominal", gap), ("unchanged_full_nominal", 0.0)):
                    rows = [_row(0.8, 0.8 - g, 0.79, 0.81 - g, direction=d)
                            for d in ("city street", "residential") for _ in range(4)]
                    blocks[(a, t, s, cfg)] = block_summary(rows, CLASSES)
    return blocks


def _meta(values, prefix, rng):
    return {f"{prefix}{k}": {"mmd": float(v), "label_tv": 0.22, "difficulty": float(rng.uniform(0.2, 0.35))}
            for k, v in enumerate(values)}


def _setup(monkeypatch, step_at=None, seed=0):
    monkeypatch.setattr(ext, "MARGIN_PP", 1.5)
    rng = np.random.default_rng(seed)
    main_meta = _meta([0.054, 0.073, 0.099, 0.101, 0.111, 0.204, 0.209, 0.253, 0.260], "M", rng)
    ext_meta = _meta(np.linspace(0.125, 0.185, 6), "E", rng)
    return (_blocks(main_meta, 40, rng, step_at), main_meta, _blocks(ext_meta, 40, rng, step_at), ext_meta)


def test_graded_effect_is_supported_and_predicted(monkeypatch):
    result = ext.analyze(*_setup(monkeypatch))
    assert len(result["graded"]["assignments"]) == 11          # 5 lower-group main + 6 new
    assert result["graded"]["decision"] == "supported"
    assert result["prediction"]["inside_pi95"] >= 5
    assert abs(result["prediction"]["mean_error"]) < 1.5


def test_pure_step_is_not_graded(monkeypatch):
    # severity jumps only above MMD 0.2: no graded relation below it
    result = ext.analyze(*_setup(monkeypatch, step_at=0.2, seed=3))
    assert result["graded"]["decision"] != "supported"
    assert result["prediction"]["mean_error"] < 0                  # main line over-predicts the middle
