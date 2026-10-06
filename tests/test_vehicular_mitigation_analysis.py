"""Synthetic checks of the mitigation analysis (no campaign outcome is read)."""

from vehicular.mitigation_analysis import BASELINES, KEYS, VARIANTS, analyze


def test_verdicts_follow_planted_differences():
    names = [f"A{k}" for k in range(9)]
    shift = {"full_nominal": 0.0, "local": 1.0, "provenance_nominal": 3.0,
             "severity_nominal": -3.0, "partial_nominal": -1.0, "cache_nominal": 0.0}
    rows, logs = {}, {}
    for i, a in enumerate(names):
        for s in (1, 2, 3):
            noise = 0.1 * ((i + s) % 3 - 1)
            for c in BASELINES + VARIANTS:
                bump = shift[c] + (noise if c == "cache_nominal" else 0.0)
                rows[(a, s, c)] = {k: 60.0 + bump for k in KEYS}
                logs[(a, s, c)] = {"uploads_ok": 1}
    r = analyze(rows, logs, names)
    assert r["verdict"]["provenance_nominal"] == "improves"
    assert r["verdict"]["severity_nominal"] == "worsens"
    assert r["verdict"]["cache_nominal"] == "no clear difference"
    assert abs(r["vs_partial"]["severity_nominal"]["dest_60"]["mean_diff"] + 2.0) < 1e-9
