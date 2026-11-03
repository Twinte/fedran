"""Work 4 A1 (adaptation after the alarm): policy logic on synthetic rounds (docs/protocols/work4_a1.md)."""

from vehicular.adaptation import MITIGATION, Policy

CARAVAN = {"mode": "triggered", "detector": "D1c", "tau": 0.42, "min_reporters": 5, "validate_rounds": 6,
           "rollback_backoff": True, "mitigation_lr": 0.03, "mitigation_epochs": 5}
REG = ("D0", "D1")


def rows(rate, n=30):
    return [{"region": "D0", "errors": rate * 8, "n": 8} for _ in range(n)]


def make(extra, alarm_at=400):
    p = Policy({**CARAVAN, **extra}, regions=REG)
    p.detector.step = lambda r, rws: ["D0"] if r == alarm_at else []
    return p


def run(p, rate_of, r0=200, r1=520):
    for r in range(r0, r1):
        p.end_of_round(r, rows(rate_of(r)), {}, {})


def test_inactive_without_keys():
    p = Policy(CARAVAN, regions=REG)
    assert not p.a1 and "a1" not in p.summary() and p.fixed_rounds == MITIGATION


def test_extension_until_settled():
    p = make({"extend": {"delta": 0.01, "max_rounds": 120}})
    steps = {401: 0.3, 416: 0.25, 431: 0.245}

    def rate(r):
        if r <= 400:
            return 0.5
        return steps[max(k for k in steps if k <= r)]
    for r in range(200, 446):
        p.end_of_round(r, rows(rate(r)), {}, {})
        if r == 400:
            assert p.until["D0"] == 415
    assert [c["extend"] for c in p.chunk_log["D0"]] == [True, True, False]
    assert p.until["D0"] == 445 and p.mitigating(445, "D0") and not p.mitigating(446, "D0")
    assert p.detector.hold["D0"] >= 445 + 6


def test_extension_capped():
    p = make({"extend": {"delta": 0.0, "max_rounds": 60}})
    run(p, lambda r: 0.5 if r <= 400 else 0.5 - 0.001 * (r - 400))
    assert p.until["D0"] == 400 + 60 and len(p.chunk_log["D0"]) == 4


def test_fixed_rounds():
    p = make({"fixed_rounds": 60})
    run(p, lambda r: 0.3)
    assert p.until["D0"] == 460 and p.detector.hold["D0"] == 466 and p.episodes["D0"] == [401]


def test_readapt_after_rise():
    p = make({"readapt": {"rise": 0.05}})
    for r in range(200, 520):
        if r == 421:                                   # validation ends (until 415 + 6): adaptation kept
            p.record_validation("D0", 0.9, 0.3)
            assert p.decide(r, "D0")
        p.end_of_round(r, rows(0.5 if r <= 400 else (0.2 if r < 437 else 0.3)), {}, {})
        if p.readapts["D0"]:
            break
    # reference rounds 422-436 at 0.2; the 15-round window reaches 0.25 after 8 rounds at 0.3 (round 444)
    assert p.readapts["D0"] == [445] and p.episodes["D0"] == [401, 445]
    assert p.until["D0"] == 459 and p.detector.hold["D0"] == 465


def test_readapt_not_on_rollback():
    p = make({"readapt": {"rise": 0.05}})
    for r in range(200, 520):
        if r == 421:
            p.record_validation("D0", 0.2, 0.3)       # rolled back: no ageing watch
            assert not p.decide(r, "D0")
        p.end_of_round(r, rows(0.5 if r <= 400 else (0.2 if r < 437 else 0.4)), {}, {})
    assert p.readapts["D0"] == []


def test_trend_rule_alarm_at_onset():
    """Alarm at the onset: the error before the start is low (nothing converted yet), so the chunk rule never
    extends; the trend rule extends while the error falls within the chunk."""
    def rate(r):
        if r <= 400:
            return 0.1
        if r <= 415:
            return 0.4 if r <= 407 else 0.3
        return 0.25
    for rule, until in (("chunk", 415), ("trend", 430)):
        p = make({"extend": {"delta": 0.01, "max_rounds": 120, "rule": rule}})
        run(p, rate)
        assert p.until["D0"] == until, rule


DAREFL = {"mode": "triggered", "detector": "D8", "tau": 2.5, "mitigation_lr": 0.03, "mitigation_epochs": 5}


def make_darefl(conv, alarm_at=400):
    p = Policy({**DAREFL, "converge": conv}, regions=REG)
    p.detector.step = lambda r, rws: ["D0"] if r == alarm_at else []
    return p


def test_converge_stops_after_patience():
    """DareFL convergence detection: the KPI (1 - error rate) improves until round 420, then stays flat;
    with patience 10 the mitigation ends at round 430, one round at a time until then."""
    p = make_darefl({"patience": 10})
    for r in range(200, 520):
        p.end_of_round(r, rows(0.5 if r <= 400 else max(0.3, 0.5 - 0.01 * (r - 400))), {}, {})
        if r == 400:
            assert p.until["D0"] == 401 and p.episodes["D0"] == [401]
    assert p.until["D0"] == 430 and p.conv_log["D0"][0]["end"] == 430
    assert p.mitigating(430, "D0") and not p.mitigating(431, "D0") and p.detector.hold["D0"] >= 430


def test_converge_capped():
    p = make_darefl({"patience": 10, "max_rounds": 30})
    run(p, lambda r: 0.5 if r <= 400 else 0.5 - 0.005 * (r - 400))
    assert p.until["D0"] == 430


def test_readapt_restarts_ddm():
    """With DDM as detector, a re-adaptation restarts DDM's statistics and holds it, as its own alarm does."""
    p = Policy({**DAREFL, "validate_rounds": 6, "extend": {"delta": 0.01, "max_rounds": 120, "rule": "trend"},
                "readapt": {"rise": 0.05}}, regions=REG)
    p.detector.step = lambda r, rws: ["D0"] if r == 400 else []
    p.detector.st["D0"] = [5.0, 50.0, 0.1, 0.1, 0.01]
    for r in range(200, 520):
        if r == 421:
            p.record_validation("D0", 0.9, 0.3)
            assert p.decide(r, "D0")
        p.end_of_round(r, rows(0.5 if r <= 400 else (0.2 if r < 437 else 0.3)), {}, {})
        if p.readapts["D0"]:
            break
    assert p.readapts["D0"] == [445] and p.detector.st["D0"][1] == 0.0 and p.detector.hold["D0"] == 459 + 6
