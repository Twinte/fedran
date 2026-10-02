import math

import numpy as np

from vehicular.radio import (RadioParams, link_rate_bps, los_probability,
                             path_loss_db, place_rsus)


def test_hand_computed_los_path_loss():
    p = RadioParams(rsu_height_m=1.5, ue_height_m=1.5)
    # d3d = 100 m, fc = 5.9 GHz: 32.4 + 21*2 + 20*log10(5.9)
    expected = 32.4 + 42.0 + 20 * math.log10(5.9)
    assert abs(path_loss_db(100.0, True, p) - expected) < 1e-9
    assert path_loss_db(100.0, False, p) >= path_loss_db(100.0, True, p)


def test_los_probability_bounds_and_monotone():
    assert los_probability(10) == 1.0
    values = [los_probability(d) for d in (20, 50, 100, 300, 800)]
    assert all(0 < v <= 1 for v in values)
    assert values == sorted(values, reverse=True)


def test_rate_deterministic_bounded_and_range_limited():
    p = RadioParams()
    kwargs = dict(seed=7, vehicle="v", rsu="r", time_s=12.0)
    first = link_rate_bps(50.0, p, **kwargs)
    assert first == link_rate_bps(50.0, p, **kwargs)          # keyed, not stateful
    assert 0 < first <= p.max_rate_bps
    assert link_rate_bps(p.max_range_m + 1, p, **kwargs) == 0.0
    # same fading block -> same draw; different block may differ
    assert link_rate_bps(50.0, p, seed=7, vehicle="v", rsu="r", time_s=13.0) == first


def test_mean_rate_decreases_with_distance():
    p = RadioParams()
    def mean_rate(d):
        return np.mean([link_rate_bps(d, p, seed=1, vehicle=f"v{k}", rsu="r", time_s=0)
                        for k in range(400)])
    assert mean_rate(30) > mean_rate(200) > mean_rate(600)


def test_deterministic_variant_matches_hand_computed_shannon():
    p = RadioParams(los_only=True, shadowing=False)
    d = 200.0
    snr = p.tx_power_dbm - path_loss_db(d, True, p) - p.noise_dbm()
    expected = min(p.eta * p.bandwidth_hz * math.log2(1 + 10 ** (snr / 10)), p.max_rate_bps)
    rates = {link_rate_bps(d, p, seed=s, vehicle=f"v{s}", rsu="r", time_s=s) for s in range(20)}
    assert len(rates) == 1 and abs(rates.pop() - expected) < 1e-6


def test_mcs_model_steps_and_efficiency():
    from vehicular.radio import mcs_effective_rate
    p = RadioParams(rate_model="mcs", mac_overhead_s=3e-4, frame_bytes=1536)
    assert mcs_effective_rate(-90.0, p) == 0.0
    data = 1536 * 8 / 27e6
    assert abs(mcs_effective_rate(-60.0, p) - 27e6 * data / (data + 3e-4)) < 1e-6
    rates = [mcs_effective_rate(dbm, p) for dbm in (-84.5, -81, -76, -66)]
    assert rates == sorted(rates) and rates[0] > 0
    det = RadioParams(rate_model="mcs", los_only=True, shadowing=False)
    near = link_rate_bps(50.0, det, seed=1, vehicle="v", rsu="r", time_s=0)
    far = link_rate_bps(600.0, det, seed=1, vehicle="v", rsu="r", time_s=0)
    assert near > far > 0


def test_place_rsus_on_road_points_and_spacing():
    road = np.array([[x, 0.0] for x in np.arange(0, 1000, 5.0)])
    rsus = place_rsus(road, spacing_m=250)
    assert len(rsus) == 4
    assert all(y == 0.0 for _, y in rsus.values())
    xs = sorted(x for x, _ in rsus.values())
    assert all(abs((b - a) - 250) <= 5 for a, b in zip(xs, xs[1:]))
