import numpy as np

from vehicular.parking import ParkedLookup, stop_intervals
from vehicular.v2v import NLOS, received_dbm, street_key


def test_long_stops_only_and_gaps_break_runs():
    t = np.arange(0, 200, 1.0)
    v = np.full(len(t), 10.0)
    v[10:40] = 0.0            # 30 s stop: traffic light, stays active
    v[100:170] = 0.0          # 70 s stop: parked
    iv = stop_intervals(t, v, min_stop_s=60, speed_mps=0.1)
    assert iv == [(100.0, 169.0)]
    # a trace gap splits a stop into two short runs
    t2 = np.r_[np.arange(0, 40.0), np.arange(45, 80.0)]
    assert stop_intervals(t2, np.zeros(len(t2)), min_stop_s=60, speed_mps=0.1) == []
    look = ParkedLookup({"car": [[100.0, 169.0], [300.0, 400.0]]})
    assert look("car", 100) and look("car", 169) and look("car", 350)
    assert not look("car", 99) and not look("car", 200) and not look("other", 120)


def test_v2v_street_keys_and_cross_street_reach():
    assert street_key("152987#0") == street_key("152987#3") == "152987"
    assert street_key(":137320_6") == street_key(":137320_2") == "J137320"
    d = np.array([50.0, 77.0, 150.0])
    rx, state = received_dbm(d, np.zeros(3, bool), np.random.default_rng(0))
    assert (state == NLOS).all()
    # median NLOS reach ~77 m: mean received power crosses -85 dBm near there
    many = lambda x: received_dbm(np.full(4000, x), np.zeros(4000, bool), np.random.default_rng(1))[0].mean()
    assert many(50.0) > -80 and abs(many(77.0) + 85) < 1.0 and many(150.0) < -90
