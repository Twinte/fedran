from vehicular.headroom_analysis import block_means, crossing_candidates


def _ev(acc):
    # supported classes 0, 2, 3, 8, 9 all at `acc`
    correct = [0] * 10
    for c in (0, 2, 3, 8, 9):
        correct[c] = int(acc * 100)
    return {"class_correct": correct, "class_count": [100] * 10}


def _row(t, src, dst, before, arrival, server_dep, h30=None, server30=None, still=True):
    row = {"status": "evaluated", "vehicle": "v", "crossing_time_s": t,
           "source_region": src, "destination_region": dst,
           "source_before": _ev(before), "destination_arrival": _ev(arrival),
           "diag_server": {"departure": {"dst": _ev(server_dep)}}}
    if h30 is None:
        row["h30"] = {"censored": True}
    else:
        row["h30"] = {"censored": False, "still_in_destination": still, "destination_after": _ev(h30)}
        row["diag_server"]["h30"] = {"dst": _ev(server30)}
    return row


def test_cache_is_the_state_that_left_the_destination():
    rows = [_row(100, "A", "B", before=0.80, arrival=0.60, server_dep=0.70),
            _row(200, "B", "A", before=0.75, arrival=0.50, server_dep=0.65, h30=0.70, server30=0.72)]
    items = crossing_candidates(rows)
    first, back = items
    assert not first["return"] and back["return"]
    t0 = back["times"]["0"]
    # returning to A: cache = the state that left A at t=100 (0.80 on A)
    assert abs(t0["R_cache"] - 80) < 1e-9 and abs(t0["R_ant"] - 80) < 1e-9
    assert abs(t0["best"] - 80) < 1e-9 and abs(t0["own"] - 50) < 1e-9
    f0 = first["times"]["0"]
    assert abs(f0["R_cache"] - 60) < 1e-9 and abs(f0["R_ant"] - 70) < 1e-9
    assert abs(back["times"]["30"]["best"] - 80) < 1e-9


def test_horizon_dropped_when_left_destination_and_subsets():
    rows = [_row(100, "A", "B", 0.8, 0.6, 0.7, h30=0.65, server30=0.7, still=False)]
    items = crossing_candidates(rows)
    assert "30" not in items[0]["times"]
    means = block_means(items, "first")
    assert abs(means["0"]["headroom"]["R_ant"] - 10) < 1e-9
    assert block_means(items, "returns") == {}
