import numpy as np

from vehicular.prepare_main import select_cohort
from vehicular.schedule import build_schedule


def visit(vehicle, region, entry, exit, previous=None):
    return {"vehicle_id": vehicle, "region_id": region, "entry_time_s": entry,
            "exit_time_s": exit, "previous_region": previous}


VISITS = [visit("a", "city street", 0, 9), visit("a", "residential", 10, 19, "city street"),
          visit("b", "residential", 0, 3)]
POOLS = {"cd": 4, "rn": 50}
MAP = {"city street": "cd", "residential": "rn"}


def test_schedule_follows_region_and_is_deterministic():
    one = build_schedule(VISITS, ["a", "b"], POOLS, MAP, slot_s=2, samples_per_slot=1, block_seed=5)
    two = build_schedule(VISITS, ["a", "b"], POOLS, MAP, slot_s=2, samples_per_slot=1, block_seed=5)
    a = one["schedule"]["a"]
    assert list(a["pool"][:5]) == ["cd"] * 5 and list(a["pool"][5:]) == ["rn"] * 5
    assert all(np.array_equal(a[k], two["schedule"]["a"][k]) for k in a)
    # 5 draws from a pool of 4: the first 4 are a permutation, the 5th is flagged reuse
    assert sorted(a["index"][:4].tolist()) == [0, 1, 2, 3]
    assert a["reused"].tolist()[:5] == [False] * 4 + [True]
    other = build_schedule(VISITS, ["a"], POOLS, MAP, slot_s=2, samples_per_slot=1, block_seed=6)
    assert not np.array_equal(other["schedule"]["a"]["index"], a["index"])


def test_schedule_is_independent_of_other_vehicles():
    alone = build_schedule(VISITS, ["a"], POOLS, MAP, slot_s=2, samples_per_slot=1, block_seed=5)
    both = build_schedule(VISITS, ["a", "b"], POOLS, MAP, slot_s=2, samples_per_slot=1, block_seed=5)
    assert np.array_equal(alone["schedule"]["a"]["index"], both["schedule"]["a"]["index"])


def test_cohort_presence_rule_and_cap():
    cohort = select_cohort(VISITS, window=(0, 20), min_presence_s=10, max_vehicles=5, seed=1)
    assert cohort["vehicles"] == ["a"] and cohort["eligible"] == 1
    capped = select_cohort(VISITS, window=(0, 20), min_presence_s=0, max_vehicles=1, seed=1)
    assert len(capped["vehicles"]) == 1 and capped["eligible"] == 2


def test_cohort_movers_filter():
    """min_moving_s: vehicles outside `movers` are not eligible; movers=None keeps the old rule."""
    base = select_cohort(VISITS, window=(0, 20), min_presence_s=0, max_vehicles=99, seed=1)
    keep = set(base["vehicles"][:1])
    only = select_cohort(VISITS, window=(0, 20), min_presence_s=0, max_vehicles=99, seed=1,
                         movers=keep, min_moving_s=60)
    assert only["vehicles"] == sorted(keep) and only["eligible"] == 1
    assert "drives >= 60" in only["rule"] and "drives" not in base["rule"]
