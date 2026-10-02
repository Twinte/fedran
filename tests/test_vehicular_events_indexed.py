import gzip
import random

import pyarrow.parquet as pq

from vehicular.events import (Contact, Transfer, replay_transfers,
                              replay_transfers_indexed)
from vehicular.mobility import import_fcd


def random_case(seed):
    rng = random.Random(seed)
    vehicles = [f"v{k}" for k in range(rng.randint(1, 6))]
    rsus = [f"r{k}" for k in range(rng.randint(1, 3))]
    servers = ["A", "B"]
    contacts = []
    for v in vehicles:
        t = 0.0
        while t < 30:
            length = rng.choice([1.0, 2.0, 3.5])
            if rng.random() < 0.7:
                contacts.append(Contact(v, rng.choice(rsus), rng.choice(servers),
                                        t, t + length, rng.choice([1e5, 4e5, 1e6])))
            t += length
    # contacts of an unrelated vehicle exercise the index filter
    contacts.append(Contact("other", rsus[0], "A", 0.0, 30.0, 1e6))
    transfers = []
    for k in range(rng.randint(1, 10)):
        start = rng.uniform(0, 20)
        transfers.append(Transfer(f"t{k}", rng.choice(vehicles), rng.choice(servers),
                                  rng.choice(["upload", "download"]),
                                  rng.choice([0, 20_000, 150_000, 600_000]),
                                  start, start + rng.uniform(1, 10),
                                  rng.choice([None, start + rng.uniform(0.5, 12)])))
    capacity = {r: rng.choice([5e5, 2e6]) for r in rsus}
    return contacts, transfers, capacity


def test_indexed_replay_matches_reference_on_random_cases():
    for seed in range(300):
        contacts, transfers, capacity = random_case(seed)
        reference = replay_transfers(contacts, transfers, capacity)
        indexed = replay_transfers_indexed(contacts, transfers, capacity)
        assert [r.status for r in reference] == [r.status for r in indexed], seed
        for a, b in zip(reference, indexed):
            assert abs(a.bytes_completed - b.bytes_completed) <= 1e-6 * max(1, a.bytes_completed), seed
            if a.completed_at_s is None:
                assert b.completed_at_s is None
            else:
                assert abs(a.completed_at_s - b.completed_at_s) <= 1e-6, seed


def test_import_filters_types_and_window(tmp_path):
    source = tmp_path / "t.xml.gz"
    with gzip.open(source, "wt") as stream:
        stream.write('<fcd-export>' + "".join(
            f'<timestep time="{t}"><vehicle id="c" type="passenger1" x="{t}" y="0" lane="e_0"/>'
            f'<vehicle id="b" type="bus" x="{t}" y="0" lane="e_0"/></timestep>'
            for t in range(10)) + '</fcd-export>')
    report = import_fcd(source, tmp_path / "p.parquet", traffic_seed=1,
                        vehicle_types={"passenger1"}, time_window=(3.0, 6.0))
    rows = pq.read_table(tmp_path / "p.parquet").to_pylist()
    assert {r["vehicle_id"] for r in rows} == {"c"}
    assert [r["time_s"] for r in rows] == [3.0, 4.0, 5.0, 6.0]
    assert rows[0]["spawn_observed"] is True          # window-start censoring
    assert rows[-1]["despawn_observed"] is False      # window-end censoring
    assert report["time_window"] == [3.0, 6.0]
