from pathlib import Path

import pyarrow.parquet as pq

from vehicular.mobility import import_fcd
from vehicular.regions import build_visits


BOUNDARY = {"kind": "axis_cut", "axis": "x", "threshold_m": 5,
            "lower": "west", "upper": "east"}


def test_crossing_return_and_identity_gap_are_distinct(tmp_path: Path):
    source = tmp_path / "trace.xml"
    source.write_text("""<fcd-export>
      <timestep time="0"><vehicle id="a" x="1" y="0" lane="A_0"/></timestep>
      <timestep time="1"><vehicle id="a" x="6" y="0" lane="B_0"/></timestep>
      <timestep time="2"><vehicle id="a" x="2" y="0" lane="A_0"/></timestep>
      <timestep time="3"/>
      <timestep time="4"><vehicle id="a" x="6" y="0" lane="B_0"/></timestep>
    </fcd-export>""")
    positions = tmp_path / "positions.parquet"
    visits_path = tmp_path / "visits.parquet"
    imported = import_fcd(source, positions, traffic_seed=7)
    built = build_visits(positions, visits_path, boundary=BOUNDARY)
    visits = pq.read_table(visits_path).to_pylist()
    assert imported["observed_reappearances"] == 1
    assert built["crossings"] == 2
    assert built["return_visits"] == 1
    assert [v["region_id"] for v in visits] == ["west", "east", "west", "east"]
    assert visits[2]["return_to_prior_region"] is True
    assert visits[3]["return_to_prior_region"] is False
    assert visits[2]["end_reason"] == "disappearance_unverified"
    assert visits[3]["trip_segment"] == 2
    assert visits[3]["end_reason"] == "trace_end_censored"


def test_region_boundary_and_duplicate_vehicle(tmp_path: Path):
    source = tmp_path / "trace.xml"
    source.write_text("""<fcd-export><timestep time="0">
      <vehicle id="a" x="5" y="0"/><vehicle id="a" x="4" y="0"/>
    </timestep></fcd-export>""")
    try:
        import_fcd(source, tmp_path / "positions.parquet", traffic_seed=0)
    except ValueError as error:
        assert "Duplicate vehicle" in str(error)
    else:
        raise AssertionError("duplicate identity was accepted")
