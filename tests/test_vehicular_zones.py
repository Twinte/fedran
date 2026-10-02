import gzip
from pathlib import Path

import pyarrow.parquet as pq

from vehicular.mobility import import_fcd
from vehicular.regions import build_visits
from vehicular.zones import (CITY, HIGHWAY, RESIDENTIAL, GridAssigner,
                             RoadClassAssigner, road_class)


def test_road_class_mapping():
    assert road_class("highway.motorway_tunnel") == HIGHWAY
    assert road_class("highway.secondary") == CITY
    assert road_class("highway.residential_bridge") == RESIDENTIAL
    assert road_class("highway.steps") is None
    assert road_class("railway.rail") is None


def test_road_assigner_keeps_previous_region_on_junctions():
    assigner = RoadClassAssigner({"m": HIGHWAY, "r": RESIDENTIAL})
    rows = [{"vehicle_id": "a", "road_id": rid} for rid in ("m", ":j1", "r", ":j2")]
    assert [assigner(row) for row in rows] == [HIGHWAY, HIGHWAY, RESIDENTIAL, RESIDENTIAL]
    assert assigner({"vehicle_id": "b", "road_id": ":j"}) == "unresolved"


def test_grid_dominant_label_and_nearest_fill():
    shapes = [(CITY, [(0.0, 50.0), (100.0, 50.0)]),          # 100 m in cell (0,0)
              (RESIDENTIAL, [(10.0, 10.0), (40.0, 10.0)]),   # 30 m in cell (0,0)
              (HIGHWAY, [(300.0, 50.0), (390.0, 50.0)])]     # cell (3,0)
    grid = GridAssigner(shapes, cell_m=100.0)
    assert grid({"x_m": 50.0, "y_m": 20.0}) == CITY
    assert grid({"x_m": 350.0, "y_m": 20.0}) == HIGHWAY
    # empty cell (1,0) is nearer to (0,0) than (3,0)
    assert grid({"x_m": 150.0, "y_m": 20.0}) == CITY


def test_gz_trace_with_types_and_filtered_visits(tmp_path: Path):
    source = tmp_path / "trace.xml.gz"
    with gzip.open(source, "wt") as stream:
        stream.write("""<fcd-export>
          <timestep time="0"><vehicle id="car" type="passenger" x="0" y="0" lane="m_0"/>
                             <vehicle id="bus" type="bus" x="0" y="0" lane="m_0"/></timestep>
          <timestep time="1"><vehicle id="car" type="passenger" x="0" y="0" lane="r_0"/>
                             <vehicle id="bus" type="bus" x="0" y="0" lane="r_0"/></timestep>
        </fcd-export>""")
    positions = tmp_path / "positions.parquet"
    import_fcd(source, positions, traffic_seed=1)
    rows = pq.read_table(positions).to_pylist()
    assert {row["vehicle_type"] for row in rows} == {"passenger", "bus"}
    assigner = RoadClassAssigner({"m": HIGHWAY, "r": RESIDENTIAL})
    report = build_visits(positions, tmp_path / "visits.parquet", assigner=assigner,
                          rule_text=assigner.rule_text,
                          vehicle_filter=lambda row: row["vehicle_type"] == "passenger")
    visits = pq.read_table(tmp_path / "visits.parquet").to_pylist()
    assert {visit["vehicle_id"] for visit in visits} == {"car"}
    assert report["crossings"] == 1
    assert report["filtered_positions"] == 2
