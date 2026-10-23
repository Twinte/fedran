"""Scenario generalization: other SUMO scenarios than MoST, with MoST behaviour as the default."""

import json
from pathlib import Path

import pytest

from vehicular.most import fingerprint, load_main_config, sumo_command, verify_scenario
from vehicular.prepare_main import load_rsu_file, region_assigner
from vehicular.scenario_report import summarize
from vehicular.zones import CITY, HIGHWAY, RESIDENTIAL, GridAssigner, RoadClassAssigner

OUTPUTS = {k: Path(f"/o/{k}") for k in ("log", "fcd", "tripinfo", "summary", "statistics")}


def test_sumo_command_defaults_to_most_and_accepts_other_scenarios():
    most = sumo_command(Path("sumo"), begin_s=0, end_s=10, seed=1, fcd_period_s=1, outputs=OUTPUTS)
    assert most[:3] == ["sumo", "-c", "most.sumocfg"] and most[-1] == "/o/statistics"
    other = sumo_command(Path("sumo"), begin_s=0, end_s=10, seed=1, fcd_period_s=1, outputs=OUTPUTS,
                         sumocfg="aveiro.sumocfg", extra_args=["--ignore-route-errors", "true"])
    assert other[2] == "aveiro.sumocfg" and other[-2:] == ["--ignore-route-errors", "true"]
    assert other[3:-2] == most[3:]


def test_config_kinds(tmp_path: Path):
    for kind, ok in (("main_most", True), ("main_scenario", True), ("fixture", False)):
        path = tmp_path / f"{kind}.json"
        path.write_text(json.dumps({"schema_version": 1, "kind": kind}))
        if ok:
            assert load_main_config(path)[0]["kind"] == kind
        else:
            with pytest.raises(ValueError):
                load_main_config(path)


def test_sha256_pin_for_plain_scenario_folders(tmp_path: Path):
    (tmp_path / "a.sumocfg").write_text("cfg")
    (tmp_path / "net.xml").write_text("net")
    pin = fingerprint(tmp_path, ["a.sumocfg", "net.xml"])
    revision = verify_scenario({"scenario_sha256": pin}, tmp_path)
    assert revision.startswith("sha256:")
    (tmp_path / "net.xml").write_text("changed")
    with pytest.raises(ValueError, match="net.xml"):
        verify_scenario({"scenario_sha256": pin}, tmp_path)
    with pytest.raises(ValueError, match="Pin the scenario"):
        verify_scenario({}, tmp_path)


def test_rsu_file_formats(tmp_path: Path):
    a = tmp_path / "a.json"
    a.write_text(json.dumps({"rsus": {"r2": [10.04, 20], "r1": [0, 5.06]}}))
    assert load_rsu_file(a) == {"r1": (0.0, 5.1), "r2": (10.0, 20.0)}
    b = tmp_path / "b.json"
    b.write_text(json.dumps([{"id": 7, "x": 1, "y": 2}]))
    assert load_rsu_file(b) == {"7": (1.0, 2.0)}
    with pytest.raises(ValueError):
        load_rsu_file(b, crs="lonlat")                   # needs the network's projection


def test_road_class_accepts_dotted_suffixes():
    from vehicular.zones import road_class
    assert road_class("highway.primary.bridge") == CITY                 # LuST style
    assert road_class("highway.primary.tunnel") == CITY
    assert road_class("highway.motorway_link") == HIGHWAY               # MoST style unchanged


def test_region_rule_default_is_road_class():
    classes = {"e": CITY}
    shapes = [(CITY, [(0.0, 0.0), (100.0, 0.0)])]
    assert isinstance(region_assigner({}, classes, shapes), RoadClassAssigner)
    assert isinstance(region_assigner({"rule": "grid", "cell_m": 200}, classes, shapes), GridAssigner)
    with pytest.raises(ValueError):
        region_assigner({"rule": "voronoi"}, classes, shapes)


def test_lust_comparison_pairs_assignments_and_fog_contrast():
    from vehicular.lust_analysis import compare
    meta = {"cFair_rFog": {"city_level": "fair", "residential_level": "fog"},
            "cFog_rFair": {"city_level": "fog", "residential_level": "fair"},
            "cFair_rFair": {"city_level": "fair", "residential_level": "fair"}}

    def analysis(values):
        dest = {"mean_diff": 3.0}
        return {"primary": {"decision": "supported", "pp_over_span": 5.0, "ci95_pp_over_span": [4, 6], "p": 0.01,
                            "assignment_values_pp": values},
                "secondary": {"collaboration_benefit_absolute": {"dest_60": dest}}}
    ref = analysis({"cFair_rFog": 6.0, "cFog_rFair": 1.0, "cFair_rFair": 0.5})
    new = analysis({"cFair_rFog": 8.0, "cFog_rFair": 1.0, "cFair_rFair": 1.5})
    out = compare(ref, new, meta)
    assert out["assignment_values"]["n"] == 3
    assert abs(out["assignment_values"]["mean_difference_pp"] - 1.0) < 1e-12
    assert out["fog_asymmetry"]["most"]["contrast_pp"] == 5.0
    assert out["fog_asymmetry"]["lust"]["contrast_pp"] == 7.0
    assert out["verdict"]["lust"]["decision"] == "supported"


def visit(vehicle, region, t0, t1, prev=None, ret=False):
    return {"vehicle_id": vehicle, "region_id": region, "entry_time_s": t0, "exit_time_s": t1,
            "previous_region": prev, "return_to_prior_region": ret}


def test_summary_counts_direct_and_highway_crossings_parking_and_coverage():
    regions = (CITY, RESIDENTIAL)
    visits = [visit("a", CITY, 0, 100), visit("a", RESIDENTIAL, 100, 160, CITY),
              visit("a", CITY, 160, 200, RESIDENTIAL, True),
              visit("b", CITY, 0, 50), visit("b", HIGHWAY, 50, 80, CITY), visit("b", RESIDENTIAL, 80, 200, HIGHWAY),
              visit("x", CITY, 0, 200)]                                   # not in the cohort
    parked = {"b": [[100.0, 199.0]]}                                     # b parked in residential
    contacts = {"nominal": [{"vehicle_id": "a", "start_s": float(t), "region_server": CITY} for t in range(10)] +
                           [{"vehicle_id": "a", "start_s": 120.0, "region_server": RESIDENTIAL},
                            {"vehicle_id": "b", "start_s": 150.0, "region_server": RESIDENTIAL}]}   # b parked
    out = summarize(visits, {"a", "b"}, (0.0, 200.0), regions, parked, contacts)
    assert out["crossings_direct"] == 2 and out["crossings_via_outside_region"] == {HIGHWAY: 1}
    assert out["return_share"] == 0.5
    assert out["stay_s"]["median"] == 50.0                               # stays 60 and 40
    assert out["time_share_all"][HIGHWAY] == round(30 / 400, 4)
    # driving in study regions: a 200 s, b 50 + 20 (residential 80-100, then parked) = 270 s
    assert out["driving_share_study_regions"][RESIDENTIAL] == round((60 + 20) / 270, 4)
    assert out["parked_share_in_regions"] == round(1 - 270 / 370, 4)
    cov = out["coverage"]["nominal"]
    assert cov["covered_share_of_driving_s"] == round(11 / 270, 4)
    assert cov["stays_without_contact_share"] == 0.5                    # a's return to city has no contact
