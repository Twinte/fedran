"""Prepare the bounded Manhattan mobility fixture from an existing FCD trace."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import input_path, load_config, save_json, sha256
from .mobility import import_fcd
from .connectivity import build_fixture_contacts
from .preflight import audit
from .regions import build_visits


def prepare(config_file: Path) -> dict:
    config, source = load_config(config_file)
    fixture = config["fixture"]
    check = audit(source)
    if not check["fixture_import_ready"]:
        raise FileNotFoundError("A fixture input is missing; inspect preflight report")
    output = input_path(source, fixture["output_dir"])
    save_json(output / "preflight.json", check)
    trace = import_fcd(input_path(source, fixture["fcd"]),
                       output / "traces" / "vehicles.parquet",
                       traffic_seed=int(fixture["traffic_seed"]),
                       max_gap_s=float(fixture.get("max_gap_s", 1.5)))
    verification_file = output / "generated" / "verification.json"
    if check["sumo_fixture_reproduction_verified"]:
        verification = json.loads(verification_file.read_text())
        trace["trip_termination_verified"] = True
        trace["teleports_verified"] = True
        trace["completed_trips"] = verification["completed_trips"]
        trace["final_teleports"] = verification["final_teleports"]
        trace["generated_summary_sha256"] = verification["generated_files"]["summary.xml"]["sha256"]
    save_json(output / "traces" / "manifest.json", trace)
    visits = build_visits(output / "traces" / "vehicles.parquet",
                          output / "regions" / "visits.parquet",
                          boundary=fixture["region_boundary"])
    save_json(output / "regions" / "manifest.json", visits)
    from .regions import assign_region
    network = fixture["connectivity"]
    contacts = build_fixture_contacts(
        output / "traces" / "vehicles.parquet",
        input_path(source, fixture["rsus"]),
        output / "connectivity" / "contacts.parquet",
        radius_m=float(network["radius_m"]), link_bps=float(network["link_bps"]),
        server_for_region=lambda row: assign_region(row["x_m"], row["y_m"],
                                                     fixture["region_boundary"]),
    )
    contacts["rsu_shared_capacity_bps"] = float(network["rsu_shared_capacity_bps"])
    save_json(output / "connectivity" / "manifest.json", contacts)
    report = {"schema_version": 1, "config_sha256": sha256(source),
              "trace": trace, "visits": visits, "contacts": contacts,
              "m0_simulator_gate_passed": check["m0_simulator_gate_passed"]}
    save_json(output / "manifest.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    report = prepare(Path(args.config))
    print(f"Fixture ready: {report['trace']['positions']} positions; "
          f"{report['visits']['visits']} visits; "
          f"simulator gate={report['m0_simulator_gate_passed']}")


if __name__ == "__main__":
    main()
