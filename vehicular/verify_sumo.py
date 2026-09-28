"""Regenerate the Manhattan fixture with pinned SUMO and compare positions."""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

from .config import input_path, load_config, save_json, sha256


def position_digest(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    count = 0
    for _, element in ET.iterparse(path, events=("end",)):
        if element.tag != "timestep":
            continue
        time_s = element.attrib["time"]
        for vehicle in element.findall("vehicle"):
            digest.update(f"{time_s}:{vehicle.attrib['id']}:"
                          f"{vehicle.attrib['x']}:{vehicle.attrib['y']}\n".encode())
            count += 1
        element.clear()
    return digest.hexdigest(), count


def verify(config_file: Path) -> dict:
    config, source = load_config(config_file)
    fixture = config["fixture"]
    target = input_path(source, fixture["sumo_target"])
    binary = target / "bin" / "sumo"
    if not binary.is_file():
        raise FileNotFoundError(f"Pinned SUMO binary missing: {binary}")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(target) + os.pathsep + env.get("PYTHONPATH", "")
    version = subprocess.run([str(binary), "--version"], env=env,
                             capture_output=True, text=True, check=True,
                             timeout=15).stdout.splitlines()[0]
    if "Version 1.22.0" not in version:
        raise ValueError(f"Expected SUMO 1.22.0, found {version}")
    output = input_path(source, fixture["output_dir"]) / "generated"
    output.mkdir(parents=True, exist_ok=True)
    generated = output / "mobility.fcd.xml"
    tripinfo = output / "tripinfo.xml"
    summary = output / "summary.xml"
    command = [str(binary), "-c", str(input_path(source, fixture["sumocfg"])),
               "--end", "60", "--seed", str(fixture["traffic_seed"]),
               "--fcd-output", str(generated),
               "--tripinfo-output", str(tripinfo),
               "--summary-output", str(summary),
               "--no-step-log", "true"]
    subprocess.run(command, env=env, capture_output=True, text=True,
                   check=True, timeout=120)
    saved_hash, saved_count = position_digest(input_path(source, fixture["fcd"]))
    new_hash, new_count = position_digest(generated)
    steps = ET.parse(summary).getroot().findall("step")
    trips = ET.parse(tripinfo).getroot().findall("tripinfo")
    if not steps:
        raise ValueError("SUMO summary has no steps")
    if new_hash != saved_hash or new_count != saved_count:
        raise AssertionError("Generated positions differ from saved fixture trace")
    return {
        "schema_version": 1, "status": "pass",
        "sumo_version": version, "sumo_binary": str(binary),
        "traffic_seed": fixture["traffic_seed"],
        "sumocfg_sha256": sha256(input_path(source, fixture["sumocfg"])),
        "saved_trace_sha256": sha256(input_path(source, fixture["fcd"])),
        "saved_positions_sha256": saved_hash,
        "generated_positions_sha256": new_hash,
        "positions": new_count, "timesteps": len(steps),
        "completed_trips": len(trips),
        "final_running": int(steps[-1].attrib["running"]),
        "final_arrived": int(steps[-1].attrib["arrived"]),
        "final_collisions": int(steps[-1].attrib["collisions"]),
        "final_teleports": int(steps[-1].attrib["teleports"]),
        "generated_files": {
            path.name: {"sha256": sha256(path), "bytes": path.stat().st_size}
            for path in (generated, tripinfo, summary)},
        "command": command,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config, source = load_config(args.config)
    report = verify(source)
    output = input_path(source, config["fixture"]["output_dir"]) / "generated"
    save_json(output / "verification.json", report)
    print(f"Reproduced {report['positions']} positions with {report['sumo_version']}")


if __name__ == "__main__":
    main()
