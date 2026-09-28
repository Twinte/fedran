"""Pin and smoke-test the published MoST/SUMO main-scenario candidate."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

from .config import input_path, save_json, sha256


def check(config_file: Path) -> dict:
    source = config_file.expanduser().resolve()
    config = json.loads(source.read_text())
    if config.get("schema_version") != 1:
        raise ValueError("Expected main candidate schema_version=1")
    scenario = input_path(source, config["scenario_dir"])
    repository = scenario.parent
    revision = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True, timeout=10
    ).stdout.strip()
    if revision != config["scenario_commit"]:
        raise ValueError(f"MoST revision mismatch: {revision}")
    target = input_path(source, config["sumo_target"])
    binary = target / "bin" / "sumo"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(target) + os.pathsep + env.get("PYTHONPATH", "")
    version = subprocess.run(
        [str(binary), "--version"], env=env, capture_output=True,
        text=True, check=True, timeout=10
    ).stdout.splitlines()[0]
    if f"Version {config['sumo_version']}" not in version:
        raise ValueError(f"SUMO version mismatch: {version}")
    sumocfg = scenario / "most.sumocfg"
    root = ET.parse(sumocfg).getroot()
    inputs = {"most.sumocfg": sha256(sumocfg)}
    for entry in root.findall("./input/*"):
        for filename in entry.attrib.get("value", "").split(","):
            if filename:
                path = scenario / filename
                if not path.is_file():
                    raise FileNotFoundError(path)
                inputs[filename] = sha256(path)
    output = input_path(source, config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    summary = output / "smoke.summary.xml"
    tripinfo = output / "smoke.tripinfo.xml"
    log = output / "smoke.log"
    command = [
        str(binary), "-c", "most.sumocfg",
        "--end", str(config["smoke_end_s"]),
        "--seed", str(config["traffic_seed"]),
        "--no-step-log", "true",
        "--summary-output", str(summary),
        "--tripinfo-output", str(tripinfo),
        "--log", str(log),
        "--output-prefix", "",
    ]
    subprocess.run(command, cwd=scenario, env=env, capture_output=True,
                   text=True, check=True, timeout=120)
    steps = ET.parse(summary).getroot().findall("step")
    if not steps:
        raise ValueError("MoST smoke generated no steps")
    final = steps[-1].attrib
    return {
        "schema_version": 1, "status": "candidate_smoke_passed",
        "scenario_url": config["scenario_url"], "scenario_commit": revision,
        "scenario_input_sha256": inputs,
        "sumo_version": version, "sumo_binary": str(binary),
        "traffic_seed": config["traffic_seed"],
        "simulated_steps": len(steps),
        "first_time_s": float(steps[0].attrib["time"]),
        "last_time_s": float(final["time"]),
        "final_inserted": int(final["inserted"]),
        "final_running": int(final["running"]),
        "final_teleports": int(final["teleports"]),
        "final_collisions": int(final["collisions"]),
        "command": command,
        "output_sha256": {
            "summary": sha256(summary), "tripinfo": sha256(tripinfo),
            "log": sha256(log),
        },
        "study_window_selected": config["study_window"] is not None,
        "driving_data_available": config["driving_data"]["available"],
        "packet_stack_installed": config["packet_validation"]["installed"],
        "main_campaign_ready": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    report = check(args.config)
    output = input_path(args.config.resolve(), config["output_dir"])
    save_json(output / "preflight.json", report)
    print(f"MoST candidate: {report['simulated_steps']} steps, "
          f"{report['final_inserted']} inserted vehicles")


if __name__ == "__main__":
    main()
