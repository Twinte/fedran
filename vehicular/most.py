"""Run a pinned SUMO scenario headless and export vehicle traces (M1).

This module only executes traffic. It writes FCD, trip, summary and
statistics records plus a manifest; it does not select a study window, a
vehicle cohort or regions, and it reads no learning outcome.

The main scenario is MoST (Monaco). Other scenarios use the same pipeline with
config kind "main_scenario", a `sumocfg` key and, when the scenario folder is
not a git checkout, a `scenario_sha256` pin ({file: sha256}, see --fingerprint).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from .config import input_path, save_json, sha256

SCENARIO_KINDS = ("main_most", "main_scenario")


def load_main_config(path: str | Path) -> tuple[dict, Path]:
    source = Path(path).expanduser().resolve()
    config = json.loads(source.read_text())
    if config.get("schema_version") != 1 or config.get("kind") not in SCENARIO_KINDS:
        raise ValueError(f"Expected a main-scenario configuration (kind {' or '.join(SCENARIO_KINDS)}), "
                         "schema_version=1")
    return config, source


def fingerprint(scenario: Path, files: list[str]) -> dict[str, str]:
    """sha256 of scenario files, keyed by their path relative to the scenario folder."""
    return {name: sha256(scenario / name) for name in sorted(files)}


def verify_scenario(config: dict, scenario: Path) -> str:
    """Check the scenario pin: a git commit (MoST) or per-file sha256 (plain folders).
    Returns the pinned revision recorded in the traffic manifest."""
    if "scenario_commit" in config:
        revision = subprocess.run(
            ["git", "-C", str(scenario.parent), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True, timeout=10).stdout.strip()
        if revision != config["scenario_commit"]:
            raise ValueError(f"Scenario revision mismatch: {revision}")
        return revision
    pinned = config.get("scenario_sha256")
    if not pinned:
        raise ValueError("Pin the scenario with scenario_commit (git) or scenario_sha256 ({file: sha256})")
    actual = fingerprint(scenario, list(pinned))
    changed = [name for name in pinned if actual[name] != pinned[name]]
    if changed:
        raise ValueError(f"Scenario files changed since pinning: {changed}")
    combined = hashlib.sha256(json.dumps(actual, sort_keys=True).encode()).hexdigest()
    return f"sha256:{combined}"


def sumo_command(binary: Path, *, begin_s: float, end_s: float, seed: int,
                 fcd_period_s: float, outputs: dict[str, Path], sumocfg: str = "most.sumocfg",
                 extra_args: tuple[str, ...] | list[str] = ()) -> list[str]:
    if end_s <= begin_s or fcd_period_s <= 0:
        raise ValueError("Invalid traffic window or FCD period")
    return [
        str(binary), "-c", sumocfg,
        "--begin", str(begin_s), "--end", str(end_s),
        "--seed", str(seed),
        "--no-step-log", "true",
        "--output-prefix", "",
        "--log", str(outputs["log"]),
        "--fcd-output", str(outputs["fcd"]),
        "--device.fcd.period", str(fcd_period_s),
        # Persons are not learning clients; keep FCD to vehicles only.
        "--person-device.fcd.probability", "0",
        "--tripinfo-output", str(outputs["tripinfo"]),
        "--summary-output", str(outputs["summary"]),
        "--statistic-output", str(outputs["statistics"]),
        *map(str, extra_args),
    ]


def run_most(config_file: Path) -> dict:
    config, source = load_main_config(config_file)
    scenario = input_path(source, config["scenario_dir"])
    revision = verify_scenario(config, scenario)
    target = input_path(source, config["sumo_target"])
    binary = target / "bin" / "sumo"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(target) + os.pathsep + env.get("PYTHONPATH", "")
    version = subprocess.run([str(binary), "--version"], env=env,
                             capture_output=True, text=True, check=True,
                             timeout=10).stdout.splitlines()[0]
    if f"Version {config['sumo_version']}" not in version:
        raise ValueError(f"SUMO version mismatch: {version}")
    traffic = config["traffic"]
    output = input_path(source, config["output_dir"]) / "traffic"
    output.mkdir(parents=True, exist_ok=True)
    outputs = {
        "fcd": output / "vehicles.fcd.xml.gz",
        "tripinfo": output / "tripinfo.xml",
        "summary": output / "summary.xml",
        "statistics": output / "statistics.xml",
        "log": output / "sumo.log",
    }
    command = sumo_command(binary, begin_s=float(traffic["begin_s"]),
                           end_s=float(traffic["end_s"]),
                           seed=int(traffic["seed"]),
                           fcd_period_s=float(traffic["fcd_period_s"]),
                           outputs=outputs, sumocfg=config.get("sumocfg", "most.sumocfg"),
                           extra_args=traffic.get("sumo_extra_args", ()))
    started = time.time()
    subprocess.run(command, cwd=scenario, env=env, check=True,
                   capture_output=True, text=True)
    elapsed = time.time() - started
    stats = ET.parse(outputs["statistics"]).getroot()
    vehicles = stats.find("vehicles")
    teleports = stats.find("teleports")
    report = {
        "schema_version": 1, "kind": "most_traffic_run",
        "scenario_commit": revision, "sumo_version": version,
        "config_sha256": sha256(source), "command": command,
        "wall_clock_s": round(elapsed, 1),
        "vehicles": dict(vehicles.attrib) if vehicles is not None else None,
        "teleports": dict(teleports.attrib) if teleports is not None else None,
        "output_sha256": {name: sha256(path) for name, path in outputs.items()},
        "selection_note": ("Traffic characterization only; study window, "
                           "cohort and regions are selected afterwards from "
                           "traffic/coverage/data-support criteria."),
    }
    save_json(output / "manifest.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--fingerprint", nargs="+", metavar=("SCENARIO_DIR", "FILE"),
                        help="print a scenario_sha256 pin for FILEs (relative to SCENARIO_DIR) and exit")
    args = parser.parse_args()
    if args.fingerprint:
        if len(args.fingerprint) < 2:
            parser.error("--fingerprint needs SCENARIO_DIR and at least one FILE")
        scenario, *files = args.fingerprint
        print(json.dumps({"scenario_sha256": fingerprint(Path(scenario), files)}, indent=1))
        return
    if not args.config:
        parser.error("--config is required")
    report = run_most(Path(args.config))
    print(f"Traffic done in {report['wall_clock_s']} s; "
          f"vehicles={report['vehicles']}; teleports={report['teleports']}")


if __name__ == "__main__":
    main()
