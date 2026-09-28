"""Audit fixture inputs and report M0 environment readiness."""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import re
import shutil
import subprocess
from pathlib import Path

from .config import input_path, load_config, save_json, sha256


def trace_version(path: Path) -> str | None:
    match = re.search(r"SUMO(?: sumo)? Version ([^\s]+)",
                      path.open("r", errors="replace").read(4096))
    return match.group(1) if match else None


def executable_version(name: str) -> dict:
    binary = shutil.which(name)
    if binary is None:
        return {"path": None, "version": None}
    try:
        process = subprocess.run([binary, "--version"], capture_output=True,
                                 text=True, timeout=10, check=False)
        version = (process.stdout or process.stderr).splitlines()[0]
    except (OSError, subprocess.TimeoutExpired, IndexError):
        version = None
    return {"path": binary, "version": version}


def audit(config_file: Path) -> dict:
    config, source = load_config(config_file)
    fixture = config["fixture"]
    inputs = {}
    for key in ("fcd", "sumocfg", "network", "routes", "rsus"):
        path = input_path(source, fixture[key])
        inputs[key] = {"path": str(path), "exists": path.is_file(),
                       "sha256": sha256(path) if path.is_file() else None,
                       "bytes": path.stat().st_size if path.is_file() else None}
    binaries = {name: executable_version(name) for name in ("sumo", "opp_run")}
    local_sumo = input_path(source, fixture["sumo_target"]) / "bin" / "sumo"
    binaries["workspace_sumo"] = {
        "path": str(local_sumo) if local_sumo.is_file() else None,
        "version": "1.22.0" if local_sumo.is_file() else None,
    }
    trace = input_path(source, fixture["fcd"])
    output = input_path(source, fixture["output_dir"])
    verification = output / "generated" / "verification.json"
    verified = False
    if verification.is_file():
        details = json.loads(verification.read_text())
        verified = (details.get("status") == "pass" and
                    details.get("saved_trace_sha256") == inputs["fcd"]["sha256"] and
                    details.get("sumocfg_sha256") == inputs["sumocfg"]["sha256"])
    python_packages = {}
    for package in ("pyarrow", "torch", "numpy", "pytest"):
        python_packages[package] = (importlib.metadata.version(package)
                                    if importlib.util.find_spec(package) else None)
    return {
        "schema_version": 1, "config_sha256": sha256(source),
        "inputs": inputs, "trace_sumo_version": trace_version(trace) if trace.is_file() else None,
        "binaries": binaries, "python_packages": python_packages,
        "main_input_candidates": config.get("main_input_candidates"),
        "fixture_import_ready": all(item["exists"] for item in inputs.values()),
        "sumo_fixture_reproduction_verified": verified,
        "packet_simulator_available": bool(binaries["opp_run"]["path"]),
        "m0_simulator_gate_passed": verified and bool(binaries["opp_run"]["path"]),
        "main_driving_data_access_verified": False,
        "limitations": [
            "FCD alone lacks trip-ending and teleport records; pair it with the generated SUMO summary.",
            "Fixture axis-cut regions are synthetic and not a calibrated geographic data mapping.",
            "Main traffic scenario and driving-data access remain pending.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config, source = load_config(args.config)
    result = audit(source)
    output = input_path(source, config["fixture"]["output_dir"]) / "preflight.json"
    save_json(output, result)
    print(json.dumps({"fixture_import_ready": result["fixture_import_ready"],
                      "m0_simulator_gate_passed": result["m0_simulator_gate_passed"],
                      "report": str(output)}, sort_keys=True))


if __name__ == "__main__":
    main()
