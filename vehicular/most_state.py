"""Save the MoST SUMO state at the study-window start (M4 packet-level check).

Same scenario, SUMO version, seed and processing options as the traffic run
used by the analytical layer, without FCD output (outputs do not change the
dynamics). The saved state includes RNG states so that a run loaded from it,
e.g. under Veins/TraCI, can continue the same traffic.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import time
from pathlib import Path

from .config import input_path, save_json, sha256
from .most import load_main_config


def save_state(config_file: Path) -> dict:
    config, source = load_main_config(config_file)
    scenario = input_path(source, config["scenario_dir"])
    target = input_path(source, config["sumo_target"])
    traffic = config["traffic"]
    at = float(config["main"]["window"]["start_s"])
    out = input_path(source, config["output_dir"]) / "state"
    out.mkdir(parents=True, exist_ok=True)
    state = out / f"most_state_{int(at)}.xml.gz"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(target) + os.pathsep + env.get("PYTHONPATH", "")
    command = [str(target / "bin" / "sumo"), "-c", "most.sumocfg",
               # SUMO saves the state while executing the step at `at`; ending
               # exactly at `at` skips that step, so run one second past it.
               "--begin", str(traffic["begin_s"]), "--end", str(at + 1),
               "--seed", str(traffic["seed"]), "--no-step-log", "true",
               "--output-prefix", "", "--log", str(out / "sumo_state.log"),
               "--save-state.times", str(at), "--save-state.files", str(state),
               "--save-state.rng", "true"]
    started = time.time()
    subprocess.run(command, cwd=scenario, env=env, check=True, capture_output=True, text=True)
    report = {"schema_version": 1, "command": command, "state_time_s": at,
              "wall_clock_s": round(time.time() - started, 1),
              "state_sha256": sha256(state), "config_sha256": sha256(source)}
    save_json(out / "manifest.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    report = save_state(Path(args.config))
    print(f"state saved at {report['state_time_s']} s in {report['wall_clock_s']} s")


if __name__ == "__main__":
    main()
