"""Work 3: district regions for MoST (contiguous areas instead of road classes).

Declared rule (fixed before any learning run; artifacts/work3/districts/strips.json):
the drivable network (classified edges of most.net.xml) is projected on its principal axis
(lane-length weighted) and cut into K strips of equal drivable length. A position belongs to the
strip containing its projection: "D0" (lowest) ... "D{K-1}". Every position is resolved, so no
"keep previous region" rule is needed.

Inputs reuse VEDRA's builders unchanged (regions.build_visits, prepare_main.build_contacts) on the
existing traces, with the same cohort and RSU deployments as the road-class inputs, so a district run
differs from a road-class run only in the region map and the data each region is given.

    python -m vehicular.districts --config configs/work3/vedra_shared_parked.json --k 4 \
        --out artifacts/work3/districts/inputs_t42
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .config import input_path, save_json, sha256
from .most import load_main_config
from .prepare_main import build_contacts
from .radio import RadioParams
from .regions import build_visits

STRIPS = Path("artifacts/work3/districts/strips.json")


class StripAssigner:
    def __init__(self, center, axis, cuts):
        self.center, self.axis, self.cuts = np.asarray(center), np.asarray(axis), list(cuts)
        self.names = [f"D{k}" for k in range(len(self.cuts) + 1)]
        self.rule_text = (f"districts: projection on axis {list(np.round(self.axis, 6))} through "
                          f"{list(np.round(self.center, 2))}; cuts {list(np.round(self.cuts, 2))} m; "
                          f"names {self.names}")

    def region(self, x: float, y: float) -> str:
        p = (x - self.center[0]) * self.axis[0] + (y - self.center[1]) * self.axis[1]
        return self.names[int(np.searchsorted(self.cuts, p))]

    def __call__(self, row: dict) -> str:
        return self.region(row["x_m"], row["y_m"])


def load_assigner(k: int, strips: Path = STRIPS) -> StripAssigner:
    s = json.loads(strips.read_text())
    return StripAssigner(s["center"], s["axis"], s["cuts"][str(k)])


def prepare(config_file: Path, k: int, out: Path, deployments: tuple[str, ...] = ("nominal",)) -> dict:
    config, source = load_main_config(config_file)
    main = config["main"]
    src = input_path(source, config["output_dir"]) / "inputs"
    out.mkdir(parents=True, exist_ok=True)
    traces = (out / "traces.parquet")
    if not traces.exists():
        os.symlink(os.path.relpath(src.resolve() / "traces.parquet", out.resolve()), traces)
    shutil.copyfile(src / "cohort.json", out / "cohort.json")
    assigner = load_assigner(k)
    visit_report = build_visits(traces, out / "visits.parquet", assigner=assigner, rule_text=assigner.rule_text)
    visits = pq.read_table(out / "visits.parquet").to_pylist()
    cohort = set(json.loads((out / "cohort.json").read_text())["vehicles"])
    params = RadioParams(**main["radio"].get("params", {}))
    reports = {}
    for name in deployments:
        rsus = json.loads((src / f"rsus_{name}.json").read_text())
        save_json(out / f"rsus_{name}.json", rsus)
        reports[name] = build_contacts(traces, visits, cohort, rsus["rsus"], params, int(main["radio"]["channel_seed"]),
                                       out / f"contacts_{name}.parquet")
    manifest = {"schema_version": 1, "kind": "work3_districts", "k": k, "regions": assigner.names,
                "rule": assigner.rule_text, "strips_sha256": sha256(STRIPS), "source_inputs": str(src),
                "cohort_sha256": sha256(out / "cohort.json"), "visits": visit_report, "deployments": reports}
    save_json(out / "manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.config, args.k, args.out), indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()
