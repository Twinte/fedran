# Adding a mobility scenario to VEDRA

VEDRA keeps mobility, data and connectivity independent, so a new city reuses the data pools,
assignments, learning setup and analyses of the MoST campaigns; only traces, regions, RSUs and
contacts change. MoST (Monaco) stays the default of every option below.

## 1. Config

Copy `configs/vehicular/main_most_corrected.json` (BDD100K) or `shift_most.json` (SHIFT) and change:

| Key | MoST value | New scenario |
|---|---|---|
| `kind` | `main_most` | `main_scenario` (both accepted) |
| `scenario_dir` | MoST checkout | folder with the SUMO scenario |
| `scenario_commit` | git commit | keep if the folder is a git checkout; otherwise remove it and add `scenario_sha256` |
| `scenario_sha256` | — | `python -m vehicular.most --fingerprint <scenario_dir> <sumocfg> <net> <routes...>` |
| `sumocfg` | `most.sumocfg` (default) | the scenario's SUMO config |
| `network` | `in/most.net.xml` (default) | network file, relative to `scenario_dir` |
| `sumo_target`, `sumo_version` | SUMO 1.14.0 | the version the scenario needs (1.22.0 is vendored) |
| `traffic.begin_s/end_s`, `traffic.sumo_extra_args` | 04:00–14:00 | traffic span with warm-up; optional extra SUMO options |
| `main.window` | 07:00–09:00 | study window |
| `main.client_vehicle_types` | MoST vTypes | the scenario's passenger vTypes |
| `main.cohort` | 1,000, ≥ 300 s | keep unless the scenario is much smaller |
| `main.region_rule` | `{"rule": "road_class"}` (default) | `{"rule": "grid", "cell_m": ...}` if the network has no OSM `highway.*` edge types |
| `main.radio.deployments` | `{"nominal": 300, "sparse": 600}` | spacing in m, or `{"file": "...json", "crs": "xy" \| "lonlat"}` for real RSU positions (`lonlat` needs `pyproj`) |
| `main.parked_inactive.intervals`, `output_dir` | MoST paths | scenario paths |

Keep `main.regions` absent (two road-class regions, "city street" and "residential") unless the
design changes; the assignments map those two region names to data domains.

## 2. Pipeline

```
python -m vehicular.most --config C            # SUMO run → <output_dir>/traffic (FCD, manifest)
python -m vehicular.prepare_main --config C    # traces, visits, cohort, RSUs, contacts
python -m vehicular.parking --config C         # parked intervals (switched-off vehicles)
python -m vehicular.scenario_report --config C --out <output_dir>/scenario_report.json
```

Compare the report with `artifacts/vehicular/scenario_report_most.json` before writing the frozen
plan: crossings (direct and via highways), driving-time share per region, parked share, stay
lengths, returns, coverage. Vehicles on motorway/trunk roads are in no study region (no training,
no transfers), and a passage through a highway is not a crossing.

## 3. Campaign and analysis

Runs use `vehicular.main_run` unchanged. The frozen analyses accept the new configs:

```
python -m vehicular.corrected_analysis --configs C42 C43 C44 --sensitivity none \
    --previous artifacts/vehicular/corrected_analysis.json --protocol docs/protocols/<x>_freeze.md --out ...
python -m vehicular.shift_analysis analyze --configs C42 C43 C44 --protocol ... --out ...
```

With `--previous artifacts/vehicular/corrected_analysis.json`, the secondary "vs_original_campaign"
compares the new city with the MoST final campaign, assignment by assignment.
