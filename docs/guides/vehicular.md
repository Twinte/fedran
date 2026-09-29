# Vehicular framework: bounded integration fixture

This is an executable engineering fixture for the [vehicular framework plan](../protocols/vehicular_framework.md). It uses a 60-second Manhattan SUMO trace, four selected vehicle IDs, synthetic west/east CIFAR-10 label pools, and a fixed-rate RSU coverage model. Its learning scores are **not** main-paper evidence. The main traffic/data scenario, packet-level communication check, driving-data pixel adapter and frozen campaign remain pending.

## Inputs and environment

The fixture configuration is [fixture_manhattan.json](../../configs/vehicular/fixture_manhattan.json). It reads the existing Manhattan scenario and CIFAR files from sibling directories without changing them. Run from the project root in an environment satisfying [requirements-vehicular.txt](../../requirements-vehicular.txt); the current verified environment is fl_torch.

The exact SUMO 1.22.0 wheel is installed locally under .vendor/sumo-1.22.0 and ignored by Git. To recreate that installation, use the [official SUMO Python package route](https://sumo.dlr.de/docs/Downloads.php):

    python -m pip install --target .vendor/sumo-1.22.0 --no-deps eclipse-sumo==1.22.0

The wheel provides the simulator for this fixture. OMNeT++/Veins is not installed; the packet-level comparison has not been run.

The main traffic candidate is the published [MoST scenario](https://github.com/lcodeca/MoSTScenario) at commit b29b2f65f1096a9c69a601ec62a724815cb4a43f with SUMO 1.14.0, the version its authors report testing. Its separate [candidate configuration](../../configs/vehicular/most_candidate.json) and [preflight artifact](../../artifacts/vehicular/most_candidate/preflight.json) pin source files and a successful 10-second headless run. This establishes version compatibility only; it does not select the study window or vehicle cohort. Recreate the local inputs and repeat the check with:

    git clone https://github.com/lcodeca/MoSTScenario.git .vendor/MoSTScenario
    git -C .vendor/MoSTScenario checkout b29b2f65f1096a9c69a601ec62a724815cb4a43f
    python -m pip install --target .vendor/sumo-1.14.0 --no-deps eclipse-sumo==1.14.0
    python -m vehicular.main_preflight --config configs/vehicular/most_candidate.json

## Reproduce the fixture

    python -m vehicular.verify_sumo --config configs/vehicular/fixture_manhattan.json
    python -m vehicular.prepare --config configs/vehicular/fixture_manhattan.json
    python -m vehicular.data --config configs/vehicular/fixture_manhattan.json
    python -m vehicular.run --config configs/vehicular/fixture_manhattan.json --verify
    python -m vehicular.audit artifacts/vehicular/fixture_manhattan/runs
    python -m vehicular.preflight --config configs/vehicular/fixture_manhattan.json

The verify_sumo command generates fresh FCD, trip and summary records. It compares all time/vehicle/x/y observations against the existing FCD, ignoring the generated XML header. The prepare command streams the existing FCD to Parquet, derives visits with a fixed boundary rule, and builds fixed-rate contact intervals. The data command freezes the potential observation schedule independently of the learning method. The run command compares local, full, partial and partial-with-bounded-replay incorporation under identical potential observations and contacts. The replay archive contains only previously observed examples and replaces two current examples within an eight-example update budget when available. The audit command checks saved transfer, aggregation, transition, replay-provenance and pairing records.

Current result: 5,992 reproduced positions; 129 visits, 29 crossings and 9 return visits across the full 100-vehicle trace; 3,435 fixture contact intervals; 384 observations for the four-vehicle learning cohort. The 60-second SUMO summary reports zero finished trips, zero collisions and zero teleports, so all trip ends are censored by the trace window. Each collaborating method completes four uploads and two downloads; the replay arm trains on 30 earlier observations while keeping its total processed-example budget paired. The audit passes 1,334 artifact checks. These numbers are verification counts, not treatment findings.

Round-boundary restart is supported with the resume flag. An engineering check stopped all four methods after round 3, resumed from saved checkpoints, and produced the same final manifest as an uninterrupted run.

Artifacts are under [artifacts/vehicular/fixture_manhattan](../../artifacts/vehicular/fixture_manhattan/). Source paths, file hashes, simulator version, traffic seed, observation rule and generated outputs are recorded in manifests. The fixture's fixed rate and 250 m radius are declared implementation test values, not validated radio parameters. The west/east boundary is a synthetic x-coordinate cut; the CIFAR pools differ in class support.

## Main-run gate

The [fixture preflight report](../../artifacts/vehicular/fixture_manhattan/preflight.json) records the 2026-09-25 state and distinguishes successful SUMO reproduction from M0 readiness. Its missing-data flag predates the acquisition below. Main readiness remains false: packet-simulator validation, annotation conversion, pixel transforms, the main MoST time window and driving-data mapping are pending. A [BDD100K crop index builder](../../vehicular/bdd.py) is tested on synthetic annotations but has not been validated against the acquired Supervisely annotations. The current vehicular.run command implements the bounded fixture only; it does not accept a frozen main-campaign manifest.

## BDD100K acquisition — 2026-09-29

The [Dataset Ninja / Supervisely source](https://github.com/dataset-ninja/bdd100k/blob/main/DOWNLOAD.md) supplied an 8,885,575,680-byte tar archive. The published dataset-tools 0.2.6 command saved an HTML page rather than an archive. Downloading the same provider's published direct archive link using HTTP range requests succeeded. The source URL, response headers, resumable download scripts and [download manifest](../../artifacts/bdd100k_download/download_manifest.json) are retained locally under artifacts/bdd100k_download, which is excluded from Git.

Archive SHA-256: `d0f6e268426f6f860d885c07111a3cf2fb98d9959207977e114621d7645c6c4e`. This records the acquired bytes; no upstream reference checksum was supplied or compared.

The extracted dataset root is `artifacts/bdd100k_download/supervisely/`:

- `train/img/` and `train/ann/`: 70,000 images and matching per-image annotation JSON files.
- `val/img/` and `val/ann/`: 10,000 images and matching per-image annotation JSON files.
- `meta.json`, `LICENSE.md` and `README.md`: source metadata and notices.

The archive also contains 20,000 test images and corresponding annotation files; this split was counted but not extracted. The proposed experiment still reserves the annotated official validation split as its held-out test set. The [input audit](../../artifacts/bdd100k_download/audit.json) found no unmatched image/annotation filenames in any split, parsed all extracted annotations, recorded geometry/class/domain counts, and verified 50 JPEG samples from each extracted split. The extracted train/val data occupy approximately 7.2 GiB; the retained archive occupies approximately 8.3 GiB.

This is a Supervisely export with weather, scene and timeofday tags. It includes detection rectangles alongside lane/drivable-area geometry, and uses class names such as person, bike and motor. Equivalence to Detection 2020 annotations has not been established. The existing bdd.py loader requires a list of BDD-format frames with box2d labels, so this copy needs an explicit format adapter and class mapping before building the main crop index. Acquisition is complete; integration and the main experiment are not.
