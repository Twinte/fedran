# VEDRA: vehicular drift assessment for federated learning

Code, frozen analysis plans, input hashes, analysis outputs and run logs for

> J. Sousa, D. Rosário, E. Cerqueira, *Directional Accuracy Gaps at Region Crossings:
> Implications for Managing Vehicular Federated Learning*, submitted to IEEE/IFIP NOMS 2027.

The submitted version corresponds to the tag **`noms2027-submission`**.

VEDRA replays vehicular federated learning (VFL) over city-scale SUMO traffic, calibrated
vehicle-to-infrastructure transfers and regional driving data. Learning does not change how vehicles
drive or how the channel behaves, so mobility, connectivity and data pools are computed once, and
federated learning is replayed over them for every assignment of data domains to regions. Every region
crossing is evaluated with the model the vehicle carries (arrival gap), against a paired control in
which both regions draw from the same domain.

## Repository map

| Path | Content |
|---|---|
| `vehicular/` | VEDRA: mobility (`most.py`, `mobility.py`), connectivity (`connectivity.py`, `linklevel.py`), data pools (`bdd*.py`, `crops.py`, `shift*.py`), distances (`domains.py`), the federated replay (`main_run.py`) and the frozen analyses (`corrected_analysis.py`, `shift_analysis.py`, `lust_analysis.py`, `connectivity_ablation.py`) |
| `configs/vehicular/` | Campaign configurations and the SHA-256 manifests of all frozen inputs (`*_FROZEN_SHA256`) |
| `docs/protocols/` | Frozen analysis plans, each committed before the runs it governs |
| `docs/guides/vehicular_main.md` | Pipeline and commands to build the inputs (traffic, BDD100K pools, distances) |
| `results/noms2027/` | Analysis outputs used in the paper, figure scripts and campaign-level run logs |
| `docker/veins/` | Veins 5.3.1 image used to calibrate the link abstraction |
| `tests/` | Unit tests |
| `docs/RESEARCH.md`, `docs/README_previous.md` | Earlier research record (CIFAR-10 pilots, prediction study), kept for history |

## Frozen plans behind the paper

| Campaign | Plan | Input hashes | Committed before the runs | Analysis code | Output (`results/noms2027/`) |
|---|---|---|---|---|---|
| BDD100K, Monaco (final setup) | `docs/protocols/vedra_corrected_freeze.md` | `CORRECTED_FROZEN_SHA256` | `43aa145` | `vehicular/corrected_analysis.py` | `corrected_analysis.json` |
| SHIFT, Monaco | `docs/protocols/shift_freeze.md` | `SHIFT_FROZEN_SHA256` | `f7d2758` | `vehicular/shift_analysis.py` | `shift_analysis.json` |
| BDD100K and SHIFT, Luxembourg (second city, with declared predictions P1–P4) | `docs/protocols/lust_freeze.md` | `LUST_FROZEN_SHA256` | `11c0394` | `corrected_analysis.py`, `shift_analysis.py`, `lust_analysis.py` | `lust_corrected_analysis.json`, `shift_lust_analysis.json`, `lust_comparison.json` |
| Connectivity ablation (post hoc, exploratory) | `docs/protocols/connectivity_ablation.md` | — | `107076a` | `vehicular/connectivity_ablation.py` | `connectivity_ablation.json` |

Earlier campaigns (main campaign, weather/highway extension, shared-initialization replication,
mitigation studies) have their own plans in `docs/protocols/` and are described in the paper's
companion work; their setups were superseded by the final setup above.

Analyses added after the frozen verdicts are labeled exploratory in the paper; their outputs are
`analytic_checks.json` (class-conditional distances), `lust_direction_age.json` (crossing-direction
mix), `p1_review_checks.json` (leave-one-assignment-out and class-conditional refits) and
`predictability_checks.json` (cross-city transfer checks).

## Where each result comes from

| Paper element | Source in `results/noms2027/` |
|---|---|
| Table II (frozen tests) | `primary` of `corrected_analysis.json`, `lust_corrected_analysis.json`, `shift_analysis.json`, `shift_lust_analysis.json` |
| Table III (held-out prediction) | `secondary.leave_one_domain_out` of `shift_analysis.json` and `shift_lust_analysis.json` |
| Fig. 3(a) | `primary.assignment_values_pp` and `metadata` of `corrected_analysis.json`, `lust_corrected_analysis.json` |
| Fig. 3(b), Fig. 4, direction costs | `secondary.from_city_street` / `from_residential` of `shift_analysis.json`, `shift_lust_analysis.json`; distances in `metadata.json` (SHIFT assignments) |
| Fig. 3(c), fog contrast | `lust_direction_age.json` |
| Collaboration gain (P4) | `lust_comparison.json` |
| Connectivity paragraph | `connectivity_ablation.json` |
| Appendix B (robustness) | `p1_review_checks.json`; leave-one-domain-out slopes computed from the frozen assignment values |

Figure scripts: `results/noms2027/figures/fig_p1_v3.py` (Fig. 3; run
`python fig_p1_v3.py <out_dir> <results/noms2027>`) and the exploratory check scripts next to it.
The Monaco scenario map is produced by `vehicular/paper_figures.py`.

## Data and scenarios (not redistributed)

- **BDD100K** (real driving images): obtain it under its own license from the BDD100K website; the
  Supervisely export was used. Pools are built with the commands in `docs/guides/vehicular_main.md`.
- **SHIFT** (synthetic): the official download server was offline during this work; a public mirror
  was used. Pools are built with `vehicular/shift_pools.py`; `results/noms2027/shift_pools_manifest.json`
  lists the SHA-256 of every pool, so a rebuilt pool can be checked against ours.
- **Traffic**: Monaco SUMO Traffic (MoST) and Luxembourg SUMO Traffic (LuST), run in SUMO 1.14.0;
  the exact scenario commits and settings are recorded in the configurations.

## Reproducing a campaign

1. Install the environment in `requirements-vehicular.txt` (Python, PyTorch with CUDA) and SUMO 1.14.0.
2. Build the inputs as in `docs/guides/vehicular_main.md` (traffic, contacts, pools, distances).
3. Check the inputs against the frozen manifest, e.g. `sha256sum -c configs/vehicular/LUST_FROZEN_SHA256`.
4. Run each simulation with
   `python -m vehicular.main_run --config configs/vehicular/<config>.json --assignment <name> --seed <1|2|3> --configuration <full_nominal|unchanged_full_nominal|local>`.
   `scratch/lust_campaign.sh` shows the full loop used for the second city.
5. Run the frozen analysis named in the plan, e.g.
   `python -m vehicular.shift_analysis analyze --configs <configs> --protocol docs/protocols/lust_freeze.md --out <out.json>`.

A simulation takes about 6 minutes on one GPU (NVIDIA RTX PRO 6000).

## Run logs

`results/noms2027/logs/` contains the campaign-level logs (one line per simulation, `ok` or `FAILED`,
with time stamps) and the identity checks showing that the scenario-generic code reproduces the
Monaco inputs, a replay block and the frozen Monaco analyses bit for bit.

## License

Code: MIT (see `LICENSE`). BDD100K, SHIFT, MoST and LuST keep their own licenses.
