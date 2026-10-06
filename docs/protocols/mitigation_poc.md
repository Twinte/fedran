# Mitigation proof of concept — frozen plan

Status: **frozen 2026-10-06 before any test-pool mitigation run**; requested by the author ("implement each of them to compare"). The study is a proof of concept for the paper's design section; it does not change the frozen severity analyses.

## Methods (configuration keys in `vehicular/main_run.py`, all off by default)

| Name | Key | Mechanism targeted | Rule |
|---|---|---|---|
| A — provenance-aware aggregation (`provenance_nominal`) | `aggregation: provenance` | Contamination of regional aggregates by crossing vehicles (STATUS §5.7) | The server accepts a vehicle's upload only if the region whose model the vehicle last incorporated is the region it is in; otherwise the upload is withheld. Incorporation α = 1, nominal links. |
| B — severity-aware incorporation (`severity_nominal`) | `incorporation: {table, threshold_pp, rounds}` | Arrival gap and forgetting | α = 0.3 by default. In the first 6 rounds (60 s) after a crossing whose predicted gap is ≥ 10 pp, α = 1. Nominal links. |
| C — per-region caching (`cache_nominal`) | `region_cache: true` | Forgetting and the arrival hit on revisits | On a crossing, the vehicle stores its model under the region it leaves and switches to its stored model of the new region if it has one. α = 1, nominal links. |
| Partial baseline (`partial_nominal`) | — | Comparator for B | α = 0.3 always. |

**Severity table for B:** `artifacts/vehicular/mitigation/gap_table.json`. It holds S(warm_s on s) − S(warm_s on d) for every domain pair, computed with shared-initialization warm models (seed 101, not a campaign seed) on validation pools.

**B's parameters were set from data alone, without outcomes:**
- **Threshold 10 pp:** the table has a natural break between 10.4 and 9.0 pp.
- **6 rounds:** the primary horizon of 60 s.
- **α_low = 0.3:** the existing partial configuration.

## Setup

- **Config:** `configs/vehicular/main_most_shared_mitig.json`, equal to `main_most_shared.json` (shared initialization, traffic seed 42) plus the four configurations above. Its output directory links to the same inputs and warm models.
- **Runs:** 9 assignments × training seeds 1–3 × 4 variants = **108 runs** on test pools.
- **Baselines without new runs:** `full_nominal` and `local` of the shared-initialization replication, on the same blocks.
- **Prerequisite:** with all mitigation keys off, the modified runner must reproduce the frozen runner exactly. The identity check (`scratch/identity_check.sh`, validation pools) must show identical transitions and server hashes before any mitigation run.

## Analysis (`vehicular/mitigation_analysis.py`, run once)

**Metric:** absolute supported-class macro accuracy of crossing vehicles (`review_reanalysis._accuracy_rows`). The arrival gap is excluded by design, because it is measured before any method can act.

**Primary:** for each method, `dest_60` (accuracy on the destination 60 s after the crossing) minus `full_nominal`.
- Paired by block and averaged over seeds per assignment.
- 95 % CI over the 9 assignments.
- **improves** if the CI lies above 0; **worsens** if it lies below 0; **no clear difference** otherwise.
- No multiplicity correction; the four comparisons are reported together.

**Secondary:**
- the same differences for `source_before`, `dest_arrival`, `dest_30` and `dest_120`;
- all methods against `local`;
- B against `partial_nominal`;
- process counts: withheld uploads, cache hits, full incorporations.

**Note:** for C, the model in use after a crossing is the cached model of the destination. Retention-loss measures are therefore not comparable for C and are not used.
