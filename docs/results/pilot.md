# Vehicle transition pilot — completed

Status: completed research stage. This document preserves its original protocol or assessment; see the [current research record](../RESEARCH.md) for subsequent experiments and decisions.

Completed on 2026-09-21 using the existing `fl_torch` Conda environment and NVIDIA
RTX 5060 Ti. Configuration: [pilot_config.json](../../pilot_config.json). Protocol:
[Pilot protocol](../protocols/pilot.md). Training was limited to the agreed pilot.

## Execution and verification

- 48/48 branches: 8 conditions × 2 adaptation modes × 3 seeds.
- CIFAR-10; 20 vehicles; two regions; common 100-round regional warmup;
  30 destination rounds followed by 30 return rounds.
- 5 correctness tests passed, including vectorized-client equivalence to ordinary
  independent SGD. The short real-data smoke test passed all 4 artifact checks.
- Full pilot: 10/10 report checks and 59/59 additional integrity checks passed.
- All 34,944 metric records were finite and complete. The unchanged-region and
  stationary controls matched exactly over all recorded accuracy/loss curves.
- The source checkpoint was shared across treatments within each seed. Mean source
  accuracy before departure was 52.70% (sample SD 1.28 percentage points).
- Appearance calibration increased across low/medium/high noise for all seeds.

## Initial findings

Numbers below are mean ± sample SD across three independent seeds, in percentage
points. They are descriptive pilot estimates, not confidence intervals or formal
significance claims. Positive retention loss means A accuracy decreased after the
30-round stay in B.

| Condition | Adaptation after departure | Raw A retention loss | Excess loss versus matched stay control |
|---|---|---:|---:|
| High noise | Local | 7.23 ± 1.25 | 3.90 ± 2.01 |
| High noise | Regional | 10.37 ± 1.08 | 13.53 ± 1.46 |
| High label shift | Local | 17.63 ± 3.04 | 14.30 ± 1.93 |
| High label shift | Regional | 17.27 ± 0.61 | 20.43 ± 0.95 |

The stationary local-adaptation control lost 3.33 ± 1.15 pp, whereas the regional
control gained 3.17 ± 0.38 pp. Baseline adjustment is therefore essential for
interpreting the region-crossing effect; raw degradation alone overstates the
noise-induced loss in the local arm.

At high noise, final destination accuracy was 41.20% locally and 45.70% with
regional collaboration. At high label shift it was 56.29% and 61.27%, respectively.
The observed benefit for destination adaptation did not guarantee better retention
of A. This supports studying adaptation and retention as separate outcomes.

The mean retention-loss curves increase across the tested nonzero severity levels
for both shift families in this pilot. The four levels and three seeds are
insufficient to establish a general curve shape or a universal severity law.

## Review before expanding

The pipeline is operational and produces a measurable transition response. Before
committing to the full experiment, review the local control's degradation, the
finite-budget warmup and optimization settings, and the desired degree of
independence between regional image pools. Common image identities and random
sampling streams deliberately strengthen this pilot's matching, but require a
separate-pool robustness condition in the definitive experiment.

The current regional learner uses synchronous averaging, ideal connectivity and no
replay. It is not a full reproduction of C²FL. Pooled-RGB MMD is a calibration proxy;
pretrained-feature or joint-distribution distances belong in the next protocol.
No larger experimental campaign has been started.

## Artifacts

- [Full result report](../../artifacts/pilot/ebb2da4dc289/analysis/report.md)
- [Severity-response figure](../../artifacts/pilot/ebb2da4dc289/analysis/severity_response.png)
- [Transition curves](../../artifacts/pilot/ebb2da4dc289/analysis/transition_curves.png)
- [Per-run measurements](../../artifacts/pilot/ebb2da4dc289/analysis/per_run.csv)
- [Paired comparisons](../../artifacts/pilot/ebb2da4dc289/analysis/paired_vs_stay.csv)
- [Integrity audit](../../artifacts/pilot/ebb2da4dc289/analysis/integrity_audit.json)
- [Configuration, code and dataset hashes](../../artifacts/pilot/ebb2da4dc289/manifest.json)

Each seed directory also contains split indices and pre-departure checkpoints;
each branch contains round-by-round measurements and final focal-vehicle models.
