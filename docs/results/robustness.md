# Robustness pass — completed

Status: completed research stage. This document preserves its original protocol or assessment; see the [current research record](../RESEARCH.md) for subsequent experiments and decisions.

Reviewed on 2026-09-22. All 186 planned branches completed in the existing
`fl_torch` environment. The original pilot is preserved separately.

Protocol: [Robustness protocol](../protocols/robustness.md). Configuration:
[robustness_config.json](../../robustness_config.json).

## What was tested

- 54 validation branches: three adaptation learning rates, stationary/high-noise/
  high-label conditions, two learning modes, and seeds 11/22/33.
- 84 held-out construction branches: shared versus disjoint regional pools,
  unchanged/noise/label/three blur levels, two modes, and new seeds 44/55/66.
- 48 additional mechanism branches: fixed versus dwell-dependent mixing crossed
  with replay, using disjoint pools and the same new evaluation seeds.
- Equal regional pool sizes (22,500 images), a new 1,000-image test subset disjoint
  from the original pilot's subset, and an equal per-vehicle training budget.
- 12 correctness tests passed. Full-result checks: 424/424. Additional replay,
  budget, source and rate-selection provenance checks: 381/381.

## Optimization concern addressed within this configuration

The predefined stationary-validation criterion selected adaptation learning rate
**0.01**. Warmup remained at 0.03 for every branch; only the post-departure rate was
selected. The mean stationary validation cross-entropy was 1.2892 at 0.01, 1.3006
at 0.003, and 1.3701 at 0.03.

In the calibration local-learning arm, the stationary final accuracy change was
an improvement of 1.17 pp at 0.01, compared with a loss of 4.07 pp at 0.03. The
mean first-round local accuracy loss fell from 3.00 pp to 0.03 pp in this matched
calibration. This substantially reduces the optimization problem seen in the
pilot; it does not establish a universally optimal learning rate.

On the new test images and evaluation seeds, stationary local learning improved
by 0.93 pp on average and regional learning improved by 3.70 pp. The primary
pre-departure accuracy averaged 52.37%.

## Drift effects survive disjoint regional data

Mean excess retention loss relative to the paired stationary control, in
percentage points. Values are mean ± sample SD over three evaluation seeds.
Positive values mean the crossing loses more source-region accuracy than remaining
stationary. These are descriptive estimates, not confidence intervals.

| Disjoint-pool transition | Local adaptation | Full regional averaging |
|---|---:|---:|
| Unchanged generating task | -0.03 ± 0.67 | -0.10 ± 1.21 |
| High Gaussian noise | 6.13 ± 1.29 | 14.53 ± 1.72 |
| High label shift | 15.50 ± 0.46 | 20.43 ± 1.55 |
| Low blur | 0.23 ± 0.70 | 1.70 ± 0.85 |
| Medium blur | 3.53 ± 0.76 | 7.17 ± 1.61 |
| High blur | 8.97 ± 2.44 | 11.37 ± 4.37 |

The blur response increases across the three tested levels. Strong noise, label
shift and blur all produce positive excess retention loss in the disjoint-pool
conditions. The result therefore survives removing shared training identities and
using the lower, validation-selected adaptation rate.

For these high-shift conditions, full regional averaging improved destination
accuracy relative to local adaptation while producing greater baseline-adjusted
source retention loss. The destination accuracies were 45.70% versus 43.90% for
noise, 62.86% versus 61.16% for label shift, and 49.80% versus 45.80% for blur.
This observed trade-off deserves study; it is not evidence that regional
collaboration is generally harmful.

## Replay helps conditionally

Paired effects of adding replay to dwell-dependent mixing. Negative retention-loss
change means replay improved retention. Destination accuracy changes are measured
in the same paired runs.

| Condition | Retention-loss change (pp), mean ± SD | Individual seed changes | Mean destination-accuracy change (pp) |
|---|---:|---|---:|
| High noise | +0.40 ± 2.62 | -1.40, -0.80, +3.40 | +1.03 |
| High label shift | -2.47 ± 1.16 | -3.80, -1.90, -1.70 | -0.04 |
| High blur | -1.63 ± 4.05 | -4.90, -2.90, +2.90 | -0.50 |

Replay improved label-shift retention in all three evaluation seeds. Noise and blur
show seed-dependent effects, including a worsening in one seed. The average blur
improvement is not enough to claim consistent benefit. Fixed-mixing replay shows
the same qualitative pattern. Adaptive mixing alone changes final retention only
modestly in this setup; alpha reaches its 0.3 cap at round 9 of a 30-round visit,
so this is a short early-transition intervention, not a sustained mixing contrast.

## Research assessment and next experiment

Continue the vehicle-centered research. The transition effect survives the main
pilot objections, and the measured benefits of retention mechanisms depend on the
shift and seed. The evidence supports studying severity, adaptation and retention
jointly. It does not yet establish a novel mechanism or universal law.

For the proper experiment:

1. Keep label shift as a precisely controlled reference; use multiple appearance
   families with calibrated, overlapping distance ranges and destination-task
   difficulty references. The current noise and blur levels are not severity-matched.
2. Replicate on a second architecture and dataset, including a driving-data arm
   before making vehicular external-validity claims.
3. Size paired replication around a declared meaningful retention/adaptation effect
   and desired precision. The replay variance under blur is much larger than under
   label shift; three seeds cannot resolve it reliably.
4. Preserve stationary controls, disjoint pools, matched source checkpoints, fixed
   sample/replay budgets, and before-local/after-local/after-mixing measurements.
5. Keep the C²FL-inspired ablation distinct from a faithful reproduction of its
   decentralized protocol and unlimited replay setting.

This pass is exploratory and all planned conditions are reported. Tests passed
for implementation correctness; they do not establish statistical significance,
novelty, convergence or real-world applicability. The larger confirmatory campaign
has not been launched.

## Reproducible artifacts

- [Full report](../../artifacts/robustness/ed68e0f9333c/analysis/report.md)
- [Results figure](../../artifacts/robustness/ed68e0f9333c/analysis/robustness.png)
- [Aggregate tables](../../artifacts/robustness/ed68e0f9333c/analysis/aggregate.csv)
- [Per-run measurements](../../artifacts/robustness/ed68e0f9333c/analysis/per_run.csv)
- [Paired mechanism effects](../../artifacts/robustness/ed68e0f9333c/analysis/paired_mechanism_contrasts.csv)
- [Frozen learning-rate selection](../../artifacts/robustness/ed68e0f9333c/selection.json)
- [Planned runs](../../artifacts/robustness/ed68e0f9333c/resolved_plan.json)
- [Result checks](../../artifacts/robustness/ed68e0f9333c/analysis/checks.json)
- [Additional provenance audit](../../artifacts/robustness/ed68e0f9333c/analysis/additional_audit.json)
- [Source/config/data manifest](../../artifacts/robustness/ed68e0f9333c/manifest.json)

The artifact directory contains source snapshots, regional splits, warmup and final
checkpoints, per-round measurements, training budgets and replay archives. Analysis
can be regenerated without retraining:

```bash
cd /home/john/Downloads/NextConference/fedran
conda activate fl_torch
python -m robustness.analyze artifacts/robustness/ed68e0f9333c
python review_robustness.py artifacts/robustness/ed68e0f9333c
```
