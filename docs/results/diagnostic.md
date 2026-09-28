# Diagnostic results: regional incorporation depends on shift and horizon

Reviewed: 2026-09-23. Artifact: [f518464b2500](../../artifacts/diagnostic/f518464b2500/).

## Completion and verification

The full diagnostic completed **105 focal trajectories and 21 resident streams**, with 30 destination rounds, seeds 44/55/66 and alpha values 0/0.1/0.3/0.6/1. This is the full diagnostic, not a smoke run.

- Re-executed artifact analysis: **9,408/9,408 checks passed**.
- Independently recomputed **315 paired outcome rows** from raw source/destination accuracy measurements at rounds 1, 10 and 30; they match the reported contrasts.
- Current recorded source hashes and reused upstream input hashes match the manifest.
- No predictor was fitted and no additional training was performed for this review.

The 105 trajectories are correlated treatment branches within three reused seed blocks. All means and sample SD below are descriptive, not confidence intervals or significance claims.

## 1. The direction of the incorporation effect differs across conditions

The following is the primary round-30 contrast: **full incorporation (alpha 1) versus local adaptation (alpha 0)**. Positive additional retention cost C means incorporating the regional model loses more source accuracy. Positive destination benefit G means it improves destination accuracy.

| Condition | C: additional source loss, mean ± SD (pp) | G: destination gain, mean ± SD (pp) | Source loss from departure: local → full (pp, means) |
|---|---:|---:|---:|
| Unchanged movement | −2.30 ± 0.62 | +2.30 ± 0.62 | −1.33 → −3.63 |
| High noise | +8.30 ± 3.35 | +1.80 ± 1.55 | 3.93 → 12.23 |
| High label shift | +1.60 ± 0.75 | +4.48 ± 1.75 | 14.63 → 16.23 |
| High blur | −2.50 ± 1.30 | +4.07 ± 2.16 | 10.60 → 8.10 |

The high-noise cost is positive in every seed: +11.70, +5.00 and +8.20 pp. Full-incorporation destination benefits are +0.30, +3.40 and +1.70 pp.

For high blur, both endpoints improve relative to local adaptation in every seed: retention costs −3.30, −3.20 and −1.00 pp, and destination gains +5.00, +5.60 and +1.60 pp. In fact, all four tested positive alpha values improve both endpoints for high blur in all three seeds at round 30.

Label shift is already damaging under local adaptation. Its additional incorporation cost is smaller than the high-noise cost, even though its total source loss is larger. This separates damage during local adaptation from the additional effect of incorporating the regional stream.

These comparisons do not establish a ranking at matched distribution severity. Noise, label and blur settings differ in difficulty and construction.

## 2. The sign of the effect can change with the observation horizon

For high blur and full incorporation:

| Destination horizon | Additional source loss C (pp, mean) | Destination gain G (pp, mean) | Per-seed C |
|---|---:|---:|---|
| Round 1 | +2.43 | +5.47 | +0.80, +4.80, +1.70 |
| Round 10 | +0.73 | +4.10 | +0.80, +0.40, +1.00 |
| Round 30 | −2.50 | +4.07 | −3.30, −3.20, −1.00 |

Thus full incorporation hurts relative source retention early, but helps it later, in every seed at these reported horizons.

**This is not recovery of all old knowledge.** Mean source accuracy at departure is 52.37%. Under high blur, full incorporation yields 45.03% after round 1 and 44.27% after round 30. Local adaptation drops from 47.47% to 41.77% over those same endpoints. The comparative advantage changes because the local baseline deteriorates more, not because the regional model restores departure performance.

The immediate incorporation effect is therefore not interchangeable with its 30-round effect. This is a concrete reason to make prediction horizon explicit in the next study.

[Temporal effects figure](../../artifacts/diagnostic/f518464b2500/analysis/temporal_effects.png)

## 3. A smaller per-round mixing coefficient is not necessarily safer over a long visit

Under high noise:

| Alpha | C at round 1 (pp, mean) | C at round 10 | C at round 30 | G at round 30 |
|---|---:|---:|---:|---:|
| 0.1 | +0.17 | +4.73 | +9.90 | +0.40 |
| 1 | +9.23 | +7.07 | +8.30 | +1.80 |

Small mixing reduces immediate damage in this comparison, but its additional cost grows over repeated rounds. At round 30, alpha 1 has lower direct retention cost and higher destination accuracy than alpha 0.1 in each of the three seeds.

This does not mean full incorporation is the right policy: local adaptation still retains substantially more source knowledge under noise. It shows that alpha is a per-round intervention, not a complete measure of cumulative influence. The pattern could reflect repeated attraction to the regional stream, interaction with local updates, or regional-model quality; this experiment does not identify one of these mechanisms conclusively.

The stationary-adjusted noise costs are more similar across positive alpha values (approximately 10.67–11.13 pp). The direct-cost conclusion above should not be silently substituted for a stationary-adjusted conclusion.

## 4. Direct and stationary-adjusted effects answer different questions

Full incorporation improves stationary source accuracy by 2.63 pp relative to local training. Consequently:

| Condition | Direct additional cost C | Cost after subtracting the stationary incorporation effect |
|---|---:|---:|
| Unchanged movement | −2.30 | +0.33 |
| High noise | +8.30 | +10.93 |
| High label shift | +1.60 | +4.23 |
| High blur | −2.50 | +0.13 |

For high blur, incorporation is beneficial compared with local adaptation. Its gain is approximately the gain available in the stationary setting. A near-zero stationary-adjusted mean does not prove equivalence or imply that blur produces no forgetting: source loss remains 8.10 pp with full incorporation.

This distinction also clarifies the previous robustness experiment. Its reported high-blur excess losses were 8.97 pp locally and 11.37 pp regionally, each relative to its own stationary control. The direct regional-minus-local cost in that earlier experiment was actually −0.37 pp on average, with mixed seed signs (+2.40, −2.10, −1.40). We should not describe the new blur result as a demonstrated reversal of the previous direct effect.

The new protocol changes resident count, sampling schedule and focal feedback. Differences between campaigns cannot be attributed specifically to feedback removal without a matched comparison.

## 5. What this contributes to the research question

The result is more informative than a generic claim that distribution shift causes forgetting:

1. The additional effect of regional incorporation depends on the transition condition.
2. Local-adaptation damage and regional-incorporation damage can have very different relative importance.
3. The sign of the comparative retention effect can change with the prediction horizon.
4. Reducing incorporation strength can postpone harm without improving the final trade-off.

These are candidate empirical findings in a controlled CIFAR-10 setting. The study has not established literature novelty, a general law, a predictive model, or driving-data external validity.

The recorded pooled-RGB MMD is about 0.0405–0.0436 for high noise and 0.0466–0.0496 for high blur, despite opposite round-30 incorporation effects. This is a useful warning against interpreting this appearance proxy as a complete predictor. The families are not formally severity/difficulty-matched, and the proxy intentionally does not encode label-prior changes.

At alpha 1, the focal model is exactly the resident broadcast after every round. Its outcome therefore directly reflects resident-model quality relative to the locally adapted vehicle. A complicated gradient explanation should not be preferred before testing this simpler account.

## 6. Recommended next experiment

Keep the vehicle-centered question, but state the prediction target explicitly:

> Given an arriving vehicle and a regional broadcast, can we predict the additional retention cost and destination benefit at a specified future horizon?

The next design should:

- Add intermediate noise levels and additional blur/label region pairs; current high-noise versus high-blur comparisons alone cannot establish a general rule.
- Use new development and evaluation seed/region-pair blocks. Keep all alpha values and horizons from the same block together when splitting prediction data.
- Compare distribution/arrival-performance baselines against destination-regional-model quality and early source-probe effects before adding more elaborate geometry.
- Evaluate horizons separately: a predictor that detects immediate source damage need not forecast the sign of the longer-term benefit.
- Run a matched fixed-stream versus coupled-feedback comparison if making a claim about reciprocal regional collaboration.
- Predeclare meaningful prediction improvements and replication precision before launching a confirmatory campaign. The current three reused seeds cannot determine those thresholds reliably.

Replay and large deployment simulations are secondary until this explanation is resolved. Probe measurements here use privileged validation labels, so any later deployment claim needs a separate information-access and memory-budget design.

## Reproduction

```bash
cd /home/john/Downloads/NextConference/fedran
conda activate fl_torch
python -m diagnostic.analyze artifacts/diagnostic/f518464b2500
python review_diagnostic.py artifacts/diagnostic/f518464b2500
```

- [Main artifact report](../../artifacts/diagnostic/f518464b2500/analysis/report.md)
- [Paired seed results](../../artifacts/diagnostic/f518464b2500/analysis/paired_results.csv)
- [Aggregate results](../../artifacts/diagnostic/f518464b2500/analysis/aggregate.csv)
- [Review summary and per-seed values](../../artifacts/diagnostic/f518464b2500/analysis/review_summary.json)
- [Full per-round contrasts](../../artifacts/diagnostic/f518464b2500/analysis/review_curves.csv)
- [Existing final-horizon trade-off figure](../../artifacts/diagnostic/f518464b2500/analysis/tradeoff.png)
