# Prediction development findings

Reviewed 2026-09-24. Run: [7fe80d628f9e](../../artifacts/prediction/7fe80d628f9e/). The full development campaign completed: eight new seed blocks, 440 focal trajectories, 88 resident streams and 88 warmups. An artifact-only re-audit passed **38,869 checks** and verified 1,320 paired outcome rows and completed analysis checksums. At the time of this development assessment, scientific evaluation had not been frozen or run. It is now complete; the [independent evaluation assessment](prediction_evaluation.md) supersedes the next-step and horizon interpretations below.

## Primary finding

Arrival-time regional-model information provides a small average improvement in forecasting round-30 incorporation cost. P1 MAE is 2.007 percentage points; P2 MAE is 1.862. The **0.145-point improvement (about 7.2%)** is below the predeclared 0.5-point meaningful-gain margin. P2 improves six of eight held-out seed blocks and worsens two, including a 0.687-point deterioration in seed 303. These are nested development estimates, not final confirmatory evidence; overlapping training folds also preclude treating them as independent final-evaluation errors.

| Horizon | P1 cost MAE (pp) | P2 cost MAE (pp) | Improvement (pp) |
|---|---:|---:|---:|
| 1 | 1.707 | 1.088 | 0.619 |
| 10 | 2.218 | 1.849 | 0.369 |
| 30, primary | 2.007 | 1.862 | 0.145 |

The benefit decreases across the measured horizons. A plausible interpretation is that arrival-model features describe immediate incorporation effects better than later learning dynamics. This is a hypothesis, not an identified causal mechanism. Immediate prediction also has a particularly close relationship to the hypothetical arrival-mixing features.

At round 30, P1-to-P2 improvement is 0.408 pp for noise, 0.026 for blur and 0.003 for label shift. The aggregate benefit therefore comes mainly from noise. P3, which adds geometry features, has lower aggregate cost MAE (1.704 pp), but that is a secondary comparison and must not replace the primary P1/P2 contrast after observing these results. Its control-case MAE is worse than P2's (2.559 versus 1.090 pp).

Destination-gain prediction is weaker: round-30 P0 MAE is 1.260 pp versus P1 1.393, P2 1.369 and P3 1.494. Additional features do not outperform the simple baseline on this companion endpoint. The adapted SPOT comparator has round-30 cost MAE 2.642 pp; this does not establish inferiority of the original method outside our documented adaptation.

## What happened to the earlier drift findings?

C is additional source-retention loss relative to local adaptation at the same horizon; positive C is harmful. G is the corresponding destination-accuracy gain. These quantities are not total forgetting.

At full incorporation and round 30:

| Condition | Mean C (pp) | Mean G (pp) |
|---|---:|---:|
| Strong noise, 0.24 | +7.488 | +1.338 |
| Strong blur, 2.4 | +0.700 | +4.800 |
| Full label mixture | +3.038 | +2.833 |
| Stationary | −2.775 | +2.775 |

Strong noise adds retention cost in all eight new seeds (4.8–10.2 pp), consistent with the earlier qualitative finding. Strong blur has positive C in four seeds and negative C in four (−3.7 to +4.4 pp). Thus the earlier three-seed mean retention benefit under strong blur does **not** persist as a general finding in this development sample, although destination gain remains positive in every seed. The runs use newly trained checkpoints and different seed blocks; this is evidence of sensitivity, not a controlled causal attribution to a single changed factor. The old three-seed result remains valid for its recorded run but needs this qualification.

## Next decision

Continue with the predeclared independent evaluation if assessing the existing claim; do not strengthen the claim, lower the margin or switch the primary horizon/model because development was mixed. The precision rule selects **12 new seeds, 480 focal trajectories** with planned interval half-width approximately 0.372 pp. This is a variability-based sample-size calculation, not evidence of adequate power to show a benefit above 0.5 pp. A development mean of 0.145 pp provides no basis to expect that stronger claim to pass.

The next operation is an explicit freeze followed by evaluation using the [run guide](../guides/prediction.md). Review and interpretation in this session did not freeze predictors or launch further training. If a different research question is chosen instead, record it as a development-informed revision and preserve the original comparison.

## Resources and evidence

Recorded source-warmup plus group durations total about **10.1 minutes**, excluding startup, domain construction outside group timers and regression analysis. Artifacts occupy approximately **2.08 GB**. These measured components supersede the rough 55-minute smoke extrapolation for planning on this machine, but are not total wall-clock runtime.

Sources: [generated report](../../artifacts/prediction/7fe80d628f9e/analysis/report.md), [seed metrics](../../artifacts/prediction/7fe80d628f9e/analysis/seed_metrics.csv), [paired errors](../../artifacts/prediction/7fe80d628f9e/analysis/primary_paired_errors.csv), [outcomes](../../artifacts/prediction/7fe80d628f9e/analysis/outcomes.csv), [precision plan](../../artifacts/prediction/7fe80d628f9e/analysis/precision_plan.json), [audit](../../artifacts/prediction/7fe80d628f9e/analysis/audit.json).
