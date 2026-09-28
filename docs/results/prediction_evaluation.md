# Independent prediction evaluation

Evaluation completed 2026-09-24; research record finalized 2026-09-25. Frozen evaluation: [a490f457206b](../../artifacts/prediction-evaluation/a490f457206b/), using predictors from development [7fe80d628f9e](../../artifacts/prediction/7fe80d628f9e/). All **480 focal trajectories, 96 resident streams and 96 warmups** completed over the predeclared 12 seed blocks (1001–1012). Evaluation uses intermediate severities and a separate 1,000-image test subset. Predictors were frozen before these outcomes and were not refitted.

## Primary result: positive benefit, meaningful-gain criterion not met

At round 30, P1 mean absolute error is **2.3759 pp**, versus **1.9104 pp** for P2. Adding regional-model features reduces error by **0.4654 pp**, approximately 19.6% relative to P1. The paired seed-level 95% t interval is **[0.2367, 0.6942] pp**. P2 improves on P1 in **11 of 12 seeds**.

The interval is above zero, providing evidence of a positive average improvement under this fixed benchmark. However, the predeclared success criterion required its lower bound to exceed **0.5 pp**. **That primary criterion was not met.** The interval includes 0.5: this also does not establish that the true improvement is below the margin or practically negligible. Do not add seeds, change the margin or replace the primary model/horizon after this result.

P0's round-30 MAE is 2.2164 pp, better than P1's. P2 improves over P0 by only **0.3060 pp**. Thus the P1/P2 result must be presented alongside the simple baseline; P1 is not the best available comparator in evaluation.

These intervals quantify seed variability conditional on frozen development predictors, this architecture/dataset, severity grid and common evaluation image set. They are not uncertainty estimates over all driving environments or repeated model-selection campaigns.

## The horizon explanation needs revision

| Horizon | Development P1−P2 MAE (pp) | Independent evaluation P1−P2 MAE (pp) |
|---|---:|---:|
| 1 | 0.619 | 0.280 |
| 10 | 0.369 | 0.160 |
| 30, primary | 0.145 | 0.465 |

The earlier suggestion that regional information steadily loses value with horizon does **not** reproduce. In evaluation, its largest aggregate benefit occurs at round 30. P2's absolute error still grows with horizon, but that is different from whether its advantage over P1 shrinks. The distinction corrects the earlier development-based interpretation.

Development and evaluation differ simultaneously in seeds, severity levels and outcome images. Their contrast cannot isolate the cause of the changed horizon pattern. Arrival-only information becoming outdated remains a possible mechanism in principle, but this experiment does not demonstrate it.

## Shift families and secondary models

Round-30 additional retention-cost prediction:

| Family | P1 MAE (pp) | P2 MAE (pp) | P1−P2 (pp) |
|---|---:|---:|---:|
| Noise | 3.3411 | 2.2890 | 1.0521 |
| Blur | 2.1161 | 2.0174 | 0.0986 |
| Label shift | 1.6704 | 1.4249 | 0.2455 |

The largest incremental value is again under noise, as in development. These family comparisons are descriptive secondary analyses, not separately confirmed mechanisms or multiplicity-adjusted discoveries. P2 does not uniformly help: at round 10 it worsens blur and label-shift errors, and its round-30 control MAE is 1.2323 versus P1's 1.1450.

P3 has the lowest round-30 shifted-condition MAE, **1.6438 pp**, but its control MAE is **3.2532 pp**. Geometry features are a candidate for further study, not a substitute primary result or a uniformly superior model. The adapted SPOT baseline has round-30 cost MAE 2.2903 pp; conclusions apply to our adaptation only.

Destination-gain prediction improves only slightly: round-30 P0 MAE 1.2223, P1 1.2426 and P2 1.1986 pp (rounded values; the generated table reports three decimals). This supports keeping retention cost and destination gain as separate outcomes rather than assuming one predictor solves both.

## Descriptive incorporation effects

At full incorporation, round 30:

| Evaluation condition | Mean additional source cost C (pp) | Mean destination gain G (pp) |
|---|---:|---:|
| Noise 0.08 | +0.583 | +1.258 |
| Noise 0.18 | +5.550 | +1.100 |
| Blur 0.9 | −1.258 | +2.500 |
| Blur 1.8 | +0.142 | +2.992 |
| Label mixture 0.375 | −1.958 | +2.411 |
| Label mixture 0.75 | −0.150 | +3.070 |
| Stationary | −1.683 | +1.683 |

C is relative to local adaptation, not total forgetting. Noise 0.18 has positive C in 11 of 12 seeds. Blur 1.8 has positive C in seven seeds and negative C in five. The evaluation did not repeat development's highest severity levels; do not treat these as matched-severity replication of noise 0.24 or blur 2.4. Stationary incorporation also helps on average, so movement-specific claims need stationary-adjusted contrasts.

## Optional mechanism follow-up (superseded as the next priority)

Author clarification, 2026-09-25: the required next work is SUMO mobility, connectivity and learning integration for the main vehicular experiment. The following mechanism proposal is optional and must not delay that work. See the [current scope](../RESEARCH.md).

The most repeatable descriptive pattern is that regional features provide more incremental predictive value under noise than blur. To investigate a cause, the next useful design is a **matched regional-checkpoint intervention**: hold the source checkpoint, destination data distribution, focal sample schedule and incorporation strength fixed, while deliberately varying the regional checkpoint available at arrival. Generate the resident stream consistently from each checkpoint and measure both source cost and destination gain. Select checkpoint variants by training schedule or validation-only criteria, never final outcome performance.

This would test whether regional-model state changes outcomes within the same distribution, instead of attributing a cross-family correlation to a mechanism. Changing checkpoint training age also changes geometry and quality together; it identifies a checkpoint-state intervention, not an isolated causal effect of scalar accuracy. Separating geometry from quality would need further controls. A later-observation predictor is a separate question because it changes the information budget.

Specify that follow-up's contrasts, paired seed blocks and budget before implementation. Do not promote P3 to the primary model using this evaluation set and report the same set as a new confirmation. No follow-up mechanism campaign was launched in this session.

## Verification and reproducibility

- Main artifact audit: **42,425 checks passed**.
- Independent [review script](../../review_prediction.py): recalculated **14,400 frozen forecasts**, **1,800 seed-level MAE entries**, and the primary confidence interval. All matched.
- [Review summary](../../artifacts/prediction-evaluation/a490f457206b/review/summary.json), [generated report](../../artifacts/prediction-evaluation/a490f457206b/analysis/report.md), [primary inference](../../artifacts/prediction-evaluation/a490f457206b/analysis/inference.json), [frozen plan](../../artifacts/prediction/7fe80d628f9e/frozen/plan.json).
- Recorded source-warmup plus group time: about **11.0 minutes**; excludes startup, transforms outside group timers and analysis. Artifact size: about **2.27 GB**.

![Frozen evaluation prediction errors](../../artifacts/prediction-evaluation/a490f457206b/review/prediction_errors.png)

Reproduce the independent review without training:

```bash
conda activate fl_torch
python review_prediction.py artifacts/prediction-evaluation/a490f457206b
```
