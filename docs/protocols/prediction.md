# Prediction study: forecasting the cost of regional incorporation

Prepared: 2026-09-24.
Status updated 2026-09-25: development (440 trajectories) and frozen independent evaluation (480 trajectories, 12 seeds) are complete. Scientific settings below remain the original plan. See [evaluation findings](../results/prediction_evaluation.md) and the [run guide](../guides/prediction.md).

This is the next substantive study after feasibility, not another open-ended check of whether the original idea is worth pursuing. It tests a candidate paper claim; success and novelty are not presumed.

## 1. Candidate claim and falsification

**Candidate claim:** At vehicle arrival, information about the destination regional model improves prediction of the additional source-retention cost of incorporating that model at a specified future horizon, beyond distribution descriptors, arrival performance and a local task-similarity probe.

The original motivation remains the severity of the vehicle's regional transition. Prediction is the selected way to test whether our characterization supports a useful, generalizable explanation.

If regional-model features fail to improve held-out prediction, report that result. Do not automatically add architectures or search for a more complicated metric until a favorable result appears. A well-supported characterization of when collaboration helps or hurts remains a possible contribution, but requires its own novelty assessment.

## 2. Targets and prediction cutoff

For the same seed, region pair and broadcast stream:

- C(alpha,H) = source retention loss with incorporation minus source retention loss with local adaptation.
- G(alpha,H) = destination accuracy with incorporation minus destination accuracy with local adaptation.
- Both are in percentage points. Positive C is additional source damage; positive G is destination benefit.
- Primary target: C at H = 30.
- Required companion target: G at H = 30, analyzed separately.
- Secondary targets: C and G at H = 10. H = 1 is an immediate-effect diagnostic.
- Raw source loss, source/destination accuracies and stationary-adjusted C remain in the descriptive report.

**Prediction time is arrival**, before the focal vehicle's first destination update. Only the source model, destination warmup broadcast b0, source archive and first destination batch may supply features. Do not use b1, later broadcasts, future gradients, test outcomes, full-visit sample statistics or the actual later trajectory.

A temporary local gradient probe is permitted using the first destination batch. It changes a disposable model copy, not the training checkpoint, stream or random-number state. Predicting H = 1 from this probe is a near-term diagnostic, not the main generalization claim.

## 3. Information and memory budget

All learned baselines receive the same information budget:

| Input | Access rule |
|---|---|
| Source model | Vehicle checkpoint after its 100-round source warmup |
| Regional model | Destination warmup model available before the first new destination round |
| Source archive | Uniform reservoir of at most 200 labeled observations actually encountered by focal slot 0 during source warmup |
| Destination probe | First 200 labeled observations the focal vehicle will use in destination round 1 |
| Treatment | Alpha and the requested prediction horizon |
| Evaluation data | Never available to feature extraction or predictor fitting on the final holdout |

The archive contains observations, so repeated image identities are possible. Save their encounter provenance and reservoir decisions. No validation examples may substitute for unseen source memories.

Destination labels are assumed available immediately in this supervised study. This is not a label-free deployment claim. Previewing the first training batch does not add 200 extra observations: use that same batch for round-1 training in all alpha branches. No replay is performed.

The source archive is used for measurement only; it does not alter the focal model's training. Temporary feature-computation models, gradients, compute time and additional storage must be reported separately from the 200-observation archive. A small archive is not a bound on total model memory.

Use empirical probe frequencies for predictive label-distance features. Exact constructed label TV and severity settings may be reported as oracle descriptors but must not enter the primary predictor. Shift-family names and condition identifiers are excluded from its inputs.

## 4. Learning environment and development grid

Retain the fixed-broadcast design so prediction is first studied for a clearly specified intervention:

- CIFAR-10, current SmallCNN, ten original client slots per region.
- Region A and B training identities disjoint; reconstruct new pools per seed.
- Warmup 100 rounds at learning rate 0.03, sharing initialization across A/B within seed.
- Nine resident slots generate each destination broadcast stream; focal slot 0 does not feed back.
- Focal and residents use four SGD batches of 50 per round at rate 0.01.
- Destination horizon 30 rounds, no replay, no return phase.
- Alpha values: 0, 0.1, 0.3, 0.6, 1. The alpha-0 branch creates the paired outcome reference.
- Source and destination checkpoints must be newly trained for these seed blocks; do not relabel the earlier warmups as independent data.

Development seeds: **101, 202, 303, 404, 505, 606, 707, 808**. These are eight development blocks, not eight final inferential replications.

| Condition family | Development settings |
|---|---|
| Controls | Stay; unchanged movement |
| Gaussian noise | Standard deviations 0.04, 0.12, 0.24 |
| Gaussian blur | Sigma 0.6, 1.2, 2.4 pixels |
| Label prior | Mixture strengths s = 0.25, 0.5, 1; exact TV = 0.10, 0.20, 0.40 |

Use the existing label target [0.18] x 5 + [0.02] x 5 and uniform source prior.

Development size: **8 seeds x 11 conditions x 5 alpha values = 440 focal trajectories**, **88 resident streams**, and **88 warmup checkpoints** (one A and ten distinct B checkpoints per seed; stay reuses A).

This is a development budget, not a claim that eight seeds achieve statistical precision. All severities are reported; the grid is not selected for large outcome effects.

## 5. Data partitioning and independent evaluation

Reserve 500 training images per class for validation and split the remaining training images into equal disjoint A/B pools per seed, as before. Validation may support explicitly declared optimization checks but does not supply the primary source archive or destination probe.

For development outcome measurement, use the existing robustness 1,000-image official-test subset. Those scores become development labels for forecasting; they are not an untouched confirmatory test.

Before fitting predictors, generate and save a new stratified 1,000-image final evaluation subset from official-test images excluded from both the earlier pilot and robustness test subsets. Use selection seed 9242026. Save its indices and hash without computing performance on it.

Final evaluation uses new seed blocks (1001, 1002, ...), never development or earlier exploratory seeds, and unseen intermediate severities:

| Family | Evaluation settings |
|---|---|
| Controls | Stay; unchanged movement |
| Gaussian noise | 0.08, 0.18 |
| Gaussian blur | 0.9, 1.8 pixels |
| Label prior | s = 0.375, 0.75; exact TV = 0.15, 0.30 |

Each evaluation seed entails **40 focal trajectories, eight resident streams and eight warmups**. These are unseen seeds/region pools and severity settings within known families. They test interpolation, not unseen-family, new-city or new-dataset generalization.

Generate/freeze this evaluation plan before inspecting its outcomes. All conditions, alpha values and horizons sharing a seed remain in the same partition. Random row splitting is forbidden because source checkpoints, broadcasts, data pools and outcome references are shared.

Inference over seed blocks is conditional on this benchmark, severity grid and fixed evaluation-image subset. It is not a confidence statement about all road environments or independent image populations.

## 6. Baselines and candidate predictors

Use simple regularized linear regression first, fitted separately for each outcome and horizon. Do not start with a large predictor that can memorize a small number of region pairs.

| Model | Inputs / role |
|---|---|
| P0 | Development mean outcome for each alpha; no region information |
| P1 | Alpha, empirical label TV, pooled-RGB MMD, source/archive loss, destination arrival loss and a temporary local-update source-loss probe |
| P2 | P1 plus source/archive and destination-probe losses of b0, and source/destination loss changes from temporarily mixing the source model with b0 at the requested alpha |
| P3, secondary | P2 plus normalized regional parameter displacement and gradient magnitude/alignment descriptors |

The main comparison is **P2 versus P1**, so regional information must add value beyond an early local-transfer probe. P2 versus P0 and P3 versus P2 are secondary.

For P1/P2/P3 use alpha, alpha squared, the listed features and alpha-by-feature interactions. Standardize nonconstant columns using training-fold statistics only. Tune ridge penalty over {0.001, 0.01, 0.1, 1, 10, 100}; use the same search budget for each model. Fit the intercept without penalty. Near-zero gradient norms produce a declared missing/low-norm indicator with imputation fitted on training folds, rather than an unstable cosine.

Define the local probe as one full-batch SGD step with rate 0.01 on the first 200 destination observations, followed by empirical source-archive loss measurement. The realized training round still consists of four minibatches; the feature is a cheap hypothetical probe, not a reproduction of the full round.

Source/archive and destination-probe losses are empirical means over the available observations; do not secretly weight them by oracle label priors. Normalize parameter displacement by source parameter norm plus a fixed numerical epsilon.

**Prior-art comparison:** SPOT already estimates task similarity and forgetting risk using a small probe. Before a novelty claim or final evaluation freeze, reproduce its score against the paper/author implementation and document any necessary adaptation to our bounded archive. Do not label the generic P1 probe as a faithful SPOT reproduction. Include the verified score as an additional baseline with the same information access, and include it in the frozen reporting plan. [SPOT, Wang et al., 2025](https://eprints.whiterose.ac.uk/id/eprint/229544/)

Implementation review completed before scientific evaluation: the author CIFAR code uses a loss ratio with a second-minibatch, post-first-step numerator and source validation denominator. Our bounded-memory arrival adaptation substitutes source-archive loss and restricts the probe to the first two destination minibatches. The fitted SPOT comparator uses this ratio, alpha, alpha squared and their score interaction. A separately recorded exponential archive-loss probe is diagnostic only. Exact source hashes, a direct-SGD verification test and deviations are documented in the [run guide](../guides/prediction.md#spot-comparison-and-scope). This is not an end-to-end reproduction.

## 7. Development and selection procedure

Use nested leave-one-seed-block-out prediction within the eight development seeds:

1. Hold all rows from one seed out as the outer development fold.
2. Select the ridge penalty by leave-one-seed-out validation among the remaining seven seeds.
3. Fit scaling, missing-value handling and coefficients only inside the corresponding training fold.
4. Save outer-fold predictions and errors, including unfavorable conditions.
5. Repeat for all eight seeds.

Primary prediction metrics exclude alpha 0 because its targets are identically zero. Controls are reported as sanity cases but excluded from the primary shifted-condition score. Give each of the three shift families equal weight, each severity equal weight within family, and each positive alpha equal weight within severity. Average these losses inside a seed before aggregating seeds.

Use the development folds to estimate variance, diagnose baseline failure and make any feature-definition revisions. Log revisions. After development, lock the feature set, verified prior-art baseline, preprocessing, tuning rules, main contrasts and evaluation size. Fit the final models on all development blocks. No evaluation labels enter tuning.

## 8. Primary evidence criterion and precision planning

Primary metric: mean absolute error (MAE, percentage points) for C at H = 30.

For each evaluation seed, compute d = MAE(P1) - MAE(P2), with the balancing above. Positive d favors regional-model information.

Proposed research threshold: **0.5 pp reduction in forecasting MAE**. This is a declared study-design choice, not an operational vehicle-safety threshold or an effect inferred from earlier results. A lower bound above 0.5 pp in a two-sided 95% paired seed-level t interval would support the specific claim of an improvement exceeding that margin. Otherwise report the estimate and uncertainty; do not convert an inconclusive interval into evidence of equivalence.

Report companion G errors, P0/prior-art comparisons, H = 10 results, per-family results and source/destination curves. These are secondary, not multiple opportunities to replace the primary result. Report RMSE and sign-confusion tables secondarily; use a predeclared +/-1 pp band for near-zero observed C, without treating that band as an equivalence test.

Fix final evaluation seed count **before generating evaluation outcomes**:

- From outer development folds, compute the SD of the seed-level paired MAE difference.
- Use planning SD = 1.5 times that estimate, acknowledging its uncertainty from only eight blocks.
- Choose the smallest n from 12 through 40 for which t(0.975, n-1) * planning_SD / sqrt(n) <= 0.5 pp.
- This is a conservative planning heuristic and a desired interval width, not a guaranteed power calculation.
- If no n <= 40 meets the target, stop at the design boundary and revise the precision target or budget explicitly before evaluation. Do not launch an underpowered campaign and then keep adding seeds after seeing its result.
- Freeze the resulting n and its specific seeds in a separate evaluation manifest.

The candidate range corresponds to **480–1,600 evaluation trajectories**, plus development's 440. It is not authorization to execute the maximum automatically. Benchmark compute/storage during implementation and record the estimate before scheduling. Use a single full evaluation at the frozen size, without outcome-dependent stopping.

## 9. Implementation order and completion gates

1. Add an isolated prediction-study package/config; preserve completed experiment code, artifacts and their fingerprints.
2. Generalize condition construction to the specified numeric levels while preserving common random sampling across severities. Unit-test priors, transform construction and split isolation.
3. Train new development warmups and collect actual source-archive provenance; instrument b0 and the first destination batch before focal learning.
4. Implement outcome extraction, baselines and grouped folds. Add leakage tests and compare the linear solver against a reference implementation.
5. Verify the SPOT adaptation, source/probe budgets, checkpoint immutability, alpha endpoints and common resident streams.
6. Run a separate short smoke case, then the 440-trajectory development campaign. Record runtime/storage estimates and a development report.
7. Lock the final protocol and precision-based evaluation manifest, then execute evaluation and report every planned comparison.

Steps 1–5 and the separate smoke verification are complete: 31 tests passed; development and frozen evaluation smoke audits passed 1,013 and 509 checks respectively. Resource estimates and launch commands are in the [run guide](../guides/prediction.md). The 440-trajectory development and 480-trajectory evaluation campaigns are complete. Their artifact audits passed 38,869 and 42,425 checks respectively; the evaluation models and 12-seed count were frozen before outcomes.

## 10. Limits and subsequent validation

The fixed-broadcast experiment answers a controlled incorporation question. A matched experiment restoring focal-to-region feedback is needed before claiming the same forecast performance in reciprocal collaboration. A second model/dataset and real driving-region data are needed for broader external validity.

The 100-round warmup and selected learning rate are inherited controlled settings, not proofs of task convergence. Regional quality features may explain much of the outcome; that simpler explanation is scientifically useful and should be reported.

This protocol does not assume that a distance-only predictor must fail, that a regional predictor must win, that forgetting increases monotonically with severity, or that replay is required.

Related records: [research record](../RESEARCH.md), [completed diagnostic findings](../results/diagnostic.md), [completed diagnostic protocol](diagnostic.md).
