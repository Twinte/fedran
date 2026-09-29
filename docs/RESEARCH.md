# Regional Distribution Shift, Adaptation and Forgetting in Mobile Federated Learning

Updated: 2026-09-29.

**Current question:** How do the magnitude and type of regional distribution shift affect a moving vehicle's adaptation and retention, and how does regional federated collaboration change those effects?

**Current status:** Pilot (48 branches), robustness (186 branches), fixed-broadcast diagnostic (105 trajectories), prediction development (440 trajectories), and independent prediction evaluation (480 trajectories) are complete. The evaluation passed 42,425 artifact checks; an independent review reproduced 14,400 forecasts and the primary interval. Regional-model information reduces round-30 cost MAE by 0.465 pp (95% interval 0.237–0.694), supporting a positive average benefit but not the declared lower-bound-above-0.5 criterion. Noise accounts for the largest improvement. The development suggestion that the benefit declines with horizon did not reproduce. Strong-blur retention effects remain variable. See [evaluation findings](results/prediction_evaluation.md), [development findings](results/prediction.md), and the [run guide](guides/prediction.md).

This is the current research record. Detailed protocols and results remain linked below. The [previous research outline](archive/research_outline_2026-09-22.md) is preserved as historical material; its hypotheses, novelty labels, implementation claims and proposed three-paper program are not the current plan.

## 1. Motivation and scope

### Author-confirmed scope and completion boundary — 2026-09-25

The actionable build plan is [Vehicular framework implementation](protocols/vehicular_framework.md), including reuse candidates, module contracts, six milestones, a bounded campaign structure and the main-run readiness gate.

The author confirmed that the current vehicle-centered paper **requires SUMO, connectivity and mobility**. These are core experiment components, not optional future validation. Earlier edits that deferred the vehicular layer or made a checkpoint-mechanism study the next prerequisite did not reflect the intended scope. This clarification retains the current vehicle-level research questions; it does not reinstate the archived three-paper program or make global drift transmission the primary question.

The completed pilot, robustness, diagnostic and prediction studies provide controlled supporting evidence. The prediction study is complete as a study, but **the main vehicular experiment and the paper's required experimental program are not complete**.

| Required component | Required output | Current workspace status |
|---|---|---|
| SUMO mobility | Reproducible vehicle positions and regional-transition traces, including dwell times and revisits | Bounded Manhattan fixture exactly reproduced with SUMO 1.22.0; MoST/SUMO 1.14.0 main candidate pinned and smoke-tested; study window pending |
| Connectivity | A declared communication model turning movement and coverage into contact opportunities, deadlines and successful participation | Fixed-rate RSU integration fixture implemented; packet-level comparison and nominal main model pending |
| Regional data assignment | Explicit mapping from regions/conditions to learning distributions, with independent data splits and measured distribution differences | Synthetic west/east CIFAR assignment works; BDD100K train/val images and Supervisely annotations acquired and audited on 2026-09-29; annotation conversion, pixel transforms and regional mapping pending |
| Integrated regional learning | Vehicle models and regional collaboration driven by the mobility and connectivity traces; participation affects the actual updates | Four-vehicle CIFAR integration fixture runs local/full/partial/replay incorporation and passes a resume check; driving-data main runner pending |
| Main experiment and analysis | Vehicle-level arrival degradation, adaptation, retention and return, comparing local learning and regional collaboration under declared mobility/connectivity conditions | Pending on the integrated pipeline |

Implementation order: **SUMO traces → region mapping → connectivity/participation schedule → regional data and learning integration → one end-to-end verification → frozen main experiment → analysis and paper writing**. The verification is an execution gate, not a new open-ended scientific study.

Before the main run, document one bounded configuration: mobility scenario and time window, regional definitions, communication assumptions, learning/data task, comparison methods, paired replication units and compute budget. Preserve the current vehicle-level endpoints and distinguish distribution severity from observed performance loss. Exact scenario and radio-model choices require implementation specification; they are not reasons to change the paper's question.

Additional checkpoint mechanisms, new prediction models, broad architecture sweeps or global-transmission studies are not prerequisites. Add experiments only to satisfy the author's required scope, repair a demonstrated validity issue, or address an explicit later scope change. This replaces the previous recommendation to prioritize a checkpoint-state intervention.


The starting point was a vehicle crossing from region A into region B, where the data distribution differs. The objective is to characterize the severity of that experience and its consequences for the vehicle's learned knowledge.

C²FL provides a relevant regional-learning setting: devices carry local models, collaborate within regions, and combine regional consensus with replay and dwell-time-dependent averaging. Its published formulation and experiments motivate this study, but our implementations so far are idealized controlled baselines and bounded-memory ablations, not a full reproduction of its decentralized protocol. [C²FL](https://arxiv.org/html/2606.18003v1).

The primary unit is the **vehicle's regional transition**: A → B → A in the pilot/robustness campaigns, with the A → B phase isolated in the diagnostic. Its local model, the regional consensus model and an aggregate/global data distribution are different objects. The earlier emphasis on transmission to a global model drifted away from this original question.

The intended contribution is a controlled characterization of:

1. The relationship between regional distribution differences and vehicle-level arrival performance, adaptation and retention.
2. How regional collaboration changes that relationship.
3. When mixing and replay improve retention, with what consequences for destination performance.

These are contribution candidates, not established novelty claims. The fact that distribution shifts can cause forgetting is already known. Task-similarity research also shows that features and output mappings can affect forgetting differently; it does not establish a universal monotonic or intermediate-peak response for this setting. [Lee, Goldt and Saxe](https://proceedings.mlr.press/v139/lee21e.html), [Hiratani](https://arxiv.org/abs/2405.20236).

## 2. Questions and operational definitions

| Question | What is measured | Present coverage |
|---|---|---|
| RQ1: How different are the source and destination distributions? | A configured shift plus an independently computed distance/proxy | Exact label TV; pooled-RGB MMD for noise and blur |
| RQ2: How does that change affect the vehicle on arrival? | Destination performance before any destination update | Recorded in all three campaigns |
| RQ3: What happens during adaptation and on return? | Destination learning curve, source retention loss, return performance | Return recorded in pilot/robustness; diagnostic isolates the destination phase |
| RQ4: How does collaboration alter the response? | Local adaptation versus regional averaging; measurements around individual update stages | Pilot/robustness plus fixed-broadcast diagnostic |
| RQ5: When do mixing and replay help? | Paired changes in retention and destination accuracy at fixed training budget | Exploratory robustness factorial |

Let P_A and P_B be distributions over inputs and labels, and let θ⁻ be the vehicle model immediately before departure. A distribution distance δ_D = D(P_A, P_B) is distinct from an observed learning outcome. The configured severity parameter is also distinct from the measured distance: a noise standard deviation, blur width and label TV are not interchangeable units.

Let A_R(θ) denote accuracy on a fixed held-out test distribution for region R, expressed as a fraction.

| Quantity | Definition or implementation |
|---|---|
| Arrival performance | A_B(θ⁻), before learning or incorporating the destination model |
| Signed source retention loss | F_A(H) = 100 × [A_A(θ⁻) − A_A(θ_H)] after H destination rounds |
| Excess retention loss | F_A,move(H) − F_A,stay(H), pairing seed, method, data layout and training budget |
| Adaptation | Destination accuracy/loss trajectory, final accuracy and mean post-update accuracy over the destination phase |
| Peak-based forgetting | Peak source accuracy on the specified evaluation grid minus final source accuracy; secondary to the fixed departure reference |
| Return performance | Source accuracy immediately on return and after the return phase |
| Pilot recovery time | First return round beginning three consecutive evaluations within 2 pp of departure accuracy; censored at 30 rounds if unmet |
| Update-stage changes | Performance before local training, after local training and after regional incorporation |
| Additional incorporation cost | C(α,H) = F_A,α(H) − F_A,0(H), paired within a fixed regional broadcast stream |
| Destination incorporation benefit | G(α,H) = 100 × [A_B(θ_α,H) − A_B(θ_0,H)] |
| Stationary-adjusted incorporation cost | C_move(α,H) − C_stay(α,H); distinct from direct C |

Positive signed retention loss means degradation; negative values mean improvement. Poor performance on B before the model changes is a transfer problem, not evidence that A has already been forgotten. Within-round changes identify where a performance change appears operationally; they do not by themselves establish a causal mediation mechanism.

Evaluation uses each region's fixed class prior and also records macro accuracy and cross-entropy. The label-shift destination score is therefore weighted differently from the uniform-prior source score. Destination accuracies across different shift types should not be treated as matched task-difficulty comparisons.

## 3. Completed experimental program

A branch is one configured treatment run for one seed. **339 completed treatment trajectories (48 pilot + 186 robustness + 105 diagnostic) do not mean 339 independent replications.** The diagnostic also generates 21 reusable resident streams; these are shared inputs, not 21 extra independent replications. Each condition has three seeds, many branches share a source checkpoint, and calibration reuses the original pilot seed values. Smoke runs are excluded from these counts.

| Campaign | Branches | Purpose | Replication |
|---|---:|---|---|
| Initial pilot | 48 | Establish measurements and a severity response | Seeds 11, 22, 33 |
| Robustness: rate calibration | 54 | Examine optimization and select adaptation rate using validation only | Seeds 11, 22, 33 |
| Robustness: data construction | 84 | Shared/disjoint pools, new appearance family and held-out evaluation | New seeds 44, 55, 66 |
| Robustness: method ablations | 48 | Fixed/adaptive mixing crossed with replay | Same evaluation seeds 44, 55, 66 |
| Fixed-broadcast diagnostic | 105 | Isolate vehicle incorporation strength; 21 shared resident streams | Reused seeds 44, 55, 66 |

The 48 method branches are part of the 186-branch robustness campaign. They are not an additional campaign beyond that total.

### Common setting of the pilot and robustness campaigns

- CIFAR-10 classification; small CNN with 16/32/64 convolution channels, GroupNorm and a 128-unit head.
- Two regions, initially ten vehicles each. Two vehicles exchange regions and later return, preserving regional counts.
- A common 100-round regional warmup. Within each seed, the source checkpoint is cloned across conditions and methods.
- Primary route: A → B for 30 rounds → A for 30 rounds. Rate calibration uses the destination phase only.
- Four local SGD minibatches of 50 examples per vehicle per round; no momentum or weight decay.
- Full participation and synchronous regional communication. The experiments do not model packet loss, mobility traces or radio propagation.
- Local adaptation means no further collaboration after the shared regional warmup; it is not local training from scratch.
- Full regional averaging incorporates the entire destination-region consensus. Separate factorial arms use partial mixing.
- Fixed source and destination evaluation sets, with arrival and before-local/after-local/after-mixing measurements.

The reverse-moving vehicle participates in training. The pilot records both vehicles; the robustness analysis evaluates the primary A → B → A vehicle. Neither direction is counted as an extra independent seed.

### Initial pilot: 48 branches

Eight conditions × two adaptation modes × three seeds:

- Stationary control and a move into an unchanged region.
- Gaussian noise at standard deviations 0.04, 0.12 and 0.24 on [0,1] images, with clipping.
- Label shift q_B = (1−s)q_A + s q_target for s = 0.25, 0.5, 1.0.
- q_A is uniform; q_target assigns 0.18 to each of five classes and 0.02 to each remaining class. Label TV is exactly 0.10, 0.20 and 0.40 for these constructed distributions.

The unchanged level is shared between shift families. Both regions use the same underlying 45,000 training identities, partitioned into client slots. Another 5,000 training images are held out for validation/calibration. Evaluation uses a fixed stratified 1,000-image subset of the official test set.

Warmup and adaptation use learning rate 0.03. The two modes are local adaptation and full regional averaging, without replay.

[Protocol](protocols/pilot.md) · [Configuration](../pilot_config.json) · [Detailed pilot findings](results/pilot.md)

### Robustness: 186 branches

**Rate calibration (54).** Rates 0.003, 0.01 and 0.03 × stationary/high-noise/high-label conditions × two modes × three calibration seeds. Warmup remains at 0.03. Select one adaptation rate using the lowest mean stationary validation cross-entropy over rounds 21–30, averaged equally across modes and seeds; exact ties prefer the lower rate. Shift outcomes and test scores do not enter selection.

**Construction comparisons (84).** Two data layouts × seven conditions × two modes × three new evaluation seeds. Each region has 22,500 training images, with equal class counts before imposing label shift. Region A is identical across layouts; region B either shares A's identities or uses a disjoint half of the training pool. Conditions are stationary, unchanged movement, high noise, high label shift, and Gaussian blur at σ = 0.6, 1.2, 2.4 pixels.

The robustness evaluation uses a new fixed 1,000-image official-test subset disjoint from the original pilot's subset. Because pool size, seeds, evaluation images and adaptation rate differ between campaigns, the two campaigns are not a single-factor before/after comparison.

**Method comparisons (48).** On disjoint pools, cross fixed α = 0.3 versus adaptive α = min(0.3, dwell/30), with versus without replay. Test stationary, high noise, high label shift and high blur across the three evaluation seeds. Full regional averaging (α = 1) is a separate construction baseline, not the fixed-α factorial cell.

The active replay archive holds at most 200 observations, with a separate current-visit reservoir of at most 200 observations for the next crossing. Archive data must actually have been encountered; region tags preserve the old appearance when replayed. Replay uses 50 old plus 150 current examples instead of 200 current examples, preserving four minibatch updates per round. Stationary vehicles have no completed previous visit and do not replay.

Adaptive mixing reaches its cap after nine rounds; the 30-round visit therefore tests a short early-transition adjustment. This bounded-memory implementation differs from the published C²FL unlimited-replay setting.

[Protocol](protocols/robustness.md) · [Configuration](../robustness_config.json) · [Detailed robustness findings](results/robustness.md) · [Frozen rate selection](../artifacts/robustness/ed68e0f9333c/selection.json)

### Fixed-broadcast diagnostic: 105 focal trajectories and 21 resident streams

Seven conditions × five constant incorporation strengths (α = 0, 0.1, 0.3, 0.6, 1) × three reused seeds. Disjoint pools and source/destination warmups come from the robustness campaign. The horizon is 30 destination rounds, with no replay or return phase.

Nine resident slots generate an evolving regional broadcast once per condition and seed; the focal vehicle cannot affect that stream. Every α branch receives identical broadcasts and sample order, performs four local SGD minibatches, then incorporates the broadcast. At α = 1, the local model is entirely replaced. Stationary and unchanged-movement controls are retained. This differs from the earlier coupled federation in resident count, sampling and feedback.

The primary comparison pairs each α with α = 0 at the same horizon, measuring additional source retention cost and destination accuracy benefit. Raw losses and stationary-adjusted costs are reported separately. Validation-probe measurements are privileged diagnostic information; no predictor has been trained.

[Protocol](protocols/diagnostic.md) · [Configuration](../diagnostic_config.json) · [Results](results/diagnostic.md) · [Run guide](guides/diagnostic.md)

## 4. Results to date

All ± values below are **sample standard deviations across three seeds**, not standard errors, confidence intervals or significance claims. “pp” means percentage points.

### Pilot: a signal and an optimization concern

| Condition | Local raw retention loss | Regional raw retention loss |
|---|---:|---:|
| Stationary | 3.33 ± 1.15 | −3.17 ± 0.38 |
| High noise | 7.23 ± 1.25 | 10.37 ± 1.08 |
| High label shift | 17.63 ± 3.04 | 17.27 ± 0.61 |

Mean source accuracy at departure was 52.70%. Stationary local learning already degraded performance, making stationary-adjusted comparisons necessary. This motivated rate calibration rather than attributing every observed drop to movement.

The pilot's full measurements and paired contrasts are in the [pilot report](../artifacts/pilot/ebb2da4dc289/analysis/report.md).

### Validation selects a more stable adaptation rate

The predefined rule selected **0.01**. Mean stationary validation cross-entropy was 1.2892 at 0.01, 1.3006 at 0.003 and 1.3701 at 0.03.

Within this matched calibration, stationary local learning improved by 1.17 pp at 0.01 versus losing 4.07 pp at 0.03. Mean first-round local loss fell from 3.00 pp to 0.03 pp. On the new evaluation seeds and test images, stationary local and regional learning improved by 0.93 and 3.70 pp, respectively. Source departure accuracy averaged 52.37%.

These results address a specific optimization concern within this setup. They do not establish a universally best rate or convergence of the trained models.

### Transition effects persist with disjoint data

The table reports **excess retention loss relative to each method's paired stationary control**, after 30 destination rounds, on disjoint regional pools.

| Transition | Local adaptation | Full regional averaging |
|---|---:|---:|
| Unchanged generating task | −0.03 ± 0.67 | −0.10 ± 1.21 |
| High Gaussian noise | 6.13 ± 1.29 | 14.53 ± 1.72 |
| High label shift | 15.50 ± 0.46 | 20.43 ± 1.55 |
| Low blur | 0.23 ± 0.70 | 1.70 ± 0.85 |
| Medium blur | 3.53 ± 0.76 | 7.17 ± 1.61 |
| High blur | 8.97 ± 2.44 | 11.37 ± 4.37 |

The mean blur response increases across the tested levels. Noise, label shift and blur retain positive excess-loss signals after the optimization and data-overlap checks. Near-zero unchanged-movement estimates are descriptive controls, not statistical equivalence results.

For these high-shift conditions, regional averaging also improves destination accuracy:

| Destination | Local accuracy | Regional accuracy |
|---|---:|---:|
| High noise | 43.90% | 45.70% |
| High label shift | 61.16% | 62.86% |
| High blur | 45.80% | 49.80% |

This is an observed adaptation–retention trade-off in the tested configurations. It does not imply that collaboration is generally harmful or that the shift families are comparable at matched severity.

### Replay benefits depend on the condition and seed

Paired effect of **adding replay to adaptive mixing**, using the same seed and condition. Negative retention-loss change means improved retention.

| Condition | Retention-loss change, mean ± SD | Individual seed changes | Mean destination-accuracy change |
|---|---:|---|---:|
| High noise | +0.40 ± 2.62 pp | −1.40, −0.80, +3.40 | +1.03 pp |
| High label shift | −2.47 ± 1.16 pp | −3.80, −1.90, −1.70 | −0.04 pp |
| High blur | −1.63 ± 4.05 pp | −4.90, −2.90, +2.90 | −0.50 pp |

Replay improves label-shift retention in all three evaluation seeds. Noise and blur include a worsening in one seed. The mean blur improvement is insufficient to claim consistent benefit. Fixed-mixing replay shows the same qualitative pattern.

Adaptive mixing alone changes final retention modestly in this configuration. Its short period below the cap limits what this experiment can establish about longer adaptation schedules.

[Full aggregate results](../artifacts/robustness/ed68e0f9333c/analysis/aggregate.csv) · [Paired method contrasts](../artifacts/robustness/ed68e0f9333c/analysis/paired_mechanism_contrasts.csv) · [Result figure](../artifacts/robustness/ed68e0f9333c/analysis/robustness.png)

### Fixed-broadcast diagnostic: condition and horizon change the effect

The full diagnostic completed 105 focal trajectories and 21 resident streams. All 9,408 artifact checks passed; a separate review recomputed 315 paired summary rows from raw accuracies. Source and upstream input hashes match the run manifest.

At round 30, **full incorporation (α = 1) versus local adaptation (α = 0)** gives:

| Transition | Additional source retention cost C (pp) | Destination benefit G (pp) | Total source loss: local → full (mean pp) |
|---|---:|---:|---:|
| High noise | +8.30 ± 3.35 | +1.80 ± 1.55 | 3.93 → 12.23 |
| High label shift | +1.60 ± 0.75 | +4.48 ± 1.75 | 14.63 → 16.23 |
| High blur | −2.50 ± 1.30 | +4.07 ± 2.16 | 10.60 → 8.10 |

Positive C means incorporation loses more source knowledge than local adaptation; negative C means it retains more. Each displayed direction of the retention effect holds in all three seeds. These families are not matched in severity or task difficulty.

Three findings now guide the paper:

1. **The additional incorporation effect depends on the transition.** Noise adds substantial retention cost, label shift has substantial local-adaptation damage with a smaller additional cost, and high blur improves both final endpoints relative to local adaptation.
2. **The horizon can change the sign of the effect.** Under high blur, full incorporation has C = +2.43 pp at round 1, +0.73 pp at round 10, and −2.50 pp at round 30. The corresponding signs hold in every seed. This is relative benefit as the local baseline deteriorates: source accuracy still falls from 52.37% at departure to 44.27% with full incorporation, versus 41.77% locally.
3. **Small repeated mixing is not necessarily safer at the final horizon.** Under noise, α = 0.1 gives C = +0.17 pp at round 1 but +9.90 pp at round 30; α = 1 gives +8.30 pp at round 30. In every seed, full incorporation has lower direct final retention cost and higher destination accuracy than α = 0.1. This does not make it preferable to local adaptation without defining how adaptation and retention are valued.

Direct and stationary-adjusted effects remain distinct. Full incorporation improves stationary retention by 2.63 pp; the high-blur direct benefit of 2.50 pp therefore corresponds to a stationary-adjusted cost of +0.13 pp. This is not equivalence or absence of forgetting. The earlier robustness experiment's direct high-blur regional-minus-local cost was −0.37 pp, so no cross-campaign reversal has been established.

See [the complete diagnostic assessment](results/diagnostic.md) and [temporal effects figure](../artifacts/diagnostic/f518464b2500/analysis/temporal_effects.png). This is a controlled intervention in one dataset/model, not an identified internal mechanism, a validated predictor, literature novelty, or a full coupled C²FL reproduction.

## 5. What the evidence supports, and what remains open

| Assessment | Evidence or limit |
|---|---|
| The vehicle-level question is experimentally tractable | Matched transitions, stationary controls, per-update measurements and reproducible artifacts are implemented |
| The observed transition effect survives the main pilot objections | Lower validation-selected rate, disjoint pools, new seeds, new test images and an additional appearance family retain a signal |
| Adaptation and retention should be evaluated separately | Destination improvements coexist with greater stationary-adjusted source loss in the tested regional-averaging arms |
| Replay is not uniformly beneficial in these experiments | Label-shift gains are consistent across three seeds; appearance-shift results are mixed |
| A universal severity–forgetting curve is not established | Sparse levels, unmatched noise/blur distances, one model and one dataset |
| The incorporation intervention is isolated in the diagnostic | Resident streams and focal samples are fixed across α; regional feedback is excluded |
| An internal causal mechanism is not established | Controlled incorporation effects do not identify why particular representations or updates help or hurt |
| A new method or theoretical contribution is not established | Current work characterizes existing learning mechanisms; novelty review remains necessary |
| Real vehicular relevance is not yet demonstrated | Vehicles are simulated learning clients; no driving dataset, trace, radio model or physical vehicle experiment has run |

Specific limits to carry into the next design:

- Appearance severity is measured with empirical RBF MMD on fixed 8×8 pooled RGB features, with a source-only bandwidth. It is a descriptive proxy, not a learned-encoder metric, exact population TV, or a universal notion of task difficulty.
- Label TV is exact under the constructed label-prior shift with fixed class-conditionals. It does not measure general joint or concept drift.
- The current study has no concept-shift arm. Feature-only distances and label marginals can miss changes in P(Y|X).
- Models use a fixed, finite warmup budget and modest source accuracy. Destination warmup models are task references, not optimal oracles; joint-training compatibility references are absent.
- Region distributions remain fixed during each run. Time-of-day, weather evolution, client churn and connectivity are not modeled.
- Three seeds per condition do not support broad generalization, precise variance estimates, significance claims or equivalence conclusions. Round-level observations are correlated and cannot replace independent seeds.
- Return-phase data are saved, but a systematic recurrence/recovery study is not yet complete.
- Stationary, moving, local and regional comparisons need their own matched controls; raw loss and excess loss answer different questions.

## 6. Corrections to the earlier framing

The earlier outline also records ALFadapt, the FedRAM method proposal and a broader three-paper program. Those ideas remain in the archive; the completed campaigns did not evaluate ALFadapt or implement the proposed return-prediction retention method.

These decisions prevent superseded claims from being mistaken for current findings.

| Earlier direction or claim | Current treatment |
|---|---|
| Make global drift transmission κ the central paper | Keep the vehicle's regional transition central; κ is optional secondary context |
| Joint-convexity and triangle bounds predict forgetting or additive learning effects | They bound distribution differences under their assumptions; learning hypotheses require additional reasoning and experiments |
| Present local/global drift separation as a new observation | Earlier FL work already distinguishes these cases; novelty cannot rest on that distinction alone |
| Expect intermediate similarity to maximize forgetting | Treat curve shape as an empirical question conditional on task construction and learning setup |
| Treat matched gradient conflict as causal mediation | Matching alone does not establish mediation; any mechanism claim needs a suitable intervention or explicit identification assumptions |
| Treat region-defined data as sufficient for disjoint-support TV identities | Region membership does not imply disjoint distribution support |
| Attach time-varying regional data to a fixed-region-distribution theorem | Time-dependent P_k(t), population changes and sampling require explicit extensions |
| Claim real vehicular evaluation or full C²FL reproduction | Both are pending; completed experiments are controlled CIFAR-10 studies |
| Assume the earlier architecture files and 16-test calibration package exist here | They were mentioned in the old outline but were not available for verification in this workspace |

For optional background, fixed-weight mixtures and a jointly convex divergence satisfy Δ ≤ mean client drift. With finite positive denominator, κ = Δ / mean client drift describes distribution-level transmission. A balanced exchange can preserve the aggregate mixture while individual vehicles undergo substantial changes. None of those statements determines a vehicle model's forgetting.

Likewise, the participation expression in the archived outline is an upper bound, not an additive causal decomposition. Persistent sampling bias can exist without temporal sampling change. This theory is not the empirical basis for the current severity results.

The local/global distinction predates this project: [Casado et al., published online 2021, journal issue 2022](https://link.springer.com/article/10.1007/s11042-021-11219-x). Distributed temporal drift is also established context: [FedDrift](https://proceedings.mlr.press/v206/jothimurugesan23a.html). A targeted literature review narrowed the candidate contribution to explaining and predicting additional regional-incorporation effects at specified horizons; an exhaustive novelty assessment remains open; the old reference catalog is historical, not a fully reverified bibliography.

## 7. Assessing the next experiments

**Prediction study selected 2026-09-24, now completed:** [Forecasting the cost of regional incorporation](protocols/prediction.md). The specified development stage uses eight new seed blocks, 11 conditions and five alpha values (440 focal trajectories). It predicts effects from arrival-time information, using an actual 200-observation source archive and the first 200 labeled destination observations. Final evaluation uses separate seed blocks and intermediate severities; its size is determined from development-only precision planning before evaluation outcomes are generated. Both stages are now complete; the independent evaluation used the frozen 12-seed precision plan. The results do not establish novelty or the stronger meaningful-gain claim.

The focused diagnostic specified in [Diagnostic protocol](protocols/diagnostic.md) is complete: five incorporation strengths received identical resident-model trajectories across treatment branches. Its [results](results/diagnostic.md) now guide prediction, replay and deployment follow-on work. The broader packages below remain candidates.

**Completed supporting-study question:** Can early information about the arriving vehicle and destination regional model predict additional retention cost and destination benefit at a specified future horizon? The immediate work is now the required SUMO–connectivity–learning integration.

The next study should use new seed/region-pair blocks and intermediate shift levels, compare regional-model quality and early-probe baselines before more elaborate predictors, and keep all α values/horizons from a block together when splitting prediction data. A matched coupled-feedback comparison is needed for claims about reciprocal collaboration. The current diagnostic is exploratory; the prediction campaign has now completed development and frozen evaluation. Those results do not establish a general horizon pattern. A checkpoint-state intervention is optional follow-up; the required next stage is the vehicular pipeline specified in Section 1.

**Status: design discussion, not an approved execution grid.** The following packages organize the questions we need to resolve. Choices of datasets, architectures, severity levels, margins, seeds and compute budget remain provisional.

| Candidate package | Question to resolve | Design work required before execution |
|---|---|---|
| N1: Calibrated severity response | Does forgetting track magnitude, shift type, or both? | Keep exact label shift as an anchor; calibrate multiple appearance families over overlapping ranges; specify distance representation, uncertainty and matching tolerances |
| N2: Task difficulty and model state | Does the relationship persist for well-learned, compatible tasks? | Define warmup adequacy, independent validation criteria, destination-only and joint-training references; report attainable performance rather than presume perfect oracles |
| N3: Replication | Is the response specific to this CNN or dataset? | Select a second architecture and dataset; reuse a limited set of informative conditions before expanding the grid |
| N4: Collaboration and retention mechanisms | When do mixing and replay improve the trade-off? | Preserve a factorial comparison, actual total memory accounting, equal per-vehicle sample budgets and paired stationary controls; choose meaningful schedule and memory contrasts |
| N5: Dwell time and recurrence | How do exposure duration and revisits change retention and recovery? | Define short/medium/long visits and repeated routes; distinguish per-round severity from cumulative exposure; specify recovery/censoring and return metrics |
| N6: Vehicular external validity | Do the findings occur in driving-region data? | Choose a defensible prediction task and regional pools; split by source sequence/video; measure scene, lighting and class-composition differences and identify confounds |
| N7: Statistical precision and resources | What effects can the full study resolve? | Declare primary endpoints, meaningful effect sizes, uncertainty targets, replication units, paired analyses and a compute cap before sizing the campaign |

SUMO-driven mobility and connectivity are required by the author-confirmed scope in Section 1. The archived outline retains implementation candidates; exact scenario, dataset and connectivity settings still need to be specified for the vehicle-centered experiment. A traffic simulator should answer an identified question about transition sequences, dwell times or participation; its realism does not by itself validate how data distributions are assigned to geography.

### Decisions to settle in the next assessment

1. **Primary claim and endpoints.** Keep vehicle-level characterization central. Decide whether the main outcome is excess retention loss at a fixed horizon, an adaptation–retention curve, or a declared pair of co-primary outcomes. Choose scientifically meaningful margins before selecting tests.
2. **Severity representation.** Determine what can be matched across families without defining severity through the same learning outcome being explained. Include joint feature–label information if concept shift is added. Matching one distance does not guarantee matching task difficulty.
3. **Core grid and staged expansion.** Select the minimum experiments that can falsify the claim. Use replication endpoints before adding a large factorial of models, datasets and network factors.
4. **Optimization policy.** Specify a fair validation-only tuning budget and warmup criterion for each architecture and method. The selected 0.01 rate belongs to the present configuration, not every future model.
5. **Replication and inference.** Use independent runs/seeds as the replication unit and retain pairing within a seed. Plan precision using the relevant paired contrast, account for noisy three-seed variance estimates, and distinguish exploratory from confirmatory analyses. Do not automatically reuse a fixed “five seeds” rule.
6. **Method attribution.** Decide whether the paper needs a faithful C²FL reproduction, a clearly labeled controlled ablation, or both. Finite versus unlimited replay and full versus partial model incorporation must remain explicit.
7. **External validity and scope.** Choose what evidence is necessary to support a vehicular claim. Defer global κ sweeps, return-prediction retention methods and the old three-paper expansion unless they directly serve that claim.

The current noise and blur experiments do not support a ranking of drift types at matched severity. They also do not justify assuming that replay's variable response is caused by gradient conflict. Those are questions for the next protocol.

### Reporting rules to retain

- Freeze configurations, outcome definitions, analysis choices and stopping rules before the next confirmatory runs.
- Keep held-out test results out of rate selection, checkpoint selection and decisions about which outcomes to report.
- Preserve stationary and unchanged-movement controls, disjoint-pool comparisons and matched pre-departure states where appropriate.
- Account for both the replay archive and any current-visit staging buffer, and preserve equal sample/optimizer-step budgets.
- Report raw retention loss, paired excess loss, destination adaptation and return outcomes with their uncertainty.
- Report null, mixed and adverse results; do not require a particular curve shape or a positive replay effect.
- Claim statistical equivalence only with a declared margin and suitable analysis, not from a small or nonsignificant estimate.
- Treat implementation audits as correctness evidence, not evidence of novelty or statistical significance.

## 8. Artifacts, verification and reproduction

| Resource | Purpose |
|---|---|
| [Pilot protocol](protocols/pilot.md), [pilot_config.json](../pilot_config.json) | Initial protocol and executable settings |
| [Pilot results](results/pilot.md) | Historical pilot findings and limitations |
| [Robustness protocol](protocols/robustness.md), [robustness_config.json](../robustness_config.json) | Robustness plan and executable settings |
| [Robustness results](results/robustness.md) | Detailed completed robustness assessment |
| [pilot/](../pilot/) | Pilot training and artifact-only analysis |
| [robustness/](../robustness/) | Validation selection, data/method comparisons and artifact-only analysis |
| [review_robustness.py](../review_robustness.py) | Additional provenance audit and paired method contrasts |
| [diagnostic/](../diagnostic/), [diagnostic_config.json](../diagnostic_config.json) | Fixed-broadcast runner, configuration and artifact analysis |
| [review_diagnostic.py](../review_diagnostic.py) | Independent contrast recalculation and temporal-effects figure |
| [Diagnostic run guide](guides/diagnostic.md) | Launch, resume and analysis instructions |
| [tests/](../tests/) | Correctness checks for updates, splits, selection, replay and mixing |
| [requirements-pilot.txt](../requirements-pilot.txt) | Declared Python dependencies |

Artifacts are local and excluded by the current version-control ignore rules. The pilot manifest records no Git commit; recorded provenance uses configuration, source and dataset hashes, plus source snapshots for the robustness pass. Packaging and archiving for a paper remain future work.

| Campaign | Artifact directory | Verification |
|---|---|---|
| Pilot | [ebb2da4dc289](../artifacts/pilot/ebb2da4dc289/) | 48 complete branches; 5 correctness tests at the pilot stage; 10 report checks and 59 additional integrity checks passed |
| Robustness | [ed68e0f9333c](../artifacts/robustness/ed68e0f9333c/) | 186 complete branches; expanded suite of 12 correctness tests passed; 424 report checks and 381 additional audits passed |
| Diagnostic | [f518464b2500](../artifacts/diagnostic/f518464b2500/) | 105 focal trajectories and 21 resident streams; full suite of 19 correctness tests passed; 9,408 artifact checks and 315 independently recalculated paired rows |

The checks are not independent statistical tests. Smoke artifacts are stored separately. The original pilot and robustness records use different data splits and should not be pooled into one reported effect.

The environment used was Conda `fl_torch` on an NVIDIA RTX 5060 Ti. Dataset files were reused locally without modification. Configuration files contain the machine-specific data path.

Regenerate reports from saved artifacts without retraining:

```bash
cd /home/john/Downloads/NextConference/fedran
conda activate fl_torch
python -m pilot.analyze artifacts/pilot/ebb2da4dc289
python -m robustness.analyze artifacts/robustness/ed68e0f9333c
python review_robustness.py artifacts/robustness/ed68e0f9333c
python -m diagnostic.analyze artifacts/diagnostic/f518464b2500
python review_diagnostic.py artifacts/diagnostic/f518464b2500
```

The fixed-broadcast diagnostic and both stages of prediction are complete. The implementation includes arrival-only features, P0–P3 baselines, a documented SPOT adaptation, nested seed-block validation, precision planning and artifact audits. The independent review script [review_prediction.py](../review_prediction.py) verifies frozen forecasts and the primary interval. Earlier experiment files remain preserved. See the [prediction run guide](guides/prediction.md) for reproduction commands and comparator limitations.

## Prediction development update (historical assessment before evaluation)

The [reviewed development findings](results/prediction.md) qualify earlier exploratory claims. Strong-noise retention harm persists across all eight new seeds; strong-blur retention benefit does not persist in the new average. Regional-model features help immediate forecasting more than round-30 forecasting. The precision rule selects 12 independent evaluation seeds (480 trajectories), but this does not imply power to establish a meaningful benefit. Next: retain the primary comparison, freeze the reviewed development artifact, and evaluate independently. No scientific evaluation was launched during this review.

## Independent evaluation update — 2026-09-25

The [independent evaluation](results/prediction_evaluation.md) is complete. P2 improves on P1 in 11/12 seeds; the primary gain is 0.465 pp, interval [0.237, 0.694]. P1 is worse than P0, so P2's improvement over the simple baseline is smaller (0.306 pp). The primary meaningful-gain criterion was not met, but neither negligible benefit nor benefit below 0.5 pp has been established. Do not add seeds or revise the endpoint using these outcomes.

The earlier explanation that arrival information steadily loses predictive value with horizon is not supported by the evaluation: relative gains are 0.280, 0.160 and 0.465 pp at rounds 1, 10 and 30. A regional-checkpoint intervention could test model-state effects, but it is optional and is not the next required experiment. The author-confirmed next stage is SUMO mobility, connectivity and regional-learning integration, followed by the main vehicular campaign. See Section 1 for the completion boundary.
