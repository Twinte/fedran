# Next experiment: vehicle response to regional model incorporation

Prepared: 2026-09-23.

Status: full diagnostic complete and reviewed; see [Diagnostic results](../results/diagnostic.md). This is an exploratory bridge to the main study, not a frozen confirmatory campaign. See [Diagnostic run guide](../guides/diagnostic.md) for launch, resume and analysis instructions.

## 1. Question and purpose

When a vehicle enters a different region, how much does incorporating the destination regional model change source retention and destination adaptation, relative to local adaptation on exactly the same incoming data?

The first objective is to isolate this intervention. Predicting its effect is the subsequent objective. A mixing-strength curve alone is not a novelty claim.

The completed robustness campaign changed the learning mode of the whole federation. Its regional-versus-local contrast is a system-level treatment effect. In particular, local branches update only the two moving vehicles, whereas collaborative branches update all clients. Those results do not isolate the effect of changing only the arriving vehicle's incorporation rule.

## 2. Controlled intervention

Generate a regional broadcast trajectory once per seed and condition, then give the identical trajectory to every focal-vehicle treatment branch. The broadcast evolves over time, but cannot respond to the focal vehicle.

For a focal vehicle state theta at round t:

1. Perform the same four local SGD updates on the same 200 destination observations in every alpha branch.
2. Let u_t be that branch's resulting local model, and b_t the shared regional broadcast after resident training at round t.
3. Set theta_next = (1 - alpha) * u_t + alpha * b_t.

Use constant alpha in {0, 0.1, 0.3, 0.6, 1}. Alpha 0 is local adaptation; alpha 1 replaces the focal model with the broadcast. The latter is an endpoint check: post-mixing performance must equal broadcast performance, and the local update is completely overwritten.

The same examples and minibatch order are used across alpha branches, but local gradients will differ after the trajectories diverge. This divergence is part of the treatment effect.

### Regional trajectory construction

- Reuse the saved A and B warmup checkpoints, regional pools, transforms and client-slot assignment from robustness artifact ed68e0f9333c.
- Use the nine resident slots 1 through 9 in the relevant region. Slot 0 supplies the focal vehicle's data; it is excluded from resident updates and aggregation during this diagnostic.
- All residents start at their region's saved warmup checkpoint. Each performs four minibatches of 50 examples per round, at rate 0.01, followed by full resident-only averaging.
- Cache each round's resident consensus. Resident seeds and sampling must not depend on focal alpha. Generate no separate peer trajectory per alpha.
- For the stationary control, the focal vehicle stays in A and receives an A-resident trajectory. Other conditions use B-resident trajectories and B data for the focal vehicle.
- The original warmup used ten clients. Excluding the focal slot starts at the diagnostic intervention; this is not a claim that the regional checkpoint was trained without that slot.

This deliberately removes focal-to-federation feedback. It estimates the effect of incorporating a fixed regional stream, not the full effect in a coupled C2FL system. Resident count is nine in every diagnostic condition. A later coupled experiment is required before generalizing the mechanism to reciprocal collaboration.

## 3. Implemented first grid

| Choice | Diagnostic setting |
|---|---|
| Dataset / model | Existing CIFAR-10 / SmallCNN |
| Regional data | Existing disjoint pools, 22,500 identities each |
| Seeds | Existing exploratory seeds 44, 55, 66 |
| Conditions | Stay; unchanged movement; high noise; high label shift; low, medium and high blur |
| Incorporation alpha | 0, 0.1, 0.3, 0.6, 1 |
| Destination horizon | 30 rounds |
| Focal training budget | 200 observations / four SGD updates per round, rate 0.01 |
| Replay | None in this diagnostic |
| Evaluation | Existing fixed source/destination tests; arrival, pre-local, post-local and post-mixing |

Total: 7 conditions x 5 alpha values x 3 seeds = **105 focal trajectories**, plus **21 reusable resident trajectories**, each of 30 rounds. Warmup checkpoints are reused. These are three seed blocks, not 105 independent replicates. The completed two-round smoke exercised all seven conditions and five alpha values on one seed, with a smaller test subset; its runtime should not be extrapolated directly to the full evaluation workload.

The noise/label conditions each have only one nonzero severity here. This grid can examine mixing effects; it cannot establish a general severity response or support strong cross-family prediction claims. Return visits, replay, extra architectures and driving data belong to subsequent stages.

## 4. Outcomes and exact comparisons

Measure accuracy in percentage points. Within seed and condition, define F(alpha, H) = source accuracy at departure minus source accuracy after H rounds. Preserve signed values.

Co-report at the primary diagnostic horizon H = 30:

- Additional retention cost C(alpha) = F(alpha, 30) - F(0, 30). Positive means that regional incorporation causes more source loss than local adaptation under the specified fixed broadcast intervention.
- Destination benefit G(alpha) = destination_accuracy(alpha, 30) - destination_accuracy(0, 30).

Plot the paired (G, C) points over alpha. An acceptable trade-off depends on application priorities; do not combine the two into an arbitrary weighted score.

Also report:

- Stationary-adjusted additional cost C_shift(alpha) - C_stay(alpha). This asks whether incorporation has an additional cost associated with the shifted route, beyond its stationary effect. It is a different estimand from C itself.
- Raw source and destination accuracies, macro accuracy and cross-entropy, including arrival.
- Curves over all rounds, with rounds 1 and 10 as secondary summaries.
- Broadcast source/destination performance, to show what the vehicle is incorporating.

Use the same source checkpoint for every condition and alpha within a seed. Source and destination scores under label shift use different priors; do not interpret cross-family destination accuracy as matched task difficulty.

Report each seed's paired contrasts and their mean/sample SD. This reused, three-seed design is exploratory; no equivalence, significance or population-generalization claim follows from it. Do not treat rounds, vehicles or alpha branches as independent replications.

## 5. First-round intervention check

At arrival, use temporary copies of the same vehicle model and a common first-round broadcast to evaluate four states:

1. Neither local update nor mixing.
2. Local update only.
3. Mixing only.
4. Local update followed by mixing.

For any loss L, the contrast L(both) - L(local only) - L(mixing only) + L(neither) measures interaction for this specified one-round intervention. It is not a causal mediation decomposition of the complete 30-round trajectory.

These copies do not change training. Preserve the original checkpoint and keep evaluation examples out of local updates. This check is particularly useful at alpha 1, where both and mixing-only must produce the broadcast exactly.

## 6. Candidate explanatory signals and information access

Before looking at new treatment outcomes, specify a short candidate list:

- Existing distribution descriptors: exact label TV and pooled-RGB MMD, clearly labeled as distinct quantities.
- Destination arrival loss and regional model performance, to account for readily observed model differences.
- Source-loss change produced by temporarily incorporating the regional model on a reserved source probe.
- Magnitude of the regional update and its alignment with source/destination probe gradients. Near-zero gradient norms require an explicit undefined/low-norm flag, not unstable cosine ratios.

Probe observations must be separated from final tests and identified in the manifest. Source probes are privileged diagnostic access unless they come from a separately budgeted archive of actually encountered observations. Destination gradient probes require labels. Do not describe a diagnostic using held-out source data or immediate destination labels as a deployment-ready predictor.

The first diagnostic need not fit a predictor. Its small, reused set of conditions is insufficient for credible claims of prediction across unseen shift types. Save the required measurements so a later development set can compare:

- Baselines using alpha, distribution descriptors and arrival performance.
- An existing task-similarity predictor such as SPOT, reproduced according to its paper.
- The same baseline plus regional-model information.

An immediate mixing probe is already a short-horizon outcome. Its correlation with immediate mixing damage is not a discovery. The substantive test is whether information available early predicts later costs on unseen region pairs beyond strong baselines.

## 7. Decision after the diagnostic

Write a decision memo reporting all conditions and seeds:

- If additional costs are stable enough to characterize and vary across incorporation strengths, proceed to a broader predictor-development design.
- If variation is explained by destination-model quality or arrival difficulty, test and report that simpler explanation before proposing a new metric.
- If effects are small, inconsistent or dominated by optimization artifacts, investigate checkpoint quality and validation-selected training settings. Do not expand a large grid merely to search for a desired pattern.
- If fixed-stream results differ from the previous fully coupled results, run a matched coupled comparison; feedback may matter, but disagreement alone does not identify its mechanism.

No numerical go/no-go threshold is inferred from three seeds. Before confirmatory prediction testing, declare a practically meaningful forecast improvement and precision target, then size independent seed/region-pair replication accordingly.

## 8. Implementation and validation checklist

1. Add an isolated diagnostic runner/configuration; leave completed campaign code and artifacts intact.
2. Validate the reused source, destination, split and configuration hashes; record differences explicitly.
3. Cache resident trajectories and log resident data/step budgets separately from focal budgets.
4. Add focused correctness tests: alpha endpoints, common broadcast across treatments, absence of focal feedback, paired sampling, and the one-round interaction calculation.
5. Run a two-round smoke case in a separate artifact directory. Inspect memory/runtime and check endpoint identities.
6. Freeze the diagnostic config and analysis definitions, then execute and report the bounded grid.

Items 1-5 are implemented and verified: 19 correctness tests and 392 smoke-result checks passed. The full diagnostic was subsequently completed and passed 9,408 artifact checks; `python -m diagnostic.run --analyze` can resume/reproduce it. No additional dataset download is needed. The implemented settings are in [diagnostic_config.json](../../diagnostic_config.json).

## 9. Relation to the paper

Potential paper question: What determines the additional adaptation-retention cost of joining a destination regional federation, and can that cost be predicted from information available shortly after arrival?

This protocol is the attribution step. Stronger claims subsequently require new region pairs, more severity levels, independent replication, a second model/dataset, and a driving-data arm for vehicle-specific external validity. A faithful C2FL implementation remains separate from these controlled diagnostics.

Relevant prior work already identified in the literature review:

- [C2FL](https://arxiv.org/html/2606.18003v1): regional mobility, retention and adaptation.
- [FedAGC](https://openaccess.thecvf.com/content/ICCV2025/papers/Zhang_FedAGC_Federated_Continual_Learning_with_Asymmetric_Gradient_Correction_ICCV_2025_paper.pdf): spatial/temporal knowledge conflicts and gradient correction.
- [SPOT](https://eprints.whiterose.ac.uk/id/eprint/229544/): low-data task-similarity estimation and forgetting-risk prediction.

Novelty cannot rest on mobility, gradient conflict, or forgetting prediction alone. The candidate contribution is a validated explanation and forecast of the additional regional-incorporation effect.
