# Vehicle transition pilot

Status: completed research stage. This document preserves its original protocol or assessment; see the [current research record](../RESEARCH.md) for subsequent experiments and decisions.

This protocol supersedes the global drift-transmission experiment as the immediate
task. Its unit of analysis is the vehicle that moves A → B → A. The full experiment
will be designed only after the user reviews this pilot.

## Frozen initial settings

- CIFAR-10, small CNN (16/32/64 convolution channels, GroupNorm, 128-unit head).
- Two regions; 20 vehicles, initially 10 in each region; full participation.
- Seeds 11, 22, 33 independently set partitions, initialization and data draws.
- Common regional warmup: 100 rounds. Clone the A checkpoint across all conditions
  and both adaptation modes; pretrain B separately at the same fixed budget.
- 200 examples sampled with replacement per client per round; four minibatches of
  50; SGD learning rate 0.03, no momentum, weight decay or augmentation.
- At departure, exchange vehicle 0 and vehicle 10. Train 30 rounds at the
  destination, swap them back, then train another 30 rounds.
- Local adaptation: focal vehicles retain their models and receive no regional
  updates after warmup. Irrelevant background clients are not simulated in this arm.
- Regional adaptation: every client performs local SGD; equally average models
  within the current region, then broadcast the regional model to its members.
- No replay or adaptive mixing. This is an idealized baseline, not full C²FL.

`pilot_config.json` is the machine-readable specification. A configuration/source/
dataset/version fingerprint isolates results; complete branches can be resumed.

## Conditions (48 complete branches)

1. Stay in A (and corresponding stationary B vehicle).
2. Cross into a statistically identical region.
3. Gaussian noise: standard deviations 0.04, 0.12, 0.24 on [0,1] pixels, clipped
   to [0,1]. Clean class proportions remain uniform. Perturbations are fixed per
   image and common random numbers couple severities.
4. Label shift: uniform q_A; q_target = [0.18]×5 + [0.02]×5;
   q_B = (1-s)q_A + s q_target, with s=0.25, 0.5, 1.0. Exact label TV is
   0.10, 0.20, 0.40. Every class remains present.

The unchanged level is shared by both shift families, not duplicated. Eight
conditions × two adaptation modes × three seeds = 48 branches. Both moving vehicles
are recorded; A→B→A is primary. The reverse direction has a severity-dependent
initial B checkpoint and must be analyzed separately, not pooled as another seed.

## Data integrity and calibration

Use the existing trusted CIFAR-10 files read-only. Record their SHA-256 checksums.
Hold out 500 training images per class for calibration/validation. Partition the
remaining training identities by class into disjoint client slots within a region.
Both regions share the underlying identity population and slot partition; their
transform or class sampling probabilities differ. Common random sampling streams
are coupled by client slot across regions and conditions, so an unchanged-region
crossing has an exact matched trajectory. Aggregation uses a fixed slot order.
Recurring training images are
therefore possible across regions. This controlled pilot does not assert geographic
or identity-independent generalization.

Use a fixed stratified subset of 1,000 official test images (100/class), shared
across seeds and independent from train/validation. Apply destination appearance
transformations to this held-out set. Compute class-weighted accuracy and loss under
each regional prior; also save macro accuracy. Never train or tune on test images.

Calibrate appearance with empirical RBF MMD on fixed 8×8 RGB average-pooling features
using 500 validation images and a source-only median bandwidth. This is a modest
model-independent proxy, not a pretrained-encoder metric or exact population TV.
The pilot only checks whether it orders the configured severity levels sensibly.

## Measurements

Evaluate both fixed regional test sets on each focal vehicle at arrival, before
local SGD, after local SGD and after aggregation, every round. A and B test sets
do not change at return. Save accuracy, macro accuracy and cross-entropy loss.

- Arrival performance: B accuracy before any B update.
- Primary retention loss: A accuracy at departure minus A accuracy after 30 B
  rounds, in percentage points. Keep signed values (negative = improvement).
- Adaptation: full B curve, final accuracy and mean accuracy across the 30 rounds.
- Report destination-only warmup performance as a finite-budget task reference.
- Peak forgetting: peak observed A accuracy through the B phase minus final A accuracy.
- Return: A accuracy before the first return update; final A accuracy; first round
  starting three consecutive evaluations within 2 pp of departure A accuracy.
  Unrecovered runs are censored at the 30-round horizon.
- Report differences from the paired stay-in-A condition, plus within-round changes
  attributable operationally to local updates versus regional aggregation.

No joint-training oracle, mechanism intervention, non-monotonicity significance
test, equivalence claim or full vehicular simulation is part of this pilot.

## Running in the existing environment

```bash
cd /home/john/Downloads/NextConference/fedran
conda activate fl_torch
python -m pytest -q
python -m pilot.run --smoke
python -m pilot.run
python -m pilot.analyze artifacts/pilot/<fingerprint>
```

Optional subset: `python -m pilot.run --seeds 11 --conditions noise_high --modes regional`.
Resume with the same full command. Short smoke runs use a separate artifact root
and cannot be confused with the full pilot. Do not change code/config mid-campaign.

Analysis reads saved CSV/JSON only. It produces per-run tables, paired contrasts,
seed means and sample standard deviations, figures and a report. Three seeds are
for feasibility/variance diagnosis; displayed SDs are not confidence intervals.

## Review before the full experiment

Confirm control equality, checkpoint matching and train/test separation; inspect
source learning above chance, target task learnability, calibration ordering,
floor/ceiling effects, between-seed variability, actual runtime and memory. Report
unexpected or null effects. A large forgetting effect is not a validity criterion.
Additional tuning or a larger campaign must be motivated by the pilot evidence and
agreed with the user; pilot completion does not launch the full experiment.
