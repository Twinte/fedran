# Robustness pass: plan fixed before running

Status: completed research stage. This document preserves its original protocol or assessment; see the [current research record](../RESEARCH.md) for subsequent experiments and decisions.

The original pilot and its source files remain unchanged. This pass tests whether
the measured transition effects survive optimization, data-pool and method changes.
It is exploratory research with a predefined selection rule, not the full paper's
confirmatory evaluation.

## Stage 1: adaptation learning rate (54 validation branches)

Rates 0.003, 0.01, 0.03 × stationary/high-noise/high-label-shift × local/regional
adaptation × seeds 11,22,33. Warmup always uses 0.03 and 100 rounds; only adaptation
rate varies. A source checkpoint is shared across rates and conditions for each
seed. Thirty destination rounds; no return phase for calibration.

Select one shared rate by minimum stationary validation cross-entropy averaged
over rounds 21–30, both modes and all seeds. Break exact ties toward the lower
rate. Shifted-condition results never enter selection. Freeze `selection.json`
before any evaluation branch. No test metric enters hyperparameter selection.

## Stage 2: data construction (84 evaluation branches)

Use new independent seeds 44,55,66 at the selected rate. Compare shared versus
disjoint regional pools, each containing 22,500 training identities with equal
class counts. Region A is identical across layouts. Unlike the original pilot's
45,000-example regional pools, this matched design controls the available data
count when changing overlap.

Conditions: stay, move unchanged, high noise (sigma .24), high label shift (TV .4),
and Gaussian blur at sigma .6, 1.2, 2.4 pixels. Run local and regional adaptation.
The unchanged case in the disjoint layout shares the generating task, not an
identical finite dataset or pretrained model, so exact trajectory equality is not
required there. Shared-layout controls must still match exactly.

Thirty destination rounds and thirty return rounds. Evaluate a fixed, stratified
1,000-image official-test subset disjoint from the original pilot's test subset.
Calibration uses held-out training data. Test performance is not used to tune rates
or choose which conditions to report.

## Stage 3: mixing and replay (48 additional evaluation branches)

Use disjoint pools and stay/high-noise/high-label-shift/high-blur. Cross fixed
mixing (alpha=.3) versus dwell-time mixing alpha=min(.3,dwell/30), with versus
without replay. Compare against Stage 2 full regional averaging as a separate
reference, not as the fixed-alpha factorial cell.

The active replay archive is capped at 200 observations per vehicle, plus a
separate 200-observation current-visit reservoir for the next crossing. At a crossing, retain a
reservoir of data actually encountered during the completed visit. On the return
crossing, allocate the same 200-entry budget equally between completed visits.
Use 25% replay and 75% current data when history exists: 200 total training examples
and four minibatch updates per vehicle per round in every method. Buffers contain
image IDs and original region tags so recalled images retain their old appearance.
Stationary vehicles have no completed prior visit and therefore no replay.

All clients apply the mixing rule, with dwell time reset only for the two crossing
vehicles. Shared regional pretraining is deliberate: the experiment compares
post-departure behavior from a matched initial state. This is an idealized,
fixed-memory ablation inspired by C²FL, not its full decentralized implementation
or a reproduction of its unlimited replay experiment. See the
[C²FL formulation](https://arxiv.org/html/2606.18003v1).

## Measurements and interpretation

Record the primary A→B→A vehicle on fixed A and B evaluation sets before local
updates, after them and after mixing. The reverse-moving vehicle participates in
training, but does not count as an independent replicate. Preserve signed loss
relative to departure, paired excess over each method's stationary control,
destination accuracy, return accuracy, and first-round local/mixing changes.

Track blur/noise using pooled-RGB MMD with a source-only bandwidth as in the pilot;
these families are not claimed to be matched in perceptual or task difficulty.
Report every condition and seed, with means and sample SDs. Separate the stationary
optimization check from claims about drift. Do not require the result to be positive.

## Execution

```bash
cd /home/john/Downloads/NextConference/fedran
conda activate fl_torch
python -m pytest -q
python -m robustness.run --smoke
python -m robustness.run
python -m robustness.analyze artifacts/robustness/<fingerprint>
```

The runner automatically completes calibration, freezes the rule-based selection,
then runs Stages 2–3. The full pass contains 186 branches. Complete branches resume
without retraining. Source snapshots, config, dataset checksums, split identities,
checkpoints, per-round CSVs and an explicit plan are saved under the fingerprint.
