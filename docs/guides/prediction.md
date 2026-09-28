# Run the arrival-time prediction study

Implemented and smoke-tested on 2026-09-24 in Conda `fl_torch`. The full development campaign has now completed as [7fe80d628f9e](../../artifacts/prediction/7fe80d628f9e/); see [reviewed findings](../results/prediction.md). Scientific evaluation is also complete as [a490f457206b](../../artifacts/prediction-evaluation/a490f457206b/); see the [independent assessment](../results/prediction_evaluation.md). Commands below are retained for reproduction, not instructions to add evaluation seeds. Scientific choices are in the [protocol](../protocols/prediction.md); settings are in [prediction_config.json](../../prediction_config.json).

## Start development

```bash
cd /home/john/Downloads/NextConference/fedran
conda activate fl_torch
python -m prediction.run --dry-run
python -m prediction.run --fit
```

The preflight checks configuration and dataset identity and prints the run size. The second command trains **440 focal trajectories, 88 resident streams and 88 warmups** (8 source, 80 destination; stationary conditions reuse the source checkpoint), then audits and fits the predictors. It uses eight new seed blocks, 11 conditions and five incorporation strengths. No evaluation campaign starts automatically.

Dependencies are declared in [requirements-prediction.txt](../../requirements-prediction.txt). The existing environment already contains them. The configured CIFAR path is read-only input; update `data_dir` in the config if moving machines.

The runner prints `OUTPUT /.../artifacts/prediction/<fingerprint>`. Keep that path. Repeating the same command verifies and skips completed groups; interrupted groups restart from their recorded warmup. Configuration, source, dataset and environment identify the run. Do not change experiment source midway through a campaign: analysis and freezing check its recorded hashes. Earlier experiment packages and configurations are unchanged.

To collect first and analyze separately:

```bash
python -m prediction.run
python -m prediction.analyze artifacts/prediction/<fingerprint>
```

Replace `<fingerprint>` with the actual directory name; it is a placeholder, not literal shell syntax.

## Inspect development before freezing

Open `analysis/report.md` in the output directory. The primary comparison is P1 versus P2 for additional source-retention cost at round 30. Positive `MAE(P1) - MAE(P2)` favors regional-model information.

- `predictions.csv` contains nested out-of-fold predictions; entire seed blocks stay together.
- `seed_metrics.csv` contains balanced errors, including family and control diagnostics.
- `primary_paired_errors.csv` records the seed-level primary differences.
- `folds.json` records fold membership, penalties and training-fold preprocessing.
- `audit.json` records stream, archive, split and endpoint checks.
- `precision_plan.json` selects the evaluation size using development variability only.

All predictors train on shifted, positive-alpha rows. Controls are sanity predictions; alpha-zero outcomes and predictions are fixed at zero. Family/severity/alpha weights are balanced within seeds. Ridge minimizes weighted mean squared error plus the declared penalty on standardized coefficients; exact tuning ties prefer the larger penalty. Features use empirical archive/arrival labels, never configured severity or outcome images.

If no size between 12 and 40 independent evaluation seeds meets the declared precision rule, freezing fails. Resolve that design limitation before scientific evaluation. A favorable development result is not final evidence.

## Freeze and run evaluation separately

After reviewing development, substitute its actual path in these commands:

```bash
python -m prediction.freeze artifacts/prediction/<fingerprint>
python -m prediction.run --stage evaluation --development artifacts/prediction/<fingerprint> --dry-run
python -m prediction.run --stage evaluation --development artifacts/prediction/<fingerprint> --fit
```

Freezing saves the exact predictor coefficients, evaluation seeds and precision-based sample size. Evaluation uses those predictors without refitting, new seed blocks, intermediate severities and 1,000 test images disjoint from both previous test subsets. Outputs go to `artifacts/prediction-evaluation/<fingerprint>/`. `analysis/inference.json` reports the paired seed-level 95% interval and whether its lower bound exceeds the predeclared 0.5 percentage-point improvement margin. Do not add seeds after observing evaluation results.

## Verification and resource planning

```bash
python -m pytest tests -q
python -m prediction.run --smoke --fit
```

Verification completed: **31 tests passed**; development smoke **1,013 artifact checks**; frozen evaluation smoke **509 checks**. Development smoke has 100 focal trajectories; evaluation smoke has 50, with only two learning rounds. Smoke evaluation deliberately uses development images and never consumes the reserved scientific evaluation subset. These outputs are execution checks, not research findings.

Verified artifacts:

- [Development smoke report](../../artifacts/prediction-smoke/b6fdf98b47ba/analysis/report.md).
- [Frozen evaluation smoke report](../../artifacts/prediction-smoke-evaluation/824e97a8db3f/analysis/report.md).
- [Resource calculation](../../artifacts/prediction-smoke/b6fdf98b47ba/resource_estimate.json).

The development smoke occupies about 103 MB; its recorded feature-stage GPU allocation peaked at about 1.32 GB (not whole-run peak memory). Full development entails 24,992,000 training-example presentations and about **1.98 GB of raw checkpoint parameters**, plus sample records, tables and filesystem overhead. Evaluation adds about 180 MB of raw checkpoint parameters per seed: 2.16–7.20 GB over the allowed range, before overhead.

A simple example-count extrapolation from smoke gives roughly **55 minutes for development**, excluding startup, transforms, disk overhead and nested regression. This is a rough planning estimate, not measured full-settings runtime or an upper bound: the smoke uses much smaller batches, archives and test subsets. Record actual full-run timings before scheduling the larger evaluation. Individual warmup/group completion files and feature-access records retain timings and memory measurements.

## SPOT comparison and scope

The comparator was checked against the [SPOT paper](https://eprints.whiterose.ac.uk/id/eprint/229544/) and [author code at commit c3c83f1](https://github.com/wang-xulong/SPOT/tree/c3c83f12f39a9f2b0861fd2318fc119854c53dfb). Exact file hashes and adaptation details are saved in [spot_reference.json](../../prediction/spot_reference.json).

The author's CIFAR script computes `1 - new_task_first_loss / basic_loss`; its helper captures the second minibatch loss after the first optimizer step and overwrites that value across epochs. Our arrival-only adaptation uses source-archive loss as the denominator and second destination-minibatch loss after one SGD step as the numerator. Both minibatches belong to the same first 200 destination examples subsequently used for round-one training. A unit test checks this against a direct SGD calculation. The source checkpoint remains unchanged.

This is a bounded-memory arrival-time adaptation, **not an end-to-end SPOT reproduction**. A separate exponential source-archive probe score is saved for inspection but excluded from fitted predictors. The generic P1 full-batch probe remains a separate feature. Neither the adaptation nor the prediction experiment establishes novelty by itself.

The source archive is sampled from actual warmup encounters; it may include repeated observations and training familiarity. Results remain conditional on this archive, fixed resident broadcasts, CIFAR-10 and the selected CNN. Reciprocal collaboration and driving-data validation remain subsequent research tasks.

## Review the completed independent evaluation

```bash
python review_prediction.py artifacts/prediction-evaluation/a490f457206b
```

This performs artifact audits, independently reconstructs 14,400 forecasts from the frozen coefficients, recalculates 1,800 seed MAEs and the primary confidence interval, and writes a figure under the artifact's `review/` directory. It does not train or change the frozen model. The full evaluation passed 42,425 artifact checks. Read the [reviewed findings](../results/prediction_evaluation.md) before planning further work.
