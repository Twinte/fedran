# Running the regional incorporation diagnostic

Implemented and full run reviewed: 2026-09-23. The full diagnostic completed at [f518464b2500](../../artifacts/diagnostic/f518464b2500/), with 9,408 artifact checks passed. See [Diagnostic results](../results/diagnostic.md) for interpretation. The commands below reproduce or resume the experiment.

This experiment gives cloned vehicles the same destination data and the same evolving resident-model broadcasts, then varies only the strength of model incorporation. See [Diagnostic protocol](../protocols/diagnostic.md) for the scientific protocol.

## Run the full experiment

From a terminal:

```bash
cd /home/john/Downloads/NextConference/fedran
conda activate fl_torch
python -m diagnostic.run --analyze
```

If your shell has not initialized Conda, use the environment interpreter directly:

```bash
cd /home/john/Downloads/NextConference/fedran
/home/john/miniconda3/envs/fl_torch/bin/python -m diagnostic.run --analyze
```

Both commands use [diagnostic_config.json](../../diagnostic_config.json). No data download or additional package installation was needed in the verified environment.

The full plan is **21 resident streams and 105 focal-vehicle trajectories**: seven conditions, three existing exploratory seeds and five mixing strengths, for 30 rounds. It reuses completed robustness warmups. It does not train new warmup models or modify the previous campaigns.

The runner prints an absolute `OUTPUT` directory under `artifacts/diagnostic/`, followed by progress for each seed/condition group. With `--analyze`, it audits the completed artifacts and writes the report automatically. Keep the terminal open until it finishes.

## Optional preflight and smoke checks

Check configuration, upstream files, dataset hashes and shared implementation compatibility without training:

```bash
python -m diagnostic.run --dry-run
```

Exercise all seven conditions with one existing seed, two rounds and a smaller test subset:

```bash
python -m diagnostic.run --smoke --analyze
```

Smoke output goes to the separate `artifacts/diagnostic-smoke/` directory. It contains 35 focal trajectories and seven resident streams. Training minibatch sizes remain unchanged; only the horizon, seed count and evaluation subset shrink. Smoke effects are not research findings.

Run correctness tests:

```bash
python -m pytest tests -q
```

## Read the results

Inside the printed `OUTPUT` directory:

| File | Contents |
|---|---|
| `analysis/report.md` | Main paired-effect table, scope and verification results |
| `analysis/tradeoff.png` | Destination benefit versus additional source retention cost |
| `analysis/paired_results.csv` | Seed-level results at rounds 1, 10 and 30; smoke uses rounds 1 and 2 |
| `analysis/aggregate.csv` | Means and sample SD across seed blocks |
| `analysis/checks.json` | Artifact and comparison audit |
| `manifest.json`, `config.json`, `plan.json` | Provenance, resolved settings and complete treatment plan |
| `groups/seed_…/metrics.csv` | Arrival and pre-local/post-local/post-mixing curves |
| `groups/seed_…/broadcasts.pt`, `broadcast_metrics.csv` | Resident model trajectory and performance |
| `groups/seed_…/samples.npz`, `budget.csv` | Actual training/probe/evaluation identities and exposure records |
| `groups/seed_…/features.json` | Privileged probe measurements and distribution descriptors |
| `groups/seed_…/first_round_factorial.csv` | Neither/local-only/mixing-only/both loss contrasts |
| `groups/seed_…/final_vehicles.pt` | Final vehicle checkpoints keyed by alpha |

The primary cost is source retention loss with mixing minus source retention loss with local adaptation. Positive means more source knowledge lost. The destination benefit is destination accuracy with mixing minus local-adaptation accuracy. Both are in percentage points.

The stationary-adjusted cost subtracts the incorporation effect seen when staying in A. It answers a different question from the direct mixing effect, so both appear in the report.

The reporter refuses incomplete or checksum-inconsistent group artifacts. To regenerate analysis separately, use `python -m diagnostic.analyze` followed by the exact output-directory path printed by the runner.

## Interrupting and resuming

Re-run the same command with unchanged configuration, source, upstream inputs and software environment:

```bash
python -m diagnostic.run --analyze
```

Completed seed/condition groups are checksum-checked and skipped. A completed resident trajectory can also be reused if focal training was interrupted. An incomplete focal group restarts from its source checkpoint; there is no mid-round focal resume. Temporary files are replaced atomically and a completion marker is written last.

Only one runner can hold the lock for a particular output directory. Changes to source, configuration, upstream file hashes or recorded environment identity produce a different fingerprint and output directory. Do not edit experiment inputs during a run.

Use `--output-dir` to choose a different output parent; the fingerprint is still appended. Relative paths inside a configuration resolve relative to that configuration file.

## What is controlled

- Nine resident client slots generate broadcasts independently of the arriving vehicle.
- All alpha branches receive identical broadcasts and focal example order.
- Each branch performs four SGD minibatches of 50 examples per round, using learning rate 0.01.
- Constant alpha values are 0, 0.1, 0.3, 0.6 and 1. Alpha 1 completely replaces the local model.
- Replay and return visits are absent.
- Probes use class-balanced held-out validation examples, with region-prior weighting for losses/gradients. These are privileged diagnostic observations, not a deployed vehicle archive.
- No forgetting predictor is trained and no SPOT implementation is claimed.
- Three reused seeds remain exploratory replication. Error bars are sample SD, not confidence intervals.
- The resident count and absence of focal feedback differ from coupled C2FL; this is an attribution diagnostic.

Historical dataset and shared-source hashes are checked against the robustness manifest. Checkpoints and split files are newly hashed for this run; historical checkpoint hashes were not available for retrospective certification. The split construction is also recomputed and compared during execution.

## Verification completed

- **19 correctness tests passed**, including the existing pilot/robustness tests.
- Final two-round GPU smoke: **35/35 focal trajectories and 7/7 resident streams completed**.
- Smoke analysis: **392/392 checks passed**.
- Resume behavior was exercised: all completed groups were skipped without retraining.
- Verified final smoke report: [report.md](../../artifacts/diagnostic-smoke/ebd174c0c918/analysis/report.md).

The smoke test verifies execution and controlled comparisons. Its shortened horizon and smaller evaluation set do not support scientific conclusions or a dependable full-run runtime estimate.
