# Experiment artifact index

Updated: 2026-09-25. This index distinguishes the completed research campaigns from implementation smoke tests. Artifact locations are preserved so configurations, hashes, source snapshots and resume behavior remain valid.

## Completed research campaigns

| Campaign | Canonical run | Protocol | Interpretation |
|---|---|---|---|
| Pilot: 48 branches | [ebb2da4dc289](../artifacts/pilot/ebb2da4dc289/) | [Pilot protocol](protocols/pilot.md) | [Pilot results](results/pilot.md) |
| Robustness: 186 branches | [ed68e0f9333c](../artifacts/robustness/ed68e0f9333c/) | [Robustness protocol](protocols/robustness.md) | [Robustness results](results/robustness.md) |
| Diagnostic: 105 focal trajectories, 21 resident streams | [f518464b2500](../artifacts/diagnostic/f518464b2500/) | [Diagnostic protocol](protocols/diagnostic.md) | [Diagnostic results](results/diagnostic.md) |

The pilot and robustness runners record completion per branch; they do not require the diagnostic runner's top-level `complete.json` convention. These three campaigns are complete. Treatment counts are not independent statistical sample sizes.

Prediction development: [7fe80d628f9e](../artifacts/prediction/7fe80d628f9e/), 440 focal trajectories, 88 resident streams, 38,869 audit checks. [Reviewed findings](results/prediction.md); [generated report](../artifacts/prediction/7fe80d628f9e/analysis/report.md). This is development evidence; the independent evaluation is indexed below.

Independent prediction evaluation: [a490f457206b](../artifacts/prediction-evaluation/a490f457206b/), 480 focal trajectories, 96 resident streams, 42,425 audit checks. [Reviewed findings](results/prediction_evaluation.md); [generated report](../artifacts/prediction-evaluation/a490f457206b/analysis/report.md); [independent review](../artifacts/prediction-evaluation/a490f457206b/review/summary.json); [prediction-error figure](../artifacts/prediction-evaluation/a490f457206b/review/prediction_errors.png). The original primary criterion was not met.

## Reports and figures

| Campaign | Generated report | Main figures |
|---|---|---|
| Pilot | [Report](../artifacts/pilot/ebb2da4dc289/analysis/report.md) | [Severity response](../artifacts/pilot/ebb2da4dc289/analysis/severity_response.png), [transition curves](../artifacts/pilot/ebb2da4dc289/analysis/transition_curves.png) |
| Robustness | [Report](../artifacts/robustness/ed68e0f9333c/analysis/report.md) | [Robustness figure](../artifacts/robustness/ed68e0f9333c/analysis/robustness.png) |
| Diagnostic | [Report](../artifacts/diagnostic/f518464b2500/analysis/report.md) | [Final trade-off](../artifacts/diagnostic/f518464b2500/analysis/tradeoff.png), [effects over time](../artifacts/diagnostic/f518464b2500/analysis/temporal_effects.png) |

Diagnostic detail: [paired results](../artifacts/diagnostic/f518464b2500/analysis/paired_results.csv), [aggregate results](../artifacts/diagnostic/f518464b2500/analysis/aggregate.csv), [audit](../artifacts/diagnostic/f518464b2500/analysis/checks.json), [independent review summary](../artifacts/diagnostic/f518464b2500/analysis/review_summary.json).

## Smoke artifacts

These are execution checks, not additional research evidence:

- [Vehicular integration fixture](../artifacts/vehicular/fixture_manhattan/): pinned SUMO reproduction, mobility/visit/contact tables, paired CIFAR observations, four learning methods and [audit](../artifacts/vehicular/fixture_manhattan/runs/audit.json). See the [run guide](guides/vehicular.md). This is not the main vehicular experiment.
- [MoST candidate preflight](../artifacts/vehicular/most_candidate/preflight.json): pinned scenario/SUMO inputs and bounded headless compatibility check; no main study window or learning results.
- [BDD100K input acquisition](../artifacts/bdd100k_download/): Dataset Ninja / Supervisely archive, extracted train/val images and annotations, [download manifest](../artifacts/bdd100k_download/download_manifest.json) and [input audit](../artifacts/bdd100k_download/audit.json). Dataset files remain local and excluded from Git; format conversion and Detection 2020 equivalence remain unverified. See the [acquisition record](guides/vehicular.md#bdd100k-acquisition--2026-09-29).

- [Pilot smoke runs](../artifacts/smoke/).
- [Robustness smoke runs](../artifacts/robustness-smoke/).
- [Diagnostic smoke runs](../artifacts/diagnostic-smoke/). The final verified implementation smoke is [ebd174c0c918](../artifacts/diagnostic-smoke/ebd174c0c918/); the earlier [d6fb1aa7d19e](../artifacts/diagnostic-smoke/d6fb1aa7d19e/) is retained as development history.

- Prediction [development smoke](../artifacts/prediction-smoke/b6fdf98b47ba/) (100 trajectories, 1,013 audit checks) and [frozen evaluation smoke](../artifacts/prediction-smoke-evaluation/824e97a8db3f/) (50 trajectories, 509 audit checks). Both use two-round visits; neither is research evidence. See the [run guide](guides/prediction.md).

No runs or checkpoints were deleted or relocated during document organization.

## Where to put future work

- Update the interpretation and research decisions in [RESEARCH.md](RESEARCH.md).
- Put experiment protocols under `docs/protocols/`, named for the experiment rather than “next experiment.”
- Put reviewed findings under `docs/results/` and operating instructions under `docs/guides/`.
- Keep generated tables, figures, logs and checkpoints in the corresponding fingerprinted run folder.
- Keep superseded conceptual notes under `docs/archive/`; identify them as historical rather than current research claims.
