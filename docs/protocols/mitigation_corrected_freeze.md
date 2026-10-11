# Mitigation study, corrected setup — parked cars switched off (frozen plan)

Status: **FROZEN 2026-10-11, approved by the author ("pode seguir e rodar")**. This file, the config and the analysis module are committed **and pushed before any run**. The original mitigation study (`mitigation_poc.md`, frozen 4006c37) and its results are not changed. This is a repetition of that study in the setup of the final corrected campaign (`vedra_corrected_freeze.md`, 43aa145).

## Why

The original study was run with parked cars learning. The corrected campaign showed that parked cars over-specialized the regional models. That over-specialization is the mechanism the three strategies act on:
- provenance-aware aggregation keeps regional models specialized;
- caching restores specialized models;
- severity-aware incorporation adopts them fully.

The paper currently labels the mitigation section "provisional, before the parking correction". This study replaces it.

## The only change

New config `configs/vehicular/main_most_corrected_mitig.json`, equal to the frozen `main_most_shared_mitig.json` (same four strategy configurations, same keys and parameters) plus:

- **`main.parked_inactive`:** identical to `main_most_corrected.json` (60 s, 0.1 m/s; the same intervals file, traffic seed 42).
- **`output_dir` → `artifacts/vehicular/main_most_corrected_mitig`**, whose `inputs/`, `warm/` and `bdd/` link to the corrected campaign's.

**Strategies, unchanged** (definitions in `mitigation_poc.md`):

| Configuration | Strategy | Setting |
|---|---|---|
| `provenance_nominal` | A, provenance-aware aggregation | α = 1 |
| `severity_nominal` | B, severity-aware incorporation | α = 0.3; α = 1 for 6 rounds after a crossing with predicted gap ≥ 10 pp |
| `cache_nominal` | C, per-region cache | α = 1 |
| `partial_nominal` | comparator for B | α = 0.3 |

**Severity table for B:** the same frozen `artifacts/vehicular/mitigation/gap_table.json`, with the same threshold of 10 pp. It was computed from warm models on validation pools. Warm models are trained centrally and are not affected by parking, so the table and its natural break are unchanged.

## Runs

- **Variants:** 4 × 9 assignments × training seeds 1–3, traffic seed 42 = **108 runs**, test pools.
- **Baselines without new runs:** `full_nominal` and `local` of the corrected campaign (`main_most_corrected.json`), on the same blocks.
- **Execution:** GPU 1 only, 4 in parallel, nice 19. A failed run is re-run deterministically from scratch.
- **Expected cost:** about 2.5–3 h.

## Analysis (`vehicular/mitigation_corrected_analysis.py`, run once)

It reuses the original analysis functions unchanged (`mitigation_analysis.analyze`; the original file's frozen hash is kept).

**Metric:** absolute supported-class macro accuracy of crossing vehicles. The arrival gap is excluded by design, since it is measured before any strategy can act.

**Primary:** for each strategy, `dest_60` minus `full_nominal`.
- Paired by block and averaged over seeds per assignment.
- 95 % CI over the 9 assignments.
- **improves** if the CI lies above 0; **worsens** if below 0; **no clear difference** otherwise.
- The four comparisons are reported together, without multiplicity correction.

**Secondary** (declared):
1. The same differences for `source_before`, `dest_arrival`, `dest_30` and `dest_120`.
2. All strategies against `local`.
3. B against `partial_nominal`.
4. Process counts: withheld uploads, cache hits, full incorporations.
5. The per-crossing view by lighting group (`impact_analysis.analyze_mitigation`, unchanged; exploratory, as in the paper): destination accuracy vs full at 60 s per group, levels along day–night crossings, and forgetting.

## Reading rules (declared now)

- The paper's mitigation section, Table `tab:mitigation`, figures `fig_time` and `fig_mitigation_impact`, and guidelines 3–4 are replaced by this study's results. The "provisional" label is removed.
- If a verdict differs from the original study, the paper says so explicitly. It attributes the difference to the parking correction, the only change, and keeps the original verdicts in one sentence for transparency.
- **Strategy-by-region-difference claims** (provenance helps between day and night but hurts between similar regions; specialization trades a deeper drop for a better recovery) are kept only if the secondary per-crossing view reproduces them. Otherwise they are dropped from the lessons and guidelines.
- No setting is changed after any outcome is seen.

## Before freezing (checklist)
1. Identity check: `full_nominal` of `main_most_corrected_mitig.json` reproduces `full_nominal` of `main_most_corrected.json` (60 rounds, one block, validation pools).
2. Smoke run of each strategy (60 rounds, validation pools); process counts > 0 where expected (withheld uploads, cache hits, full incorporations).
3. Config hash in `MITIGATION_CORRECTED_FROZEN_SHA256`.
4. Commit + push; then launch.

## Pre-freeze checks (done 2026-10-11, before any test-pool run)
- **Identity:** `full_nominal` of `main_most_corrected_mitig.json` reproduces `main_most_corrected.json` exactly (60 rounds, cNight_rDay seed 2, validation pools: transitions, server hashes, logs).
- **Smoke run** (60 rounds, cDay_rNight seed 1, validation pools):

  | Configuration | Process count |
  |---|---|
  | provenance | 157 uploads withheld |
  | severity | 681 full incorporations |
  | cache | 75 cache hits |
  | partial | runs |

  Parked vehicle-rounds: 16,719 skipped vs 4,151 trained.
- **Tests:** 84 pass. The original `mitigation_analysis.py` hash is unchanged (72093b63…).
