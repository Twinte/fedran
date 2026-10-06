# Corrected replication with a shared initialization — frozen plan

Status: **frozen 2026-10-06, approved by the author ("do the corrected replication")**. This file, the analysis code `vehicular/replication_analysis.py` and the configs are committed **and pushed to GitHub before any replication run**. The results of `main_freeze.md` and `ext_weather_freeze.md` are not changed; this is a separate, confirmatory replication.

## Why

A post-hoc diagnosis (`STATUS_vehicular.md` §5.7, `vehicular/collab_diagnosis.py`) found a defect in the main campaign:
- the regional warm models were trained from **different random initializations** (seed keyed by domain);
- regional servers average uploads, and vehicles that have just crossed upload models descended from the other region's server;
- averaging networks without a shared initialization degraded the regional models, and collaborating vehicles ended up about 6.5 pp below local ones.

With `warmup.init = "shared"`, the diagnostic reruns (validation pools, 2 assignments, 1 seed) removed most of the loss. This replication re-tests the primary hypothesis in the corrected setup.

## The only change

The configs `configs/vehicular/main_most{,_traffic43,_traffic44}_shared.json` are the frozen main configs with:
- `warmup.init = "shared"` — every domain's warm model starts from one common initialization (`keyed_seed(training_seed, "warm", "shared-init")`);
- `output_dir → artifacts/vehicular/main_most{,_traffic43,_traffic44}_shared`, whose `inputs/` links to the frozen main inputs (identical traces, regions, cohort, RSUs and contacts).

Everything else is identical to `main_freeze.md`: pools, warm-up steps and learning rate, local learning, radio, rounds, seeds and metric.

## Runs

9 assignments × traffic seeds 42/43/44 × training seeds 1/2/3 × {full_nominal, unchanged_full_nominal, local} = **243 runs**, on test pools. Warm models are rebuilt for seeds 1–3 with the shared initialization.

## Analysis (`vehicular/replication_analysis.py`, run once on the complete replication)

**Primary** — identical to `main_freeze.md` §5:
- block value = arrival gap (supported-class macro, 60 s) of `full_nominal` minus `unchanged_full_nominal`;
- assignment means are regressed by OLS on ResNet-18 MMD and difficulty;
- the MMD and difficulty metadata are those of the main campaign (`main_analysis.json`), not recomputed;
- t-test of β1 with 6 df;
- **supported** if β1 > 0 and p < 0.05; **not supported** if the upper 95 % bound of the effect over the MMD span is below 1.5 pp; **inconclusive** otherwise.

**Secondary** (declared, no multiplicity claims):
1. The same model for `local` vehicles (arrival gap, no control subtraction).
2. **Absolute collaboration benefit:** absolute supported-class macro accuracy of `full_nominal` minus `local` on the same crossings, before the crossing, on arrival and at 30/60/120 s, per assignment mean, with a 95 % CI over the 9 assignments and the count of positive assignments.
3. The primary model without difficulty, Spearman correlation, and per-direction fits.
4. Change of each assignment's primary value relative to the original campaign (descriptive).

## Reading rules (declared now)

- If the primary is **supported**, the paper reports that the severity relation holds in the corrected setup, with the replicated effect size as the headline.
- If it is **not supported** or **inconclusive**, the paper reports that, and the claim rests on local vehicles and centrally trained models, stated as such.
- The collaboration findings of the original campaign are replaced by secondary 2 in either case.
- No setting is changed after any replication outcome is seen. A failed run is re-run deterministically from scratch.
