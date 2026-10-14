# VEDRA on SHIFT — controlled, graded region differences (plan to be frozen)

Status: **FROZEN 2026-10-14, approved by the author ("You can launch the SHIFT campaign"; warm-up and local learning rates decided 2026-10-14).** Committed and pushed together with the configs, pools manifest, metadata and analysis code **before any test-pool run**; hashes in `configs/vehicular/SHIFT_FROZEN_SHA256`. The BDD100K campaigns and their protocols are not changed; this is a new, separate confirmatory campaign. Outputs go to `artifacts/vehicular/shift_most*/` and `artifacts/vehicular/shift_analysis.json`.

## 1. Why

A colleague's review of the VEDRA draft (2026-10-12) found that the BDD100K evidence rests on few, dependent assignments whose distances form two groups (night vs lit), with no assignment between MMD 0.11 and 0.20; the extension could not fill the gap because BDD100K pairs are bimodal. The review asked for (i) more and more diverse independent domain pairs, with intermediate differences; (ii) one factor varied at a time; (iii) out-of-sample tests of the predictor; (iv) explicit dependence structure; (v) longer horizons and a cumulative deficit; (vi) comparator predictors, including a directional one. SHIFT (Sun et al., CVPR 2022; synthetic, CARLA) varies weather, time of day and town under control. The author chose SHIFT for the controlled study and BDD100K as the real-data reference; the paper reports both.

## 2. Question and hypothesis

Does the severity of mobility-induced drift grow with the training-free difference between regional datasets **when the difference is graded and varied one factor at a time**, independently of how hard each domain is?

- **H-S1 (primary):** across the 36 assignments, the control-adjusted arrival gap at 60 s increases with the ResNet-18 MMD between the regions' training pools, with fixed effects for the weather level of each region.

## 3. Data (step 0 and pools; done before this plan, outcome-free)

- **Source:** SHIFT discrete set, front camera, 10 fps videos, official train + val (3,500 sequences); unofficial Hugging Face mirror `KevinConnorLee/SHIFT` (the official server no longer exists). `~/data/shift_hf` (91 GB).
- **Crops** (`vehicular/shift.py`, `artifacts/shift/step0/`): 1 frame per second, boxes ≥ 8 px, BDD100K crop geometry (square, 10 % context, 32×32); 1.18 M crops. Visibility = share of own-class semantic pixels in the box; boxes below 0.2 are dropped (2.2 %). Semantic ids in the videos merge neighbouring classes, so traffic lights and signs are unavailable; classes = pedestrian, car, truck, bus, motorcycle, bicycle (written as BDD100K ids 0, 2, 3, 4, 6, 7).
- **Domains** (`configs/vehicular/shift_pools.json`, `vehicular/shift_pools.py`, `artifacts/shift/pools/`): daylight (noon, morning/afternoon) × town group × weather level.
  - Town groups (place): **built-up** {02, 03, 05, 10HD} → city-street region; **open** {01, 04, 06, 07} → residential region. Grouped by the step-0 town distance matrix (built-up towns 0.08–0.10 apart, open towns 0.09–0.14, across groups 0.13–0.17).
  - Weather levels: fair (clear, slightly and partly cloudy), overcast, rain (small, mid), heavy rain, fog (small), heavy fog.
  - Sequences re-split by keyed hash into train / val / test = 60 / 20 / 20 %. At most 3 crops per object track; pool caps 30,000 / 3,000 / 3,000.
  - Sizes: train 2,321–19,972; val 796–3,000; test 761–3,000; every class ≥ 16 in every val and test pool → supported classes K = all six.
- **Assignments:** 6 built-up levels × 6 open levels = **36**. MMD (ResNet-18, as for BDD100K; `artifacts/vehicular/shift_most/bdd/domain_distances.json`) 0.061–0.471, 16 in [0.10, 0.20); label TV 0.014–0.134 (r with MMD 0.08); split-half noise 0.021–0.031.
- **Metadata** (`shift_analysis.py metadata` → `artifacts/shift/readiness/metadata.json`, validation pools, warm seed 101): difficulty D_a = 1 − mean in-domain supported macro of the two warm models; directional transfer loss = in-domain minus cross-domain supported macro of each warm model on the other region's validation pool, averaged over both directions. Fixed before the freeze.

## 4. Fixed settings

Identical to the corrected BDD100K campaign (`vedra_corrected_freeze.md`): MoST traffic seeds 42/43/44, window 07:00–09:00, cohort 1,000, road-class regions, calibrated radio (nominal 300 m RSUs), parked cars switched off (≥ 60 s), shared-initialization warm models (3,000 steps, batch 64, sqrt sampler), local learning (logit-adjusted, ≤ 8 examples per 10 s round, one SGD step). The differences:
- pools and assignments;
- **warm-up learning rate 0.1** instead of 0.03 and **local learning rate 0.003** instead of 0.001: the BDD100K tuning procedure (same grids, same rules, warm-up first, then local learning) applied to SHIFT validation selected them (§9); author decisions 2026-10-14;
- **horizons 10, 30, 60, 120, 300, 600 s** (extra snapshots only; an identity check confirms they do not change the 30/60/120 s outcomes).

Configs: `configs/vehicular/shift_most{,_traffic43,_traffic44}.json` (hashes in `SHIFT_FROZEN_SHA256`).

## 5. Runs

- 36 assignments × traffic seeds 42/43/44 × training seeds **1, 2, 3** × {`full_nominal`, `unchanged_full_nominal`, `local`} = **972 runs**, test pools. Script `scratch/shift_campaign.sh`; the analysis runs automatically at the end.
- GPU 1 only, 4 in parallel, nice. A failed run is re-run deterministically. Expected ≈ 37 h (readiness pace: 48 runs in 109 min).

## 6. Primary analysis (`vehicular/shift_analysis.py analyze`, run once on the complete campaign)

1. **Block value:** mean arrival gap (supported-class macro, 60 s horizon, eligible crossings as in the BDD100K campaigns) in `full_nominal` minus the paired `unchanged_full_nominal`.
2. **Assignment value:** y_a = mean over the blocks of assignment a.
3. **Model:** OLS y_a = β0 + β1·MMD_a + Σ city-level effects + Σ residential-level effects (5 + 5 dummies, fair = reference); 24 residual df. The level effects absorb how hard or atypical each domain is (and any additive difficulty), so β1 is identified only by how far apart the two regions of an assignment are.
4. **Decision:** effect = β1 × MMD span (0.41), in pp, with 95 % CI.
   - **supported** — β1 > 0 and p < 0.05;
   - **not supported** — upper 95 % bound below **3.0 pp**. This is the BDD100K margin expressed as a slope (1.5 pp over 0.206 = 7.3 pp per MMD unit) times the SHIFT span (0.41), so both verdicts use the same smallest effect of interest. The readiness detectable effect here is 0.45–0.50 pp (a lower bound: it ignores lack of fit), well below the margin;
   - **inconclusive** — otherwise.

## 7. Secondary analyses (declared; no multiplicity claims)

1. **BDD-comparable set:** the BDD100K model (MMD + difficulty, no level effects), local vehicles, Spearman, per direction, absolute collaboration benefit (`full_nominal` − `local`).
2. **Local vehicles** with the primary model.
3. **Graded below 0.20:** OLS on MMD + difficulty (and MMD alone, Spearman) over the assignments with MMD < 0.20 — the range BDD100K could not populate.
4. **Out-of-sample prediction, leave one domain out (12 folds):** hold out every assignment involving one domain, fit on the rest, predict; MAE, RMSE and out-of-sample R² against the training mean. Predictors: MMD; MMD + difficulty; reverse-direction MMD; label TV; pooled-RGB MMD; directional transfer loss; difficulty alone.
5. **Other predictors in the primary model:** label TV, pooled-RGB MMD, transfer loss.
6. **Per direction** (crossings from each region), **other outcomes** (retention loss, adaptation) **and horizons** (30, 120 s), primary model.
7. **Cumulative deficit:** per crossing, the integral of max(0, S_source,before − S_destination(t)) over the observed stay up to 600 s (linear between 0/10/30/60/120/300/600 s; the window ends at exit or the first censored time); per block, summed deficit divided by observed seconds; drift minus control; primary model. Also for first entries only.
8. **Process counts.**

## 8. Reading rules (declared now)

- The paper reports BDD100K (real data; contrast) and SHIFT (controlled; graded test) side by side, each with its own frozen verdict.
- **H-S1 supported:** severity follows region difference also when the difference is graded and changed one factor at a time (weather), beyond domain main effects. Secondary 3 says whether this holds below 0.20; secondary 4 says how well MMD predicts unseen domains and how it compares with label and directional predictors.
- **H-S1 not supported / inconclusive:** reported as such; the BDD100K contrast result then stands alone, and the paper says that a graded relation was not found under controlled weather changes.
- Differences between the datasets (synthetic vs real, weather vs lighting, six vs five classes, no traffic lights) are reported as limits of generalization, not hidden.
- No setting is changed after any outcome of this campaign is seen.

## 9. Readiness results (validation pools only, 2026-10-13; `artifacts/shift/readiness/`)

- **Local learning with BDD100K warm-up (adapt-grid, warm seed 101, 72 directed pairs):** the selection rule picks the BDD100K setting (logit-adjusted, lr 0.001): +2.25 pp at 60 s against a mean off-domain gap of 9.0 pp (BDD100K: +1.4 of 7.3). Plain cross-entropy and lr ≥ 0.01 lose 9–29 pp. (Superseded by the lr-0.1 warm-up below.)
- **In-domain supported macro of warm models (lr 0.03):** 0.37 (built-up heavy fog) to 0.68 (open fair); lower than BDD100K (~0.73–0.77), with six classes.
- **Warm-up grid** (declared rule before running: the BDD100K setting stays if it is within the 0.005 tie tolerance of the best SHIFT setting; otherwise the author decides): the BDD100K tie-break selects 3,000 steps, lr 0.1, sqrt (mean supported macro 0.561); the BDD100K setting (lr 0.03) gives 0.547, 1.4 pp lower, rank 13 of 18. **Author decision (2026-10-14): adopt lr 0.1.** Adapt-grid, design and metadata were then recomputed with lr-0.1 warm models: in-domain supported macro 0.40–0.69; r(MMD, difficulty) = 0.32; the adapt-grid rule now selects **local lr 0.003** (logit-adjusted; +1.72 pp at 60 s against a mean gap of 9.28 pp; lr 0.001 gives +1.12). **Author decision (2026-10-14): adopt it** (the BDD100K pair 0.03 / 0.001 gives +2.25 pp adaptation but 1.4 pp less accurate warm models). The variance runs (0.03 / 0.001) were not repeated — they only set the number of seeds, whose detectable effect (≤ 0.5 pp) is far below the 3.0 pp margin. The lr-0.03 readiness files are kept in `artifacts/shift/readiness/warm_lr0.03/`.
- **Design:** r(MMD, difficulty) = 0.38, VIF 1.17; r(MMD, label TV) = 0.08; r(MMD, transfer loss) = 0.78.
- **Variance** (4 assignments × traffic 42/43 × seeds 1–3, 48 runs, 0 failures): between-seed SD of the control-adjusted arrival gap 0.64 pp; assignment × traffic SD 0. Detectable effect over the MMD span 0.45 pp (3 seeds), 0.35 (5), 0.28 (8) → 3 seeds.
- **Identity:** extended horizons leave transitions at 30/60/120 s, logs and server hashes unchanged (cFog_rFair, seed 2, 60 rounds).

## 10. Before freezing (checklist)

1. Readiness on validation pools: adapt-grid sanity, design (r(MMD, difficulty) = 0.38, VIF 1.17), between-seed variance and detectable effect → seeds and margin.
2. Identity: extended horizons leave 30/60/120 s outcomes unchanged (one block, 60 rounds).
3. Metadata computed; analysis tested on synthetic data (`tests/test_vehicular_shift_analysis.py`).
4. Smoke run per traffic seed.
5. Commit + push; then launch.
