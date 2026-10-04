# Main vehicular campaign — frozen plan

Status: **frozen — approved by the author 2026-10-04**, committed together with the analysis script (`vehicular/freeze_analysis.py`) before any test-split campaign run. Any later change is a deviation and is reported as such. Config SHA-256 at freeze: see `configs/vehicular/FROZEN_SHA256`.

## 1. Question and hypothesis

Is the severity of the drift a vehicle experiences when it crosses between data regions governed by the difference between the regions' datasets?

- **H1:** across the 9 domain assignments, the block-level drift severity increases with the ResNet-18 MMD between the two regional training pools, after adjusting for destination difficulty.
- Fallback if H1 is not supported: vehicle-level adaptation/retention study (RQ1/RQ2 of `docs/RESEARCH.md`) on the same campaign data; no new runs.

## 2. Fixed settings

| Item | Value |
|---|---|
| Configs | `configs/vehicular/main_most.json`, `main_most_traffic43.json`, `main_most_traffic44.json` (SHA-256 recorded at commit) |
| Traffic | MoST, SUMO 1.14.0, window 07:00–09:00, traffic seeds 42 / 43 / 44, cohort 1,000 per seed |
| Regions | road-class map (city street / residential) |
| Radio | calibrated 802.11p MCS model, MAC overhead 0.30 ms, RSU capacity 11 Mb/s; RSU spacing 300 m (nominal) / 600 m (sparse) |
| Data | BDD100K 32×32 crops; 9 assignments of {day, dusk, night} city × residential domains |
| Warm-up | 3,000 steps, batch 64, lr 0.03, sqrt-class sampler (selected on validation, `readiness/warm_grid.json`) |
| Local learning | logit-adjusted cross-entropy (pooled training prior), lr 0.001, batch 8, ≤ 8 examples per 10 s round (`readiness/adapt_grid.json`) |
| Collaboration | round 10 s, configurations as in `main_most.json` (8) |
| Training seeds | **1, 2, 3** |
| Runs | 9 assignments × 3 traffic seeds × 3 training seeds × 8 configurations = **648**, evaluated on the **test** pools (~34 h on one GPU) |

Warm models for seeds 1–3 are rebuilt with the frozen warm-up before the campaign (`--prepare-warm 1 2 3`).

## 3. Metric and eligible transitions

- **Metric:** supported-class macro accuracy — mean per-class accuracy over the classes with ≥ 15 examples in every validation and test pool: pedestrian, car, truck, traffic light, traffic sign (indices 0, 2, 3, 8, 9). Computed from the per-class counts stored in `transitions.jsonl`.
- **Eligible transition:** every cohort crossing with `status = evaluated` whose 60 s snapshot is not censored. No other exclusions. Counts of censored and not-evaluated crossings are reported per block. Whether the vehicle is still in the destination at 60 s is reported, not filtered.

## 4. Outcomes (per transition, S = supported-class macro, in pp)

- **Arrival gap — primary severity outcome:** S(model at crossing, source pool) − S(model at crossing, destination pool).
- Source retention loss at 60 s (secondary): S(model at crossing, source) − S(model at +60 s, source).
- Destination adaptation at 60 s (secondary): S(model at +60 s, destination) − S(model at crossing, destination).

## 5. Primary analysis

1. **Block value:** for each block (assignment a, traffic seed t, training seed s), the mean arrival gap over eligible transitions in `full_nominal` minus the same mean in its paired `unchanged_full_nominal` control.
2. **Assignment value:** y_a = mean of the 9 block values of assignment a.
3. **Model:** ordinary least squares on the 9 assignment values: y_a = β0 + β1·MMD_a + β2·D_a.
   - MMD_a = ResNet-18 MMD between the assignment's two training pools (`bdd/domain_distances.json`).
   - D_a = 1 − mean in-domain supported macro of the two domains' warm models (validation pools, seed 101, `readiness/adapt_grid.json`). This is metadata, fixed now.
4. **Test:** two-sided t test of β1 (6 df), α = 0.05. Effect reported as β1 × 0.206 (the MMD span across assignments) in pp, with 95 % CI.
5. **Decision rule:**
   - **supported** — β1 > 0 and p < 0.05;
   - **not supported** — the upper 95 % bound of β1 × span is below 1.5 pp, the readiness detectable effect (`readiness/variance.json`);
   - **inconclusive** — anything else.

## 6. Secondary and descriptive analyses (no multiplicity claims)

- The same model for retention loss and adaptation at 60 s; horizons 30 and 120 s.
- Label TV in place of MMD; MMD without the difficulty term; Spearman rank correlation of y_a with MMD.
- Direction-specific results (city → residential vs residential → city).
- The other configurations, descriptive: ideal and sparse links, partial incorporation, replay, local only. Collaboration contrast: `full_nominal` − `local`.
- Assignment-level residuals, to show lack of fit beyond distance.
- Process: local updates, incorporations, transfer completion, censoring.

## 7. Integrity rules

- Test pools are touched only by the 648 campaign runs. No tuning, checkpoint selection or extra seeds after any test outcome is seen. A failed run is re-run deterministically from scratch.
- The analysis script (`vehicular/freeze_analysis.py`) is written and tested on synthetic data and committed with this file before the campaign. It is run once, on the complete campaign.
- Known limitations, to be stated in the paper:
  - 9 assignments give 6 residual degrees of freedom;
  - assignment × traffic variance was estimated as 0 from 2 traffic seeds, so the detectable effect is optimistic;
  - local adaptation within 60 s is small (+1.4 pp on validation);
  - radio calibrated at link level only;
  - a single city.
