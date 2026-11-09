# Connectivity ablation of the final BDD100K campaign (Monaco) — post hoc

Written 2026-11-09, **after** all frozen verdicts and **before any run of this ablation**.
Motivation: peer review of the P1 (VTC) draft asked whether VEDRA's networking component matters to the results
or only supplies mobility traces ("ideal / calibrated / restrictive connectivity").
Label in any paper: **exploratory, added after the frozen analyses**.

## Runs (162)
- Configs: the frozen final-campaign configs, unchanged (`main_most{,_traffic43,_traffic44}_corrected.json`;
  the run manifests check their SHA-256).
- Configurations already declared in those configs but not run in the final campaign:
  - `full_ideal`: α = 1, every transfer completes before the vehicle's next region change;
  - `full_sparse`: α = 1, RSUs every 600 m (93 RSUs) instead of 300 m (282).
- 9 assignments × 3 traffic seeds × 3 training seeds × 2 configurations, test pools.
- Reused from the final campaign (already run): `full_nominal`, `unchanged_full_nominal`, `local`.

## Analysis (`vehicular/connectivity_ablation.py`, same code path as the frozen analysis)
For each link condition L ∈ {ideal, nominal, sparse}, the frozen final-campaign analysis
(`replication_analysis.analyze`) is applied with `full_L` in place of `full_nominal`.
The control stays `unchanged_full_nominal`: its arrival gap is zero by construction, so the primary outcome
(arrival gap at 60 s) is unaffected; secondary outcomes under ideal/sparse links use the nominal control (noted).

Reported per condition:
1. effect over the MMD range (frozen model: MMD + difficulty, 9 assignments), its 95 % CI, p and verdict;
2. change of assignment values vs nominal (mean, 95 % CI over assignments);
3. collaboration benefit in absolute accuracy (full minus local) on arrival and at 60 s;
4. transfer counts and completion rates (uploads, downloads).

## Declared reading
- **Connectivity changes severity** if, for ideal or sparse, the mean change of assignment values vs nominal
  exceeds the BDD100K margin (1.5 pp) in absolute value with a 95 % CI that excludes zero.
- **Connectivity changes the verdict** if the verdict for ideal or sparse differs from nominal's (supported).
- Expectation stated before the runs: the arrival gap is measured with the model carried across the boundary,
  before any download in the destination, so it should change little; the collaboration benefit should
  shrink with sparse links.

## Execution
`scratch/conn_ablation.sh` (fedran_gen): both GPUs, 4 runs per GPU, 2 threads per run (16 threads), niced.
Output `artifacts/vehicular/connectivity_ablation.json`.
