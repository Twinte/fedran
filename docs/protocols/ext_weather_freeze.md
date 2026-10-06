# Extension: intermediate region differences via weather domains

Status: **frozen 2026-10-05.** Part A was fixed before any distance between new pools was computed; amendment A1 and part B were fixed before any extension run. The author chose this design ("option 1": graded test over all pairs below the night × day/dusk group). The main campaign (`main_freeze.md`, commit 7391c7a) and its result are not changed by this extension.

## Why

In the main campaign the nine assignments fall into two groups of ResNet MMD: 0.05–0.11 and 0.20–0.26, the upper group made of night × day/dusk pairs. The effect (10.1 pp over the MMD span, p = 0.0017) could therefore reflect "night vs. not night" rather than a graded relation. This extension adds assignments with MMD in the empty interval, using BDD100K weather tags.

## Part A — candidate domains and selection rule (fixed before computing distances)

**Candidate domains.** Scene ∈ {city street, residential} × time of day ∈ {daytime, dawn/dusk, night} × weather ∈ {clear, overcast, partly cloudy, rainy, snowy}. Foggy and undefined weather are excluded.

A domain is eligible if the crop index holds at least 4,000 train, 400 validation and 500 test crops for it. From the index counts (2026-10-05), the eligible domains are:
- **City (11):** daytime × all 5 weathers; dawn/dusk × {clear, overcast, partly cloudy, snowy}; night × {clear, rainy, snowy}.
- **Residential (7):** daytime × all 5 weathers; night × clear.

Pools are built exactly as in the main campaign:
- the same crop builder, seed, 32 px size and 10 % context;
- caps of 30,000 train and 3,000 validation/test crops;
- the same session-level splits;
- output to `bdd/pools_ext/`, which also links the 18 original pools.

After building, a domain stays eligible only if each supported class (pedestrian, car, truck, traffic light, traffic sign) has at least 15 examples in its validation and in its test pool.

**Candidate assignments.** All (city-street domain, residential domain) pairs drawn from the original 6 domains and the eligible new ones, excluding the 9 main-campaign assignments. At least one domain of each pair must be new.

**Distance.** ResNet-18 MMD computed with `vehicular/domains.py`:
- unchanged settings (3,000-crop subsample, seed 20261002, frozen ImageNet ResNet-18 at 112 px, RBF with median bandwidth);
- direction city → residential, as in the main analysis;
- train pools only.

**Selection.** Split the interval [0.12, 0.19] into 6 equal bins and pick at most one assignment per bin, in bin order:
- **Pick:** the candidate whose MMD is closest to the bin centre.
- **Domain limit:** no domain may appear in more than 2 selected assignments; skip any candidate that would break this.
- **Ties:** the smaller label total variation wins, then alphabetical order.
- **Empty bins:** an empty bin stays empty; there is no backfilling.

The selection uses only data metadata, never learning outcomes.

### Amendment A1 (2026-10-05, before any extension run, outcome-blind)

**Why the rule was amended.** Part A as written (fingerprint `scratch/ext_partA_sha256.txt`) yielded only 2 assignments, and the reason is structural:
- of 82 candidates, only 9 fall in [0.12, 0.19];
- BDD100K distances are bimodal (≤ 0.13 or ≥ 0.20), and night vs. not night dominates the distance;
- three highway domains were explored for this amendment, and their pairs are also bimodal (≤ 0.131 or ≥ 0.21).

Only distances and pool counts were looked at — no learning outcome of any new domain.

**Amended rule** (`vehicular/ext_select.py`):
- **Candidates:** the three highway domains (daytime, dawn/dusk, night; all weathers) are added as candidates for the city-street side.
- **Bins:** six equal bins over [0.10, 0.16), one pick per bin as before.
- **Domain limit:** at most 3 selected assignments per domain.
- **Gap:** every candidate in [0.16, 0.20) is added.

The original-rule output is kept as `bdd/ext_selection_v0_original_rule.json`.

**Selected** (`bdd/ext_selection.json`):

| Assignment | MMD |
|---|---|
| x_city_day_clear__dusk | 0.105 |
| x_city_dusk_clear__day_clear | 0.114 |
| x_city_night_rainy__night | 0.125 |
| x_hwy_dusk__day_snowy | 0.131 |
| x_city_dusk_clear__day_snowy | 0.149 |
| x_city_dusk_clear__night | 0.186 |

The [0.15, 0.16) bin is empty.

## Part B — runs and analysis (fixed 2026-10-05, before any extension run)

**Runs.** 6 assignments × traffic seeds 42/43/44 × training seeds 1/2/3 × {full_nominal, unchanged_full_nominal} = **108 runs** on the test pools.
- Configs `configs/vehicular/main_most{,_traffic43,_traffic44}_ext.json` are the frozen main configs; only `pool_dir` (→ `bdd/pools_ext_hwy`) and `assignments` change.
- Warm models are built for seeds 1–3.
- Difficulty metadata comes from seed-101 warm models on validation pools (`bdd/ext_difficulty.json`, same procedure as the main campaign).

**Analysis** (`vehicular/ext_analysis.py`, run once on the complete extension; synthetic tests only):
1. **Primary — graded relation.** Use all assignments with MMD < 0.20: the 5 lower-group main assignments plus the 6 new ones, 11 in total, MMD 0.054–0.186.
   - **Model:** OLS of the assignment-mean arrival gap (full_nominal − unchanged control, 60 s, supported-class macro) on MMD and difficulty (8 df).
   - **Supported** if β1 > 0 and p < 0.05.
   - **Not supported** if the upper 95 % bound of β1 × span is below **1.8 pp**, the readiness-noise detectable effect (`bdd/ext_design.json`).
   - **Inconclusive** otherwise.
2. **Secondary — out-of-sample prediction.** Refit the frozen main model (9 assignments) and predict each new assignment. Report each prediction error, its 95 % prediction interval, and how many new assignments fall inside.
3. **Secondary — combined fit.** Fit all 15 assignments together. Report per-direction arrival gaps of the new assignments.

**Power, stated before the runs** (`bdd/ext_design.json`):

| Noise assumed | Detectable effect over the 0.132 MMD span |
|---|---|
| Seed noise only | 1.8 pp |
| Main-campaign residual SD (2.0 pp per assignment, includes lack of fit) | 7.6 pp |

If the main slope held in this range, the expected effect would be 6.4 pp, i.e. roughly 60–65 % power under realistic heterogeneity. A non-significant result is therefore expected to be *inconclusive* rather than evidence against a graded relation, and will be reported as such.

The main campaign result and `main_freeze.md` are unchanged.
