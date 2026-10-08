# Work 3, step 0 — headroom check for anticipatory adaptation

Status: **written 2026-10-08 before any headroom run.** It is a go/no-go gate for work 3 of the thesis plan (anticipatory, severity-aware adaptation to mobility-induced drift). It is not a confirmatory test and does not change any frozen VEDRA analysis.

## Question

If a vehicle could choose its model perfectly at a crossing, how much more destination accuracy would it have than VEDRA's full collaboration? The choice is among the models already in the system:

- its own personal model,
- the destination region's server model ("prefetch": download before the crossing, swap at the crossing),
- the model it had when it last left the destination region ("cache", on returns only).

If even these choices recover little, a method built on anticipation and reuse cannot win. In that case work 3 pivots.

## Runs

- **Config:** `configs/vehicular/main_most_shared.json` (shared initialization, traffic seed 42), configuration `full_nominal`.
- **Blocks:** 9 assignments × training seeds 1–3 = **27 runs**.
- **Data:** validation pools only (`--eval-split val --run-tag headroom` → `runs_headroom/`). Test pools stay untouched for the later frozen method campaign.
- **Hardware:** GPU 1, 4 in parallel, nice 19.
- **Diagnostic `--diag-candidates`:** at every evaluation time of every crossing (departure and 30/60/120 s), the runner also scores the destination server model published at that time, on the destination and source pools. It does not change the simulation.
- **Identity check before the runs:** with and without the flag, on 60 rounds of one block (validation pools), the transitions without the diagnostic field and the server hashes must be identical.

## Measures (`vehicular/headroom_analysis.py`)

**Metric:** supported-class macro accuracy (classes 0, 2, 3, 8, 9) on the destination pool, absolute.

| Candidate | Arrival (0 s) | At horizon h |
|---|---|---|
| `own` (= full_nominal, actual) | departure state | personal state at h |
| `server` | destination server at the crossing | destination server at h |
| `cache` (returns only) | own state at the previous departure from the destination region | same (static) |

**Rules:**
- **R_cache:** cache on returns, else own (≈ VEDRA's region cache, without its feedback on the servers).
- **R_ant:** cache on returns, else server (anticipation plus reuse).
- **best:** per crossing, the best available candidate. This is an optimistic upper bound, biased upward by selecting on noisy evaluations.

**Headroom:** H(rule) = rule − own.
- Computed at 0, 30 and 60 s. Horizons only count crossings still in the destination.
- Averaged over crossings per block, then over seeds per assignment.
- **H̄** = mean of the 0/30/60 s values.

**Groups:**
- day–night: cDay_rNight, cDusk_rNight, cNight_rDay, cNight_rDusk
- adjacent: cDay_rDusk, cDusk_rDay
- same lighting: cDay_rDay, cDusk_rDusk, cNight_rNight

## Gate (fixed now; evaluated on day–night assignments)

- **GO:** H̄(R_ant) ≥ 2 pp **and** H̄(R_ant) − H̄(R_cache) ≥ 1 pp. There is room, and anticipation adds beyond known caching.
- **GREY:** H̄(R_ant) between 1 and 2 pp, or anticipation adds < 1 pp. Proceed only if label-free adaptation, which this check does not cover, shows its own headroom in a separate quick probe.
- **NO-GO:** H̄(R_ant) < 1 pp. Work 3 pivots to work 4 (V2V detector on VEDRA traces). Adaptation is then covered by VEDRA's evidence-based guidance.

**Reported alongside, descriptive:**
- `best`;
- adjacent and same-lighting groups;
- first entries vs returns;
- 95 % t-intervals over the 4 day–night assignments, since the unit is the assignment.

## Limits

- Candidates are scored without the feedback a real policy would have on the servers.
- The cache candidate is static after the crossing.
- Label-free adaptation is not covered.
- These are validation pools, so absolute levels differ slightly from the test-pool numbers in the VEDRA paper.
