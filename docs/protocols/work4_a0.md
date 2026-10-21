# Work 4 path A, step A0 — what is the post-alarm gap made of? (offline, P4 logs)

Status: **FROZEN 2026-10-21 before the analysis touched the P4 evaluation logs beyond step 0** (author chose path A: "Let's try path A"). Committed and pushed on branch `work4` before the single run.

## Why
Step 0 (`work4_step0.md`) found that Flash's S2 advantage over CARAVAN (+2.49 pp) lies after CARAVAN's first alarm in each region: origin +2.55, reached regions +1.32. The periods before the alarm add about 0. Path A re-scopes work 4 to adaptation after the alarm.

A mechanism can only be chosen once we know which of three causes produces that gap:
1. **Slow recovery:** the gap sits in the minutes right after the alarm, while CARAVAN mitigates (15 rounds) and validates (6 rounds).
2. **Under-adaptation:** the gap persists after the mitigation, because the regional model stays fixed once the episode ends, below what continuous training reaches.
3. **Ageing:** CARAVAN's fixed model loses accuracy later, as carriers keep arriving or the region's own onset comes after an early adaptation.

## Data
- Work 3 P4 logs, the same 18 blocks as step 0.
- Levels: S2 (primary), S1.
- Policies: CARAVAN (`p4_trig_D1c_val`), Flash, frozen, oracle (single onset adaptation).
- Same vehicle-rows across policies (checked in the code).
- T_C(g) = CARAVAN's first alarm at or after the region's exposure, as in step 0. A region without such an alarm is skipped (step 0: 42/42 reached and 18/18 origin regions have one at S2).

## Measures (`vehicular/work4_a0.py`)
- **Time profile:**
  - contributions of Flash − CARAVAN vehicle rows to the whole-run gap (pp, as in step 0), by time since T_C;
  - bins: [0, 2.5 min) mitigation, [2.5, 3.5) validation, [3.5, 10), [10, 20), ≥ 20 min;
  - split by origin / reached;
  - mean and 95 % t interval over blocks.
- **Regional model:** published-model macro on the region's evaluation subset (region's current rule), per policy and bin.
- **Personal part:** vehicle rows minus the published model, per policy and bin (what local training adds).
- **Ageing:** CARAVAN's published-model macro at ≥ 20 min minus at 3.5–10 min after T_C, per role, with t interval.
- **Episodes:** CARAVAN episodes and kept adaptations at or after T_C, per role.

## Decision rule (S2, all blocks; descriptive mapping to the mechanism family of step A1)
Let G = the sum of all post-alarm bins (origin + reached).

| Condition | Reading | Mechanism family for A1 |
|---|---|---|
| bins ≥ 3.5 min hold ≥ 50 % of G, and CARAVAN's published model is below Flash's in the 3.5–10 min bin | **UNDER-ADAPTATION** | keep training after the alarm: adaptive-length mitigation (train until the region's population error stops improving, capped) and a bounded post-alarm continuous window |
| additionally, CARAVAN's ageing in reached regions has an interval upper bound < 0 | **+ AGEING** | add re-adaptation triggered by the population signal (step 0's R0) after an adaptation |
| the first two bins (< 3.5 min) hold ≥ 50 % of G | **SLOW RECOVERY** | faster mitigation, e.g. Flash's adaptive server step during mitigation |
| Flash's personal part exceeds CARAVAN's by more than its server-model advantage in the bins ≥ 3.5 min | (note) | client-side training contributes; consider Flash-style client training during the post-alarm window |

If none applies cleanly, the profile is reported and the choice goes to the author.

## Limits
- Offline: descriptive only.
- Flash differs from CARAVAN in client training, the server optimizer and continuous uploads at once, so the decomposition cannot separate these.
- Test pools were reused (as in step 0): mechanism confirmation needs fresh seeds.
