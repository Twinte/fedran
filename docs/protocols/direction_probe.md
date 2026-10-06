# Direction probe: why is leaving night costly? (exploratory)

Status: **exploratory, written 2026-10-06 before running.** The confirmatory questions are closed (`main_freeze.md`, `ext_weather_freeze.md`). Nothing here changes those results. All probes run on **validation pools** or on already finished campaign outputs.

## Observation to explain

**In our campaigns** (crop classification, supported-class macro), the arrival gap is large when a vehicle leaves a night region for a lit one (11–18 pp) and small in the reverse direction.

**For BDD100K detection** (Yu et al. 2020, Table 4) the asymmetry is reversed:
- day-trained detectors lose 7.0 AP at night;
- non-day-trained detectors lose nothing on day images.

## Candidate explanations and probes

| Probe | Question | Reading |
|---|---|---|
| P1 cross-domain matrix | Do the *warm* (centrally trained, no collaboration) models already show the asymmetry? | Gap(s→d) = S(s on s) − S(s on d), validation pools, 12 domains × 12 domains, seeds 1–3. If night → lit ≫ lit → night here, the asymmetry belongs to task/data, not to collaboration. |
| P2 per-class breakdown | Which supported classes carry the night → lit loss? | Per-class accuracy change, averaged over pairs of each direction type. |
| P3 photometric matching | Is it lighting? | Re-evaluate s on d's validation images after affine per-channel matching of d's pixel mean/std to s's training pool. The share of the gap removed estimates the photometric part. |
| P4 collaboration | Does collaboration amplify it? | From the 648 main-campaign runs, mean arrival gap per configuration × direction type (leaving night, entering night, night–night, no night). If full-incorporation configurations show a larger night → lit / lit → night ratio than `local`, specialization amplifies it. |

**Direction types** are defined by domain names: night vs. not night (day or dusk).

**Reporting:** all four probes are reported in full, whatever they show, as exploratory. There are no significance claims beyond descriptive spreads across seeds and pairs.
