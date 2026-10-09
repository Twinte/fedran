# Work 3 (revised): which drifts deserve adaptation in vehicular FL

Status: **DRAFT for the author, 2026-10-09.** Not frozen. Each phase is frozen and committed before its runs, following the project's usual rule. Replaces the anticipatory-adaptation plan of STATUS §6 after the headroom check (§6.2).

## 1. Why this, and not a mitigation method

The headroom check (`headroom_check.md`, STATUS §6.2) leaves little to recover once vehicles collaborate. Drift caused by crossing into another region (VEDRA) is mostly absorbed within one 10 s round:
- day–night room 6.5 pp at 0 s, 0.6 pp at 30 s, 0.0 pp at 60 s;
- what remains is removed by simply downloading the destination model.

What VEDRA does show is that crossings constantly produce **virtual (covariate) drift**: 2,169 crossings per cohort in 2 h, with day–night arrival drops above 10 pp in 44 % of them. Drift-management systems in the literature that react to loss or update magnitude may treat every crossing as an alarm. These include FedAlert (Ch. 4), FLAME, DareFL, Flash and RSU-tier Page-Hinkley tests. Reacting has a cost:
- computation;
- communication;
- stability, because adaptation discards knowledge that was still valid.

The thesis's own V2V detector (Ch. 6) was built to ignore covariate shift. So the open question becomes:

> **RQ (thesis RQ2/RQ4, to agree with the advisors):** In hierarchical vehicular FL with realistic mobility, does the virtual drift that crossings cause degrade drift detection? Can a detector separate it from genuine concept change spreading through the fleet? And does adapting only on genuine change pay off in accuracy and communication?

This turns "adaptive" (thesis §1.3) into **deciding when to adapt**. It uses all three earlier pieces:
- FedAlert (detection);
- VEDRA (which drift is predictable and harmless after collaboration);
- the V2V detector (specificity).

## 2. Related work and the gap

| Work | What it does | What it lacks for this question |
|---|---|---|
| FedDAA (Peng & Tang, arXiv 2506.21054, 2025) | Separates real from virtual/label drift per client: label-based "data prototypes" clustered at the server; real drift = prototype changes cluster | Static clients, synthetic benchmarks (FMNIST/CIFAR). Needs labelled prototypes. Untested when a client's context changes because it moves |
| FL-HVD / FELK (Chen, Wang et al., Int. J. Data Sci. Anal. 2025; Yang et al. impact study) | Detects and adapts to virtual drift in FL (Ks_2samp-based); compares 11 detectors; spatial/temporal drift features | Detects virtual drift as such, but does not decide whether it needs action. No mobility |
| C2FL (Domini et al., arXiv 2606.18003, Jun 2026) | Mobility-induced drift in clustered decentralized FL; adapts via replay + dwell-time-aware averaging | No detection. Synthetic EMNIST, 4 regions, circular trajectories. Closest *mobility* neighbour; shows the topic is current |
| DareFL (Drainakis et al., IFIP Networking 2024) | Vehicular FL (SUMO + Simu5G) for predictive QoS; detects drift from performance (DDM) and schedules retraining; saves up to 70 % of network resources | Performance-based detection; does not separate location-induced from genuine drift |
| Manias et al. (GLOBECOM 2021) | Clusters FL updates to isolate drifted nodes; ITS use case | No mobility between regions; no drift-type distinction |
| Flash (Panchal et al., ICML 2023) | Detects drift from the magnitude of client updates; drift-aware server optimizer | Magnitude-based — Ch. 6 showed magnitude is non-specific. Becomes our magnitude baseline |
| FedDrift (Jothimurugesan et al., AISTATS 2023) | Drift staggered in time and space; multi-model clustering | Static clients; adaptation by clustering, not by deciding whether to act |
| FLAME (Mavromatis et al.); FedAlert (Ch. 4) | Event-triggered, communication-efficient detection in IoT FL | Static clients; loss/gradient signals |
| Chen et al. (IEEE TVT 2025); Peng et al. | Mobility accelerates HFL convergence; information-theoretic view of drift | Static data, or no detection |
| Gama & Kosina (KAIS 2013); Sousa & Menasalvas (IDA 2012) | Context to detect and anticipate recurring concepts in streams | Centralized streams; foundation for **conditioning on location context** |
| Detectron (Ginsberg et al., ICLR 2023) | Tests for *harmful* covariate shift only | Centralized; supports the idea "not all shift deserves a reaction" |
| Capanema et al. (FedPredict-Dynamic, UFMG/UNICAMP) | Adapts personalized FL to context changes, e.g. visited geolocations, at prediction time | Adaptation, not detection; Brazilian group close to the committee |

**Gap (as far as these searches show):** no study measures how pervasive, location-induced virtual drift affects FL drift detectors under realistic vehicular mobility. None tests whether conditioning a detector on location context restores specificity. None measures what adapting only on genuine change is worth there. FedDAA and FL-HVD separate drift types for static clients; C2FL handles mobility-induced drift without detection.

To check before writing: DareFL's drift scenarios in full; any 2025–26 vehicular FL drift-detection paper missed by these searches. The SBRC community (Villas, Loureiro, da Costa) is a likely source.

## 3. Hypotheses

- **H1 — mobility inflates false alarms.** With detectors calibrated on a mobility-only background with no region difference (VEDRA's unchanged-distribution control), loss-, gradient- and magnitude-based detectors raise markedly more false alarms when regions differ (day–night), with no concept change present.
- **H2 — direction is more robust than magnitude, and conditioning on location helps.**
  - The V2V pairwise-disagreement statistic inflates less than magnitude statistics.
  - A **location-conditioned** variant inflates least: pairs and references restricted to vehicles in the same region that took in the same regional model.
  - Under H2, both keep their power to detect injected concept change.
  - **Risk, stated up front:** vehicles carrying different regional models may look like two "camps" at region borders, so the unconditioned V2V statistic may fail. Either outcome is reportable.
- **H3 — selective adaptation pays.** Under a timeline with both drift kinds, triggering adaptation only on the specific detector beats triggering on any alarm, and beats never adapting. "Beats" means whole-run destination accuracy and communication spent on adaptation, at a fixed adaptation budget (lesson of Ch. 6 §6.5).

## 4. Design on VEDRA

### 4.1 Backgrounds (mobility always on; traffic seed 42; shared initialization; full_nominal links)
- **B0** unchanged-distribution control (both regions = same domain) — mobility without region difference; used to calibrate thresholds.
- **B1** same light (cDay_rDay).
- **B2** day–night (cDay_rNight and cNight_rDay, both directions, because of the asymmetry).

### 4.2 Injected concept change (P(y|x), images unchanged)

The proposal, to be decided by the author: a **labelling-rule update** that maps *truck → car* for all truck crops. This is plausible as an annotation-policy change, and both are supported classes.
- Onset 08:00 in one region; its server publishes the rule.
- Vehicles label under the new rule while in that region and keep it afterwards ("converted").
- Optional staggered roll-out to the other region at 08:20.

This yields a spreading population split, like Ch. 6, but on real images and traces. The conversion fraction is logged over time.

### 4.3 Detectors (offline over logged statistics, so one simulation serves all detectors)

| ID | Detector | Signal | Source |
|---|---|---|---|
| D1 | FedAlert client side | Z-score of gradient norm + CUSUM of loss, alert bit, server critical mass | Ch. 4 |
| D2 | RSU tier | Page-Hinkley on regional server evaluation loss | Ch. 6 / FLAME |
| D3 | Magnitude | variance of update norms per region and round | Ch. 6 / Flash |
| D4 | V2V pairwise | IQR of cosine disagreement of last updates over realized V2V contacts | Ch. 6 |
| D5 | **Location-conditioned D4** | D4 over contacts between vehicles in the same region whose last incorporation was that region's model | new |
| D6 | Prototype | FedDAA-style real-drift detector (uses each vehicle's labelled examples) | FedDAA |
| D7 | Input shift | Ks_2samp on features (virtual drift detector; expected to fire on crossings by design) | FL-HVD |

D7 + D5 together form a natural **two-signal rule**:
- a virtual alarm without a specific alarm → location drift → no adaptation;
- a specific alarm → adapt.

### 4.4 Engineering (P0)
- **V2V contacts** from SUMO positions each round. Range from the calibrated radio with car–car antenna heights, cap to be decided (e.g. 300 m).
- **Logging per vehicle per round:** batch loss before the update, gradient norm, update norm, region, synced region.
- **Logging per V2V contact:** cosine distance between the two vehicles' latest updates (computed online on GPU; no update vectors stored).
- **Logging per region server:** evaluation loss on a small regional validation set.
- **Injection hook** for the labelling rule.
- **Identity check:** with logging on and injection off, transitions and server hashes must be unchanged.
- **Code to locate:** the FedAlert and Ch. 6 V2V detector code is not on galactus. Otherwise D1 and D4 are reimplemented from the papers.

## 5. Phases and gates

**P1 + P2 — detectability (validation pools, exploratory but fixed before runs)**
- **Runs:** {B0, B1, B2 × 2 directions} × {no change, change} × training seeds 1–3 = **24 runs** (~15 min each, ~2 h on GPU 1).
- **Calibration:** each detector's threshold is set so that B0 without change gives ≤ 0.5 false alarms per region-hour (burn-in 07:00–07:30 excluded).
- **Measures:** false alarms per region-hour on B1/B2 without change (H1/H2); detection rate and delay, and converted fraction at alarm, on runs with change (H2).
- **Gate G1:**
  - **Problem exists:** at least one of D1–D3 has ≥ 3× the B0 false-alarm rate on B2.
  - **A remedy exists:** D4 or D5 stays ≤ 1.5× while detecting ≥ 80 % of injected changes.
  - **If neither of D1–D3 inflates:** location drift is not a detection problem, and the study becomes a short negative section. Pivot to RQ4 integration on static drift.
  - **If D4/D5 also inflate:** the specificity of Ch. 6 does not survive realistic mobility. Report that, and redesign before P3.

**P3 — utility (test pools, frozen and committed before runs)**
- **Timeline:** B2 background + injected change.
- **Policies:** never adapt / adapt on D1 / adapt on D3 / adapt on D5 (or the D7+D5 rule) / oracle (adapt exactly on the true onset).
- **Adaptation action:** fixed and simple, not the contribution. For K rounds, α = 1 incorporation and server aggregation restricted to converted vehicles.
- **Budget:** a fixed adaptation budget.
- **Primary:** whole-run supported-macro accuracy on each vehicle's *current* labelling rule, vs never-adapt.
- **Secondary:** bytes spent on adaptation; false-adaptation episodes.
- Seeds and assignments fixed by a readiness check, as in VEDRA.

## 6. Thesis mapping
- New chapter (or Ch. 6 extension): "Deciding when to adapt: drift discrimination under vehicular mobility". It supersedes ALFadapt as the adaptation-related contribution, with ALFadapt kept as a preliminary study.
- Closes Ch. 6 research-plan items 3 (realistic traces) and 6 (end-to-end with FedAlert's state machine, partially).
- **Target venue:** a networking venue fits the committee and the system framing (e.g. IEEE TMC / Computer Networks for the journal; SBRC / ISCC / IFIP Networking for a conference version).

## 7. Decisions needed from the author
1. Advisor agreement on reframing RQ2 (qualificação already defended).
2. The concept-change story (truck → car labelling rule, or another).
3. Where the FedAlert and V2V-detector code lives (reuse vs reimplement).
4. V2V range model.
5. Gate thresholds above (≤ 0.5 FA per region-hour; 3× / 1.5× inflation; 80 % detection) — to fix before P1.
