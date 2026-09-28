> **Current status (2026-09-22):** The vehicle-centered pilot (48 runs) and robustness pass (186 runs) are complete.
> See [robustness findings](ROBUSTNESS_RESULTS.md), [robustness protocol](ROBUSTNESS.md), and [original pilot results](PILOT_RESULTS.md).
> The earlier research outline follows; current experiments focus on the individual vehicle's adaptation and retention.

Mobility, Drift and Forgetting in Federated Learning — Research Status
Scope: consolidated record of the work done, the formal framework, what the literature establishes, the experimental program, and the tools required.
Status in one sentence: the research now rests on a formal framework with two propositions that make the central premise a theorem and generate falsifiable predictions; the experimental program is derived from that framework; the first calibration code works on synthetic data — no experiment has been run on real data yet.
Revision note (this version): the previous version listed experiments without a formal basis and at pilot scale. After calibrating against C²FL (which is strong in formal structure, narrow in evaluation), the project was restructured: formal system model and propositions first (§3), experiments derived from them (§6–§7), evaluation scaled to paper standard (§7), tools listed per experiment (§10). The formalization also exposed a flaw in the earlier 2×2 design (§3.6).
Second revision: the vehicular layer was missing — no mobility simulator, no communication model, no traces, no vehicular data. It is now part of Paper 1, not deferred (§7.10). It is not an add-on: the communication model is what generates the participation term of Proposition 2 in a real vehicular network, and real traffic produces κ values that vary over the day.
---
1. What we have done so far
Step	What happened	Outcome
1	ALFadapt (own prior work): adaptive layer freezing against forgetting under drift	Limitation: freezing protects parameters, not knowledge
2	FedRAM proposal: region-indexed server memory with trajectory-weighted retention	Method-first design, four claimed gaps
3	Adversarial literature validation of the four gaps	Gaps 1–2 do not survive; Gaps 3–4 survive; name collision with FedRAN
4	Pivot: characterize the phenomenon before proposing a method	Central idea: spatial heterogeneity is not temporal drift
5	Hypothesis triage against the literature	Two open, one narrowable, three to cite
6	Three-paper structure with dependency order	Characterization → mechanism → method
7	Framework architecture and dose-response protocol	`fedmob_arquitetura.md`, `experimento_dose_resposta.md`
8	Stage 0 calibration code	16 tests passing on synthetic images
9	Calibration against C²FL	Bar identified: formal framework and broad evaluation
10	Formalization	Propositions 1–2, drift transmission ratio κ (§3)
11	Design correction	Synchronous rotation produces zero global drift; replaced by net-vs-balanced migration (§3.6)
---
2. Positioning against the closest work
C²FL (Domini et al., 2026) formalizes regions, trajectories, a mobility-induced task stream and region-wise objectives; asks whether mobility causes forgetting and whether its method mitigates it; evaluates on synthetically partitioned benchmark datasets. Strength: formal structure. Limitation: two research questions, narrow evaluation, fixed synchronous circular trajectories, unlimited replay.
FedDrift (Jothimurugesan et al., AISTATS 2023) studies drift staggered across clients in time and space, including recurring concepts, and argues a single global model cannot fit all clients during transitions. Closest treatment of asynchronous drift. Our distinction: we show when the global training distribution is unaffected by client drift at all, and quantify how much client drift is transmitted (κ).
Fittipaldi et al. (2025) — participation variability in vehicular FL. Captured in our framework as the participation term of Proposition 2.
Target contribution relative to all three: a formal account of how client-level drift is (or is not) transmitted to the global model, a measurable quantity for it, and a broad evaluation testing whether learning follows the distribution-level theory.
---
3. Formal framework
3.1 Notation
Symbol	Meaning
𝒱	set of clients; d ∈ 𝒱
K	number of regions; k ∈ {1,…,K}
r_d^t	region of client d at round t
w_d	aggregation weight of client d, Σ_d w_d = 1
P_{d,k}	data distribution of client d when in region k
P_k	region distribution (region-level case: P_{d,k} = P_k)
π_k^t	weight of clients in region k at round t: Σ_{d: r_d^t = k} w_d
M^t	flow matrix, M_{jk}^t = Σ_{d: r_d^t = j, r_d^{t+1} = k} w_d
S_t	participating clients at round t
D(·,·)	divergence between distributions
θ^t	global model at round t
3.2 Definitions
Global training distribution.
```
P^t = Σ_d  w_d · P_{d, r_d^t}          (region-level case:  P^t = Σ_k π_k^t P_k)
```
Client-level drift.
```
δ_d^t = D( P_{d, r_d^t} , P_{d, r_d^{t+1}} )
```
Global drift.
```
Δ^t = D( P^t , P^{t+1} )
```
Mean client drift.
```
δ̄^t = Σ_d w_d δ_d^t          (region-level case:  δ̄^t = Σ_{j,k} M_{jk}^t D(P_j, P_k))
```
3.3 Proposition 1 — Drift transmission bound
For any divergence D jointly convex in its two arguments (every f-divergence, including total variation and KL; the 1-Wasserstein distance; MMD):
```
Δ^t  ≤  δ̄^t
```
Global drift is at most the weighted mean of client-level drift.
Proof. P^t and P^{t+1} are mixtures, with the same weights w_d, of the pairs (P_{d,r_d^t}, P_{d,r_d^{t+1}}). Joint convexity gives D(Σ_d w_d P_{d,r_d^t}, Σ_d w_d P_{d,r_d^{t+1}}) ≤ Σ_d w_d D(P_{d,r_d^t}, P_{d,r_d^{t+1}}). ∎
Corollary 1 — Balanced mobility. In the region-level case, if π^{t+1} = π^t then P^{t+1} = P^t and Δ^t = 0, regardless of the amount of individual movement.
Definition — Drift transmission ratio.
```
κ^t = Δ^t / δ̄^t   ∈ [0, 1]      (defined when δ̄^t > 0)
```
Corollary 2 — Interpretation. In the region-level case with pairwise-disjoint region supports and D = total variation:
```
Δ^t = ½ ‖π^{t+1} − π^t‖₁   (net migration)
δ̄^t = Σ_{j≠k} M_{jk}^t     (gross migration)
κ^t = net migration / gross migration
```
κ = 1 when all movement is one-way; κ = 0 when every move is matched by an opposite move.
3.4 Proposition 2 — Mobility and participation decomposition
Let P̂^t be the mixture over the sampled participants S_t. For total variation (a metric), by the triangle inequality and Proposition 1:
```
TV(P̂^t, P̂^{t+1})  ≤  δ̄^t   +   TV(P̂^t, P^t) + TV(P̂^{t+1}, P^{t+1})
                     mobility      participation terms
```
Mobility-induced drift (C²FL's setting) and participation-induced drift (Fittipaldi's setting) appear as separable terms of one bound.
3.5 From distributions to learning
The propositions concern the data distribution the global model is trained on. FedAvg with local steps and partial participation does not exactly minimize the mixture objective; optimization client drift can degrade the global model even when Δ^t = 0. Whether learning follows the distribution-level theory is therefore an empirical question — the central one of Paper 1.
3.6 Design correction exposed by the theory
The earlier Arm A2 (all clients rotate regions synchronously, C²FL-style) keeps the number of clients per region constant. By Corollary 1 it produces zero global drift in the region-level case. The earlier prediction of global forgetting for A2 was wrong. The corrected contrast is net migration vs balanced exchange at matched gross migration, i.e., κ ≈ 1 vs κ ≈ 0 at equal mean client drift.
A second consequence: Corollaries 1–2 are exact only if data depends on region alone. Paper 1 therefore uses region-level data (a client draws its data from the region pool on arrival, with a deterministic seed per client, region and visit). The earlier choice — fixed client index sets with only the transform changing — is kept as a robustness condition covered by the general Proposition 1.
3.7 Pending before claiming
[ ] Literature check that Propositions 1–2 and κ are not already stated for FL or distributed drift. Joint convexity is textbook; its use here must be verified as new.
[ ] Choice of D for reporting: TV on labels (exact for label shift); MMD for covariate shift (jointly convex). Fréchet distance is not used for κ — its convexity properties do not support Proposition 1.
---
4. Premises (updated)
#	Premise	Status
P1	Mobility is a mixing mechanism; its effect depends on which distributions are mixed	Framing
P2	Spatial heterogeneity is not temporal drift	Proven as Corollary 1
P3	Drift exists at two levels; global drift is bounded by client drift	Proven as Proposition 1
P4	Regional similarity sets the ceiling of drift; mobility realizes it	Formalized: δ̄^t = Σ M_{jk} D(P_j,P_k)
P5	Drift intensity has several dimensions (severity, speed, synchronism, recurrence, proportion)	Severity via D; synchronism and proportion via M^t and κ
P6	Participation variability, heterogeneity, shift, concept/virtual drift, client drift, forgetting are distinct	Proposition 2 separates participation from mobility
P7	Manipulated quantities must be model-independent	Methodological rule
P8	Forgetting is measured against peak past accuracy	Metric definition (§8)
---
5. What the literature answers
5.1 Hypotheses of the synthesis document
Hypothesis	Status	Works	Consequence
H1 mobility changes composition and learning	Settled in our setting	Fittipaldi et al. 2025	Cite
H2 effect depends on dissimilarity	Partly settled	Fittipaldi et al. 2025; FedGH (spatial conflict)	Contribution: shape, mechanism, temporal version
H3 non-monotonic curve	Existence settled elsewhere; direction contested	Lee, Goldt & Saxe 2021; arXiv:2405.20236	Test predicted direction in FL (Paper 2)
H4 gradient alignment mediates	Mechanism settled; causal role contested	MER 2019 (for); ForkMerge (against)	Matched-pair mediation test (Paper 2)
H5 no single optimal policy	Near-corollary	Fittipaldi et al. 2025	Demote
H6 online drift signals steer adaptation	Settled	Flash 2023; FedDAA 2025	Narrow to "conflict vs severity as signal" (Paper 3)
5.2 Original FedRAM gaps
Gap	Verdict	Works
1 retention ignores drift type	Does not survive	FedDAA, FL-HVD, AMR, Flash
2 memory lives on client	Does not survive	FedSpace, FedProK, FedProTIP, RefFiL, FedSTIL
3 retention is backward-looking	Survives	MACS (selection only); C²FL (dwell time)
4 no benchmark for recurrent mobility drift	Survives, narrowed	ProFed (static); C²FL (internal harness)
5.3 Genuinely new
Propositions 1–2 and the drift transmission ratio κ (pending literature check, §3.7).
Empirical test of whether learning follows the distribution-level theory.
H3 direction and H4 mediation in federated learning under mobility.
Forward-looking retention via predicted return probability (Paper 3).
A released benchmark for recurrent, mobility-driven drift.
---
6. Research questions and derived hypotheses
Main question. How is client-level drift produced by mobility transmitted to the global model in federated learning, and through which mechanisms does it cause forgetting?
Paper 1 — Transmission
RQ1. Does global degradation follow the drift transmission ratio κ, as Proposition 1 predicts?
H1.1 Global forgetting increases with κ at fixed mean client drift.
H1.2 At κ = 0, global forgetting is equivalent to the static baseline within a pre-declared margin, or the residual is attributable to optimization client drift.
H1.3 The residual at κ = 0 shrinks under SCAFFOLD and not under FedAvg.
H1.4 Client-level forgetting depends on mean client drift δ̄, not on κ.
RQ2. Do mobility and participation contribute separable global drift, as Proposition 2 predicts?
H2.1 Participation shift without mobility produces global forgetting matching its participation term.
H2.2 Effects of the two terms are approximately additive at low magnitude.
Paper 2 — Mechanism
RQ3. How does forgetting vary with regional dissimilarity, and in which direction is it non-monotonic?
H3.1 Direction declared in advance: forgetting peaks at intermediate similarity (Lee et al. 2021).
H3.2 Feature-type and label-type dissimilarity act asymmetrically (arXiv:2405.20236).
RQ4. Does gradient alignment mediate the effect of dissimilarity on forgetting?
H4.1 Within pairs matched in distance, forgetting tracks gradient conflict.
Paper 3 — Method
RQ5. Does retention weighted by predicted return probability outperform dwell-time retention, and at which trajectory predictability?
---
7. Experimental program
Each experiment lists: question, design, measurements, statistical test, prediction, falsification.
E0 — Calibration (no training)
Question: are region families usable as controlled dissimilarity scales?
Design: corruption families (Gaussian noise, Gaussian blur, contrast; brightness in reserve) swept in intensity; label regions via Dirichlet per region; concept regions via per-region label permutation.
Measured: distances in pixel space (pairing), frozen-encoder MMD, label TV.
Checks: monotonicity (Spearman > 0.99), estimator noise < level gap / 3, non-empty common range, matching error < tolerance.
Status: code written, 16 tests passing on synthetic data; real-data run pending.
E1 — Distribution-level validation of the theory (no training)
Question: do the mobility processes produce the κ, δ̄ and Δ they are designed to produce?
Design: generate schedules for every mobility process in §7.8; compute δ̄^t, Δ^t, κ^t exactly from exogenous distances.
Checks: Δ^t ≤ δ̄^t for every round (Proposition 1, numerical verification); κ within tolerance of target; matched δ̄ across κ levels.
Output: the κ-vs-target calibration figure; verification that the design means what it claims before any training.
Realistic component: compute κ^t, δ̄^t and the participation term over the full 24-hour LuST day from the vehicular pipeline (§7.10). Produces the "κ across the day" figure — a finding in itself, obtained without training (H-V1).
E2 — Transmission experiment (Paper 1, core)
Question: RQ1.
Design: factorial over κ ∈ {0, 0.25, 0.5, 0.75, 1} at fixed gross migration, plus the static baseline; crossed with datasets, heterogeneity types, aggregation algorithms and architectures (§7.9).
Measured: per-region accuracy of the global model; global forgetting; client-level forgetting; recovery time; re-visit accuracy; κ̂ and δ̄ per round.
Tests: H1.1 — regression of global forgetting on κ with mixed effects (dataset, heterogeneity type as random effects), slope > 0. H1.2 — TOST between κ = 0 and static with pre-declared margin. H1.3 — interaction algorithm × κ at κ = 0. H1.4 — client forgetting regressed on δ̄ and κ jointly; κ coefficient equivalent to 0.
Central figure: κ against global forgetting, all runs.
Falsification: no positive κ slope, or κ = 0 forgetting outside margin and not reduced by SCAFFOLD → learning does not follow the distribution-level theory; report the mechanism.
Positive control: κ = 1 must show forgetting.
Realistic arm: the same measurements on the LuST and MoST scenarios with BDD100K region data, where κ is not set but measured per time window. Test: global forgetting regressed on measured κ and participation term; coefficient signs must match the controlled experiment (H-V2).
E3 — Decomposition experiment (Paper 1)
Question: RQ2.
Design: 3×3 factorial: mobility term (none, low, high via κ) × participation term (none, low, high). In the controlled version the participation term comes from a biased sampling schedule; in the vehicular version it is generated by the communication model, varied through RSU deployment density and model size (H-V3).
Measured: as E2, plus both terms of Proposition 2 per round.
Tests: two-way model; main effects of both terms; interaction tested for additivity.
E4 — Dose-response (Paper 2)
Question: RQ3.
Design: 3 families × ≥8 levels matched in distance × seeds; single client from shared checkpoint (Tier 1), then federated with net migration (Tier 2); repeated for two architectures and two datasets.
Measured: forgetting, adaptation accuracy, distances in three spaces, gradient conflict at the shared checkpoint.
Tests: rank correlation per family; family effect at matched distance; two-lines test for non-monotonicity in the declared direction; comparison of explanatory power of the distance measures; attenuation from Tier 1 to Tier 2.
E5 — Matched-pair mediation (Paper 2)
Question: RQ4.
Design: region pairs with approximately equal distance and different gradient conflict; gradient conflict measured at a frozen model state before training on the new region.
Tests: within-pair comparison (primary); bootstrapped indirect effect (supporting).
Falsification: forgetting tracks distance while conflict varies → H4 rejected, reproducing ForkMerge in FL.
E6 — Method (Paper 3)
Question: RQ5.
Design: trajectory predictability swept via Markov entropy rate; retention by predicted return probability vs dwell time vs no retention; full baseline set (§9); one trajectory-derived regime for external validity.
7.8 Mobility processes (corrected)
Process	Construction	κ	Role
Static	no movement	undefined (δ̄ = 0)	baseline
Net migration	cyclic commute: phase 1 flow A→B, phase 2 B→A	≈ 1	positive control; creates recurrence
Balanced exchange	paired swaps between regions	0	tests Corollary 1 at learning level
Mixed	at fixed gross flow g, fraction ρ one-way and 1−ρ swaps	≈ ρ (exact under Corollary 2 conditions)	continuous κ sweep
Participation shift	static clients, region-biased sampling schedule	mobility term 0	Proposition 2 participation term
Markov	transition matrix with tunable entropy rate	measured	Paper 3 predictability axis
Trajectory-derived	region sequences from SUMO or GPS traces	measured	external validity
Every schedule is precomputed, validated by invariants (fixed gross flow, target κ, matched δ̄) and reused across seeds.
7.9 Evaluation matrix
Axis	Levels
Datasets	CIFAR-10-C, CIFAR-100-C (controlled); BDD100K (vehicular regions); FMoW (real regions and years)
Heterogeneity type	covariate (corruptions), label (Dirichlet per region), concept (per-region label permutation)
Mobility	controlled processes (§7.8); SUMO LuST and MoST; real GPS traces (§7.10)
Connectivity	ideal; analytical V2I model with RSU density × model size; packet-level validation subset
Aggregation	FedAvg, FedProx, SCAFFOLD
Architecture	small CNN; ResNet-18 with GroupNorm (DenseNet-121 pretrained for FMoW, following Wild-Time)
Clients / participation	100 clients; participation 10%, 30%, 100% (sensitivity)
Sensitivity	local epochs, number of regions, dwell time
Seeds	≥ 5 (10 where equivalence is tested)
Fractional design: full grid on CIFAR-10-C and CIFAR-100-C with the small CNN; ResNet-18 on the κ endpoints and midpoint; BDD100K on the vehicular scenarios (LuST full, MoST replication) with the connectivity factors; FMoW on the κ sweep and the SCAFFOLD contrast only.
7.10 Vehicular simulation layer
Principle. The controlled mobility processes establish causality: they can produce κ = 0 exactly, which no trace can. The vehicular layer establishes that the phenomena occur, and at what magnitude, in realistic traffic and connectivity. Both appear in Paper 1.
Pipeline (trace-driven, offline coupling).
Stage	Input → output	Tool
1. Mobility	scenario → vehicle positions over simulated time	SUMO (LuST, MoST); real GPS traces
2. Region mapping	positions → region per vehicle per round	zones from OpenStreetMap land use (urban core, residential, highway) or RSU cells
3. Connectivity	positions + RSU deployment + channel model → vehicles able to download, train and upload within the round deadline	analytical model (full grid); Veins/OMNeT++ or Simu5G (validation)
4. Data assignment	region + simulated time of day → data distribution	BDD100K scene / time-of-day / weather tags
5. Schedule	ρ[t,d] and participant sets S_t	validated by the invariant gate, consumed by the unchanged training loop
Why offline coupling is sufficient. Learning does not change vehicle movement or the radio channel. Upload success depends on model size (fixed), link rate and contact time — all computable from the trace before training. Lockstep co-simulation is required only if the communication protocol itself depends on training dynamics; in that case, FedITS-Tool (SUMO/Veins/OMNeT++ coupled with Flower) is the ready option.
Two fidelity levels for connectivity.
Analytical: distance-based path loss, achievable rate, upload time = model size / rate, participation iff contact time with an RSU covers download + local training + upload. Used for the full grid.
Packet-level: Veins/OMNeT++ (IEEE 802.11p) or Simu5G (5G NR V2I) on a subset of rounds and scenarios. Agreement between the two is reported; this is what licenses the analytical model.
Mobility scenarios.
LuST (Luxembourg, 24 h, highway and urban segments, rush-hour structure) — primary.
MoST (Monaco) — second city, replication.
Real GPS traces (taxi datasets such as Porto or T-Drive; to verify availability and licence) — trace-driven external validity, no simulator assumptions.
Own scenario from OpenStreetMap (e.g., Belém or Aveiro) — optional; requires demand calibration, so only if a calibrated origin-destination matrix is available.
Region data. BDD100K: each image carries weather, scene (city street, residential, highway, …) and time-of-day tags, and the videos include GPS/IMU trajectories. Mapping: zone type ↔ scene tag; simulated clock ↔ time-of-day tag; optional weather schedule ↔ weather tag. Task: object classification on crops from the detection annotations, which carries both label shift (class mix differs between highway and city street) and covariate shift (day/night, weather). Region-level data by construction, so Corollaries 1–2 apply. Optional segmentation replication on IDDA via FedDrive.
Networking-native factors (new experimental axes).
Factor	Affects
RSU density and coverage	participation term (Proposition 2)
Model size	upload success, hence participation
Round duration in simulated time	how many region transitions fall within one round
Time of day	natural variation of κ (commute peaks vs midday)
Channel technology (802.11p vs 5G NR)	contact-time requirement, participation
Vehicular predictions.
H-V1 κ measured on LuST varies systematically over 24 h, peaking in commute periods.
H-V2 In realistic scenarios, global forgetting tracks measured κ and the participation term, with the same signs as in the controlled experiments.
H-V3 Sparser RSU deployment increases the participation term and thus global drift at equal mobility.
Reproduction of prior setting. One condition reproduces the setting of Fittipaldi et al. (2025) as closely as their paper allows, so results can be compared directly — their traffic source and parameters must be read from the paper.
---
8. Metrics (formal)
Let test_k be the held-out test set of region k, and A_k^t = acc(θ^t, test_k).
Metric	Definition
Global accuracy	A_G^t = Σ_k π_k^t A_k^t
Region forgetting	F_k^t = max_{s ≤ t} A_k^s − A_k^t
Global forgetting	F^t = (1/K) Σ_k F_k^t; reported as mean over the final window
Client-level forgetting	with θ̃_d^t the model after client d's local training at round t: F_d^t = mean over regions k in d's history of (max past acc(θ̃_d, test_k) − acc(θ̃_d^t, test_k))
Backward transfer	standard BWT over the region sequence
Recovery time	rounds after re-entry into region k until A_k returns within ε of its pre-departure peak
Re-visit accuracy	A_k at the first round of return
Drift quantities	δ̄^t, Δ^t, κ^t (§3), computed from exogenous distances
Participation term	TV(P̂^t, P^t), computed from sampled composition
Evaluation every 5 rounds on all region test sets; every round in windows around transitions.
---
9. Comparison works
Comparison	What it rules out	Paper
FedAvg	floor	all
Oracle (joint training; per-region models)	"the gap is task difficulty"	all
FedProx, SCAFFOLD	"the effect is optimization client drift" — required by H1.3	1, 2
EWC / FedCurv	standard regularization suffices	3
FedDrift, Flash, FedDAA	existing drift adaptation suffices	3
C²FL	dwell-time retention suffices (main competitor)	3
FedProTIP / FOT	region-agnostic projection suffices	3
ALFadapt	continuity with prior work	2, 3
Mobility-aware client selection (e.g., MACS)	"selecting well-connected clients removes the problem"	1 (vehicular arm), 3
Reproduced setting of Fittipaldi et al.	direct comparability within the vehicular FL literature	1
Rules: official code where available; equal hyperparameter search budget for all methods; budget reported.
---
10. Tools
Need	Tool	Used in
Training framework	Existing PyTorch framework (Malan et al. adaptation) wrapped by the `fedmob` layers	all
Calibration and distances	NumPy, SciPy (Stage 0 code)	E0, E1
Corruptions	Reference functions from the CIFAR-10-C code (Hendrycks & Dietterich), applied to training data	E0, E2, E4
Real-region data	WILDS / Wild-Time packages (FMoW)	E2, E6
Configuration and pre-registration	Hydra config files, committed before runs	all
Experiment tracking	Weights & Biases or MLflow	all
Versioning	Git commit hash in every artifact; DVC optional for data	all
Software tests	pytest; Hypothesis (property-based tests of schedule invariants)	all
Equivalence tests	statsmodels (`ttost_ind`) or pingouin (`tost`)	E2, E4
Mixed-effects regression	statsmodels (MixedLM)	E2, E3
Few-seed aggregation	rliable (robust means, stratified bootstrap intervals)	all
Non-monotonicity	two-lines test (Simonsohn 2018), implemented in Python	E4
Mediation	bootstrapped indirect effect (statsmodels)	E5
Multiple comparisons	Holm correction	all
Power / seed count	statsmodels power analysis from pilot effect sizes	pilots
Traffic simulation	SUMO (netconvert, OSM import, TraCI/libsumo, sumolib); LuST and MoST scenarios	E1, E2, E3, E6
Real mobility traces	taxi GPS datasets (e.g., Porto, T-Drive)	E2, E6
Communication (packet level)	Veins + OMNeT++ (802.11p); Simu5G (5G NR)	E2, E3 validation
Communication (analytical)	in-framework module: path loss, rate, contact time, deadline	E2, E3 full grid
Lockstep co-simulation (only if needed)	FedITS-Tool (SUMO/Veins/OMNeT++ + Flower); Flexe (FL module for Veins)	optional
Vehicular data	BDD100K (images, attributes, detection labels); IDDA via FedDrive (optional)	E2, E3
Baselines	official repositories; FedProx/SCAFFOLD implemented in-framework	E2–E6
Theory write-up	LaTeX	Paper 1
---
11. Compute plan
Order-of-magnitude estimate, to be replaced by pilot measurements:
Small CNN, CIFAR, 100 clients, 10% participation, 1 local epoch, 400 rounds: roughly 5–15 GPU-minutes per run.
E2 controlled grid (2 datasets × 3 heterogeneity types × 6 mobility levels × 3 algorithms × 5 seeds ≈ 540 runs): on the order of 50–130 GPU-hours.
ResNet-18 and FMoW subsets: several times more per run; restricted by the fractional design.
E0, E1: no GPU.
SUMO: each scenario simulated once (CPU, hours for a 24 h city), trajectories stored and reused by every run.
Packet-level validation (Veins / Simu5G): CPU-heavy, restricted to a subset of rounds and scenarios.
Pilot first (κ ∈ {0, 1}, FedAvg, CIFAR-10-C, 2 seeds) to measure runtime and effect size, then size the grid and seed count by power analysis.
---
12. Methodological rules
Theory first; every experiment tests a stated prediction.
Prove by construction where possible; statistics where construction cannot reach.
Manipulated quantities are model-independent; model-dependent quantities are outcomes.
Nulls are tested with equivalence tests, never inferred from non-significance.
Margins, directions, tolerances and seed counts are committed before runs.
Separate seeds for partition, initialization and sampling.
Schedules precomputed, validated, reused across seeds.
Analysis reads saved artifacts only; it never imports training code.
The training loop does not know which condition it runs.
---
13. Artifacts
File	Content	Status
Research report (gap validation)	Gap verdicts, citation corrections	current
`fedmob_arquitetura.md`	Framework architecture	needs update: replace synchronous arm with net migration / balanced / mixed processes; region-level data mode
`experimento_dose_resposta.md`	Dose-response protocol	current; to be scaled per §7 E4
`fedmob_etapa0/`	Calibration code, 16 tests	current; κ and MMD computation to be added for E1
---
14. Open items
Immediate
[ ] Literature check for Propositions 1–2 and κ.
[ ] Run E0 on real CIFAR-10 (≥ 2,000 reference images).
[ ] Implement E1: schedule generators for §7.8 and exact κ / δ̄ / Δ computation.
[ ] Update `fedmob_arquitetura.md` per §13.
Vehicular layer
[ ] Read Fittipaldi et al. (2025) setup (traffic source, parameters) for the reproduction condition.
[ ] Install SUMO; run LuST 24 h once; export trajectories.
[ ] Define zones from OpenStreetMap land use; compute region sequences per vehicle.
[ ] Implement the analytical connectivity model; validate against Veins/OMNeT++ on a subset.
[ ] Build BDD100K region pools (scene × time of day) and the object-crop classification task.
[ ] E1 realistic: compute κ across the 24 h LuST day.
[ ] Verify availability and licence of real taxi GPS traces.
Paper 1
[ ] Write the formal section (notation, definitions, propositions, proofs) in LaTeX.
[ ] Implement FedProx and SCAFFOLD in the framework.
[ ] Pilot, power analysis, full grid.
Positioning and citations
[ ] Choose a new name for FedRAM.
[ ] Verify: PRO (arXiv:2606.15695), FedDEK, GraphPool; author lists for arXiv:2405.20236, ForkMerge, FedGH, arXiv:2506.12031; final venues of 2026 preprints.
---
15. References
✓ confirmed · ~ partially confirmed · ✗ unverified, do not cite yet.
Mobility, drift and FL
✓ Domini, D., Aguzzi, G., Pellegrini, L., Viroli, M., Esterle, L. (2026). C²FL: Clustered Continual Federated Learning under Spatial and Temporal Drift. arXiv:2606.18003.
✓ Jothimurugesan, E., Hsieh, K., Wang, J., Joshi, G., Gibbons, P. B. (2023). Federated Learning under Distributed Concept Drift. AISTATS 2023, PMLR 206:5834–5853.
✓ Fittipaldi, G. P., Couto, R. S., Costa, L. H. M. K. (2025). Exploring traffic pattern variability in vehicular federated learning. Computer Communications.
✓ Domini, D., Otte, C. I., Aguzzi, G., Esterle, L., Viroli, M. ProFed. Journal of Open Research Software 14. doi:10.5334/jors.624.
✓ Panchal, K., et al. (2023). Flash: Concept drift adaptation in federated learning. ICML 2023.
✓ Peng, F., Tang, M. (2025). FedDAA. arXiv:2506.21054.
✓ Chen et al. (2025). FL-HVD. Int. J. Data Science and Analytics. doi:10.1007/s41060-025-00953-2.
✓ MACS. Future Internet 17(3):109, 2025. doi:10.3390/fi17030109.
✓ Song, C., Qu, Z., Blumm, N., Barabási, A.-L. (2010). Limits of predictability in human mobility. Science 327(5968):1018–1021.
~ Yang, G., et al. (2023). An impact study of concept drift in federated learning. ICDM 2023.
Datasets and benchmarks
✓ Hendrycks, D., Dietterich, T. (2019). Benchmarking neural network robustness to common corruptions and perturbations. arXiv:1903.12261.
✓ Yao, H., Choi, C., Cao, B., Lee, Y., Koh, P. W., Finn, C. (2022). Wild-Time: A Benchmark of in-the-Wild Distribution Shift over Time. NeurIPS 2022 Datasets and Benchmarks. arXiv:2211.14238.
✓ Fantauzzo, L., et al. (2022). FedDrive: Generalizing Federated Learning to Semantic Segmentation in Autonomous Driving. IROS 2022. arXiv:2202.13670.
Vehicular simulation and data
✓ Codeca, L., et al. (2017). Luxembourg SUMO Traffic (LuST) scenario.
✓ Monaco SUMO Traffic (MoST) scenario (Codeca & Härri).
✓ Veins: vehicular network simulation framework (OMNeT++ + SUMO co-simulation).
✓ FedITS-Tool (2026). Lockstep co-simulation framework for vehicular FL (SUMO/Veins/OMNeT++ + Flower). SoftwareX (ScienceDirect).
✓ Yu, F., et al. (2020). BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning. CVPR 2020. arXiv:1805.04687.
~ Simu5G (OMNeT++ 5G NR library).
~ Flexe (FL for connected vehicles, Veins module).
Continual learning theory and mechanisms
✓ Lee, S., Goldt, S., Saxe, A. (2021). Continual learning in the teacher-student setup: impact of task similarity. ICML 2021. arXiv:2107.04384.
~ Disentangling and mitigating the impact of task similarity for continual learning. arXiv:2405.20236 (authors to verify).
✓ Riemer, M., et al. (2019). Learning to learn without forgetting by maximizing transfer and minimizing interference. ICLR 2019. arXiv:1810.11910.
~ ForkMerge. arXiv:2301.12618 (authors to verify).
~ FedGH. arXiv:2309.06692 (authors to verify).
~ Spatio-temporal gradient matching with prototypical coreset for heterogeneous FCL. arXiv:2506.12031 (authors to verify).
Federated continual learning and memory
✓ Shenaj, D., Toldo, M., Rigon, A., Zanuttigh, P. (2023). FedSpace. CVPRW 2023. arXiv:2304.03626.
✓ Gao, X., et al. (2024). FedProK. CVPRW 2024. arXiv:2405.02685.
✓ Cha, S., Chen, H., Vikalo, H. FedProTIP. arXiv:2509.21606; TMLR 2026.
✓ Ashrafee, A., Kozal, J., Woźniak, M., Krawczyk, B. Adaptive memory realignment. arXiv:2507.02310; TMLR 2026.
✓ RefFiL. arXiv:2405.13900.
✓ Zhang, L., Gao, G., Zhang, H. FedSTIL. arXiv:2207.11759.
✓ FedRAN. arXiv:2606.11480 (2026). Name collision.
Projection, freezing, own work
✓ Saha, G., Garg, I., Roy, K. (2021). Gradient projection memory. ICLR 2021.
✓ Malan, E., et al. (2024). Automatic layer freezing. IEEE IoT Journal 11(4).
— de Sousa, J. L. R. P., et al. ALFadapt (own work).
Statistics
~ Agarwal, R., et al. (2021). Deep reinforcement learning at the edge of the statistical precipice. NeurIPS 2021 (rliable).
~ Simonsohn, U. (2018). Two lines: a valid alternative to the invalid testing of U-shaped relationships with quadratic regressions. AMPPS.
Unverified — do not cite yet
✗ PRO (arXiv:2606.15695) · ✗ FedDEK · ✗ GraphPool (Ahmadi & Kramer, 2018)
