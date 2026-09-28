# Implementation plan: vehicular mobility, connectivity and regional learning

Prepared 2026-09-25. Status: **implementation in progress**. A [bounded Manhattan/CIFAR integration fixture](../guides/vehicular.md) now exercises mobility, visits, contacts, transfer deadlines and reciprocal regional learning. Packet-level validation, driving data and the frozen main campaign are still pending. This implements the [author-confirmed vehicle-centered scope](../RESEARCH.md), not a new prediction project. The main question remains how regional distribution changes affect a moving vehicle's arrival performance, adaptation, retention and return, and how regional collaboration changes those effects.

**Completion boundary:** build the required pipeline, validate it with one bounded integration case and a communication-validation subset, freeze the main campaign, execute it, and write the analysis. Favorable effects, a new predictor, a checkpoint-mechanism experiment, a second city, and a broad architecture search are not prerequisites for starting the main campaign. New work after the gate must address a documented defect or an explicit scope change.

## 1. What we can reuse

| Asset inspected | Reuse decision |
|---|---|
| `pilot/core.py`, `robustness/core.py` | Reuse tested model-state, SGD, mixing, reservoir and data-sampling helpers where their assumptions apply; keep completed experiment files unchanged |
| Existing artifact manifests and audits | Reuse the provenance pattern: source/config/data hashes, per-block completion, deterministic seeds and resume checks |
| Diagnostic/prediction runners | Reference implementations only: fixed resident broadcasts are unsuitable as the primary engine for reciprocal regional collaboration |
| `../sumo-manhattan/` | Road network, routes, RSU placements and an FCD trace exist; audit and import copies with hashes as an integration fixture |
| `../sumo-manhattan/connectivity.py` | Contains distance/path-loss/shadowing, SNR-to-PDR and rate helpers; not yet a validated model-transfer scheduler |
| `../Simple-Intersection/` | Small network and route files available for deterministic boundary/contact tests |
| Environment | PyTorch and PyArrow available in `fl_torch`; `sumo`, `netconvert`, `opp_run` absent from the current PATH, and SUMO Python modules absent from this environment. This does not establish that no installation exists elsewhere |

The Manhattan code attaches a fixed CIFAR subset to a vehicle; the required framework must instead expose region-dependent observations. Its packet-success draw cannot simply stand for delivery of an entire model. Its global random draws need named streams for paired experiments. Nearby projects remain read-only inputs; do not rewrite them or treat their old traces as newly validated runs.

## 2. Architecture and separation of concerns

```mermaid
flowchart LR
    S[SUMO scenario and demand] --> T[Timestamped vehicle traces]
    T --> R[Region visits and crossings]
    T --> C[RSU contacts and link capacity]
    D[Dataset and split manifest] --> P[Regional observation pools]
    R --> E[Deterministic event replay]
    C --> E
    P --> E
    F[Methods and training configuration] --> E
    E --> V[Vehicle and regional model states]
    V --> A[Transition outcomes and communication logs]
    A --> Q[Audited report and paper figures]
```

Use **offline trace replay** for the first framework: movement is an input and learning does not reroute vehicles. SUMO FCD exports timestamps, vehicle positions and speeds, with configurable fields and sampling periods. Record units and coordinate projection, and request lane information if road-based region assignment needs it. [Official FCD documentation](https://sumo.dlr.de/docs/Simulation/Output/FCDOutput.html).

Precompute geography, contact opportunities and exogenous channel draws. Do **not** assume successful participants are completely fixed before replay: payload size, competing transfers, training latency, queues and method behavior can change completion. The replay engine computes actual download/upload success causally for each configuration. It must not use a vehicle's future contact duration to select it with perfect foresight.

TraCI is available if runtime control becomes necessary; a live simulator in every GPU run is not required for this design. [Official Python interface](https://sumo.dlr.de/docs/TraCI/Interfacing_TraCI_from_Python.html).

**Region identity is independent of serving RSU.** A region determines observations; an RSU provides access to a specified regional server. Changing RSU density must not redraw the data-region boundaries. A handover between RSUs inside one region is not a distribution shift.

## 3. Contracts between modules

Use Parquet for large tables, JSON for manifests, and PyTorch checkpoints for model states. All tables carry schema version and upstream hashes. Proposed filenames are not existing artifacts.

| Artifact | Minimum fields |
|---|---|
| `traces/vehicles.parquet` | traffic seed, vehicle ID, simulation time in seconds, x/y in meters, speed, road/lane, spawn/despawn, discontinuity flags |
| `regions/visits.parquet` | vehicle ID, region ID, visit ID, entry/exit times, previous region, return flag, boundary rule |
| `connectivity/contacts.parquet` | vehicle, RSU, time interval, region server, link state, available/shared capacity, exogenous channel seed |
| `data/pools.parquet` | sample ID, source video/sequence, split, domain/region attributes, label, file hash |
| `data/observations.parquet` | block, vehicle, observation slot/time, region, sample ID, first encounter/reuse flag, pool and schedule seed |
| `events/transfers.parquet` | vehicle, server/model version, round, direction, requested/completed bytes, start/end/deadline, completion state, failure reason |
| `events/learning.parquet` | vehicle, region/visit, round, sample IDs, update start/end, source and last incorporated checkpoint versions, local steps, mixing/replay treatment |
| `events/aggregations.parquet` | region, round, deadline, input upload IDs and weights, prior/new server versions, zero-participant flag |
| `metrics/transitions.parquet` | departure/arrival, source/destination scores, elapsed seconds, local-update count, incorporation count, return/censoring fields |
| `manifest.json` | complete configuration, software/scenario/data versions, seed streams, hashes, payload sizes, physical timing assumptions |

Name separate RNG streams for traffic, channel, data partition, encounters, initialization and method randomness. Methods share the same traffic and potential observations for paired comparisons. Reuse exogenous channel draws by vehicle/RSU/time, not by execution order.

## 4. Six implementation milestones

| Milestone | Work and deliverable | Acceptance criterion |
|---|---|---|
| M0 — Environment and inputs | Pin a SUMO/scenario pair and a compatible packet-simulator stack; audit Manhattan assets; select main city/time window and driving-data task; create dependency and input manifests | A reproducible headless SUMO command and a minimal packet-simulator example work; asset paths, hashes and data access are established; main-input choices are recorded |
| M1 — Mobility and regions | Export traces, map geographic regions, identify crossings/dwell/returns, distinguish disappearance from return | Hand-checked crossings match the trace; no duplicate identities/timestamps; replay is deterministic; teleports and gaps are flagged |
| M2 — Connectivity and event replay | Implement contact/rate/shared-capacity model, payload transfer, deadlines, queueing and regional-server routing | Synthetic boundary cases conserve bytes and capacity; no transfer succeeds without enough service; absent or incomplete uploads never aggregate |
| M3 — Data and learning integration | Regional pool adapter, persistent vehicle models, reciprocal regional aggregation, local/full/partial/replay methods, transition metrics | Changing regions changes observations; disconnection affects communication rather than silently erasing local learning; alpha endpoints and replay provenance pass |
| M4 — One integration verification | A short reusable trace through every module; resume check; bounded packet-level comparison; actual runtime/storage benchmark | Trace-to-transfer-to-update records reconcile; restart matches uninterrupted execution; communication discrepancy is quantified and resolved or scoped explicitly |
| M5 — Freeze and main campaign | Freeze settings, contrasts, evaluation splits, replication count and stopping rule; run all conditions; produce figures and results | Every declared condition is reported, including failures/nulls; checksums and analysis pass; paper results available |

M2 and the data adapter in M3 can be developed independently once contracts are fixed. M4 is an engineering verification, not another hypothesis-selection campaign. M5 follows directly when the acceptance criteria pass.

### M0–M1: scenario selection and mobility semantics

Use the local Manhattan setup for the integration fixture; its existing files do not by themselves establish realistic traffic. Retain **LuST as the main-scenario candidate from the earlier infrastructure outline**, with a version check before committing. Its authors state that it was generated with SUMO 0.26 and that using newer versions does not preserve the original mobility validation. The same repository points users toward MoST for newer simulator compatibility. [LuST repository](https://github.com/lcodeca/LuSTScenario).

Therefore, either reproduce a pinned LuST-compatible setup, or record a justified switch to a pinned MoST setup before freezing the campaign. MoST documents testing with SUMO 1.14.0; do not infer compatibility with every current release. This is one setup decision, not a requirement to run two cities. [MoST repository](https://github.com/lcodeca/MoSTScenario).

Select and smoke-test the packet simulator in M0, before building the analytical contact model around it. The [Veins compatibility table](https://veins.car2x.org/download/#compatibility) lists tested combinations; Veins 5.3.1 with OMNeT++ 6.1.0 and SUMO 1.22.0 is one documented example, **not** a commitment until the selected traffic scenario is checked with that SUMO version. Record exact versions, build inputs and a headless minimal-run command. M4 still performs the matched-trace communication comparison; this M0 check only removes an avoidable dependency risk. A recent [vehicular FL co-simulation example](https://doi.org/10.1016/j.softx.2026.102857) couples SUMO, Veins/OMNeT++ and federated training with explicit deadline-based commit/drop records; it is a design example, not validation of our analytical radio model.

Select the study window and vehicle cohort using traffic/coverage/data-support criteria only, before inspecting learning outcomes. Preserve traffic warmup when extracting a window. Export trip termination, collision/teleport and simulation summary records alongside positions. Do not interpret SUMO teleportation as a physical region crossing.

Define regions by a fixed road-to-region map or polygons with a deterministic boundary rule. Preserve every crossing at trace resolution; do not reduce a round containing multiple crossings to a majority region. Report temporal discretization error. A vehicle retains its identity and model during the trip. A new SUMO ID is not a return of a previous vehicle.

Natural traces may contain few A→B→A visits. Quantify revisit opportunities from mobility metadata in M1. If a declared recurrence cohort is needed, select it by route metadata and report its scope and selection rate. Do not silently manufacture returns or report absent returns as zero forgetting.

### M2: communication rules must change learning participation

**Proposed v1 aggregation contract, to freeze in M4.** Use fixed-duration simulated-time regional rounds and a deadline for each round. Each vehicle trains its persistent personal model on observations available to it; a completed upload contributes its **pre-incorporation** local checkpoint to the region where that upload began only if the full payload arrives by that round's deadline and the vehicle is still eligible under the region-change rule. At the deadline, aggregate the eligible checkpoints once, in deterministic order, weighting by the number of distinct *current-round observations* used for local training; report this weight and the replay count separately. A replay-only update with zero current-round observations has zero weight and is not uploaded. With no eligible uploads, keep the server checkpoint and its version. Publish the new version after aggregation; a vehicle incorporates it only after its download completes, using its assigned mixing coefficient. Tag every upload with its round and the last regional version incorporated by the sender. Drop uploads that arrive after their round deadline, reject unknown/future version tags, and record older-but-valid personal-model provenance and version age rather than silently calling such a model a fresh FedAvg update. This follows the local-train → weighted regional consensus → dissemination → personal mixing order in [C²FL](https://arxiv.org/html/2606.18003v1), while imposing explicit server rounds and transfer deadlines for this framework. [FedAvg](https://proceedings.mlr.press/v54/mcmahan17a.html) supplies the sample-weighted round precedent; its clients start from a shared server model, so this personalized variant must be named and audited separately. [FedAsync](https://arxiv.org/abs/1903.03934) illustrates a different, staleness-weighted asynchronous policy; adopting it would be a separate method, not an implicit handling rule. Round duration, deadline and weighting details are study assumptions to declare and freeze, not constants supplied by those papers.

Start with a declared analytical V2I model plus an ideal-connectivity reference. Specify RSU locations, association/handover rule, path loss, noise/rate mapping, shared bandwidth policy, loss/retry policy, payload serialization, round deadlines and local device compute latency. Parameters need sources or explicit modeling assumptions; the existing sigmoid-PDR defaults are not measured network evidence.

For a transfer, accumulate delivered bits over eligible time intervals using the allocated effective rate. Enforce download-before-incorporation, compute-before-upload, and aggregate-after-successful-upload. Include model headers/serialization or report a declared payload approximation. A packet PDR is not the probability of delivering a whole checkpoint.

Default implementation policy: one active regional-server association per vehicle; transfers to an old data-region server are cancelled on a region change and discarded at their deadline; no inter-region forwarding. Local models persist. Use a deterministic queue and declared bandwidth sharing, not full RSU capacity independently for every vehicle. Log zero participants and retain the regional checkpoint in that case. These are proposed v1 rules to freeze, not claims about all deployed systems.

Local compute time is a simulated device parameter, separate from wall-clock GPU batching time. Measure host runtime only for resource planning. Use one fixed local-update budget/device latency initially; a hardware sweep is not required.

Validate analytical behavior on a **bounded contact/density subset** against one chosen packet-level implementation, with matched traces and payloads. Veins is a candidate for this validation; simulator version compatibility belongs in M0. Compare transfer completion, latency and participation, not just mean SNR. Declare tolerances before inspecting comparison results. If disagreement is material, correct the abstraction or explicitly restrict the communication claim; do not call it packet-validated merely because it runs. [Veins documentation](https://veins.car2x.org/documentation/).

### M3: observation pools and persistent learning state

Use two adapters: existing CIFAR regional pools for rapid integration/debugging; a driving-data adapter for the main vehicular arm. **BDD100K object-crop classification is the proposed first driving task from the earlier outline**, subject to verifying data access and annotation support in M0. The official toolkit lists road-object detection and environmental diversity; the crop task and its regional mapping are our construction. [BDD100K toolkit](https://github.com/bdd100k/bdd100k).

Freeze the label vocabulary across regions. Split by original video/sequence before producing crops; keep all derivatives of an image/sequence in one split. Build the region-to-pool mapping from documented scene/environment attributes. BDD imagery is not ground truth captured along the SUMO city routes: call this a simulated assignment of real driving observations. Do not label arbitrary geographic zones as empirically calibrated distributions.

Keep the first main arm's regional distributions fixed over simulated time to isolate crossings; time-of-day dataset shifts can be a later explicitly declared factor rather than an unnoticed extra source of drift. Report pool sizes, class priors and model-independent shift descriptors. Do not train/evaluate on the same sequence or tune boundaries to maximize forgetting. Access failure must be reported; CIFAR debugging is not a silent replacement for driving-data validation.

**Proposed v1 observation contract, to freeze before outcome analysis.** Generate fixed simulated-time observation slots independently of connectivity. At each slot, an active vehicle receives a declared number of sample IDs from the pool for its region at that instant, using a deterministic key containing block, vehicle, slot and region. Within a vehicle-region stream, draw without replacement until its allocated pool is exhausted; any subsequent reuse is explicit in the schedule and logs. Pair methods on the same complete potential-observation schedule, including observations missed for training because of compute limits, and count unique current examples separately from replayed examples. Declare the slot interval, samples per slot, pool allocation/overlap across vehicles, exhaustion policy and local compute budget in M0/M3 after checking data support; publish the generated schedule before running treatment comparisons. [C²FL](https://arxiv.org/html/2606.18003v1) formalizes region-dependent local datasets and sample counts over time, but its synthetic round schedule does not establish a physical sensor rate. The [BDD100K paper](https://arxiv.org/abs/1805.04687) describes annotated reference frames, video-level splits and scene/weather/time tags; it does not provide a calibrated observation rate for SUMO vehicles. Our slot rate and assignment are therefore explicit simulation assumptions, not properties of BDD100K or the SUMO route.

Implement a new event-driven runner under `vehicular/`. It must maintain a vehicle checkpoint, optional observed-data reservoir, and regional server checkpoints. Successful participating vehicles influence their regional server: this is **reciprocal collaboration**, unlike the completed fixed-broadcast diagnostic. Received regional versions are timestamped; late/stale messages follow the declared acceptance rule. Mixing happens only after a successful download, never on every wall-clock step by assumption.

Every vehicle observes data according to its current region independently of connectivity and can train locally while disconnected. Capture the sample IDs and region at minibatch start; a minibatch already started may finish, while subsequent observations follow the new region. Log crossings during compute/transfers and evaluate departure/arrival before destination observations or destination-model incorporation. Multiple crossed regions and incomplete visits must remain visible.

Training/focal memory follows the bounded-memory protocol when replay is enabled: only actual encounters enter the archive; replay replaces some current observations within a fixed update budget. Keep total processed examples equal between replay/no-replay and also report unique current observations. All methods start from paired warmup states and observe the same potential stream; storage eviction must not reset a returning vehicle's model.

## 5. A bounded main-campaign structure

This is a proposed contrast structure for the implementation, not an already frozen scientific grid. It addresses the current RQs without a full cross-product of cities, models, radio technologies and methods.

| Configuration | Purpose |
|---|---|
| Moving vehicle, local adaptation | Transition response without post-warmup collaboration |
| Moving vehicle, full regional incorporation, ideal links | Collaboration reference with communication limitations removed |
| Moving vehicle, full incorporation, nominal links | Primary integrated vehicular setting |
| Moving vehicle, full incorporation, sparse RSUs | Connectivity contrast; data-region definitions unchanged |
| Moving vehicle, partial incorporation, nominal links | Incorporation-strength comparison |
| Same partial incorporation with bounded replay, nominal links | Retention intervention at matched update budget |
| Same mobility/contact traces, unchanged observation distribution, local adaptation | Separates physical movement from a data-distribution change |
| Same mobility/contact traces, unchanged observation distribution, full incorporation with nominal links | Corresponding collaboration control |

This is **eight configurations per independently seeded scenario/data setting**, not eight configurations per vehicle. If B independent blocks are selected and one main setting is used, the core campaign contains 8B coupled simulations. Existing stationary controlled results remain supporting evidence; if a new stationary comparator is required for a main-paper estimand, include it explicitly at freeze and count it rather than mislabeling the unchanged-data movement control as stationary.

Within each simulation, retain all preregistered eligible transitions and report outcomes by measured shift descriptors and dwell time. Region-pool choices must provide enough supported differences to address severity; select them from data metadata and controlled calibration, not observed forgetting. One driving-data assignment alone cannot establish every possible drift type or a universal severity curve. Existing controlled experiments supply complementary evidence rather than requiring another broad calibration campaign.

Primary vehicle outcomes: departure-referenced source retention loss at a fixed elapsed time after crossing, arrival destination performance and destination adaptation. Report incorporation cost relative to paired local adaptation as a collaboration contrast. Return performance/recovery, communication success and predictor scores are secondary unless explicitly selected otherwise in the freeze. Use elapsed simulated seconds as the main horizon; also show local-update and successful-incorporation counts so disconnected clients are not compared as though they received identical updates.

Choose the primary contrast, horizon and any meaningful-effect margin once, before the main run. The prediction study's 0.5 pp threshold and 12-seed plan do not automatically transfer to this different endpoint. Account for censored/short visits: report their counts and use a declared eligible-horizon or censored analysis, not outcome-dependent exclusions. Source retention can continue to be measured offline when a vehicle is disconnected; simulated sensing/communication cannot read those test results.

Use independently seeded traffic/channel/training blocks as replication units; pair methods within each block. Vehicles, crossings and minibatches sharing regional models are correlated observations. Aggregate at block level or use a declared hierarchical analysis. Reusing a single traffic trace means inference is conditional on that trace; repeating only optimizer seeds is not evidence over traffic variation.

M4 measures compute/storage and supplies pipeline checks, not final test-effect estimates. Freeze B using the declared budget/precision rationale and available variance evidence with explicit limitations. Keep main driving-data evaluation outcomes out of tuning, checkpoint selection, and sample-size extensions. No outcome-dependent extra seeds.

## 6. Proposed code and command layout

```text
vehicular/
    config.py          # schema, validation and provenance
    preflight.py       # input/dependency checks and resource plan
    main_preflight.py  # pinned MoST/SUMO candidate smoke and input hashes
    prepare.py         # build replay-ready inputs
    freeze.py          # lock main campaign and analysis settings
    mobility.py        # SUMO execution and FCD import
    verify_sumo.py     # reproduce the bounded Manhattan trace
    regions.py         # road/polygon mapping and visits
    connectivity.py    # contacts, link service and capacity
    events.py          # causal scheduler and transfer lifecycle
    data.py            # CIFAR/BDD adapters and split manifests
    bdd.py             # driving-data crop index and split audit
    learning.py        # vehicle/server state and method adapters
    run.py             # integrated replay, checkpoints, resume
    audit.py           # cross-module invariants
    analyze.py         # block-level outcomes and figures
configs/vehicular/     # fixture, main input and campaign settings
artifacts/vehicular/   # fingerprinted runs and immutable inputs
```

Target main-campaign commands (not executable yet):

```text
python -m vehicular.preflight --config CONFIG
python -m vehicular.mobility --config CONFIG
python -m vehicular.prepare --config CONFIG
python -m vehicular.run --config CONFIG --verify
python -m vehicular.freeze --config CONFIG
python -m vehicular.run --campaign FROZEN_MANIFEST
python -m vehicular.analyze ARTIFACT
```

The current [bounded fixture run guide](../guides/vehicular.md) lists executable commands for pinned SUMO reproduction, MoST candidate preflight, CIFAR observation preparation, four-method replay and artifact audit. Those commands do not yet freeze or run the main campaign.

Provide dry-run counts, sample/transfer budgets, disk estimates and dependency checks before training. Preserve old experiment modules and manifests; import stable helpers or add adapters. Cache inactive vehicles to CPU/disk, keep only active training batches on GPU, and stream FCD rather than loading a full city-day XML tree. Benchmark all-memory and all-disk paths in the bounded integration case.

## 7. Required checks and final deliverables

Checks must cover: deterministic replay; fixed boundary assignment; absent vehicles and teleports; multiple crossings; identical regional distributions; no RSUs; ideal links; zero successful uploads; mid-transfer departure; simultaneous users sharing capacity; deadlines; unknown/stale versions; alpha 0/1; no unseen archive observations; split isolation; replay budgets; save/resume equivalence. Test calculations against simple hand-computable contact and update examples, not only against the same implementation twice.

The framework is ready for the main experiment when the M4 fixture passes, the communication model's scope is established, driving-data splits are valid, and one immutable campaign manifest lists every planned condition and analysis. Learning outcomes do not need to be favorable.

The completed paper package should contain: mobility/region/RSU map; dwell/contact/participation summaries; arrival and retention/adaptation curves; return/recovery with censoring; paired collaboration and connectivity comparisons; model/memory/communication costs; seed-level uncertainty; all configurations, traces or reproducible extraction commands, manifests and run instructions. Keep the prediction study as supporting evidence, with its mixed result reported accurately.

**First implementation deliverable:** M0 plus M1—a pinned runnable SUMO setup, an imported/generated short Manhattan trace, a deterministic region-visit table, and a selected main-scenario/data manifest. Then proceed through connectivity and learning to the single end-to-end gate. Do not insert a new scientific pilot between these engineering milestones.
