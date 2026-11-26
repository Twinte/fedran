# Regional distribution shift in mobile federated learning

Research question: **How does crossing into a region with a different data distribution affect a vehicle's adaptation and retention, and how does regional collaboration change that experience?**

Start with the [research record](docs/RESEARCH.md) for the full argument, evidence, limitations and next steps. The [latest diagnostic findings](docs/results/diagnostic.md) contain the detailed result interpretation.

## Current status

| Completed campaign | Scope | Results |
|---|---|---|
| Pilot | 48 treatment branches | [Pilot findings](docs/results/pilot.md) |
| Robustness | 186 treatment branches | [Robustness findings](docs/results/robustness.md) |
| Regional-incorporation diagnostic | 105 vehicle trajectories and 21 shared resident streams | [Diagnostic findings](docs/results/diagnostic.md) |

The diagnostic passed 9,408 artifact checks. Its main findings are:

- At round 30, full incorporation adds source-retention loss under strong noise, but improves both retention and destination accuracy relative to local adaptation under strong blur.
- Under strong blur, the additional retention effect changes from harmful early to beneficial later.
- Small repeated mixing can postpone harm without improving the final trade-off.

The earlier campaigns are exploratory CIFAR-10 findings. Prediction development (440 trajectories) and independent evaluation (480 trajectories) are now complete. In evaluation, regional-model features reduce round-30 retention-cost prediction error by **0.465 pp**, with a **95% interval of 0.237–0.694 pp**. This supports a positive benefit, but fails the declared requirement that the interval's lower bound exceed 0.5 pp. The development pattern of declining benefit with horizon did not reproduce. See the [independent evaluation findings](docs/results/prediction_evaluation.md).

**The main vehicular experiment remains pending.** A [bounded integration fixture](docs/guides/vehicular.md) now reproduces a Manhattan SUMO trace and connects region visits, simulated contacts, CIFAR observations, transfer deadlines and regional learning. It is an engineering check, not the required main experiment. BDD100K images and Supervisely annotations were acquired and audited on 2026-09-29; annotation conversion, packet-level validation and the frozen main campaign remain open. See the [scope and completion boundary](docs/RESEARCH.md#author-confirmed-scope-and-completion-boundary--2026-09-25).

## Find the right document

| Purpose | Location |
|---|---|
| Full research record and next research decisions | [docs/RESEARCH.md](docs/RESEARCH.md) |
| Build the required vehicular framework | [Framework implementation plan](docs/protocols/vehicular_framework.md) |
| Run the bounded vehicular fixture | [Vehicular run guide](docs/guides/vehicular.md) |
| Completed prediction study protocol | [Prediction protocol](docs/protocols/prediction.md) |
| Run the prediction study | [Prediction run guide](docs/guides/prediction.md) |
| Experiment designs | [docs/protocols/](docs/protocols/) |
| Independent prediction evaluation | [Evaluation findings](docs/results/prediction_evaluation.md) |
| Findings and interpretation | [docs/results/](docs/results/) |
| Run, resume and analyze the diagnostic | [docs/guides/diagnostic.md](docs/guides/diagnostic.md) |
| Canonical run folders, reports and figures | [docs/ARTIFACTS.md](docs/ARTIFACTS.md) |
| Original, superseded research outline | [docs/archive/](docs/archive/) |
| Record of document moves and preserved file hashes | [docs/organization_manifest.json](docs/organization_manifest.json) |

## Folder layout

```text
fedran/
├── README.md                  # Start here
├── docs/
│   ├── RESEARCH.md            # Main research record
│   ├── ARTIFACTS.md           # Index of completed runs
│   ├── protocols/             # Pilot, robustness, diagnostic designs
│   ├── results/               # Findings for each campaign
│   ├── guides/                # Run and analysis instructions
│   └── archive/               # Superseded notes, preserved verbatim
├── pilot/                     # Pilot implementation
├── robustness/                # Robustness implementation
├── diagnostic/                # Fixed-broadcast implementation
├── prediction/                # Arrival features, grouped prediction and frozen evaluation
├── vehicular/                 # Trace, contacts, observations and learning fixture
├── configs/vehicular/         # Vehicular fixture configuration
├── tests/
├── artifacts/                 # Saved runs, checkpoints and generated reports
├── *_config.json              # Existing executable configurations
├── review_*.py                # Reproducible post-run reviews
└── requirements-pilot.txt
```

Executable configurations and review scripts stay at the project root because existing commands, tests and run provenance use those paths. Research documents live under `docs/`. Generated outputs stay under `artifacts/`; smoke runs are indexed separately from research evidence.

## Reproduce the latest analysis

Run from the project root:

```bash
cd /home/john/Downloads/NextConference/fedran
conda activate fl_torch
python -m diagnostic.analyze artifacts/diagnostic/f518464b2500
python review_diagnostic.py artifacts/diagnostic/f518464b2500
```

These commands analyze saved results without training. For training, preflight and resume commands, use the [diagnostic run guide](docs/guides/diagnostic.md).
