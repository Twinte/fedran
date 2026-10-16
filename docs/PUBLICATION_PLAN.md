# Publication plan — VEDRA and work 3

Created 2026-10-16. Single place to coordinate the papers that come out of the vehicular drift research.
Copy in galactus `~/ResearchFL/fedran/docs/PUBLICATION_PLAN.md`; keep both identical.
Detailed state of each line lives in its status file (see §7); this file says **what goes where**.

## 1. The three papers

| | **P1 — Severity (conference)** | **P2 — Recovery (journal)** | **P3 — Drift discrimination (work 3)** |
|---|---|---|---|
| Question | Does the difference between regional datasets anticipate how much a vehicle loses when it crosses? | After a crossing, how does a vehicle recover, and what limits recovery? | Which drifts deserve adaptation under realistic mobility? |
| One-line message | Region difference **bounds** drift severity: graded under controlled change, a contrast on real data; direction depends on the model the fleet carries. | The crossing vehicle **becomes the destination's regional model**; the cost of a stay ≈ the regional model's floor × stay length; design rules follow. | Context-aware detection (CARAVAN) separates drifts worth adapting to; validation is a safety net. |
| Format | 6–8 pages, vehicular/networking conference (VNC, VTC, ISCC, MSWiM, ICC/Globecom tracks) — venue and deadline **to decide** | IEEE Transactions (T-ITS or TVT) — check page limit | IEEE T-ITS style draft (`work3_drift_discrimination/paper/main.tex`) |
| Thesis | RQ3: what governs severity under mobility | RQ3/RQ4: recovery and collaboration under mobility | Work 3 chapter: adaptation (which drifts to adapt to) |
| State | Story chosen (2026-10-16); all data exist; nothing written yet | Material exists in the 18-page `vedra_article.tex` + analytical section; to be restructured after P1 | Draft filled after P4 (2026-10-14); missing Fig. 1/layout diagrams and bib checks |

Story C ("simulation pitfalls": parked cars, shared initialization) is **not** a separate paper: it is the methods section of P2.

## 2. What belongs to which paper

### Results

| Result | Source | Home |
|---|---|---|
| Severity vs MMD, BDD corrected: 3.7 pp [0.9, 6.5], p .017 | `artifacts/vehicular/corrected_analysis.json` | **P1** (P2 summarizes, cites P1) |
| Severity vs MMD, SHIFT: 5.8 pp [4.8, 6.8], p 1.7e-11 (FE model, 36 assignments) | `artifacts/vehicular/shift_analysis.json` | **P1** |
| Gradation below MMD 0.20 (SHIFT, borderline p .053) | same | **P1** |
| Prediction on unseen domains fails (LODO R² ≤ 0.24) | same | **P1** |
| Label distribution does not predict; Remark 1 (class-averaged metric) | both analyses; `analytical_section.tex` | **P1** |
| Direction: night (BDD, traffic lights) vs fog (SHIFT); 77 % of driving time in the city region | corrected/impact analyses, direction probes, SHIFT matrix | **P1** |
| Envelope (|G| vs MMD), class-conditional ≈ marginal MMD | `artifacts/vehicular/analytic_checks.json` (C1, C2) | **P1** |
| Collaboration +3 pp in both datasets | both analyses | **P1** (one sentence) / **P2** (full) |
| Recovery anatomy, first entries vs returns, degraded time | impact analysis (BDD), SHIFT time course | **P2** |
| Floors: vehicle tracks its server (0.44 pp BDD, ~0.6 pp SHIFT); floor falls during the stay | `analytic_checks.json` (C3, SHIFT_P3_floors) | **P2** |
| Recovery speed: geometric, faster than parameter contraction (α_eff 0.35–0.38 vs 0.3) | SHIFT_P3_floors.alpha_own_server | **P2** |
| Download counting artefact (source-model download in the crossing round) | STATUS §10 | **P2** (methods note) |
| Cost of a stay ≈ floor × stay; time constant ~12 s; uncovered share 5–19 % | SHIFT_P3_timecourse | **P2** |
| Setup corrections: shared initialization (10.1 → 7.0 pp), parked cars (7.0 → 3.7 pp) | main / replication / corrected analyses | **P2** (methods); **P1**: one footnote |
| Mitigation (severity-aware incorporation, cache, provenance) | mitigation_corrected_analysis.json | **P2** (compressed) |
| BDD extension (pre-correction), warm-model direction probes, local-lr tuning | various | **P2 supplement** only |
| Drift detection / context-aware detectors / CARAVAN / P1–P4 verdicts | `fedran_work3/artifacts/work3/` | **P3** |

### Theory

| Item | Home |
|---|---|
| Remark 1 (metric ignores pure label shift), Prop. 1 (distance bound / envelope), Prop. 2 (symmetric predictors miss direction) | **P1** (short proofs) |
| Prop. 3 (contraction toward the regional model, floors, cumulative cost), Remark 2 (shared init ↔ linear mode connectivity) | **P2** (P2 restates Props. 1–2 briefly, citing P1) |
| Recovery criterion "adapt only if the stay exceeds ~1/(αλq)" | **P2**; P3 may use it citing P2 |

### Figures

| Figure | Home |
|---|---|
| Framework (scenario + pipeline) | P1 (compact), P2 (full) |
| Severity vs distance, BDD + SHIFT side by side, with envelope | **P1** (new) |
| Direction: BDD per class + SHIFT asymmetry matrix | **P1** (new) |
| Recovery: anatomy + vehicle vs server + α (SHIFT own-server version) | **P2** (redo panel c) |
| Cumulative cost vs stay length | **P2** (new, optional) |
| Mitigation figures | **P2** supplement |

## 3. Rules against overlap

1. **Order: P1 before P2.** P2 cites P1 and presents itself as its extension; its new contribution is recovery (plus methods and mitigation), which must be substantial (check the target journal's rule for extended conference papers).
2. **One home per result** (table above). P2 may restate P1's headline in one paragraph, citing it, never as a new contribution.
3. **Shared data are declared**: P1 and P2 analyze the same frozen campaigns; P2 says so.
4. **P3 is independent but uses VEDRA's setup.** If P3 is submitted before P1/P2 are public, it must describe the setup it needs itself, or cite a preprint (see §5).
5. No figure or paragraph is copied verbatim between papers; framework descriptions are rewritten to each paper's length.

## 4. Order and timeline

```
now          P1: one-sentence abstract + 3 contributions → discuss with advisors → write (no new runs)
P1 submitted P2: restructure vedra_article.tex around recovery (v2 file; old one untouched);
             optional second, more realistic model (GPU)
in parallel  P3: finish figures/bib, submit (its draft is the most advanced)
```

Dependencies:
- P3 is closest to submission → decide how it refers to VEDRA (§5).
- P2 needs P1 submitted (or a preprint) to cite.
- GPU 1 (galactus) is shared by P2 (second model) and P3 (any revision runs): schedule in the status files; GPU 0 belongs to a colleague.

## 5. Open decisions (author / advisors)

1. **Advisors' agreement** with the split P1 (conference) + P2 (journal extension) + P3 (work 3).
2. **P1 venue and deadline.**
3. **P2 venue** (T-ITS vs TVT) and whether supplementary material is allowed (decides what goes to the supplement).
4. **Mitigation** in P2: compressed section or supplement only.
5. **Preprint strategy**: arXiv for P1 (or a VEDRA technical report) so that P3 and P2 can cite the framework before P1 is published.
6. Possible later work (not in P1–P3): Aveiro scenario / ATCLL as a real-city case, LuST for time-of-day regimes, detection task.
7. **V2V instead of (or with) V2I** (idea from the author, 2026-10-16). In V2V a vehicle can receive another region's specialization *before* crossing, from vehicles coming from there. Expected effects, from the analytical model: (a) the arrival gap shrinks but forgetting moves *before* the crossing — net gain depends on timing and on knowing the route (links to the anticipation idea of work 3, whose V2I prefetch headroom was ~1 pp); (b) the recovery floor becomes the *peer's* model, whose specialization depends on how long the peer stayed in that region, so the floor becomes random and traffic-dependent; (c) the driving-time imbalance (77 % city) likely worsens it: peers met in the minority region also come mostly from the majority one; (d) mixing models of different provenance = the contamination/provenance result without a server — benign with shared init (fleet drifts to a traffic-weighted consensus, less specialized), destructive without; peer selection becomes the question; (e) λ (contact rate) rises, q uncertain, so 1/(αλq) may fall below 12 s; parked cars (85 % of vehicle time) could act as regional model caches. Feasible in VEDRA: work 3 already has moving-vehicle V2V contacts (`vehicular/v2v.py`, `contacts_v2v_*_moving.parquet`) → V2I vs V2V vs hybrid on the same traces and pools. Fits the thesis bridge V2V detector (RQ3/Ch6) → VEDRA → RQ4. Recorded as a limitation/future work in `vedra_article.tex`.

## 6. Code and data

- VEDRA code: galactus `~/ResearchFL/fedran`, GitHub `Twinte/fedran`. SHIFT campaign and analytical checks on branch **`shift-campaign`** (frozen f7d2758; latest d99cc39). `main` contains the work-3 merge (a2bf5ed) → **merge `shift-campaign` into `main` before any new campaign**, with an identity check.
- Work 3 code: `~/ResearchFL/fedran_work3` (branch `work3`); outputs only in `artifacts/work3/`.
- Paper sources: `Downloads/John_NextEvent/` (`vedra_article.tex`, `analytical_section.tex`, figures, `reference.bib`); work 3: `work3_drift_discrimination/paper/`.
- SHIFT data: galactus `~/data/shift_hf` (unofficial HF mirror; official server offline).

## 7. Where the details are

| Line | Status file |
|---|---|
| P1 / P2 (VEDRA, BDD + SHIFT, analytical checks) | galactus `fedran/docs/STATUS_vehicular.md` (copy `Projetos/fedran_STATUS_vehicular.md`), §§7–10 |
| P3 (work 3) | `Projetos/work3_drift_discrimination/STATUS_work3.md` |
| Reviewer suggestions (VEDRA) | `Downloads/sugestoes_revisao_artigo_VEDRA.txt` |

## 8. Log

- 2026-10-16 — plan created; P1 story = severity (bounded, graded, direction via carried model); P2 = recovery; C folded into P2.
- 2026-10-16 — all SHIFT results and the analytical model put into `vedra_article.tex` in full (no trimming; to be divided later): new §"Results: Controlled Region Differences" (fig_shift, tab:shift-pools), SHIFT data/learning/study paragraphs, abstract/intro/contributions/lessons/guidelines/limitations/conclusion updated; `analytical_model.tex` (after Problem Definition) and `analytical_checks.tex` (before mitigation results) `\input`; SHIFT and analytical references added to `reference.bib`. Backups `_antigos/vedra_article.backup-2026-10-16.tex`, `_antigos/reference.backup-2026-10-16.bib`. Overleaf folder and zip refreshed. Open TODOs in the .tex: SHIFT val/test pool sizes, mirror citation, fig_analytic panel (c) → SHIFT version (needs galactus). Not compiled (no LaTeX locally).
