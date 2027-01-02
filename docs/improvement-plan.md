# Validation improvement plan and implementation status

Snapshot: **2026-12-29**. This plan converts the AlphaXiv and local-data review into gated engineering work. It does not freeze a research experiment or approve a new dataset.

## Integrated follow-on plan

The [integrated runtime and research plan](integrated-runtime-research-plan.md) adds the proposed Rust-only target runtime and Zwinger adapter, Raspberry Pi/Mac mini/MacBook/Linux validation, NF3/GeNIS/MAWIFlow and external-baseline approvals, draft EXP-006 offline pattern lab, Apple Silicon diagnostic and PR #6 hold, and a Zwinger-style layered falsification regime. It is proposed documentation only: it does not implement those systems, approve payloads/dependencies/training, or change the gates below.

## Current research priorities

The [focused 2026-12-29 research memo](research-2026-12-29.md) adds new tabular JEPA, TabICL/TabPFN, BeyondArena, leakage, and MAWIFlow-version evidence. It changes the order of work:

1. Repair labels, capture/entity groups, de-duplication, chronological validation/calibration, and a sealed final holdout before more model training.
2. Add trivial quantile, threshold-only, class-weight, random-oversampling, and random/frozen-encoder controls.
3. Add effective-rank/cosine/variance collapse diagnostics and matched value-only/latent-weight-zero controls with per-arm plateau records.
4. Reproduce Random Forest/XGBoost and separately versioned TabICL arms before larger JEPA variants. External dependencies, checkpoints, licenses, and compute remain separate approvals.
5. Use biology/chemistry results only as falsifiable synthetic controls for shift separation, hybrid objectives, target layers, and robustness—not as evidence of IDS benefit.

The synthetic-only P0 evaluation package is now implemented with existing NumPy/PyTorch dependencies in `configs/p0-controls.json` and `scripts/p0-controls.sh`. It adds the trivial/resampling controls, grouped fixtures, collapse diagnostics, matched objectives, plateau records, requirement-linked tests, and legacy-checkpoint reload coverage. Its results remain software smoke evidence, not research approval or an IDS verdict. Issue #2 now contains a Mac mini M4 report at the older assigned base `792478153c574504938a3ad38b1e4586967876e0`: CPU run `0ea6b16e7b5e1b42` and MPS run `bc5318322f42c709` completed with `mps_tested: true` and reported discrete-metric parity, while prediction/checkpoint bytes differed. That single-seed synthetic report does not close the broader MPS gate or establish that the current P0 HEAD ran on MPS.

The [event-level research memo](research-event-level-2026-12-29.md) changes the next model question: current windows are not proven single-event detection. Event-P1 is implemented in `configs/event-controls.json` and `scripts/event-controls.sh` with six compatible arms, hashed event/campaign metadata, training-only frequency/PCA/dependency controls, and event-versus-campaign metrics. Frequency is a shortcut audit, not an inductive candidate; offline event-to-alert latency remains null. Draft EXP-005 records the later causal dense-event JEPA question, but Phase C is deliberately deferred to the exact-SHA Mac mini handoff. Synthetic fixtures remain software evidence, not real-world IDS results or sealed holdouts.

The [biology/chemistry research memo](research-biology-chemistry-2026-12-29.md) adds a separate CPU-only representation-control package. It implements exact pretraining/evaluation overlap checks, source and fine/coarse family-overlap reports, explicit concept-shift `not_evaluated` status, hybrid latent+value objectives, final/intermediate/multi-depth targets, and checkpoint-reloaded noise/drift/signal-suppression comparisons with embedding drift beside operational metrics. Controlled temporal arms share architecture, the maximum epoch budget, and plateau settings; early stopping is applied independently to each arm's loss history, so completed epochs and steps are not matched (per-seed epoch table in `evidence/README.md`; chief issue #16). Some arms reach the budget without an early stop; exact wall-clock/FLOP matching is not claimed. This package does not execute Phase C or bypass EXP-001, representative-data, external-baseline, or MPS gates.

## Implemented in phase 2

### 1. Reproducible data-quality audits

`src/jepa_ids/audit.py` and the `audit-reference` CLI now measure:

- exact raw-feature vector duplicates and per-label distinct counts;
- class counts and evaluation priors;
- conflicting-label vectors;
- same-label and different-label cross-split overlap;
- timestamp and host-identity columns;
- an explicit research-gate status and blocking reasons.

The reference loader writes the same audit into `data-audit.json`. `data.quality_gate: "research"` blocks duplicate vectors, cross-split overlap, conflicting labels, and unverified timestamp ordering before fitting. `data.quality_gate: "smoke"` is an explicit exception that preserves legacy software tests but labels the result as non-research evidence.

Run a read-only audit after reviewing data rights:

```bash
export JEPA_IDS_APPROVE_REAL_DATA=1
export JEPA_IDS_APPROVAL_NOTE='Explicit local read-only reference audit approval'
bash scripts/audit-reference.sh /path/to/cic.csv /tmp/cic-audit.json
```

The command performs no training and starts no service. The full-source and subset CSVs remain outside the repository.

### 2. Window-context audits and honest policy choices

Every reference split now records, before and after capping:

- target class and family counts;
- cross-binary and cross-family context counts;
- attack targets with any, all, mixed, or no attack context;
- benign targets with attack context;
- an oracle context-label rule with an explicit non-deployable warning.

`data.window_label_policy` supports `mixed`, `binary_homogeneous`, and `family_homogeneous`. Mixed windows remain the default. Homogeneous policies remove transitions and can make the oracle context rule perfect, so their audit output carries an ongoing-classification/onset warning. They are not presented as a universal leakage fix.

Research loading also requires verified timestamp ordering. The current CIC CSV has no timestamp columns, so it cannot support a confirmatory temporal or detection-delay claim without a new data protocol.

### 3. Calibration and degenerate-threshold gates

Synthetic data supports `data.calibration_sequences`; reference manifests support an optional `calibration` source split. `evaluation.threshold_source` selects `validation` or `calibration`, and checkpoints record the actual choice.

`evaluation.min_validation_recall` rejects thresholds that do not meet the configured recall floor before test evaluation. The default for new configs is `0.05`. The legacy files `configs/smoke.json` and `configs/reference-smoke.json` explicitly set `0.0` so weak smoke arms remain visible. `configs/comparison.json` also uses that smoke-only exception to keep the random frozen arm visible; none of these exceptions is research approval.

### 4. Family metrics and honest uncertainty

New evidence includes:

- overall and per-family confusion matrices and classification metrics;
- false positives per 10,000 benign flows at the saved evaluation prior;
- row-wise Wilson 95% intervals for recall and FPR;
- explicit warnings that overlapping windows and grouped captures need group-aware intervals;
- null one-seed normal confidence intervals with a reason;
- null false-alerts/day and detection delay when timestamps or observation windows are unavailable.

`evaluate` recomputes these fields from saved predictions and remains backward-compatible with the original committed runs.

### 5. Local comparison arms

`configs/comparison.json` exercises five dependency-free arms with a separate synthetic calibration split:

- `supervised_linear`;
- `supervised_mlp`;
- `supervised_temporal`;
- `random_temporal`;
- `temporal_jepa`.

Runs record total and trainable parameter counts and reload every checkpoint. This is a broader software comparison, not a capacity- or compute-matched scientific ablation.

### 6. Synthetic P0 controls and collapse diagnostics

`configs/p0-controls.json` runs nine arms over three seeds without new dependencies. It includes a training-only median/IQR quantile control, an explicit training-threshold linear control, class-weight and random-oversampling linear controls, random/frozen encoders, and matched temporal value-only/latent-weight-zero/latent arms. Grouped fixtures report zero group/row overlap and retain a repeated-final-fixture-holdout caution. Validation-only target/predictor diagnostics record effective rank, cosine, variance, and energy; per-arm plateau records and checkpoint metadata are verified. Existing temporal state keys and a committed legacy checkpoint remain loadable.

The focused tests verify nine records and 336 predictions for the one-seed small fixture, paired linear validation scores, matched temporal parameter counts, and evidence recomputation. These are software contracts, not evidence that any arm detects real attacks.

### 7. Event-P1 controls and campaign-aware evidence

`src/jepa_ids/event.py`, the event-unit data path, and `tests/test_event_controls.py` add explicit arrival/event/entity/campaign metadata, metadata-preserving subsetting and oversampling, and saved-prediction verification. The frequency control learns only a smoothed training triple lookup; PCA learns training-only SVD reconstruction; dependency control learns training-only robust scaling and pairwise correlation residuals. All three have zero trainable parameters and reload through JSON state dictionaries. Event predictions retain the legacy CSV schema for window runs and add metadata columns only for event runs.

The focused tests cover shortcut separation, training-only fitting, invalid event configs, known-answer campaign metrics, null offline latency, checkpoint reloads, consistency checks, and the unchanged legacy synthetic hash `349c0a26b36066b9ec165c17a5dacb1d3dedb853ea52ee6ff0c548e4a4c04278`. These tests verify software semantics only. They do not establish single-event attack-family classification, contextual risk, streaming detection, or operational detection delay.

### 8. Biology/chemistry-inspired representation controls

`src/jepa_ids/shift.py` separates exact deduplication, source overlap, fine/coarse attack-family overlap, and unavailable concept shift. `src/jepa_ids/representation.py` independently reloads checkpoints on CPU and recomputes clean and perturbed predictions and embeddings. New opt-in temporal arms add hybrid latent+value prediction and intermediate/multi-depth targets while sharing existing state keys. Legacy configs do not enable these paths.

`configs/representation-controls.json` and `scripts/representation-controls.sh` run eight arms over three seeds. Six temporal objective arms share parameter counts; latent-zero is explicitly skipped-pretext and supervised/random arms are context only. The audit covers clean, noise, covariate-drift, and signal-suppression conditions at frozen thresholds. Tests cover target-loss math, deterministic perturbations, training-only centroid construction, duplicate/granularity detection, invalid configs, checkpoint reloads, evidence recomputation, and refusal of inconsistent files. Negative robustness results are preserved rather than tuned away.

## Measured problems that motivated the gates

The read-only audit of the pinned source found:

- 28,099 duplicate rows beyond first occurrence across the full source;
- 99 train→validation, 17 train→test, and 35 validation→test rows with exact cross-split feature overlap;
- 3 feature vectors with conflicting labels;
- 21,677 Friday test rows but only 2,155 distinct vectors, including 20,000 `port_scan` rows with only 494 distinct vectors.

The 256-row smoke subset had no exact cross-split overlap, but still had 11 duplicate rows. After window capping, 24/25 test attack targets had attack context and no benign target had attack context. An oracle using true context labels therefore achieved 96% test recall and 0% FPR. Both legacy validation operating points produced zero positive predictions.

These are data-protocol findings, not evidence for or against JEPA.

## Deferred behind explicit gates

The following are **not** silently implemented or claimed complete:

1. **Full-source or expanded-data retraining.** Requires a new explicit data/training approval after de-duplication, label review, and split repair.
2. **A confirmatory final holdout.** The current CIC test split has been inspected during development and is not untouched. A new holdout and frozen card are required.
3. **External datasets and cross-network evaluation.** Requires dataset rights, a common exporter/feature audit, and separate approval. See the [MAWIFlow metadata-first approval plan](mawiflow-approval-plan.md); neither the raw corpus nor a processed sample is approved.
4. **Official T-JEPA, LeJEPA/SIGReg, dense V-JEPA-style objectives, XGBoost, Random Forest, TabICL/TabPFN, and other external baselines.** These need implementation review and, where applicable, new dependencies and license/compute review. TabICL code is BSD-3-Clause but checkpoint terms require review; LeJEPA's current repository is CC BY-NC 4.0; TabPFN weights have separate research/production restrictions. The current local arms do not impersonate those methods. See the [external-baseline approval plan](external-baselines-approval-plan.md); no installation or checkpoint download is approved.
5. **Grouped repeated-split confidence intervals and operational alert budgets on real data.** Synthetic grouped fixtures are implemented, but research intervals still require verified group identifiers, timestamps or observation windows, and a pre-registered operations budget.
6. **Apple Silicon MPS validation across the intended protocol.** Issue #2 now reports one completed Mac mini M4 MPS run at the older base SHA, with discrete-metric parity and cross-platform byte differences. This is useful single-machine/single-seed synthetic evidence, not general MPS correctness, current-P0 validation, or gate closure. Multi-seed, multi-machine, and PyTorch-version coverage plus an MPS-gated test remain separate work.
7. **Action-conditioned world models or defensive response.** Requires a separate simulator and safety review. No live infrastructure may be used.
8. **Causal dense-event JEPA (EXP-005/Phase C).** Remains draft and unimplemented in the cloud Event-P1 package. The Mac mini agent must first validate Event-P1 on CPU/MPS at the exact handed-off SHA, then use a separate one-writer branch with matched controls. No real data, new dependencies, external checkpoints, or live response is approved.
9. **Release publication.** `v0.2.0-event-p1` is only a Rivet planning scope. Open experiment and handoff gates keep it non-cuttable; no Git tag or release is published.
10. **Frozen hybrid/target-layer research comparisons.** The new synthetic controls are software evidence only. A frozen comparison still requires EXP-001, representative approved data, exact compute budgets, grouped repeated splits, pre-registered alert budgets, and an independent judge. Phase C remains separately gated.

## Literature basis

The phase-2 gates were informed by [Prior Shift in Disguise](https://www.alphaxiv.org/abs/2612.00810?utm_source=alphaxiv-mcp&utm_medium=mcp), [Unmasking Shortcut Learning](https://www.alphaxiv.org/abs/2609.28725?utm_source=alphaxiv-mcp&utm_medium=mcp), [Mitigating Feature Suppression in JEPA](https://www.alphaxiv.org/abs/2612.16728?utm_source=alphaxiv-mcp&utm_medium=mcp), [T-JEPA](https://www.alphaxiv.org/abs/2410.05016?utm_source=alphaxiv-mcp&utm_medium=mcp), [LeJEPA](https://www.alphaxiv.org/abs/2511.08544?utm_source=alphaxiv-mcp&utm_medium=mcp), and [V-JEPA 2.1](https://www.alphaxiv.org/abs/2603.14482?utm_source=alphaxiv-mcp&utm_medium=mcp). The representation controls were additionally informed by [ProteinJEPA](https://www.alphaxiv.org/abs/2605.07554?utm_source=alphaxiv-mcp&utm_medium=mcp), [PS-JEPA](https://www.alphaxiv.org/abs/10.64898/2026.11.25.769343?utm_source=alphaxiv-mcp&utm_medium=mcp), [RetroOOD](https://www.alphaxiv.org/abs/2312.10900?utm_source=alphaxiv-mcp&utm_medium=mcp), [biomedical seq-JEPA-dense](https://www.alphaxiv.org/abs/2612.05651?utm_source=alphaxiv-mcp&utm_medium=mcp), and [Cracks in Embeddings](https://www.alphaxiv.org/abs/2611.17905?utm_source=alphaxiv-mcp&utm_medium=mcp). These are focused sources, not a systematic review or proof of NIDS state of the art.

## Clean phase-2 evidence and next review point

`evidence/synthetic-comparison/` preserves clean run `014525625ef012e1`, produced at implementation commit `6b5b04e11f965e656b2017a779b4c65c70085752` with `dirty: false`. It includes all five arms and preserves the random encoder's zero-recall result. `evidence/p0-controls/` preserves clean run `7d4ffe3a8abe0fd0`, produced at `3ee70f4ce3f0d34106120711cb0c3296fc974a57` with `dirty: false`; it contains 27 arm/seed records, 2,784 predictions, three grouped fixtures, and negative control results. `evidence/event-controls/` preserves clean run `ea8fd40857427859`, produced at `11926697659edee4c61ed22c0e9c99fc0996bfcb` with `dirty: false`; it contains 18 arm/seed records, 1,728 predictions, explicit campaign-overlap cautions, and the frequency control's negative result. `evidence/reference-data-audit.json` records the read-only full-source audit and its blocked research gate; no new reference training was run. `evidence/representation-controls/` preserves clean CPU run `1f1da98312d7b74f`, produced at `9ccea6a21335a914bcdace87337e4a74b4efab72` with `dirty: false`; it contains 24 arm/seed records, 2,304 source predictions, 96 independently recomputed clean/perturbed conditions, and 3,072 audit predictions. Hybrid and intermediate targets score perfectly on the clean fixture but drop to zero mean signal-suppression recall, while multi-depth also trails on clean PR-AUC/recall; these negative results are preserved without tuning.

The next acceptable engineering step is exact-SHA Mac mini CPU/MPS validation of Event-P1 on a separate one-writer branch. The next acceptable research step remains the repaired data/split protocol in [the focused research memo](research-2026-12-29.md) followed by a frozen `EXP-001` audit, not an enlarged model run on the current test set. Phase C causal dense-event JEPA stays draft until the Mac validation, matched controls, data approvals, and EXP-005 gates are reviewed. External data, checkpoints, dependencies, and large pretraining remain unapproved. The representation-control package does not change these gates or the PR #6 review hold.

The [integrated runtime and research plan](integrated-runtime-research-plan.md) separately sequences Rust-only runtime/Zwinger contract work on synthetic fixtures, both Mac devices and Raspberry Pi/Linux validation, dataset and pattern-lab approvals, and the Apple numeric-delta diagnostic. It does not replace exact-SHA Mac validation, authorize MPS or tolerance changes, merge PR #6, or bypass EXP-001 and the existing approval documents.
