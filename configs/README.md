# Configuration files

Nine executable software-smoke configurations are committed:

- `smoke.json`: deterministic synthetic data and the original two arms, used for backward-compatible local and CI checks.
- `comparison.json`: deterministic synthetic data, a separate calibration split, and five local linear/supervised/frozen/latent-prediction arms.
- `p0-controls.json`: three seeds and nine synthetic arms covering quantile/threshold/resampling controls, grouped repeated-split fixtures, random/frozen encoders, matched value-only/latent-weight-zero/latent objectives, plateau records, and validation-only collapse diagnostics.
- `event-controls.json`: three seeds and six single-event-compatible controls with event/campaign metadata and separate campaign metrics.
- `representation-controls.json`: CPU-only hybrid/target-layer objectives, shift/deduplication/granularity audits, and checkpoint-reloaded robustness/embedding-drift comparisons. Controlled temporal arms share the maximum epoch budget and plateau settings, not exact wall-clock/FLOP matching; early stopping is applied independently to each arm's loss history, so completed epochs and steps are not matched (per-seed epoch table in `evidence/README.md`; chief issue #16). Some arms reach the budget without an early stop. Phase C is excluded.
- `event-controls-100-epochs.json` and `representation-controls-100-epochs.json`: the two configs above with one change, `baseline_epochs` 100 instead of 4, for the question whether the supervised baselines are undertrained (issue #53). CI doesn't run them.
- `link-break.json`: windows in which each event follows from the one before it, and an attack shows only as a break of that link (issue #33). Run it with `python3 -m jepa_ids pattern-check --config configs/link-break.json --output DIR`. That trains once per data seed (about 2.5 minutes for all five on an Apple Silicon CPU), applies the rules in `src/jepa_ids/pattern_check.py` and exits with 0 (pass), 1 (a rule is broken) or 2 (the run is invalid). CI runs only the fast tests, not this command. It has no JEPA arm and says nothing about JEPA.
- `few-labels-settings.json` isn't a run configuration: it holds the three settings of the few-labels comparison (issue #33), which uses the data of `link-break.json`.
- `noise-comparison-settings.json` isn't a run configuration either: it holds the settings of the second comparison (issue #33), per strength of noise. Its data come from `src/jepa_ids/hidden_causes.py`.
- `reference-smoke.json`: the pinned 256-row CIC-IDS2017-derived subset, requiring explicit real-data approval and exact manifest/CSV hash validation. The CSV itself is not committed.

All are smoke configs, not approved or frozen research-experiment configs. The `planned:configs/...` values in `artifacts/experiments.yaml` remain deliberate draft pointers.

New configs default to `data.quality_gate: "research"`, mixed windows with context audits, and `evaluation.min_validation_recall: 0.05`. The committed legacy smoke files explicitly use smoke quality mode and a zero recall floor so their previous weak-arm behavior remains reproducible. `configs/comparison.json` also uses the zero floor to keep the random frozen arm visible. These exceptions are not research approval.

Reference manifests may add a `calibration` source split, and synthetic configs may set `data.calibration_sequences`. Set `evaluation.threshold_source: "calibration"` to select thresholds separately from model-selection validation. Missing calibration data fails closed. `evaluation.threshold_source_overrides` supports an explicit per-arm choice; the `supervised_linear_train_threshold` control requires a `training` override, and training overrides are rejected for other arms. `data.capture_groups` and `controls.grouped_folds` are synthetic-fixture controls, not verified real capture identities or confirmatory holdouts.

The representation config's `model.arm_overrides` is restricted to the new controlled temporal arms. Intermediate and multi-depth targets require `hidden_dim == latent_dim` so target choice does not silently change downstream capacity. `controls.representation` is synthetic-window-only and requires explicit family mappings and robustness severities; missing mappings, invalid devices, and unsupported conditions fail closed. Its signal-suppression fixture uses test attack labels only for offline stress construction, never as model inputs or for threshold selection.

Before freezing a research card, replace each planned pointer with a reviewed configuration containing representative approved data, de-duplication and overlap reports, verified temporal windows, preprocessing, hyperparameters, training budget, hardware, software environment, split manifests, and a separate calibration rule. Use multiple grouped splits and seeds with capacity/compute-matched baselines. Never tune on the final test set.

See `docs/prototype-runbook.md` for commands and `docs/improvement-plan.md` for implemented safeguards and deferred approval gates.
