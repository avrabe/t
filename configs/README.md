# Configuration files

Three executable software-smoke configurations are committed:

- `smoke.json`: deterministic synthetic data and the original two arms, used for backward-compatible local and CI checks.
- `comparison.json`: deterministic synthetic data, a separate calibration split, and five local linear/supervised/frozen/latent-prediction arms.
- `reference-smoke.json`: the pinned 256-row CIC-IDS2017-derived subset, requiring explicit real-data approval and exact manifest/CSV hash validation. The CSV itself is not committed.

All are smoke configs, not approved or frozen research-experiment configs. The `planned:configs/...` values in `artifacts/experiments.yaml` remain deliberate draft pointers.

New configs default to `data.quality_gate: "research"`, mixed windows with context audits, and `evaluation.min_validation_recall: 0.05`. The committed legacy smoke files explicitly use smoke quality mode and a zero recall floor so their previous weak-arm behavior remains reproducible. `configs/comparison.json` also uses the zero floor to keep the random frozen arm visible. These exceptions are not research approval.

Reference manifests may add a `calibration` source split, and synthetic configs may set `data.calibration_sequences`. Set `evaluation.threshold_source: "calibration"` to select thresholds separately from model-selection validation. Missing calibration data fails closed.

Before freezing a research card, replace each planned pointer with a reviewed configuration containing representative approved data, de-duplication and overlap reports, verified temporal windows, preprocessing, hyperparameters, training budget, hardware, software environment, split manifests, and a separate calibration rule. Use multiple grouped splits and seeds with capacity/compute-matched baselines. Never tune on the final test set.

See `docs/prototype-runbook.md` for commands and `docs/improvement-plan.md` for implemented safeguards and deferred approval gates.
