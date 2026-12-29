# Measured local smoke evidence

These are complete outputs from three real local training runs. The two legacy runs were produced at implementation commit `9d915cb1d10df06c989e15fcd08db927c8e2a35d`; the five-arm comparison was produced at `6b5b04e11f965e656b2017a779b4c65c70085752`. Every run manifest recorded `dirty: false`. They are **software smoke evidence only**, not a frozen experiment, operational IDS evaluation, state-of-the-art claim, or research verdict.

- Legacy synthetic run: `synthetic-smoke/`, run ID `f43eaec363086c0d`, data SHA-256 `349c0a26b36066b9ec165c17a5dacb1d3dedb853ea52ee6ff0c548e4a4c04278`.
- Five-arm synthetic comparison: `synthetic-comparison/`, run ID `014525625ef012e1`, data SHA-256 `74382ace3eb954b468a4c88664af5873b985b6adbc6380b9958352761f5148d5`.
- Legacy reference run: `reference-smoke/`, run ID `6ea1c2c921f8718d`, data SHA-256 `0e5eed85f9568eebbd06eef3d7787332a1e21bc2f63bb5cda40487faf94a2b09`.
- Read-only full-source audit: `reference-data-audit.json`; it is data-quality evidence, not model evidence.
- Cross-run inventory: `comparison.md`. Different data hashes are not scientifically comparable.

All runs used seed 42 on Linux x86_64 CPU with Python 3.12.16, NumPy 2.6.0, and PyTorch 2.16.0+cpu. CUDA and MPS were unavailable; `mps_tested` is false. No managed job, paid API call, cloud spending, public service, or live-network response was used. Cloud cost is null with that reason in each manifest.

## Legacy observed metrics

Legacy thresholds were selected on validation only. Validation recall/FPR and test metrics are shown together to make distribution shift visible; test results were not used to tune the models or thresholds.

| Run | Arm | Parameters | Validation recall | Validation FPR | Test PR-AUC | Test ROC-AUC | Test recall | Test FPR | Test F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthetic | `supervised_mlp` | 545 | 1.000000 | 0.000000 | 1.000000 | 1.000000 | 1.000000 | 0.000000 | 1.000000 |
| Synthetic | `temporal_jepa` | 849 | 1.000000 | 0.000000 | 1.000000 | 1.000000 | 0.875000 | 0.000000 | 0.933333 |
| Reference | `supervised_mlp` | 3,233 | 0.000000 | 0.000000 | 0.852350 | 0.914783 | 0.960000 | 0.173913 | 0.905660 |
| Reference | `temporal_jepa` | 2,193 | 0.000000 | 0.000000 | 0.545493 | 0.596522 | 0.000000 | 0.043478 | null |

The reference temporal arm is a negative smoke result: it detected none of the 25 test attacks. Both reference arms selected thresholds with zero validation recall and zero validation FPR. The supervised arm's test FPR was 0.173913 despite validation FPR 0 and the smoke `target_fpr` of 0.05. This demonstrates why validation FPR is not an operational guarantee under shift; it is not a reason to tune on the test split.

## Five-arm calibration comparison

The phase-2 synthetic run uses 96 train, 32 validation, 32 calibration, and 32 test sequences. Thresholds were selected on calibration only, then applied unchanged to validation and test. The configured zero minimum-recall floor is an explicit software-smoke exception that keeps a degenerate arm visible; it is not a research operating point.

| Arm | Total / trainable parameters | Calibration recall | Calibration FPR | Validation recall | Test PR-AUC | Test recall | Test FPR | Test FP / 10k benign |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `supervised_linear` | 33 / 33 | 1.000000 | 0.000000 | 1.000000 | 1.000000 | 1.000000 | 0.000000 | 0.000000 |
| `supervised_mlp` | 545 / 545 | 1.000000 | 0.000000 | 1.000000 | 1.000000 | 1.000000 | 0.000000 | 0.000000 |
| `supervised_temporal` | 289 / 289 | 1.000000 | 0.000000 | 1.000000 | 1.000000 | 1.000000 | 0.000000 | 0.000000 |
| `random_temporal` | 289 / 9 | 0.000000 | 0.000000 | 0.000000 | 0.542122 | 0.000000 | 0.000000 | 0.000000 |
| `temporal_jepa` | 849 / 9 | 1.000000 | 0.000000 | 1.000000 | 1.000000 | 1.000000 | 0.000000 | 0.000000 |

The frozen random encoder's zero recall is preserved as a negative result. Perfect results on this deterministic synthetic signal do not establish detection effectiveness or JEPA superiority. The arms are not capacity- or compute-matched ablations. Full confusion matrices, per-family metrics, Wilson intervals, thresholds, losses, and timings are in `synthetic-comparison/metrics.json`; one-seed normal confidence intervals are null with a reason.

Total recorded training time was 0.768842064 seconds for the legacy synthetic run, 1.270569479 seconds for the five-arm comparison, and 0.848878511 seconds for the reference run. These tiny local timings, single-pass latency/throughput measurements, and one-seed results are not production benchmarks or statistical evidence.

`false_alerts_per_day` and `detection_delay_seconds` are null with reasons: the inputs lack the required timestamps and observation window. No values are inferred.

## Reference provenance and data-quality audits

The reference run used the explicitly approved minimal local batch with approval note `User requested a minimal public-reference local training batch`. The pinned 256-row subset came from `Shrd7/Network_IDS_ML_workflow_TME_6015_project` at commit `aef4075a1cbab06fa26744a5fc3ff518d173e803`; full provenance and hashes are in `references/cic-ids2017-smoke.json`.

The source repository states MIT License, Copyright (c) 2026 Sharad Khurana; upstream CIC-IDS2017 rights and citation terms are separate and must be reviewed before redistribution or production use. Neither the full source CSV nor the subset CSV is committed. The subset is label-stratified and non-representative. Source-file periods are proxy holdouts, row-order windows can cross labels, and the subset contains zero non-finite/invalid numeric values, so the legacy reference run did not exercise non-finite cleaning.

The legacy reference audit records 90/93/61 source windows before capping and exactly 48 sequences after capping for train/validation/test. The subset has 11 duplicate rows beyond first occurrence. After capping, 24/25 test attack targets had attack context and no benign target had attack context; the non-deployable oracle context-label rule therefore achieved 96% recall and 0% FPR. This is an ongoing-attack classification/leakage finding, not detector evidence.

The separate read-only full-source audit verified the pinned SHA-256 `8f983e37d12b607da6b048a7927561ce0dadbcf66678e388d8e7f9db4bb67c6e` and found:

- 77,192 rows, 49,093 distinct raw feature vectors, and 28,099 duplicate rows beyond first occurrence;
- 99 train→validation, 17 train→test, and 35 validation→test rows with exact cross-split overlap;
- 3 conflicting-label vectors;
- 21,677 test rows but only 2,155 distinct vectors, including 20,000 `port_scan` rows with only 494 distinct vectors;
- no timestamp columns, so temporal ordering and detection delay are not validated.

Its research gate is `blocked`. No new reference training was run. The current test split was inspected during development and is not an untouched confirmatory holdout.

## Verify the committed evidence

After `scripts/boot.sh`, run from the repository root:

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
PY="${JEPA_IDS_VENV:-${TMPDIR:-/tmp}/jepa-ids-venv}/bin/python"
"$PY" -m jepa_ids evaluate --run-dir evidence/synthetic-smoke
"$PY" -m jepa_ids evaluate --run-dir evidence/synthetic-comparison
"$PY" -m jepa_ids evaluate --run-dir evidence/reference-smoke
"$PY" -m jepa_ids compare \
  --runs evidence/synthetic-smoke evidence/synthetic-comparison evidence/reference-smoke \
  --output "${TMPDIR:-/tmp}/jepa-ids-evidence-comparison.md"
```

Expected verification: 9 hashed artifacts and 2 arm/seed records for each legacy run, and 12 hashed artifacts and 5 records for the comparison. Saved prediction counts are 128 for legacy synthetic, 480 for the five-arm comparison, and 192 for reference. Verification checks safe paths, hashes and byte counts, config/data/split consistency, audit counts, checkpoints, threshold-selection rules, and overall/per-family metrics recomputed from saved predictions. It does not independently retrain the models.

See `docs/prototype-runbook.md` for reproduction commands and `docs/improvement-plan.md` for remaining approval gates. The temporal arm is a simplified stop-gradient latent-prediction prototype, not full I-JEPA/V-JEPA. All experiment cards remain draft and the draft judge has not produced a verdict.
