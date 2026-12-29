# Measured local smoke evidence

These are complete outputs from two real local training runs at implementation commit `9d915cb1d10df06c989e15fcd08db927c8e2a35d`; both run manifests recorded `dirty: false`. They are **software smoke evidence only**, not a frozen experiment, operational IDS evaluation, state-of-the-art claim, or research verdict.

- Synthetic run: `synthetic-smoke/`, run ID `f43eaec363086c0d`, data SHA-256 `349c0a26b36066b9ec165c17a5dacb1d3dedb853ea52ee6ff0c548e4a4c04278`.
- Reference run: `reference-smoke/`, run ID `6ea1c2c921f8718d`, data SHA-256 `0e5eed85f9568eebbd06eef3d7787332a1e21bc2f63bb5cda40487faf94a2b09`.
- Cross-run inventory: `comparison.md`. Different data hashes are not scientifically comparable.

Both runs used seed 42 on Linux x86_64 CPU with Python 3.12.16, NumPy 2.6.0, and PyTorch 2.16.0+cpu. CUDA and MPS were unavailable; `mps_tested` is false. No managed job, paid API call, cloud spending, public service, or live-network response was used. Cloud cost is null with that reason in each manifest.

## Observed metrics

Thresholds were selected on validation only. Validation recall/FPR and test metrics are shown together to make distribution shift visible; test results were not used to tune the models or thresholds.

| Run | Arm | Parameters | Validation recall | Validation FPR | Test PR-AUC | Test ROC-AUC | Test recall | Test FPR | Test F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthetic | `supervised_mlp` | 545 | 1.000000 | 0.000000 | 1.000000 | 1.000000 | 1.000000 | 0.000000 | 1.000000 |
| Synthetic | `temporal_jepa` | 849 | 1.000000 | 0.000000 | 1.000000 | 1.000000 | 0.875000 | 0.000000 | 0.933333 |
| Reference | `supervised_mlp` | 3,233 | 0.000000 | 0.000000 | 0.852350 | 0.914783 | 0.960000 | 0.173913 | 0.905660 |
| Reference | `temporal_jepa` | 2,193 | 0.000000 | 0.000000 | 0.545493 | 0.596522 | 0.000000 | 0.043478 | null |

The reference temporal arm is a negative smoke result: it detected none of the 25 test attacks. Both reference arms selected thresholds with zero validation recall and zero validation FPR. The supervised arm's test FPR was 0.173913 despite validation FPR 0 and the smoke `target_fpr` of 0.05. This demonstrates why validation FPR is not an operational guarantee under shift; it is not a reason to tune on the test split.

Total recorded training time was 0.768842064 seconds for the synthetic two-arm run and 0.848878511 seconds for the reference two-arm run. These tiny local timings, single-pass latency/throughput measurements, and one-seed results are not production benchmarks or statistical evidence. Full confusion matrices, thresholds, calibration metrics, losses, timings, and per-seed records are in each `metrics.json`.

`false_alerts_per_day` and `detection_delay_seconds` are null with reasons: the inputs lack the required timestamps and observation window. No values are inferred.

## Reference provenance and scope

The reference run used the explicitly approved minimal local batch with approval note `User requested a minimal public-reference local training batch`. The pinned 256-row subset came from `Shrd7/Network_IDS_ML_workflow_TME_6015_project` at commit `aef4075a1cbab06fa26744a5fc3ff518d173e803`; full provenance and the full-file hash are in `references/cic-ids2017-smoke.json`.

The source repository states MIT License, Copyright (c) 2026 Sharad Khurana; upstream CIC-IDS2017 rights and citation terms are separate and must be reviewed before redistribution or production use. Neither the full source CSV nor the subset CSV is committed. The subset is label-stratified and non-representative. Source-file periods are proxy holdouts, row-order windows can cross labels, and the subset contains zero non-finite/invalid numeric values, so this run did not exercise non-finite cleaning.

The reference audit records 90/93/61 source windows before capping and exactly 48 sequences after capping for train/validation/test. The split manifest and evidence verifier check those capped counts.

## Verify the committed evidence

After `scripts/boot.sh`, run from the repository root:

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
PY="${JEPA_IDS_VENV:-${TMPDIR:-/tmp}/jepa-ids-venv}/bin/python"
"$PY" -m jepa_ids evaluate --run-dir evidence/synthetic-smoke
"$PY" -m jepa_ids evaluate --run-dir evidence/reference-smoke
"$PY" -m jepa_ids compare \
  --runs evidence/synthetic-smoke evidence/reference-smoke \
  --output "${TMPDIR:-/tmp}/jepa-ids-evidence-comparison.md"
```

Expected verification: 9 hashed artifacts and 2 arm/seed records per run; 128 saved predictions for synthetic and 192 for reference. Verification checks safe paths, hashes and byte counts, config/data/split consistency, capped audit counts, checkpoints, and metrics recomputed from saved test predictions. It does not independently retrain the models.

See `docs/prototype-runbook.md` for reproduction commands and all limitations. The temporal arm is a simplified stop-gradient latent-prediction prototype, not full I-JEPA/V-JEPA; the arms are not capacity- or compute-matched. All experiment cards remain draft and the draft judge has not produced a verdict.
