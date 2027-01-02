# Measured local smoke evidence

These are complete outputs from six real local training runs. The two legacy runs were produced at implementation commit `9d915cb1d10df06c989e15fcd08db927c8e2a35d`; the five-arm comparison was produced at `6b5b04e11f965e656b2017a779b4c65c70085752`; the P0 control run was produced at `3ee70f4ce3f0d34106120711cb0c3296fc974a57`; the Event-P1 run was produced at `11926697659edee4c61ed22c0e9c99fc0996bfcb`; the representation-control run was produced at `9ccea6a21335a914bcdace87337e4a74b4efab72`. Every run manifest recorded `dirty: false`. They are **software smoke evidence only**, not a frozen experiment, operational IDS evaluation, state-of-the-art claim, or research verdict.

- Legacy synthetic run: `synthetic-smoke/`, run ID `f43eaec363086c0d`, data SHA-256 `349c0a26b36066b9ec165c17a5dacb1d3dedb853ea52ee6ff0c548e4a4c04278`.
- Five-arm synthetic comparison: `synthetic-comparison/`, run ID `014525625ef012e1`, data SHA-256 `74382ace3eb954b468a4c88664af5873b985b6adbc6380b9958352761f5148d5`.
- Legacy reference run: `reference-smoke/`, run ID `6ea1c2c921f8718d`, data SHA-256 `0e5eed85f9568eebbd06eef3d7787332a1e21bc2f63bb5cda40487faf94a2b09`.
- Nine-arm P0 synthetic controls: `p0-controls/`, run ID `7d4ffe3a8abe0fd0`, data SHA-256 `14e779a7de3bd6c3f22cd91dd2d6f609c145ea24f291020ff5e1b888c004dafa`.
- Six-arm Event-P1 synthetic controls: `event-controls/`, run ID `ea8fd40857427859`, data SHA-256 `083a0d671711e0d61181ab22911aa5b4184534eab1ae74ea63ccbac5a573cc0a`.
- Eight-arm CPU representation controls: `representation-controls/`, run ID `1f1da98312d7b74f`, data SHA-256 `14e779a7de3bd6c3f22cd91dd2d6f609c145ea24f291020ff5e1b888c004dafa`, config SHA-256 `a832453b3771f8d8a85fb93c0216bdaa0c0161c5dfd83b54a108cb380dc74fd7`.
- Read-only full-source audit: `reference-data-audit.json`; it is data-quality evidence, not model evidence.
- Cross-run inventory: `comparison.md`. Different data hashes are not scientifically comparable.
- Rivet planning evidence: `rivet-release-status-v0.2.0-event-p1.json` and `rivet-release-notes-v0.2.0-event-p1.md`. The scope is non-cuttable; “delivered” in Rivet's generated note means ready-status artifacts, not a published release.

The three legacy runs used seed 42; the P0, Event-P1, and representation-control runs used model seeds 42, 43, and 44 on one deterministic synthetic dataset per config. All runs used Linux x86_64 CPU with Python 3.12.16, NumPy 2.6.0, and PyTorch 2.16.0+cpu. CUDA and MPS were unavailable; `mps_tested` is false. No managed job, paid API call, cloud spending, public service, or live-network response was used. Cloud cost is null with that reason in each manifest.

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

## Nine-arm P0 synthetic controls

Clean run `7d4ffe3a8abe0fd0` used 96 train, 32 validation, 32 calibration, and 32 test sequences, six synthetic capture groups, three rolling grouped fixtures, and model seeds 42/43/44 on one fixed dataset. The table reports arithmetic means across those three model seeds; it is not a grouped repeated-split uncertainty estimate. Thresholds were selected on calibration except for the explicit linear training-threshold control. The zero minimum-recall floor is a software-smoke exception.

| Arm | Total / trainable parameters | Mean test PR-AUC | Mean test recall | Mean test FPR | Mean test FP / 10k benign |
| --- | ---: | ---: | ---: | ---: | ---: |
| `supervised_linear` | 33 / 33 | 1.000000 | 1.000000 | 0.000000 | 0.000000 |
| `supervised_linear_train_threshold` | 33 / 33 | 1.000000 | 1.000000 | 0.000000 | 0.000000 |
| `supervised_linear_class_weight` | 33 / 33 | 1.000000 | 1.000000 | 0.000000 | 0.000000 |
| `supervised_linear_ros` | 33 / 33 | 1.000000 | 1.000000 | 0.000000 | 0.000000 |
| `quantile_control` | 0 / 0 | 0.582238 | 0.250000 | 0.125000 | 1250.000000 |
| `random_temporal` | 289 / 9 | 0.732131 | 0.437500 | 0.041667 | 416.666667 |
| `temporal_latent_zero` | 849 / 9 | 0.907199 | 0.500000 | 0.020833 | 208.333333 |
| `temporal_value_only` | 849 / 9 | 1.000000 | 1.000000 | 0.000000 | 0.000000 |
| `temporal_jepa` | 849 / 9 | 1.000000 | 0.979167 | 0.000000 | 0.000000 |

The quantile and random-frozen controls preserve weak/negative results. The synthetic training labels are balanced, so class weighting and random oversampling do not create a prior shift in this config; their imbalanced behavior is covered separately by unit fixtures. Perfect or near-perfect synthetic results do not establish detection effectiveness or JEPA superiority. The value-only and latent-zero arms are software controls, not proof that feature suppression is absent or present on real networks. Per-seed test values behind every variable mean in the table follow, weakest first by PR-AUC, recall, then higher FPR (`p0-controls/metrics.json`):
- `random_temporal`: seed 42 PR-AUC 0.448224 / recall 0.000000 / FPR 0.062500; seed 43 PR-AUC 0.748169 / recall 0.312500 / FPR 0.062500; seed 44 PR-AUC 1.000000 / recall 1.000000 / FPR 0.000000.
- `temporal_jepa`: seed 44 PR-AUC 1.000000 / recall 0.937500 / FPR 0.000000; seed 42 PR-AUC 1.000000 / recall 1.000000 / FPR 0.000000; seed 43 PR-AUC 1.000000 / recall 1.000000 / FPR 0.000000.
- `temporal_latent_zero`: seed 43 PR-AUC 0.739048 / recall 0.125000 / FPR 0.000000; seed 42 PR-AUC 0.986225 / recall 0.437500 / FPR 0.000000; seed 44 PR-AUC 0.996324 / recall 0.937500 / FPR 0.062500.

The `temporal_jepa` predictor effective rank (latent size 8; `p0-controls/metrics.json`), in ascending rank order, is seed 44 1.019704, seed 42 1.091531, seed 43 1.131500. These validation-only matrix diagnostics do not alone establish useful or non-collapsed task representations; no fixture-signal rank is claimed (chief issue #18).

`grouped-folds.json` records three zero-overlap synthetic fixtures. Its final fixture holdout repeats across origins and is not a sealed confirmatory test. Validation-only target/predictor diagnostics and per-arm plateau records are in every temporal record and checkpoint. The legacy temporal checkpoint and legacy synthetic data hash remain unchanged and are covered by regression tests.

Total recorded training time was 0.768842064 seconds for the legacy synthetic run, 1.270569479 seconds for the five-arm comparison, 0.848878511 seconds for the reference run, 1.693406105 seconds for the P0 run, 1.471060806994501 seconds for Event-P1, and 2.285750024002482 seconds for the representation controls. These tiny local timings and single-pass latency/throughput measurements are not production benchmarks or statistical evidence.

For window runs, `false_alerts_per_day` and `detection_delay_seconds` are null with reasons because the inputs lack the required timestamps and observation window. Event runs keep operational false-alerts/day and event-to-alert latency null; only explicitly labeled synthetic campaign-delay differences are reported. No operational values are inferred.

## Six-arm Event-P1 synthetic controls

Clean run `ea8fd40857427859` was produced at `11926697659edee4c61ed22c0e9c99fc0996bfcb` with `dirty: false`. It used 96 train, 32 validation, 32 calibration, and 32 test single events, six synthetic capture groups, three grouped software fixtures, and model seeds 42/43/44 on one fixed dataset. Thresholds were selected on calibration with the explicit zero minimum-recall smoke exception. The table reports arithmetic means across model seeds, not grouped repeated-split uncertainty.

| Arm | Total / trainable parameters | Mean test PR-AUC | Mean test recall | Mean test FPR | Mean test FP / 10k benign | Mean campaign detection rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `supervised_linear` | 9 / 9 | 0.737931 | 0.666667 | 0.012821 | 128.205128 | 0.666667 |
| `supervised_mlp` | 161 / 161 | 0.962302 | 0.944444 | 0.089744 | 897.435897 | 1.000000 |
| `quantile_control` | 0 / 0 | 0.958333 | 1.000000 | 0.076923 | 769.230769 | 1.000000 |
| `frequency_control` | 0 / 0 | 0.187500 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| `pca_control` | 0 / 0 | 0.645751 | 0.333333 | 0.000000 | 0.000000 | 0.666667 |
| `dependency_control` | 0 / 0 | 0.601984 | 0.166667 | 0.000000 | 0.000000 | 0.333333 |

`frequency_control` has exactly one distinct saved score, 0.9746193289756775, across 288 saved rows (3 seeds × 3 saved splits × 32 rows; `event-controls/predictions.csv`). Its test PR-AUC 0.1875 equals the attack share 6/32, and its recall and campaign detection rate are 0 (`event-controls/metrics.json`). Each committed frequency checkpoint records 24 triples with count 4 and 72 with count 0 (total 96), and every saved evaluation row addresses a count-4 triple (`event-controls/checkpoints/frequency_control-seed{42,43,44}.json` and `event-controls/predictions.csv`). So the score is constant by construction: the fixture numbers event types, sources and destinations by row, without looking at the label, and every combination is equally frequent. This result says nothing about shortcuts, because the control could not have found one here. `jepa_ids evaluate` names such arms in `constant_score_arms`. Whether the control can find a shortcut is tested on other data, in `tests/test_event_shortcut.py` (issue #15).

PCA and dependency controls are weak on this fixture. Per-seed test values behind every variable mean in the table follow, weakest first by PR-AUC, recall, then higher FPR (`event-controls/metrics.json`):
- `supervised_linear`: seed 43 PR-AUC 0.213794 / recall 0.000000 / FPR 0.038462 / campaign 0.000000; seed 42 PR-AUC 1.000000 / recall 1.000000 / FPR 0.000000 / campaign 1.000000; seed 44 PR-AUC 1.000000 / recall 1.000000 / FPR 0.000000 / campaign 1.000000.
- `supervised_mlp`: seed 42 PR-AUC 0.910714 / recall 0.833333 / FPR 0.076923 / campaign 1.000000; seed 44 PR-AUC 0.976190 / recall 1.000000 / FPR 0.153846 / campaign 1.000000; seed 43 PR-AUC 1.000000 / recall 1.000000 / FPR 0.038462 / campaign 1.000000.

Quantile FPR is 0.076923 for seeds 42/43/44; MLP per-seed FPR is listed above (`event-controls/metrics.json`). Quantile and MLP results must not be tuned on test; the 0.05 target in `configs/event-controls.json` is not an operational guarantee under shift. These synthetic outcomes do not establish real attack detection or JEPA superiority.

Event metadata and campaign metrics are recomputed from the 1,728 saved predictions. Offline `event_to_alert_latency_seconds` is null with a reason; campaign delays are synthetic timestamp differences only. `grouped-folds.json` reports campaign overlap explicitly and warns that capture-group folds are not campaign-disjoint or sealed confirmatory holdouts. Temporal JEPA/value/random arms are excluded from this single-event config; causal dense-event JEPA remains draft EXP-005 Phase C work for the exact-SHA Mac handoff.

## Eight-arm CPU representation controls

Clean run `1f1da98312d7b74f` was produced at `9ccea6a21335a914bcdace87337e4a74b4efab72` with `dirty: false`. It used 96 train, 32 validation, 32 calibration, and 32 test windows, six synthetic capture groups, three grouped software fixtures, and model seeds 42/43/44 on one fixed dataset. Thresholds were selected on calibration with the explicit zero minimum-recall smoke exception. Tables report arithmetic means across model seeds, not grouped repeated-split uncertainty. Controlled temporal objective arms share architecture, the maximum epoch budget, and plateau settings; early stopping is applied independently to each arm's loss history, so completed epochs and steps are not matched. Exact wall-clock/FLOP matching is not claimed (`representation-controls/metrics.json`; chief issue #16). Latent-zero is an explicit skipped-pretext control, and supervised/random arms are context only.

| Arm | Total / trainable parameters | Mean test PR-AUC | Mean test recall | Mean test FPR | Mean test FP / 10k benign |
| --- | ---: | ---: | ---: | ---: | ---: |
| `supervised_temporal` | 153 / 153 | 1.000000 | 1.000000 | 0.000000 | 0.000000 |
| `random_temporal` | 153 / 9 | 0.886269 | 0.583333 | 0.041667 | 416.666667 |
| `temporal_latent_zero` | 441 / 9 | 0.881138 | 0.708333 | 0.083333 | 833.333333 |
| `temporal_value_only` | 441 / 9 | 1.000000 | 1.000000 | 0.000000 | 0.000000 |
| `temporal_jepa` | 441 / 9 | 0.929493 | 0.666667 | 0.041667 | 416.666667 |
| `temporal_hybrid` | 441 / 9 | 1.000000 | 1.000000 | 0.000000 | 0.000000 |
| `temporal_target_intermediate` | 441 / 9 | 1.000000 | 1.000000 | 0.000000 | 0.000000 |
| `temporal_target_multidepth` | 441 / 9 | 0.838568 | 0.666667 | 0.000000 | 0.000000 |

The controlled temporal objective arms share the maximum epoch budget and plateau settings; early stopping is applied independently to each arm's loss history. Completed pretraining epochs differ for several arms, while `temporal_value_only` completes 12 epochs for seeds 42/43/44 with `stopped_early: false` (`representation-controls/metrics.json`; chief issue #16). Completed pretrain epochs (maximum budget 12; `representation-controls/metrics.json`):

| Arm | Seed 42 | Seed 43 | Seed 44 |
| --- | ---: | ---: | ---: |
| `temporal_value_only` | 12 | 12 | 12 |
| `temporal_jepa` | 9 | 12 | 6 |
| `temporal_hybrid` | 7 | 9 | 10 |
| `temporal_target_intermediate` | 12 | 8 | 8 |
| `temporal_target_multidepth` | 9 | 8 | 6 |

All arms use the same data and batch size, so arms with different completed epoch counts also have different completed step counts (`configs/representation-controls.json` and `representation-controls/metrics.json`). Per-seed test values behind every variable mean in the table follow, weakest first by PR-AUC, recall, then higher FPR (`representation-controls/metrics.json`):
- `random_temporal`: seed 44 PR-AUC 0.727412 / recall 0.062500 / FPR 0.000000; seed 42 PR-AUC 0.938341 / recall 0.687500 / FPR 0.000000; seed 43 PR-AUC 0.993056 / recall 1.000000 / FPR 0.125000.
- `temporal_jepa`: seed 43 PR-AUC 0.788478 / recall 0.125000 / FPR 0.125000; seed 44 PR-AUC 1.000000 / recall 0.875000 / FPR 0.000000; seed 42 PR-AUC 1.000000 / recall 1.000000 / FPR 0.000000.
- `temporal_latent_zero`: seed 43 PR-AUC 0.647092 / recall 0.312500 / FPR 0.187500; seed 42 PR-AUC 0.996324 / recall 0.812500 / FPR 0.000000; seed 44 PR-AUC 1.000000 / recall 1.000000 / FPR 0.062500.
- `temporal_target_multidepth`: seed 43 PR-AUC 0.515704 / recall 0.000000 / FPR 0.000000; seed 42 PR-AUC 1.000000 / recall 1.000000 / FPR 0.000000; seed 44 PR-AUC 1.000000 / recall 1.000000 / FPR 0.000000.

The central `temporal_jepa` means are PR-AUC 0.929493 and recall 0.666667; weak seed 43 is explicit above (`representation-controls/metrics.json`). The predictor effective rank (latent size 8; `representation-controls/metrics.json`), in ascending rank order, is seed 42 1.039456, seed 44 1.597444, seed 43 1.764612. These validation-only matrix diagnostics do not alone establish useful or non-collapsed task representations; no fixture-signal rank is claimed (chief issue #18).

Two other arms have a predictor effective rank near 1 of 8 (`representation-controls/metrics.json`): `temporal_target_intermediate` in all seeds (seed 43 1.031, seed 42 1.041, seed 44 1.045) and `temporal_target_multidepth` in two of three (seed 42 1.052, seed 43 1.053, seed 44 1.413). On the validation split their predictor outputs vary along almost one direction only. Single seeds of other arms are low too: `temporal_value_only` seed 44 1.068, `temporal_hybrid` seed 43 1.122 and seed 44 1.127. Rank does not track the scores here: the intermediate arm is perfect on the clean test split, while the multi-depth arm finds no attack with seed 43 and is perfect with seed 42, at almost the same rank (chief issue #18).

Stopping rule (`model` section of the P0, Event-P1 and representation configs): a training phase ends at its maximum epoch count, or earlier after `plateau_patience: 3` epochs in a row in which the training loss doesn't fall more than `plateau_min_delta: 0.0001` below its best value so far. The maximum is 12 epochs for pretraining, 4 for supervised baselines (`baseline_epochs`) and 3 for detectors on a frozen encoder (`detector_epochs`). The weights of the last epoch are used, not those of the best. With a patience of 3, a phase can stop after its fourth epoch at the earliest, so the rule can shorten pretraining only. The supervised baselines always ran all 4 epochs, and their training loss was still falling by 6.8 to 37.1 percent in the last one, and the budgets were not tuned. Four epochs are too few: see [the run with 100 epochs](#supervised-baselines-with-100-epochs). The three older configs (`smoke`, `comparison`, `reference-smoke`) have no plateau rule and always train for the full epoch count (chief issue #18).

The older optimizer-step-matched wording remains in `src/jepa_ids/representation.py` (in the audit's limitations) and in the committed representation metrics, audit JSON, and temporal checkpoints. New runs write the corrected text from `src/jepa_ids/runner.py`. Changing the text in `representation.py` would also change the committed audit file it is compared with, so it stays open (chief issue #16). No evidence data files are rewritten.

The independent CPU audit reloaded every checkpoint, reproduced clean evidence, and evaluated clean/noise/covariate-drift/signal-suppression conditions at unchanged thresholds. Each cell below reports **recall / FPR / mean embedding cosine** across the three seeds.

| Arm | Noise recall / FPR / cosine | Drift recall / FPR / cosine | Suppression recall / FPR / cosine |
| --- | ---: | ---: | ---: |
| `supervised_temporal` | 1.000000 / 0.000000 / 0.999288 | 1.000000 / 0.000000 / 0.988097 | 0.062500 / 0.000000 / 0.897003 |
| `random_temporal` | 0.541667 / 0.062500 / 0.998475 | 0.583333 / 0.125000 / 0.994370 | 0.333333 / 0.041667 / 0.964235 |
| `temporal_latent_zero` | 0.687500 / 0.104167 / 0.998475 | 0.708333 / 0.041667 / 0.994370 | 0.000000 / 0.083333 / 0.964235 |
| `temporal_value_only` | 1.000000 / 0.000000 / 0.998066 | 1.000000 / 0.000000 / 0.987603 | 0.000000 / 0.000000 / 0.913842 |
| `temporal_jepa` | 0.708333 / 0.041667 / 0.998758 | 0.791667 / 0.041667 / 0.994059 | 0.020833 / 0.041667 / 0.903845 |
| `temporal_hybrid` | 1.000000 / 0.000000 / 0.997797 | 1.000000 / 0.000000 / 0.984113 | 0.000000 / 0.000000 / 0.900967 |
| `temporal_target_intermediate` | 1.000000 / 0.000000 / 0.998436 | 1.000000 / 0.000000 / 0.991429 | 0.000000 / 0.000000 / 0.948977 |
| `temporal_target_multidepth` | 0.666667 / 0.000000 / 0.999153 | 0.666667 / 0.000000 / 0.994434 | 0.166667 / 0.000000 / 0.921035 |

Value-only, hybrid, and intermediate-target arms are perfect on this clean fixture, while pure latent and multi-depth trail on PR-AUC/recall. The robustness result is deliberately negative: hybrid and intermediate drop to zero mean suppression recall, pure latent reaches only 0.020833, and multi-depth reaches 0.166667. High clean scores and high embedding cosine therefore do not establish rare-signal preservation or robustness. No arm was tuned after seeing these results. The suppression fixture is an offline synthetic interpolation toward a training-only benign centroid, not a realizable network attack or operational evaluation.

`shift-audit.json` reports zero exact transformed-vector overlap, overlapping synthetic source names, disjoint fine-grained attack families but shared coarse `attack` labels, and concept shift as `not_evaluated`; `confirmatory` remains false. The source run contains 33 hashed artifacts, 24 arm/seed records, and 2,304 predictions. The independent representation manifest contains three hashed artifacts, 96 arm/seed/condition results, and 3,072 predictions. Full metrics, losses, thresholds, family breakdowns, embeddings, and negative results are under `representation-controls/`; this is software smoke evidence, not EXP-002, EXP-003, EXP-005, Phase C, or an IDS verdict.

## Supervised baselines with 100 epochs

**Four epochs are too few for the supervised baselines.** With up to 100 epochs, four of nine arm and seed pairs leave the limits that issue #53 fixed before the run: at most 1 of 32 test decisions changed, PR-AUC changed by less than 0.02, and at most 1 of 16 attacks with the signal suppressed. Only `baseline_epochs` was changed; the other arms made the same decisions as before.

| Arm | Seed | Epochs | Changed test decisions | Test PR-AUC | Test Brier score | Attacks found with the signal suppressed | Limits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `supervised_linear` (events) | 42 | 100, still improving | 0 | 1.000 → 1.000 | 0.159 → 0.006 | | within |
| `supervised_linear` (events) | 43 | 100, still improving | 7 | 0.214 → 1.000 | 0.244 → 0.008 | | over |
| `supervised_linear` (events) | 44 | 100, still improving | 0 | 1.000 → 1.000 | 0.185 → 0.007 | | within |
| `supervised_mlp` (events) | 42 | 74 | 2 | 0.911 → 1.000 | 0.109 → 0.001 | | over |
| `supervised_mlp` (events) | 43 | 65 | 1 | 1.000 → 1.000 | 0.063 → 0.001 | | within |
| `supervised_mlp` (events) | 44 | 63 | 4 | 0.976 → 1.000 | 0.079 → 0.000 | | over |
| `supervised_temporal` (windows) | 42 | 25 | 0 | 1.000 → 1.000 | 0.047 → 0.001 | 3 → 0 of 16 | over |
| `supervised_temporal` (windows) | 43 | 29 | 0 | 1.000 → 1.000 | 0.053 → 0.000 | 0 → 0 of 16 | within |
| `supervised_temporal` (windows) | 44 | 22 | 0 | 1.000 → 1.000 | 0.047 → 0.000 | 0 → 0 of 16 | within |

- **Settled:** the MLP and the temporal model stopped by the plateau rule, and three of their six pairs are over a limit.
- **Not settled:** the linear event model still improved in epoch 100, by 1.1 to 1.2 percent, so its final level is unknown.
- **The tables above understate the supervised event models.** Longer training didn't make `supervised_temporal` more robust: with the signal suppressed it now finds 0 of 48 attacks, before 3. `temporal_jepa` finds 1 of 48 in both runs; none of these numbers is good.
- **Still open:** the detectors on frozen encoders, JEPA's included, train for 3 epochs only. A fair comparison needs enough epochs on both sides, chosen from the training loss and not from test results.

Runs: `16b157d3028a4588` (events) and `dd6fcdd7e8e93714` (windows), made at `b87bba4` on an Apple processor (CPU) with the configs `event-controls-100-epochs.json` and `representation-controls-100-epochs.json`. A control with the unchanged configs gave all 7,104 saved decisions again, with scores at most 1.2e-7 apart. To stay small, `baseline-epochs-100/` holds configs, manifests, metrics and predictions only, without checkpoints and embeddings, so `evaluate` can't check these two folders. This is one small synthetic data set per config and says nothing about real traffic.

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
PY="${JEPA_IDS_VENV:-$(bash scripts/private-env.sh)/venv}/bin/python"
"$PY" -m jepa_ids evaluate --run-dir evidence/synthetic-smoke
"$PY" -m jepa_ids evaluate --run-dir evidence/synthetic-comparison
"$PY" -m jepa_ids evaluate --run-dir evidence/reference-smoke
"$PY" -m jepa_ids evaluate --run-dir evidence/p0-controls
"$PY" -m jepa_ids evaluate --run-dir evidence/event-controls
"$PY" -m jepa_ids evaluate --run-dir evidence/representation-controls
"$PY" -m jepa_ids representation-audit --run-dir evidence/representation-controls --repo-root "$PWD" --check
"$PY" -m jepa_ids compare \
  --runs evidence/synthetic-smoke evidence/synthetic-comparison evidence/reference-smoke evidence/p0-controls evidence/event-controls evidence/representation-controls \
  --output "${TMPDIR:-/tmp}/jepa-ids-evidence-comparison.md"
```

Expected verification: 9 hashed artifacts and 2 arm/seed records for each legacy run, 12 hashed artifacts and 5 records for the comparison, 35 hashed artifacts and 27 records for P0, 26 hashed artifacts and 18 records for Event-P1, and 33 hashed artifacts and 24 records for representation controls. Saved prediction counts are 128 for legacy synthetic, 480 for the five-arm comparison, 192 for reference, 2,784 for P0, 1,728 for Event-P1, and 2,304 for representation controls. The independent representation audit additionally verifies three artifacts, 96 conditions, and 3,072 clean/perturbed predictions. Verification checks safe paths, hashes and byte counts, config/data/split consistency, audit counts, checkpoints, per-arm threshold-selection rules, grouped-fold records, control/diagnostic consistency, and overall/per-family metrics recomputed from saved predictions. Event verification also recomputes campaign metrics from saved metadata and scores. Representation verification independently reloads checkpoints on CPU and recomputes clean/perturbed metrics and embedding drift. For the five synthetic runs it also scores every checkpoint again (76 in total). `reference-smoke` is `PARTIAL`, because its data isn't here. None of these checks independently retrains the models, and none protects against somebody who can change a whole folder: see [what isn't protected](../docs/prototype-runbook.md#cli-and-evidence-layout).

See `docs/prototype-runbook.md` for reproduction commands and `docs/improvement-plan.md` for remaining approval gates. The temporal arm is a simplified stop-gradient latent-prediction prototype, not full I-JEPA/V-JEPA. All experiment cards remain draft and the draft judge has not produced a verdict.

## Pre-training on hidden states, with few labels

`few-labels/` holds the first JEPA comparison of issue #33: its settings, loss curves and numbers for 40 seeds, and the verdict. The rules were posted in the issue before any run. It isn't EXP-005.

**With 300 labels, pre-training on its own hidden states helps the network: "better" by the posted rules, in both seed sets, with both kill tests passed.** All numbers are test PR-AUC on the synthetic link-break data, mean over 20 seeds; chance is about 0.20.

**Seeds 101 to 120**

| Arm | 300 labels | Minus labels-only (95 % interval) | 100 labels | 1,000 labels |
|---|---|---|---|---|
| **JEPA** | 0.694 | +0.275 (+0.222 to +0.328) | 0.418 | 0.807 |
| **Labels only** | 0.419 |  | 0.229 | 0.712 |
| Values | 0.773 | +0.354 (+0.287 to +0.421) | 0.450 | 0.859 |
| JEPA, frozen | 0.869 | +0.450 (+0.377 to +0.523) | 0.717 | 0.900 |
| Never trained | 0.207 | −0.212 (−0.283 to −0.142) | 0.203 | 0.247 |
| JEPA, constant past | 0.204 | −0.214 (−0.287 to −0.142) | 0.203 | 0.203 |
| JEPA, shuffled past | 0.435 | +0.016 (−0.046 to +0.079) | 0.276 | 0.548 |
| Plain MLP | 0.621 | +0.202 (+0.138 to +0.267) | 0.259 | 0.850 |
| Plain MLP, last event only | 0.207 | −0.212 (−0.284 to −0.140) | 0.205 | 0.204 |
| Plain MLP, shuffled past | 0.248 | −0.171 (−0.239 to −0.103) | 0.209 | 0.575 |
| One-value threshold | 0.203 | −0.215 (−0.288 to −0.143) | 0.203 | 0.204 |
| Canary (sees the answer) | 1.000 | +0.581 (+0.510 to +0.652) | 1.000 | 1.000 |

**Seeds 121 to 140**

| Arm | 300 labels | Minus labels-only (95 % interval) | 100 labels | 1,000 labels |
|---|---|---|---|---|
| **JEPA** | 0.701 | +0.304 (+0.240 to +0.368) | 0.508 | 0.794 |
| **Labels only** | 0.398 |  | 0.288 | 0.704 |
| Values | 0.781 | +0.384 (+0.326 to +0.442) | 0.603 | 0.871 |
| JEPA, frozen | 0.864 | +0.466 (+0.405 to +0.528) | 0.764 | 0.891 |
| Never trained | 0.206 | −0.191 (−0.255 to −0.128) | 0.204 | 0.253 |
| JEPA, constant past | 0.202 | −0.196 (−0.257 to −0.134) | 0.202 | 0.199 |
| JEPA, shuffled past | 0.428 | +0.030 (−0.032 to +0.093) | 0.314 | 0.554 |
| Plain MLP | 0.677 | +0.280 (+0.231 to +0.328) | 0.336 | 0.851 |
| Plain MLP, last event only | 0.202 | −0.196 (−0.258 to −0.133) | 0.203 | 0.201 |
| Plain MLP, shuffled past | 0.269 | −0.129 (−0.184 to −0.073) | 0.222 | 0.579 |
| One-value threshold | 0.203 | −0.194 (−0.256 to −0.133) | 0.200 | 0.203 |
| Canary (sees the answer) | 1.000 | +0.602 (+0.541 to +0.663) | 1.000 | 1.000 |

- **Predicting plain values did better than JEPA**, by 0.078 and 0.080 with 300 labels (no verdict).
- **Labels only is a weak opponent.** The plain MLP, also without pre-training, comes within 0.073 and 0.024 of JEPA with 300 labels and is ahead with 1,000.
- **Training only the detector works much better** than training everything. Values has no such arm, so this doesn't show that JEPA beats values.
- **What this can't show:** the attack breaks exactly what pre-training learns. A win says that the method can work, not that it works on network traffic.

The seeds ran from commit `bb70f46` of the branch before it was merged; the code of the comparison is unchanged. The test scores of all arms (21 MB) aren't in the repository. `python3 -m jepa_ids.few_labels run` makes them again from the settings and the seed; on another processor the last digits may differ. `python3 -m jepa_ids.few_labels verdict --output evidence/few-labels` repeats the verdict from the saved numbers.

## Hidden states against values under noise

`noise-comparison/` holds the second JEPA comparison of issue #33: the numbers and loss curves of 40 seeds, the development table and the verdict. The rules were posted in the issue before any network saw the data. It isn't EXP-005.

**With strong noise, JEPA loses to a rule that uses no labels.** By the posted rules JEPA is "better" than the same detector on value predictions, with all kill tests passed, and noise is the reason. It isn't "useful": it beats neither the values rule nor the linear rule. The recommendation that follows is to stop using JEPA for this.

All numbers are test PR-AUC with 300 labels on synthetic data, mean over 20 seeds; chance is about 0.20.

**Seeds 201 to 220**

| Arm | Strong noise | JEPA minus this arm (95 % interval) | No noise |
|---|---|---|---|
| **JEPA** | 0.500 |  | 0.657 |
| **Values** | 0.195 | +0.304 (+0.254 to +0.354) | 0.553 |
| Values rule (no labels) | 0.644 | −0.144 (−0.198 to −0.091) | 0.339 |
| Linear rule (no labels) | 0.558 | −0.058 (−0.116 to −0.000) | 0.571 |
| PCA values | 0.199 | +0.301 (+0.250 to +0.352) | 0.535 |
| Plain MLP | 0.200 | +0.300 (+0.248 to +0.352) | 0.254 |
| JEPA's hidden errors, same rule (no labels) | 0.570 | −0.070 (−0.119 to −0.021) | 0.673 |
| JEPA, constant past | 0.201 | +0.298 (+0.247 to +0.350) |  |
| JEPA, shuffled past | 0.242 | +0.258 (+0.210 to +0.306) |  |
| Best possible score | 0.927 | −0.427 (−0.477 to −0.377) | 0.927 |

**Seeds 221 to 240**

| Arm | Strong noise | JEPA minus this arm (95 % interval) | No noise |
|---|---|---|---|
| **JEPA** | 0.558 |  | 0.657 |
| **Values** | 0.195 | +0.363 (+0.339 to +0.387) | 0.570 |
| Values rule (no labels) | 0.658 | −0.100 (−0.128 to −0.072) | 0.345 |
| Linear rule (no labels) | 0.577 | −0.019 (−0.054 to +0.015) | 0.588 |
| PCA values | 0.200 | +0.358 (+0.334 to +0.382) | 0.574 |
| Plain MLP | 0.205 | +0.353 (+0.330 to +0.375) | 0.260 |
| JEPA's hidden errors, same rule (no labels) | 0.566 | −0.009 (−0.032 to +0.015) | 0.677 |
| JEPA, constant past | 0.202 | +0.356 (+0.333 to +0.378) |  |
| JEPA, shuffled past | 0.251 | +0.307 (+0.284 to +0.330) |  |
| Best possible score | 0.929 | −0.371 (−0.396 to −0.346) | 0.929 |

- **Noise breaks the detector, not the prediction of values.** The values arm is at chance, but the errors of a network trained in the same way give 0.644 and 0.658 without any label.
- **JEPA's pre-training hadn't settled** after the fixed 200 epochs in 36 of 40 seeds with strong noise.
- **What this can't show:** how any of these methods does on network traffic. We built the data, and the attack breaks exactly the link that pre-training learns.

The seeds ran from commit `6b51a8c` of the branch before it was merged; the code of the comparison is unchanged. The test scores (10 MB) aren't in the repository. `python3 -m jepa_ids.noise_comparison run` makes them again from the settings and the seed; on another processor the last digits may differ. `python3 -m jepa_ids.noise_comparison verdict --output evidence/noise-comparison` repeats the verdict from the saved numbers.
