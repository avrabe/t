# Local JEPA-IDS prototype runbook

## Scope and starting point

This repository contains a research backlog plus an executable, local software-smoke prototype. The prototype trains supervised and latent-prediction arms, selects thresholds on validation or a separate calibration split, evaluates saved test predictions, and writes hashed evidence with data-quality and window-context audits.

It is **not** a full I-JEPA or V-JEPA implementation, a capacity- or compute-matched ablation, a frozen experiment, an operational IDS, or a research verdict. All cards in `artifacts/experiments.yaml` remain draft. The draft judge must not be enabled or treated as evidence. See `evidence/README.md` for the preserved measured smoke results.

A next agent should read, in order:

1. `README.md`, this runbook, and `docs/improvement-plan.md`.
2. `configs/smoke.json`, `configs/comparison.json`, `configs/p0-controls.json`, `configs/event-controls.json`, `configs/reference-smoke.json`, and `references/cic-ids2017-smoke.json`.
3. `REQ-013` through `REQ-024` in `artifacts/requirements.yaml` and their links in `artifacts/design.yaml`.
4. `docs/experiment-plan.md` before proposing any real research experiment.

Work locally. Do not start a public service, tunnel, broad listener, live-network response, managed training job, or paid API workload. Do not begin an autonomous or timed work loop.

## Bootstrap, check, and synthetic smoke

Requirements: Bash, Git, Python 3.12 to 3.15, and network access for the initial Python/Rivet downloads. On macOS, set `PYTHON` to the desired Python 3 executable if `python3` is not on `PATH`.

Run from the repository root:

```bash
root="$(bash scripts/private-env.sh)" &&
  bash scripts/boot.sh &&
  bash scripts/install-rivet.sh &&
  export RIVET="${JEPA_IDS_TOOLS:-$root/tools}/rivet" &&
  bash scripts/check.sh &&
  bash scripts/smoke.sh "${TMPDIR:-/tmp}/jepa-ids-smoke-output" &&
  bash scripts/compare.sh "${TMPDIR:-/tmp}/jepa-ids-comparison-output" &&
  bash scripts/p0-controls.sh "${TMPDIR:-/tmp}/jepa-ids-p0-controls-output" &&
  bash scripts/event-controls.sh "${TMPDIR:-/tmp}/jepa-ids-event-controls-output"
```

Each command runs only if the one before it succeeded. The environment and Rivet are installed in a private folder, `${TMPDIR:-/tmp}/jepa-ids-uid<your user id>`. If that folder is a link, belongs to somebody else or is open to others, `private-env.sh` refuses it and nothing is installed. Set `JEPA_IDS_VENV` and `JEPA_IDS_TOOLS` to use other folders.

`boot.sh` creates an isolated virtual environment, installs the NumPy and PyTorch versions locked in `locks/`, and runs directly from `src` without generating package metadata or bytecode in the checkout. Linux installs CPU PyTorch from the dedicated PyTorch CPU index; macOS installs the standard PyTorch package so PyTorch can report MPS availability. No service is started.

`check.sh` validates the synthetic config and hardware, runs all unit/contract tests, verifies the committed evidence directories, and executes these Rivet oracles:

```bash
"$RIVET" validate
"$RIVET" check bidirectional
"$RIVET" check gaps-json
"$RIVET" coverage --strict-empty
"$RIVET" coverage --tests
```

`smoke.sh` performs real local training for both legacy arms, verifies the run, and writes a descriptive comparison. The output directory must be absent or empty; the runner refuses to overwrite a non-empty run. Set `JEPA_IDS_DEVICE=cpu`, `cuda`, or `mps` to request a specific device. Explicitly requesting an unavailable device fails before fitting. `auto` selects CUDA, then MPS, then CPU.

Run the five-arm comparison with a separate calibration split:

```bash
bash scripts/compare.sh "${TMPDIR:-/tmp}/jepa-ids-comparison-output"
```

The equivalent individual commands are `python -m jepa_ids train --config configs/comparison.json --device cpu --output /tmp/jepa-ids-comparison-output` followed by `python -m jepa_ids evaluate --run-dir /tmp/jepa-ids-comparison-output`, with `PYTHONPATH` set to `src`.

Run the synthetic-only P0 control package with:

```bash
bash scripts/p0-controls.sh "${TMPDIR:-/tmp}/jepa-ids-p0-controls-output"
```

`configs/p0-controls.json` uses three seeds and nine arms: linear, linear with a training-selected threshold, class-weighted linear, random-oversampled linear, a zero-trainable-parameter median/IQR quantile control, random frozen temporal, latent-weight-zero temporal, value-only temporal, and latent-prediction temporal. The value objective reconstructs the mean of the first `latent_dim` raw features over time through the existing predictor; the latent-weight-zero arm skips pretext fitting and trains only the detector. These arms share temporal state-dict keys, and the legacy checkpoint reload is tested.

The config writes `grouped-folds.json` with three rolling synthetic capture-group fixtures. Every fold checks train/validation/calibration/holdout group and row-ID overlap. The final fixture holdout repeats across development origins, so this file is a software fixture and **not** a sealed confirmatory holdout. Target/predictor effective rank, standard rank, pairwise and paired cosine, variance, and singular-value energy are computed on validation only. Plateau metadata records best epoch/loss, patience, min-delta, completed epochs, and early-stop status. None of these diagnostics alone establishes representation quality or JEPA superiority.

Run the synthetic-only Event-P1 package with:

```bash
bash scripts/event-controls.sh "${TMPDIR:-/tmp}/jepa-ids-event-controls-output"
```

`configs/event-controls.json` uses seeds 42/43/44, 96/32/32/32 train/validation/calibration/test single events, six capture groups, three grouped software fixtures, and `sequence_length: 1`. Its six arms are supervised linear, supervised MLP, quantile, frequency, PCA, and dependency controls. Frequency uses only training event triples and is a shortcut audit, not an inductive candidate. PCA and dependency statistics are also fit on training rows only and have zero trainable parameters. Temporal JEPA/value/random arms are excluded because they require window data.

Event runs add arrival timestamp, event type, source/destination group, campaign ID/label, and attack-start fields to split manifests and prediction CSVs. `metrics.json` separates per-event classification from campaign detection, including campaign detection rate, synthetic delay differences, false positives before the first true positive, and undetected campaign IDs. `event_to_alert_latency_seconds` is null because offline batch scoring is not streaming or alert-delivery latency. The fixtures are not real telemetry or sealed confirmatory holdouts. See [the event-level research memo](research-event-level-2026-12-29.md) and draft EXP-005 for the next causal dense-event hypothesis.

MPS selection support is present, but MPS execution is **untested** in the original Linux CPU-only environment. `mps_tested` becomes true only in the hardware record of a run that actually completes on MPS; do not infer Apple Silicon correctness from CPU tests. [Issue #2](https://github.com/avrabe/t/issues/2) now reports a Mac mini M4 CPU run `0ea6b16e7b5e1b42` and MPS run `bc5318322f42c709` at older base `792478153c574504938a3ad38b1e4586967876e0`, with `mps_tested: true` and discrete-metric parity. It does not validate the current P0 HEAD or close the multi-machine/multi-seed gate.

Prediction and checkpoint byte identity should be expected only within the same platform, Python, and PyTorch stack. The Mac report preserved different bytes across Linux, macOS CPU, and MPS while reporting identical discrete metrics; classify that as an environment difference, not a demonstrated software defect or a general cross-platform byte-determinism guarantee.

## CPU representation controls

`configs/representation-controls.json` is an opt-in synthetic-window package for shift/deduplication/granularity audits, hybrid latent+value objectives, final/intermediate/multi-depth targets, and checkpoint-reloaded robustness comparisons. It does not run Phase C, MPS, external data, external checkpoints, or new dependencies.

```bash
bash scripts/representation-controls.sh "${TMPDIR:-/tmp}/jepa-ids-representation-controls"
```

The script forces CPU, trains eight arms over seeds 42/43/44, verifies the source run, writes the representation audit, recomputes it with `--check`, and writes a descriptive comparison. Controlled temporal objective arms share architecture, the maximum epoch budget, and plateau settings; early stopping is applied independently to each arm's loss history, so completed epochs and steps are not matched. Latent-zero is an explicit skipped-pretext control and supervised/random arms are context only. Exact wall-clock/FLOP matching is not claimed.

`shift-audit.json` reports exact pretraining/evaluation overlap, source overlap, fine/coarse family overlap, and concept shift as `not_evaluated` when no independent fixture or verified ordering exists. `representation-audit.json` records clean/noise/covariate-drift/signal-suppression metrics and embedding drift at frozen thresholds. `representation-predictions.csv`, `representation-embeddings.json`, and `representation-manifest.json` support independent recomputation and consistency checks. Test attack labels are used only to construct the offline suppression fixture, never as model inputs or for threshold selection. Synthetic source names and perturbations do not establish cross-network, temporal, concept, problem-space adversarial, or operational robustness claims.

## Approved pinned-reference smoke

Reference-data training is disabled by default. It requires both an explicit approval flag and exact hash/schema/label/source validation. Approval for this minimal local smoke does not approve a larger dataset, a final experiment, redistribution, production use, or live response.

The pinned source is `Shrd7/Network_IDS_ML_workflow_TME_6015_project`, commit `aef4075a1cbab06fa26744a5fc3ff518d173e803`, file `dataset/cic.csv`:

- Full CSV: 77,192 rows, 22,949,328 bytes, SHA-256 `8f983e37d12b607da6b048a7927561ce0dadbcf66678e388d8e7f9db4bb67c6e`.
- Deterministic subset: first 32 rows per `(source_file, label)` in original order; 256 rows, 80,919 bytes, SHA-256 `0e5eed85f9568eebbd06eef3d7787332a1e21bc2f63bb5cda40487faf94a2b09`.
- Source repository license: MIT, Copyright (c) 2026 Sharad Khurana. Upstream data: CIC-IDS2017, Canadian Institute for Cybersecurity.
- Repository MIT terms and upstream CIC-IDS2017 rights/citation terms are distinct. Review both before redistribution or production use. CSV files are deliberately not committed.

After the user explicitly approves this exact minimal public-reference local batch, the complete helper path is:

```bash
export JEPA_IDS_APPROVE_REAL_DATA=1
export JEPA_IDS_APPROVAL_NOTE='<who approved what, and when>'
export WORK="${TMPDIR:-/tmp}/jepa-ids-reference-work"
export REFERENCE_OUTPUT="${TMPDIR:-/tmp}/jepa-ids-reference-output"
bash scripts/reference-smoke.sh "$WORK" "$REFERENCE_OUTPUT"
```

The equivalent individual commands, run from the repository root after `boot.sh`, are:

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
PY="$JEPA_IDS_VENV/bin/python"
WORK="${TMPDIR:-/tmp}/jepa-ids-reference-work"
REFERENCE_OUTPUT="${TMPDIR:-/tmp}/jepa-ids-reference-output"
NOTE='<who approved what, and when>'
mkdir -p "$WORK"
"$PY" -m jepa_ids download-reference --manifest references/cic-ids2017-smoke.json --output "$WORK/cic-full.csv"
"$PY" -m jepa_ids prepare-reference --manifest references/cic-ids2017-smoke.json --input "$WORK/cic-full.csv" --output "$WORK/cic-smoke.csv"
"$PY" -m jepa_ids check --config configs/reference-smoke.json --data "$WORK/cic-smoke.csv" --device cpu --approve-real-data --approval-note "$NOTE"
"$PY" -m jepa_ids train --config configs/reference-smoke.json --data "$WORK/cic-smoke.csv" --device cpu --approve-real-data --approval-note "$NOTE" --output "$REFERENCE_OUTPUT"
"$PY" -m jepa_ids evaluate --run-dir "$REFERENCE_OUTPUT"
```

Omitting `--approve-real-data` or the approval note, changing the CSV hash, using malformed labels/sources, or requesting an unsupported device fails closed before model fitting. `prepare-reference` also refuses to overwrite its input. CI never downloads or trains on the reference CSV.

## Read-only reference audit

After reviewing data rights, audit exact vector duplicates, per-label distinct counts, priors, conflicting labels, cross-split overlap, and timestamp/identity columns without training:

```bash
export JEPA_IDS_APPROVE_REAL_DATA=1
export JEPA_IDS_APPROVAL_NOTE='<who approved what, and when>'
bash scripts/audit-reference.sh /path/to/cic.csv "${TMPDIR:-/tmp}/cic-audit.json"
```

The equivalent CLI is `python -m jepa_ids audit-reference --manifest references/cic-ids2017-smoke.json --data /path/to/cic.csv --output /tmp/cic-audit.json --approve-real-data --approval-note "$JEPA_IDS_APPROVAL_NOTE"`. The command accepts only the pinned full or subset hash. It performs no fitting and starts no service.

## Data and evaluation protocol

### Synthetic default

`configs/smoke.json` uses seed 42, eight features, sequence length four, and 96/32/32 train/validation/test sequences. `configs/comparison.json` adds 32 calibration sequences and five local arms. `configs/p0-controls.json` uses 96/32/32/32 train/validation/calibration/test sequences, six synthetic capture groups, three grouped development fixtures, and seeds 42/43/44. `configs/event-controls.json` uses the same split sizes and seeds with single events, explicit event/campaign metadata, and six event-compatible controls. Data generation is deterministic. These exercise software only; they are not IDS evidence.

### Reference smoke

The 256-row subset uses 50 features and sequence length four. Source-file holdouts are:

- Train: Monday and Tuesday; 96 raw rows, capped at 48 sequences.
- Validation: Wednesday; 96 raw rows, capped at 48 sequences.
- Test: Friday port-scan period; 64 raw rows, capped at 48 sequences.

Windows are contiguous in original row order within each `source_file`, and the final row is the target. They can cross label boundaries and are **not validated temporal sequences**. Source periods are a proxy holdout, not a timestamp-validated temporal split. Training contains benign and `ssh_brute`; validation contains benign, `http_flood`, and `slow_dos`; test contains benign and `port_scan`.

The loader now records exact vector quality and context-label audits before and after capping. `mixed` windows preserve transitions. `binary_homogeneous` and `family_homogeneous` remove transitions and can make context labels perfectly predictive, so they carry an ongoing-classification/onset warning and are not default fixes. Research quality mode blocks duplicates, cross-split overlap, conflicting labels, and unverified timestamp ordering before fitting. The legacy reference smoke file explicitly uses smoke mode and remains non-research evidence.

Subset selection is label-stratified for software coverage, not representative benchmark sampling. The selected subset contains zero non-finite and zero invalid numeric values, so the legacy reference smoke does not exercise non-finite cleaning. When such values occur, the loader counts them and fits median imputation and mean/std scaling on training rows only, then clips transformed values to `[-10, 10]`.

### Thresholding and metrics

Thresholds maximize recall subject to `target_fpr` and `min_validation_recall` on the configured training, validation, or calibration split, then apply unchanged to test data. If the selection split has so few benign rows that one false alert is already above `target_fpr`, the target means "no false alert at all"; `metrics.json`, `comparison.md` and `evaluate` then carry a warning with both numbers. Training selection is available only through an explicit per-arm override for the designated threshold-only control; other arms reject that override. New configs default to a 0.05 recall floor; explicit legacy smoke exceptions use 0.0 to keep weak arms visible. Missing calibration data or an infeasible strict operating point fails before test evaluation. The `0.05` FPR value is a smoke configuration, not a pre-registered operational false-alert budget. Selection-split FPR does not guarantee test FPR under shift.

Metrics include overall and per-family confusion matrices, accuracy, precision, recall, FPR, F1, PR-AUC as average precision, ROC-AUC, Brier score, expected calibration error, false positives per 10,000 benign flows, Wilson intervals, inference latency, and throughput. Operational rates use the saved evaluation prior and are not forecasts. Wilson intervals assume row independence; overlapping windows and grouped captures require group-aware intervals. Timings are single local passes, not production benchmarks. One-seed normal confidence intervals are null with a reason.

For window runs, `false_alerts_per_day` and `detection_delay_seconds` remain `null` with reasons because the data lacks the necessary timestamps and observation window. Event runs additionally report synthetic campaign-delay differences but keep `event_to_alert_latency_seconds` null: offline scoring cannot measure streaming inference or alert delivery. Do not invent operational values. Cloud cost is `null` with a local-only reason; training seconds, total and trainable parameter counts, device, and software versions are recorded.

## CLI and evidence layout

| Command | Purpose |
| --- | --- |
| `hardware` | Report Python, PyTorch, platform, and device availability/selection. |
| `check` | Validate effective config, hardware, data, and splits without training. |
| `audit-reference` | Audit reference vectors, labels, priors, and split overlap without training. |
| `download-reference` | Download the pinned HTTPS source and verify its full-file hash and bytes. |
| `prepare-reference` | Reproduce and verify the deterministic subset. |
| `train` | Train configured arms and write a new run directory. |
| `evaluate` | Check that the files of a run agree with each other. |
| `compare` | Verify existing runs and write a descriptive inventory; different data hashes are not a controlled benchmark. |

Each run directory contains:

```text
config.json
data-audit.json
split-manifest.json
preprocessing.json
grouped-folds.json  # only when controls.grouped_folds is nonzero
checkpoints/<arm>-seed<seed>.json
predictions.csv
metrics.json
comparison.md
run-manifest.json
```

The manifest hashes every other run file. It also records the code commit/dirty state, effective config, data and split hashes, seeds, split counts, hardware, software, resource usage, approval note, and claim level. `evaluate` checks safe relative paths, hashes and byte counts, saved config/split consistency, data-quality and window-context counts, checkpoint hashes and per-arm threshold splits, grouped-fold overlap records when configured, checkpoint/control/diagnostic consistency, and overall/per-family metrics recomputed from saved predictions. For event runs it also checks event-schema hashes and recomputes campaign metrics from saved event metadata and scores. Representation-enabled runs additionally require a matching `shift-audit.json`; `representation-audit --check` independently reloads checkpoints on CPU and recomputes clean/perturbed predictions, family metrics, and embedding drift. It remains compatible with the original evidence format and does not independently retrain the model.

`evaluate` is a consistency check. It compares the saved rows with the split manifest (number, order, row ids, labels, event columns, and how often each family and source occurs), and the arms and seeds with the config. For synthetic runs it also makes the data again from the config, compares families and sources row by row, runs every saved checkpoint and compares the scores (limit 5e-7, the same as in the representation audit).

`evaluate` says `PARTIAL`, not `PASS`, and names the reason if the scores weren't made again; `compare` names such runs above its table. That is so for `reference-smoke`, whose data isn't in the repository, and for runs made on a GPU, for which no limit has been measured. The exit code is 0 in both cases.

**Not protected:** everything `evaluate` compares lies in the run's own folder or is made from it. Somebody who can change the whole folder can train another model and make all files agree again. In a `PARTIAL` run better scores are enough, and the folder itself says whether it is one: a run that used to be `PASS` and is now `PARTIAL` needs a look. A test fixes which committed run may be. What lies outside the folder is Git's history: `git log -p -- evidence/<run>` shows every change since the run was committed, as long as you compare with a copy the editor couldn't rewrite. `tests/test_representation_controls.py` also holds the hash of one file, the manifest of the representation audit.

`references/run-manifests.sha256` holds the hash of every committed run manifest outside the run folders. A test compares them: a changed manifest, a run without a pin and a pin without a run are red. Whoever can change the repository can change both in one commit, but then both show in the diff. `evaluate` itself doesn't read this file. After adding a run on purpose, write the file anew from the repository root:

```bash
find evidence -name run-manifest.json | sort | xargs shasum -a 256 > references/run-manifests.sha256
```

To compare separate synthetic and reference runs without treating them as scientifically comparable:

```bash
"$PY" -m jepa_ids compare \
  --runs "${TMPDIR:-/tmp}/jepa-ids-smoke-output" "$REFERENCE_OUTPUT" \
  --output "$WORK/cross-run-inventory.md"
```

Committed measured runs (summarized in `evidence/README.md`) can be verified without the source CSV:

```bash
"$PY" -m jepa_ids evaluate --run-dir evidence/synthetic-smoke
"$PY" -m jepa_ids evaluate --run-dir evidence/synthetic-comparison
"$PY" -m jepa_ids evaluate --run-dir evidence/reference-smoke
"$PY" -m jepa_ids evaluate --run-dir evidence/p0-controls
"$PY" -m jepa_ids evaluate --run-dir evidence/event-controls
"$PY" -m jepa_ids compare --runs evidence/synthetic-smoke evidence/synthetic-comparison evidence/reference-smoke evidence/p0-controls evidence/event-controls --output "${TMPDIR:-/tmp}/jepa-ids-evidence-comparison.md"
```

## Rivet release planning, not publication

The scope `v0.2.0-event-p1` is a planning label for the Event-P1 artifacts and already verified P0 work. It is **not** a Git tag, package release, or approval to cut a release. Inspect it with:

```bash
"$RIVET" release list
"$RIVET" release status v0.2.0-event-p1
"$RIVET" release notes v0.2.0-event-p1
```

`release status` is expected to exit nonzero while draft EXP-005, the Mac handoff, and other open gates remain in scope. `release notes` generates the note but also exits nonzero while artifacts are withheld. Capture both results explicitly in automation; do not hide them with `|| true`. Only evidence-backed artifacts are marked implemented/verified. No `rivet release` subcommand used here publishes a tag or release.

## Approval-only external work

[The MAWIFlow plan](mawiflow-approval-plan.md) is metadata-first and reconciles rights, exact hashes, label semantics, feature roles, capture/entity groups, and split manifests before any small processed-sample approval. It does not approve the approximately 6.5 TB raw corpus. [The external-baseline plan](external-baselines-approval-plan.md) records dependency, checkpoint-license, memory, and cost gates for Random Forest, XGBoost, TabICL, TabPFN, LeJEPA, and larger benchmarks. Neither plan authorizes downloads, installs, API calls, external training, or paid work.

## Evidence boundaries and next research step

Preserve negative and inconclusive smoke results. Do not tune model or threshold choices using test results. Do not convert the simplified temporal arm into a claim of JEPA superiority, and do not compare synthetic and reference metrics as if their data hashes were identical.

The smoke prototype does not complete `EXP-001` or `EXP-002`. See `docs/improvement-plan.md` for the implemented phase-2 safeguards and deferred gates. Before any frozen research experiment, approve representative data and labels, repair duplicates and split overlap, implement verified temporal/entity/attack-family holdouts, pre-register capacity- and compute-matched baselines and grouped repeated splits, review the judge, and freeze the exact configs and evidence plan through the Rivet workflow. Any expanded dataset, final research experiment, deployment, or live response requires new explicit approval.
