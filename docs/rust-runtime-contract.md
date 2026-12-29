# Rust runtime, dependency, and golden-parity contract

Status: **draft for review; no implementation or dependency approval**. Base: `404ac7d124086e2762376a1f407eb7ee89736e3d` on `vibe/jepa-ids-tests-8d42d3`. This is the next contract under `REQ-026`, `FEAT-028`, and `VER-022` in the [integrated plan](integrated-runtime-research-plan.md).

The merged base passed 47 tests, all committed evidence checks, Rivet validation with 0 warnings and 0 gaps, 27/27 requirement V-closure, and 28/28 test traceability. `main` remains at `7510c2fc2a138c10d04ec7350f4481c2f49e2145`; this contract does not merge the integrated branch into `main`.

## 1. Decisions requested before implementation

| Decision | Current evidence | Proposal and gate |
| --- | --- | --- |
| Crate location | The repository currently has Python packaging but no Rust workspace | Use one root Cargo workspace with one library/binary package named `jepa-ids-replay`; keep offline exporters under `tools/` and target runtime under `crates/jepa-ids-replay/` |
| Rust toolchain | Cloud has `rustc`/`cargo` 1.101.0; current Zwinger CI pins 1.99.1; Pi and Mac toolchains are not inventoried | Propose 1.99.1 initially to match Zwinger, but require a fleet inventory and explicit pin approval. Local 1.101.0 is evidence of availability, not acceptance of a different fleet toolchain |
| Project license | No root `LICENSE` or copying file exists at this base | Do not assign a crate license yet. Confirm the project’s licensing and add the appropriate license text before publishing or releasing a binary |
| Runtime dependencies | No Rust dependencies are installed or approved | Approve exact versions, source hashes, licenses, transitive dependencies, and `Cargo.lock` before the first build |
| Bundle format | Existing checkpoints, preprocessing, metrics, and manifests are separate JSON artifacts | Approve `jepa-ids-model-bundle-v1` and the offline join/verification rules below before writing an exporter |
| Numerical parity | Python and Rust can accumulate float32 operations differently | Approve the golden-fixture and tolerance-freezing protocol below; never choose a tolerance only to make a failure disappear |

No `Cargo.toml`, crate source, toolchain installation, package download, or target binary is created by this contract.

## 2. Runtime boundary

The target package contains a library and a `jepa-ids-replay` binary for offline scoring only. It shall not contain Python bindings, a Python launcher, PyTorch, NumPy, ONNX Runtime, a network client, packet capture, a listener, training, an optimizer, checkpoint writing, automatic labels, or online learning.

The initial implementation supports only:

1. approved input and model-bundle verification;
2. median imputation, training-fitted mean/std scaling, and clipping to `[-10, 10]`;
3. Linear → ReLU → Linear encoding;
4. mean over the temporal dimension;
5. a linear detector and sigmoid;
6. comparison with the frozen threshold;
7. local scores, alerts, and a replay manifest.

Every additional arm or operator requires a new supported-operator register and golden-parity review. Training-only predictor and target-encoder tensors are not deployed for detection replay.

## 3. Minimal dependency proposal

Exact versions remain **TBD** until the dependency review. The proposal deliberately avoids an ML framework and uses explicit `Vec<f32>` inference.

| Crate | Proposed use | Required review |
| --- | --- | --- |
| `serde` | Typed model-bundle, approval, score, alert, and manifest records | Exact version/features, license, and transitive dependencies |
| `serde_json` | JSON parsing and JSONL output | Exact version plus duplicate-key and unknown-field behavior; default parsing must not silently accept security-relevant duplicates |
| `sha2` | SHA-256 for bundles, inputs, approvals, binaries, and outputs | Exact version, license, and known-answer tests |
| `csv` | Approved flow CSV input | Exact version, flexible-record policy, duplicate-header behavior, and resource limits |
| `clap` | `--help`, `--version`/`-V`, typed arguments, and usage exit 2 | Exact version/features and CLI-conformance tests |
| `tempfile` | Development-only temporary directories | Dev-dependency only; exact version and license |
| `proptest` | Development-only parser, shape, and preprocessing properties | Dev-dependency only; exact version and license |

No networking crate, async runtime, TLS stack, ML tensor framework, or Python interoperability crate is proposed. `cargo-mutants`, Kani, Verus, Stateright, spar, SBOM, signing, and provenance tools are separate later approvals, not runtime dependencies.

## 4. Offline model-bundle join

A checkpoint alone is insufficient. The offline exporter shall join and verify:

- `run-manifest.json` for run ID, code commit, config/data/split hashes, and artifact inventory;
- `config.json` for model dimensions, feature count, sequence length, and arm configuration;
- `preprocessing.json` for median, mean, scale, nonfinite policy, and clipping;
- the selected checkpoint for feature names and tensor dtype/shape/values;
- the matching `metrics.json` record for the actual frozen threshold and selection split;
- the source evidence hashes before exporting anything.

For example, `temporal_hybrid` seed 42 in the current representation evidence has checkpoint SHA-256 `529433416544c7c96264ebd69c65fd21a11b461ab336543bbcaf0bdff233b3dc` and threshold `0.564507246017456` from its calibration record. The checkpoint itself records only `threshold_selection: "calibration"`; an exporter must not invent or recompute the threshold.

The bundle shall use format `jepa-ids-model-bundle-v1` and contain:

- format, architecture, and dtype versions;
- source run ID, code commit, config/data/split/checkpoint hashes, and source-artifact hashes;
- ordered feature names and sequence length;
- preprocessing values and policies;
- only required inference tensors with explicit names, shapes, dtypes, and values;
- frozen threshold, selection split, target FPR, and minimum recall;
- claim level and limitations.

The approval manifest pins the exact bundle file’s SHA-256. Hashing covers exact bytes; semantic JSON canonicalization is not a substitute for file identity.

### Initial tensor allowlist

For the temporal detection path, permit only:

- `encoder.0.weight`, `encoder.0.bias`;
- `encoder.2.weight`, `encoder.2.bias`;
- `detector.weight`, `detector.bias`.

Exclude `predictor.*` and `target_encoder.*` from the detection bundle. PyTorch `nn.Linear` stores weight as `[out_features, in_features]`; Rust shall compute `output = input × weightᵀ + bias`, with shape checks before every operation.

## 5. Numeric contract

1. Parse preprocessing median/mean/scale as float64 and perform imputation, scaling, and clipping in float64, matching the current NumPy path.
2. Cast the transformed input to float32 before inference.
3. Parse model tensors as float32 and perform encoder/detector operations in float32 with a documented accumulation order and recorded build/target flags.
4. Apply sigmoid to the float32 logit, then convert the resulting score to float64 for recording and comparison.
5. Compare the float64 score with the float64 frozen threshold using `score >= threshold`; do not cast the threshold to float32.
6. Reject nonfinite inputs after the documented policy, nonfinite tensors, shape mismatches, and nonfinite scores before writing alerts.

Repeated execution of the same binary, bundle, input, and approval on one device shall produce identical score and alert files. A manifest may additionally contain wall-clock time, so deterministic comparison covers `scores.jsonl`, `alerts.jsonl`, and the deterministic replay ID rather than assuming the entire manifest is byte-identical.

Python↔Rust comparisons shall report maximum absolute score drift, per-row deltas, and every changed discrete decision. Development fixtures may be used to diagnose accumulation differences; any numerical tolerance for later sealed evaluation shall be justified and frozen before that evaluation, never tuned on its results.

## 6. Input and approval contract

Define `jepa-ids-replay-approval-v1` with:

- data class (`synthetic` or `real`), claim level, reviewer, approval note, and retention/deletion terms;
- exact input SHA-256 and byte count;
- exact model-bundle SHA-256;
- CSV schema version, ordered feature names, sequence/window rule, and allowed metadata fields;
- source and split manifest hashes where applicable.

Synthetic software fixtures may use `approval_required: false` only when their data class and software-smoke claim are explicit. Real input always requires explicit approval and exact hashes. Missing approval, a changed file, an unknown feature, duplicate security-relevant JSON keys, excessive input size, or an unsupported window rule fails before model execution.

PCAP is rejected by format and by file-signature checks even if renamed. No payload, credential, cookie, raw IP/MAC identifier, or content field is accepted into the alert schema.

## 7. Output and failure contract

Successful replay creates a new directory containing:

- `scores.jsonl` for every scored unit;
- `alerts.jsonl` for threshold crossings only;
- `replay-manifest.json` with binary/bundle/input/approval/output hashes, counts, versions, hardware, timing, and claim level.

Records use `jepa-ids-score-v1`, `jepa-ids-alert-v1`, and `jepa-ids-replay-manifest-v1`. The deterministic replay ID derives from the binary, bundle, input, and approval hashes; timestamps are excluded from that ID.

Output creation uses a verified parent, rejects `..` and symlink escapes, and uses create-new/no-overwrite semantics. Files are restrictive-permission local files. No alert is emitted after a refused input.

Proposed CLI behavior follows PulseEngine conventions:

- `--help` and `--version`/`-V`: exit 0;
- unknown arguments or malformed CLI usage: exit 2;
- approval/hash/schema/safety refusal: exit 78 with structured stderr and no scoring;
- unexpected I/O or internal failure: nonzero with a distinct error record;
- `--format json`: structured result output.

Zwinger’s own exit 78 is distinguished through its confinement event and the replay ID, not through exit status alone.

## 8. Golden-parity and falsification plan

The first implementation shall produce offline golden fixtures from the deterministic synthetic source at the exact exporter commit. Each fixture records raw sequences, the bundle hash, expected Python scores/decisions, source hashes, and the Python/PyTorch versions. Fixtures are software evidence, not operational IDS evidence or a sealed research holdout.

Required test layers:

1. **Unit:** tensor shapes, Linear transpose semantics, ReLU, temporal mean, sigmoid, threshold equality, preprocessing, and nonfinite handling.
2. **Golden parity:** Python↔Rust score deltas and identical discrete decisions on development fixtures, with every difference reported.
3. **Fail closed:** wrong hashes, missing approval, duplicate features/keys, malformed CSV, unsupported operators, PCAP, unsafe paths, and output overwrite attempts.
4. **No-learning/no-network:** source/dependency review plus confined execution; the runtime has no training or network path.
5. **Planted bugs:** wrong file hashed, feature order swapped, mean/scale swapped, clipping removed, weight not transposed, temporal mean replaced by last step, ReLU removed, threshold changed from `>=` to `>`, refusal emitting alerts, and manifest omission. Every planted bug must fail an oracle; empty test/mutant runs fail.
6. **Zwinger:** direct Rust binary execution with `network.mode: none`, read-only bundle/input, write-only new output, no Python grants, and event/replay-ID correlation.
7. **Devices:** separate exact-base evidence for Raspberry Pi, Mac mini, MacBook, and approved Linux cloud; hosted CI is not a substitute for those machines.

## 9. Implementation acceptance gate

Implementation may start only after the decisions in section 1 are approved. The first implementation PR is acceptable only when:

- the toolchain and `Cargo.lock` are pinned and dependency/license review is complete;
- the bundle exporter verifies every source hash and excludes training-only tensors;
- all golden, fail-closed, output-safety, and planted-bug tests pass;
- no Python or network path exists in the target runtime;
- standalone synthetic replay succeeds before any Zwinger or device claim;
- all new evidence retains its software-smoke claim and existing research gates remain unchanged.

Until then, the runtime and Zwinger adapter remain unimplemented and no device, MPS, real-data, deployment, or learning claim is made.
