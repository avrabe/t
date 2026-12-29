# Rust runtime, Rivet YAML, dependency, and golden-parity contract

Status: **draft for review; no implementation or dependency approval**. Base: `404ac7d124086e2762376a1f407eb7ee89736e3d` on `vibe/jepa-ids-tests-8d42d3`. This is the next contract under `REQ-026`, `FEAT-028`, and `VER-022` in the [integrated plan](integrated-runtime-research-plan.md).

The merged base passed 47 tests, all committed evidence checks, Rivet validation with 0 warnings and 0 gaps, 27/27 requirement V-closure, and 28/28 test traceability. `main` remains at `7510c2fc2a138c10d04ec7350f4481c2f49e2145`; this contract does not merge the integrated branch into `main`.

## 1. Decisions requested before implementation

| Decision | Current evidence | Proposal and gate |
| --- | --- | --- |
| Crate location | The repository currently has Python packaging but no Rust workspace | Use one root Cargo workspace with the target package `jepa-ids-replay` under `crates/jepa-ids-replay/`; a separate offline Rust exporter requires its own approval and is never installed on target devices |
| Rust toolchain | Cloud has `rustc`/`cargo` 1.101.0; current Zwinger CI pins 1.99.1; Pi and Mac toolchains are not inventoried | Propose 1.99.1 initially to match Zwinger, but require a fleet inventory and explicit pin approval. Local 1.101.0 is evidence of availability, not acceptance of a different fleet toolchain |
| Project license | No root `LICENSE` or copying file exists at this base | Do not assign a crate license yet. Confirm project licensing before publishing or releasing a binary |
| Serialization | The user requested PulseEngine Rivet YAML rather than new JSON work | Use `rivet-yaml` for every new runtime bundle, approval, score, alert, manifest, and CLI result. Existing JSON evidence is offline exporter input only; approved CSV flow input remains unchanged |
| `rivet-yaml` version | JEPA pins Rivet 0.44.1 at commit `0ab5ee10ecdd3a6b9e92f1116a984f65e9c7cb7d`; Zwinger locks `rivet-yaml` 0.43.3 at `3422f42e8461b17ec08dcfb6be215535cc9ede38` | Propose git tag `v0.44.1` to match JEPA. Record the intentional version difference or align Zwinger through a separate reviewed change; never claim both currently use the same parser |
| Runtime dependencies | No Rust dependencies are installed or approved | Approve exact versions, git commits, source hashes, licenses, transitive dependencies, and `Cargo.lock` before the first build |
| Reference numerical stack | PR #8 CI run `52561326318` failed four representation-audit metric comparisons after 47 tests passed; local checks passed with the same Python 3.12.16, NumPy 2.6.0, and Torch 2.16.0+cpu version strings | Keep this as an open portability gate. Isolate CPU/BLAS/build-flag differences and record actual deltas before changing any contract; do not weaken the audit or assume equal version strings imply equal numerics |
| Numerical parity | Python and Rust can accumulate float32 operations differently | Approve the golden-fixture and tolerance-freezing protocol below; never choose a tolerance only to make a failure disappear |

No `Cargo.toml`, crate source, toolchain installation, package download, or target binary is created by this contract.

## 2. Runtime boundary

The target package contains a library and a `jepa-ids-replay` binary for offline scoring only. It shall not contain Python bindings, a Python launcher, PyTorch, NumPy, ONNX Runtime, a network client, packet capture, a listener, training, an optimizer, checkpoint writing, automatic labels, or online learning.

It shall also contain **no JSON serializer, JSONL output, `serde_json` runtime dependency, or call to `rivet_yaml::json`**. Dependency review shall confirm that `serde_json` is absent from the normal runtime dependency tree; a dev-dependency inside `rivet-yaml` is not a reason to permit JSON in this runtime.

The initial implementation supports only:

1. approved input and model-bundle verification;
2. median imputation, training-fitted mean/std scaling, and clipping to `[-10, 10]`;
3. Linear → ReLU → Linear encoding;
4. mean over the temporal dimension;
5. a linear detector and sigmoid;
6. comparison with the frozen threshold;
7. local Rivet YAML scores, alerts, and a replay manifest.

Every additional arm or operator requires a new supported-operator register and golden-parity review. Training-only predictor and target-encoder tensors are not deployed for detection replay.

## 3. Minimal dependency proposal

Exact versions remain **TBD** until dependency review. The proposal avoids an ML framework and uses explicit `Vec<f32>` inference.

| Crate | Proposed use | Required review |
| --- | --- | --- |
| `serde` | Typed bundle, approval, score, alert, and manifest records | Exact version/features, license, transitive dependencies, and `deny_unknown_fields` on every runtime record |
| `rivet-yaml` | Rivet YAML parsing and emission through `from_str`/`to_string` | Proposed git tag `v0.44.1`, commit `0ab5ee10ecdd3a6b9e92f1116a984f65e9c7cb7d`; crate is not on crates.io. Review Apache-2.0 workspace terms and `indexmap`, `itoa`, `ryu`, and `rowan` transitive pins |
| `sha2` | SHA-256 for bundles, inputs, approvals, binaries, and outputs | Exact version, license, and known-answer tests |
| `csv` | Approved flow CSV input | Exact version, flexible-record policy, duplicate-header behavior, and resource limits |
| `clap` | `--help`, `--version`/`-V`, typed arguments, and usage exit 2 | Exact version/features and CLI-conformance tests |
| `tempfile` | Development-only temporary directories | Dev-dependency only; exact version and license |
| `proptest` | Development-only parser, shape, and preprocessing properties | Dev-dependency only; exact version and license |

No networking crate, async runtime, TLS stack, ML tensor framework, Python interoperability crate, or JSON serialization crate is proposed. `cargo-mutants`, Kani, Verus, Stateright, spar, SBOM, signing, and provenance tools are separate later approvals, not runtime dependencies.

## 4. Rivet YAML artifact contract

New runtime artifacts are:

- `model-bundle.yaml`;
- `replay-approval.yaml`;
- `scores.yaml`;
- `alerts.yaml`;
- `replay-manifest.yaml`.

Each file contains exactly one YAML document. Score and alert files use a top-level mapping with `format`, `replay_id`, and a `records` sequence; they are not JSONL and not multi-document YAML streams. The manifest and bundle are single mappings.

Required parser and schema rules:

- Use typed records with `deny_unknown_fields`; parser acceptance alone does not define the application schema.
- Duplicate mapping keys are errors. Tags, complex keys, and multi-document streams are refused. Merge keys and anchor/alias use are prohibited by the application schema unless separately reviewed.
- YAML 1.2 scalar behavior is explicit: `yes`, `no`, `on`, and `off` remain strings. Typed fields shall reject unintended scalar coercion, and nullable text shall use an explicit optional type rather than guessing null semantics.
- Application byte, record, depth, and alias limits shall be smaller than or independent of parser expansion caps; parser caps are not a substitute for application resource limits.
- The runtime shall not call `rivet_yaml::json` and shall not emit JSON through another dependency.

Emitter tests shall cover semantic round trips, deterministic bytes with the same crate version, mapping/sequence order, float formatting, and parser-version recording. Byte identity across different `rivet-yaml` versions is not assumed; exact file hashes always identify the emitted bytes.

`rivet-yaml` reads and emits a whole document. Initial fixtures shall remain small and have explicit memory limits. Larger real-data replay requires a reviewed chunking or streaming format; this contract does not claim streaming operation.

## 5. Offline model-bundle join

Existing evidence remains JSON at rest. A separate offline Rust exporter may read those source artifacts through `rivet-yaml`’s flow-style parser only after compatibility tests; it shall emit `model-bundle.yaml`. The target runtime reads only that YAML bundle, never the source evidence directory.

Using Rivet 0.44.1, semantic round-trip checks succeeded for `preprocessing.json` and `checkpoints/temporal_hybrid-seed42.json`. This is exporter compatibility evidence, not a runtime JSON feature.

A checkpoint alone is insufficient. The offline exporter shall join and verify:

- `run-manifest.json` for run ID, code commit, config/data/split hashes, and artifact inventory;
- `config.json` for model dimensions, feature count, sequence length, and arm configuration;
- `preprocessing.json` for median, mean, scale, nonfinite policy, and clipping;
- the selected checkpoint for feature names and tensor dtype/shape/values;
- the matching `metrics.json` record for the actual frozen threshold and selection split;
- source evidence hashes before exporting anything.

For example, `temporal_hybrid` seed 42 has checkpoint SHA-256 `529433416544c7c96264ebd69c65fd21a11b461ab336543bbcaf0bdff233b3dc` and threshold `0.564507246017456` from its calibration record. The checkpoint itself records only `threshold_selection: "calibration"`; an exporter must not invent or recompute the threshold.

The YAML bundle uses format `jepa-ids-model-bundle-v1` and contains format/architecture/dtype versions, source hashes, ordered features, sequence length, preprocessing, inference-only tensors, frozen operating point, claim level, and limitations. The approval pins the exact bundle file’s SHA-256; semantic canonicalization is not a substitute for file identity.

### Initial tensor allowlist

Permit only `encoder.0.weight`, `encoder.0.bias`, `encoder.2.weight`, `encoder.2.bias`, `detector.weight`, and `detector.bias`. Exclude `predictor.*` and `target_encoder.*`. PyTorch `nn.Linear` stores weight as `[out_features, in_features]`; Rust shall compute `output = input × weightᵀ + bias` with shape checks before every operation.

## 6. Numeric contract

1. Parse preprocessing median/mean/scale as float64 and perform imputation, scaling, and clipping in float64, matching NumPy.
2. Cast transformed input to float32 before inference.
3. Parse model tensors as float32 and perform encoder/detector operations in float32 with documented accumulation order and build/target flags.
4. Apply sigmoid to the float32 logit, then convert the score to float64 for recording and comparison.
5. Compare float64 score with the float64 frozen threshold using `score >= threshold`; do not cast the threshold to float32.
6. Reject nonfinite tensors, invalid transformed values, shape mismatches, and nonfinite scores before writing alerts.

Repeated execution of the same binary, bundle, input, and approval on one device shall produce identical `scores.yaml` and `alerts.yaml` files and the same deterministic replay ID. A manifest may contain wall-clock time, so deterministic comparison does not assume the entire manifest is byte-identical.

Python↔Rust comparisons report maximum absolute score drift, per-row deltas, and every changed discrete decision. Any tolerance for later sealed evaluation shall be justified and frozen before that evaluation. PR #8 CI run `52561326318` remains an open example: equal Python/NumPy/Torch version strings did not prevent four metric mismatches, so the execution environment and actual deltas must be investigated rather than guessed.

## 7. Input and approval contract

Define `jepa-ids-replay-approval-v1` in `replay-approval.yaml` with data class, claim level, reviewer, approval note, retention/deletion terms, exact input and bundle SHA-256 values, byte count, CSV schema version, ordered features, sequence/window rule, allowed metadata, and source/split hashes where applicable.

Approved CSV flow input remains unchanged. Synthetic software fixtures may use `approval_required: false` only with explicit synthetic data class and software-smoke claim. Real input always requires explicit approval and exact hashes. Missing approval, changed files, unknown features, duplicate mapping keys, excessive input size, or unsupported window rules fail before model execution.

PCAP is rejected by format and file-signature checks even if renamed. No payload, credential, cookie, raw IP/MAC identifier, or content field enters the alert schema.

## 8. Output and failure contract

Successful replay creates a new directory containing `scores.yaml` for every scored unit, `alerts.yaml` for threshold crossings only, and `replay-manifest.yaml` with binary/bundle/input/approval/output hashes, counts, versions, hardware, timing, and claim level.

Formats are `jepa-ids-score-set-v1`, `jepa-ids-alert-set-v1`, and `jepa-ids-replay-manifest-v1`. The deterministic replay ID derives from binary, bundle, input, and approval hashes; timestamps are excluded.

Output creation uses a verified parent, rejects `..` and symlink escapes, and uses create-new/no-overwrite semantics with restrictive permissions. No score or alert is emitted after a refused input.

Proposed CLI behavior:

- `--help` and `--version`/`-V`: exit 0;
- unknown arguments or malformed usage: exit 2;
- approval/hash/schema/safety refusal: exit 78 with structured Rivet YAML stderr and no scoring;
- unexpected I/O or internal failure: nonzero with a distinct error record;
- `--format yaml`: structured result output.

The generic PulseEngine CLI guidance names `--format json`; the user’s Rivet-YAML-only requirement intentionally proposes `--format yaml` instead. This convention exception requires explicit review rather than silently claiming conformance. Zwinger’s exit 78 is distinguished through its confinement event and replay ID, not exit status alone.

## 9. Golden-parity and falsification plan

Offline golden fixtures record raw sequences, bundle hash, expected Python scores/decisions, source hashes, and Python/PyTorch versions. They are software evidence, not operational IDS evidence or a sealed research holdout.

Required test layers:

1. **Unit:** tensor shapes, Linear transpose semantics, ReLU, temporal mean, sigmoid, threshold equality, preprocessing, and nonfinite handling.
2. **Rivet YAML:** duplicate keys, unknown fields, scalar typing, tags, complex keys, merge keys, aliases, multi-document refusal, semantic round trips, deterministic emission, and resource limits.
3. **Dependency shape:** `cargo tree` confirms no normal-runtime `serde_json` or networking dependency and no call to `rivet_yaml::json`.
4. **Golden parity:** Python↔Rust score deltas and identical discrete decisions on development fixtures, with every difference reported.
5. **Fail closed:** wrong hashes, missing approval, duplicate features/keys, malformed CSV/YAML, unsupported operators, PCAP, unsafe paths, and overwrite attempts.
6. **No learning/network:** source/dependency review plus confined execution.
7. **Planted bugs:** wrong file hashed, feature order swapped, mean/scale swapped, clipping removed, weight not transposed, temporal mean replaced by last step, ReLU removed, threshold changed from `>=` to `>`, refusal emitting alerts, JSON output introduced, or manifest omission. Every planted bug must fail an oracle; empty test/mutant runs fail.
8. **Zwinger and devices:** direct Rust binary execution with `network.mode: none`, read-only YAML bundle/input, write-only new output, no Python grants, event/replay-ID correlation, and separate exact-base Pi/Mac/Linux evidence.

## 10. Implementation acceptance gate

Implementation may start only after section 1 decisions are approved. The first implementation PR is acceptable only when:

- toolchain and `Cargo.lock` are pinned and dependency/license review is complete;
- the offline exporter verifies every source hash, emits Rivet YAML only, and excludes training-only tensors;
- all YAML, golden, fail-closed, output-safety, dependency-shape, and planted-bug tests pass;
- no Python, JSON serialization, or network path exists in the target runtime;
- the reference numerical portability failure is either fixed with evidence or explicitly accepted by the human without weakening gates;
- standalone synthetic replay succeeds before any Zwinger or device claim;
- all evidence retains its software-smoke claim and existing research gates remain unchanged.

Until then, the runtime and Zwinger adapter remain unimplemented and no device, MPS, real-data, deployment, or learning claim is made.
