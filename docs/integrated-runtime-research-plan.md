# Integrated Rust runtime, Zwinger, device, and research approval plan

Snapshot: **2026-12-29 15:49 UTC**. Status: **proposed only**. This document integrates the requested runtime, device, dataset, baseline, pattern-generation, Apple Silicon, and verification work. It does not implement a runtime, approve data or dependencies, freeze an experiment, merge PR #6, or authorize deployment.

## 1. Governing boundaries

- The target runtime on the Raspberry Pi, Mac mini, MacBook, and Linux cloud hosts shall be **Rust-only**. Python, a virtualenv, NumPy, and PyTorch shall not be installed or invoked in that runtime path.
- The current Python/PyTorch prototype remains an offline research and training tool. Any future exporter runs offline and produces a versioned model bundle; it is not part of target runtime.
- Replay is a human-triggered offline batch over synthetic or separately approved files. It writes local scores, alerts, and evidence only.
- “Run, record, learn” means replay → local recording → human review → a separately approved offline experiment. It does not mean live capture, continuous recording, automatic labels, online retraining, or automatic model promotion.
- No public service, tunnel, broad listener, packet capture, live-network response, managed or paid workload, external dataset, checkpoint, dependency, expanded training, or deployment is approved by this plan.
- EXP-001 remains the prerequisite for EXP-002. Final test data shall not tune models, features, thresholds, generators, or alert budgets. Negative, degenerate, and inconclusive results remain evidence.
- PR #1 and PR #6 are not modified by this planning change. Issues #4 and #5 and their exact-base handoffs remain separate.

## 2. Integrated workstreams and dependency order

| Order | Workstream | Permitted next artifact | Blocking dependency |
| --- | --- | --- | --- |
| 0 | Preserve Apple Silicon and PR #6 gates | Numeric mismatch diagnostic and review memo on a separate exact-base branch | No tolerance change, MPS run, issue #4/#5 work, or PR #6 merge without the required evidence and human decision |
| 1 | Rust runtime contract | [Rust runtime/dependency and golden-parity contract](rust-runtime-contract.md), drafted at `404ac7d`; no implementation | Human review of Rust crates, licenses, toolchain, project license, and bundle format |
| 2 | Standalone Rust replay | `jepa-ids-replay` binary and synthetic golden fixtures | Order 1 approved; no Python on the target path |
| 3 | Zwinger adapter | Generic offline-replay profiles, profile tests, and integration runbook | Order 2 passes standalone; Zwinger profile and binary remain outside write grants |
| 4 | Device validation | Raspberry Pi, Mac mini, MacBook, and approved Linux cloud evidence packages | Order 3 passes on Linux; each device has an exact-base handoff |
| 5 | Dataset approvals | Metadata-only cards for NF3-UNSW-NB15, GeNIS, then MAWIFlow | Rights, hash, label, exporter, feature-role, timestamp, and split review; no payload download implied |
| 6 | External baselines | Pinned Random Forest/XGBoost proposal, then optional TabICL inference-only spike | The existing external-baseline approval plan and separate dependency/checkpoint/data approvals |
| 7 | Offline pattern lab | Draft EXP-006, rule-based generator validity tests, and synthetic software fixtures | No research claim or reference training until the EXP-001 data/label/split protocol is accepted; no live injection |
| 8 | Offline learning | Human-reviewed dataset and candidate-model experiment | Separate data/training approval, frozen comparison card, fixed alert budget, and rollback bundle |

Orders 5–7 are planning and metadata work only. Their order does not authorize payload access or training. Runtime work must not be used as a reason to bypass the research data protocol.

## 3. Rust-only runtime contract

### 3.1 Model bundle

An offline export produces a hashed `model-bundle.yaml` containing, serialized with PulseEngine `rivet-yaml` rather than JSON:

- bundle format and model architecture versions;
- feature names/order, sequence length, and event-metadata schema where applicable;
- frozen preprocessing parameters, nonfinite policy, and clipping rule;
- only inference-required tensors, excluding training-only predictor/target-encoder state unless a separate representation audit needs it;
- frozen threshold and its original validation/calibration source;
- source run ID, config/data/split/checkpoint hashes, code commit, claim level, and limitations.

The replay approval manifest pins the exact bundle SHA-256. A changed bundle requires a new approval and retention of the previous rollback bundle.

### 3.2 Supported initial inference

The first runtime supports only the reviewed temporal detection path: preprocessing, Linear → ReLU → Linear encoder, temporal mean, linear detector, sigmoid, and frozen-threshold comparison. The current checked-in path has no attention or Transformer inference. Every additional operator or arm requires an explicit support and parity review.

### 3.3 Runtime behavior

The Rust binary shall:

- verify input, approval, and model-bundle hashes before scoring;
- validate CSV schema, feature order, sequence construction, and permitted metadata;
- fail closed on malformed, unapproved, hash-mismatched, or unsupported input;
- reject PCAP until an exporter and dependencies are separately approved;
- create a new output directory and never overwrite prior evidence;
- write minimized `scores.yaml`, `alerts.yaml`, and `replay-manifest.yaml` files with restrictive permissions;
- record bundle/input/output hashes, software and hardware versions, counts, timing, and explicit claim level;
- contain no training, optimizer, checkpoint-write, network-client, capture, listener, response, or automatic-learning path.

Repeated execution of the same Rust binary on the same device shall be deterministic. Python↔Rust and cross-device comparisons shall report maximum score drift and every changed discrete decision rather than hiding differences behind a new tolerance.

## 4. Zwinger adapter contract

Zwinger remains a confinement layer, not the model runtime. The same standalone Rust binary runs with or without Zwinger; confined execution uses the direct binary path, never `python -m jepa_ids`.

The generic profile shall provide:

- `network.mode: none`, empty host allowances, no local binding, no loopback ports, and confined UNIX sockets;
- read-only access to the Rust binary, approved model bundle, input, approval manifest, and required system runtime files;
- write access only to a new replay-output directory and private session temporary storage;
- `noexec` on output and temporary trees;
- no Python, virtualenv, credential, SSH, cloud-credential, or keychain grants;
- profile, Zwinger binary, and event directory outside every session write grant.

`zwinger check --require` shall prove required read/write grants before execution. `zwinger run --join agent_session_id=REPLAY_ID` shall correlate the local confinement event with the replay manifest. The evidence records the profile SHA-256, confined/refused verdict, network mode, grant counts, and every “not enforced” item. Warte collection is not claimed until separately verified.

## 5. Device validation matrix

| Device | Initial runtime | Required evidence | Current blocker or limit |
| --- | --- | --- | --- |
| Raspberry Pi 5 | Linux aarch64 Rust binary, CPU only | Actual Pi kernel/version, Landlock ABI, Zwinger version/profile SHA, packaged-binary SHA, replay hashes, score drift, resource use, and event record | Hosted aarch64 CI is not Pi-kernel evidence; Zwinger `REQ-ZW-007` remains open until the real device passes |
| Mac mini M4, 16 GB | macOS arm64 Rust binary, CPU only | Exact base SHA, macOS/Rust/Zwinger versions, Seatbelt limitations, replay hashes, numerical comparison, memory/runtime, and event record | Seatbelt is a prototype and cannot be nested; Python MPS and the representation-audit mismatch remain separate blockers |
| MacBook M1, 32 GB | macOS arm64 Rust binary, CPU only | A separate exact-base handoff and the same evidence as the Mac mini; do not copy the Mac mini result | One Mac does not validate the other; larger memory does not close numerical or MPS gates |
| Approved Linux x86_64 cloud host | Linux x86_64 Rust binary, CPU only | Existing-host approval, kernel/Landlock data, binary/profile/input/output hashes, confined replay, and cost record | No new managed or paid workload; cgroup limits require a delegated scope or remain explicitly unmeasured |
| Optional Linux aarch64 cloud host | Linux aarch64 Rust binary, CPU only | Hosted-aarch64 CI and packaged-binary smoke evidence | Useful precheck only; not a substitute for the Raspberry Pi |

Each device run records checks not run and skips with reasons. A skip is never counted as a pass. Cross-device promotion requires the same schema and alert decisions plus reviewed numerical deltas; byte identity is expected only where the platform and stack support it.

## 6. Apple Silicon diagnostic and PR #6 hold

Two Apple Silicon machines reproduced five deterministic `representation-audit --check` mismatches at the reviewed content: supervised temporal seed 42 clean Brier score and expected calibration error, family `synthetic_attack_test` Brier score and expected calibration error, and family `benign` expected calibration error. Linux passes the identical audit.

The next diagnostic shall record actual/expected values, absolute and relative deltas, and maximum clean-score drift for all five mismatches. Simply increasing `evidence.py`’s numeric tolerance is insufficient because `representation.py` later requires exact artifact equality. After measurement, a separate reviewed change shall choose either:

1. an explicitly platform-pinned evidence/check contract; or
2. semantic cross-platform comparison with frozen, justified tolerances and intact tamper detection.

No tolerance shall be chosen merely to make the current failure disappear.

PR #6 remains unmerged at head `731aa89501c12a47d47ef13e0ef609efba5d46f4`. Its successful CI does not close the Mac audit issue, independent MPS evidence or explicit human risk acceptance, issue #4, or the human merge decision. Issues #4 and #5 retain their own exact-base and one-writer rules.

## 7. Dataset and external-baseline approvals

The existing [MAWIFlow approval plan](mawiflow-approval-plan.md) and [external-baseline approval plan](external-baselines-approval-plan.md) remain governing documents and are included in this integrated sequence rather than replaced.

### 7.1 Metadata-first dataset order

1. **NF3-UNSW-NB15** (`2503.04404`) for temporal experiments, subject to exact release, rights, hash, label, and timestamp audits. Session 2 may be proposed as a sealed cross-session holdout only after the metadata supports it.
2. **GeNIS** (`2511.08660` and `2612.17143`) for scenario-disjoint and multi-stage evaluation, subject to rights and feature-role review. Topology identifiers and exporter context fields shall not become predictors.
3. **MAWIFlow/MAWILab** (`2506.17041`) for later real temporal drift, governed by the existing MAWIFlow plan. The approximately 6.5 TB raw corpus remains out of scope; heuristic labels and version/protocol contradictions remain blockers.

Every dataset card records exporter family/version/commit/settings, exact payload hash and bytes, rights/citation terms, label semantics, duplicate/conflict counts, feature roles, capture/entity groups, verified time ordering, and split/final-holdout hashes. The timestamp-leakage audit (`2612.39747`) and extractor-fault audit (`2612.12931`) are required in addition to the current duplicate and timestamp-column checks. Cross-network work requires a common exporter; columns shall not be merged by name alone.

### 7.2 External baselines

Random Forest and XGBoost remain first only after exact package, transitive-dependency, source-hash, and license review. TabICL remains a small inference-only spike after code, dependency, checkpoint, memory, and data approval. TabPFN, LeJEPA/SIGReg, large pretraining, managed APIs, and full benchmark reproduction remain deferred under the existing plan. No package or checkpoint is installed or downloaded by this integrated plan.

## 8. Draft EXP-006 — offline generator-held-out pattern lab

EXP-006 remains draft. It proposes an **offline, rule-based, generator-held-out pattern lab**, not large LLM/diffusion generators and not packet-level injection into real or third-party networks.

- Patterns: bursts, periodic beacons, slow transitions, fan-out behavior, and multi-stage sequences represented as versioned behavior records.
- Test tiers: same generator/seen parameters; held-out parameter ranges; held-out generator family; independently approved real data.
- Validity gates: protocol/telemetry consistency, nonnegative and internally consistent counters, declared support or extrapolation, family plausibility, and duplicate/memorization analysis.
- Controls: benign-only, random perturbation, weighted replay, class weighting, random oversampling, threshold-only, quantile/trivial, supervised, value-only, random encoder, applicable JEPA arms, and validity-blind versus validity-constrained generation.
- Metrics: per-family recall at a frozen alert budget, PR-AUC, false positives per 10k benign flows, per-window FPR, calibration, and grouped uncertainty.
- Kill rules: memorization, generator artifacts, no information beyond prior/threshold shift, recall-only gains without PR-AUC improvement, cross-partition duplicates, validity failure, or any live-network injection.

The design draws on CAST (`2612.17030`) for inspectable behavior records, DiffuVader (`2612.01796`) for offline flow-validity gates, Adversarial Robustness Is Not Zero-Day Generalization (`2611.00713`) for separating perturbation robustness from unseen-family detection, and Prior Shift in Disguise (`2612.00810`, existing `REF-015`) for duplicate/prior/threshold controls. These papers justify tests, not a claim that generation improves our data.

## 9. Zwinger verification regime: analysis and adaptation

Zwinger’s assurance comes from layered, independent oracles and from proving that the oracles can fail. Copying its test count or tool names would not copy that assurance.

| Zwinger regime | Current JEPA-IDS regime | Planned adaptation here | Claim boundary |
| --- | --- | --- | --- |
| Pinned Rust toolchain, `Cargo.lock`, locked tests, warnings as errors | Python tests with pinned Rivet but broader dependency ranges | Pin the Rust toolchain and lockfile; run fmt, clippy, and locked tests; review any Python pinning separately | No reproducibility claim for unpinned components |
| Unit, CLI, integration, and real-kernel confinement tests on Linux x86_64/aarch64 and macOS | Python unit/project contracts and Linux CI | Rust unit/integration/CLI tests plus real Zwinger profile tests and explicit skip ledgers | Hosted tests do not prove Pi or either Mac |
| Kani and Verus proofs on shipped enforcement/path code | No formal proof layer | Evaluate bounded proofs for parsing, preprocessing, output-path, and lifecycle properties after tool approval | No formal-verification claim in the initial runtime |
| Stateright session-model exploration with reachable-state checks | Evidence recomputation but no explicit state-model exploration | Model replay states such as verify, refused, load, score, write, and exit; test that refusal cannot score or emit alerts | A hand-written model still requires review against code |
| `cargo-mutants` with zero missed or timed-out mutants and nonempty-run checks | Tamper tests but no systematic mutation gate | Apply mutation testing to Rust parsing/inference/gates and planted-bug tests to Python metrics/evidence contracts | Mutation score is not correctness proof |
| spar AADL/EMV2 architecture, lifecycle, generated-interface, and pinned-count checks | Rivet graph and evidence manifests | Start with a reviewed threat/data-flow and replay-lifecycle model; add spar/generated-artifact diffs only after approval | No architecture-analysis claim before the model and tool actually run |
| Manifest/payload, trusted-base, skip-list, and generated-file consistency gates | Run manifests hash evidence and tests detect tampering | Add bundle/payload set equality, golden-fixture/source linkage, CI-matrix/device-evidence linkage, and profile/command contract checks in both directions | Empty comparisons and one-way citation checks fail |
| Rivet validation, inverse links, gaps, and coverage thresholds | Strict Rivet validation and 100% coverage contracts | Preserve the existing strict gates; link new draft requirements to plan and future verification artifacts | Traceability does not supply missing evidence |
| Static Linux/macOS packages, packaged-binary smoke, SBOM, signed sums, and SLSA provenance | No Rust release pipeline | Later add reproducible Rust packages, packaged smoke, SHA-256, SBOM, signatures, and provenance after separate release approval | No tag, signature, or publication is created now |
| Fresh-context review and explicit reporting of red/missing platform jobs | GitHub handoffs and local independent recomputation | Request Copilot review where supported, preserve human/Mac-agent review, and report unavailable checks | No hidden polling or autonomous review loop |

## 10. Falsification tests to add with implementation

The initial runtime and adapter shall include planted bugs that must make the relevant gate fail. At minimum:

- hashing the wrong file, skipping a hash check, or accepting a manifest/payload mismatch;
- swapping feature order, mean/scale, or removing clipping;
- replacing temporal mean with last-step selection or removing ReLU;
- changing sigmoid or the frozen-threshold comparison;
- accepting `..`, symlink escape, duplicate output, or an unsafe output path;
- emitting scores or alerts after a refused input;
- introducing checkpoint writes, training, network access, or automatic retraining;
- accepting `network.mode: unfiltered`, a Python grant, a writable profile/binary, or a writable event directory;
- omitting an artifact from a manifest or citing a device check that did not run;
- converting an explicit skip or empty mutant/proof run into success.

Each planted bug shall have an observable failing oracle. Mutation, model, proof, and architecture jobs shall fail when they test nothing, miss a required planted bug, or time out. Existing evidence tolerances and final-holdout rules shall not be weakened to accommodate a fix.

## 11. Verification and review sequence

1. **This planning change:** integrated document, draft Rivet artifacts, EXP-006 draft, README/improvement-plan links, and a project-contract test. Run focused tests, Rivet oracles, and the full existing `scripts/check.sh`.
2. **Independent recheck:** request GitHub Copilot review if supported and preserve a human/receiving-agent review through the normal handoff template. Record unavailable reviews and checks rather than implying they ran.
3. **Future implementation PRs:** one workstream per exact-base branch with one writer. Trace every code change to a requirement and verifying test before implementation.
4. **Device handoffs:** separate exact-base packages for Raspberry Pi, Mac mini, MacBook, and approved Linux cloud. A human sends each handoff; no background listener is created.
5. **Release decision:** only after runtime, adapter, device, mutation/model, and required independent evidence pass. Formal proof, spar, attestation, and publication remain separate explicit gates.

## 12. Approval ledger

| Action | Status under this plan |
| --- | --- |
| Documentation and Rivet planning | Proposed in this change |
| Rust crate/dependency selection | Requires separate review |
| Synthetic Rust runtime and golden fixtures | Not implemented; allowed only after contract review |
| Zwinger profile/adapter | Not implemented; requires standalone runtime evidence first |
| Raspberry Pi/Mac/Linux device execution | Requires exact-base handoff and existing-host approval |
| Apple MPS or representation tolerance change | Blocked pending numeric diagnostic and reviewed contract |
| PR #6 merge | Held for its existing technical and human gates |
| NF3/GeNIS/MAWIFlow payload download | Not approved; metadata-only cards first |
| External package/checkpoint installation | Not approved; existing baseline plan governs |
| Pattern generation on real data or live injection | Not approved; offline synthetic design only |
| Automatic learning, deployment, response, or continuous loop | Not approved |

## 13. Questions for independent recheck

- Does the plan enforce a Rust-only target runtime without secretly retaining a Python bridge?
- Are all requested workstreams present: both existing approval documents, dataset order, pattern lab, Raspberry Pi, both Macs, Linux cloud, Apple diagnostic, and PR #6 hold?
- Are EXP-001, final-holdout, data/license/dependency, and human-review dependencies preserved?
- Does every proposed verification layer have a nonempty, falsifiable oracle and an explicit claim boundary?
- Are formal proof, architecture analysis, mutation, device, and release claims deferred until their actual evidence exists?
- Are any safety, privacy, reproducibility, or delivery gaps still unresolved?
