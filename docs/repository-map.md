# Repository map and limits

Details that used to be on the front page. Commands are in the [runbook](prototype-runbook.md), results in the [evidence summary](../evidence/README.md).

## Three separate claims

The project separates three claims that are often conflated:

1. **Representation evidence:** whether latent prediction learns useful, stable features.
2. **Detection evidence:** whether those features improve operational detection under held-out conditions.
3. **Action-conditioned world-model evidence:** whether a model can predict consequences of defensive actions and support planning in a simulator.

A positive result at one level is not evidence for the others.

## Non-goals

- Claiming that JEPA is already an IDS state-of-the-art method.
- Treating a latent space, an autoencoder, or a contrastive acronym collision as proof of JEPA.
- Using pixel or video generation as the definition of a world model.
- Training or threshold tuning on the final test period, unseen attack families, or unseen networks.
- Claiming autonomous response capability from a detector-only experiment.
- Running response experiments against live infrastructure.
- Claiming ISO 21434 or Automotive SPICE certification from the optional cybersecurity traceability artifacts.
- Turning a small synthetic or label-stratified reference smoke into a benchmark, operational false-alert guarantee, or detection-delay measurement.

## What Rivet does not check

Rivet checks artifact shape, required fields, links, and graph integrity. It does **not** check whether a requirement is valuable, whether a dataset label is correct, whether an experiment is safe, or whether a linked test actually exists. Human review and real evidence remain necessary. The schemas are vendored, so validation does not silently change when the binary changes.

## Experiment gate

The cards in `artifacts/experiments.yaml` are intentionally `draft`. Before any card is frozen:

- approve representative data and its labels;
- commit the exact arm configurations;
- implement and review the judge;
- hash the held-out data and evidence inputs;
- confirm that the split prevents temporal, attack-family, and entity leakage;
- pre-register capacity/compute-matched baselines, multiple seeds, and operational metrics;
- commit the card and configuration, then create the required Git tag through the Rivet workflow.

Do not edit a frozen card. A changed hypothesis or added seed requires a new card linked with `supersedes`.

Use the smoke prototype to verify a fresh-clone bootstrap and preserve its measured positive, negative, and inconclusive outputs. This does **not** complete `EXP-001` or `EXP-002`. Complete `EXP-001` (representative data/label audit and baseline reproduction) before running `EXP-002` (temporal JEPA comparison). A negative, inconclusive, or boundary result is useful evidence and must be preserved with the same rigor as a positive result.

## Hardware

Linux boot uses the dedicated CPU PyTorch index. macOS boot installs standard PyTorch and can select MPS. [Issue #2](https://github.com/pulseengine/argwohn/issues/2) reports one Mac mini M4 MPS run at an older base SHA; the current P0 HEAD and the Event-P1 evidence are Linux CPU-only.

## Repository map

Paths are relative to the repository root.

- `artifacts/requirements.yaml`: measurable research and engineering requirements.
- `artifacts/design.yaml`: draft design decisions, planned features, and verification activities.
- `artifacts/research.yaml`: academic references, technology evaluations, market findings, and company landscape records.
- `artifacts/experiments.yaml`: draft pre-registration cards; none are frozen.
- `artifacts/security.yaml`: a small optional threat-to-verification traceability chain.
- `artifacts/hazards.yaml`: hazard analysis of the detector, explained in `docs/hazard-analysis.md`.
- `docs/research-landscape.md`: GEPA/JEPA terminology, AMI Labs timeline, company approaches, and IDS evidence.
- `docs/research-2026-12-29.md`: prioritized modern JEPA/tabular-baseline evidence and the repaired data/split protocol.
- `docs/research-event-level-2026-12-29.md`: event-versus-campaign label semantics, primary NIDS evidence, Event-P1 controls, and draft EXP-005.
- `docs/research-biology-chemistry-2026-12-29.md`: biology/chemistry analogies, hybrid/target-layer controls, shift audits, robustness evidence, and kill rules.
- `docs/release-plan-event-p1.md`: evidence-backed Rivet lifecycle states and the non-cuttable `v0.2.0-event-p1` planning scope; no tag or publication.
- `docs/mawiflow-approval-plan.md`: metadata-first rights, hash, label, and split gates; no dataset download is approved.
- `docs/external-baselines-approval-plan.md`: dependency, checkpoint-license, memory, and cost gates; no installation or checkpoint download is approved.
- `docs/experiment-plan.md`: proposed splits, baselines, metrics, evidence package, and decision rules.
- `docs/idea-backlog.md`: prioritized follow-up ideas and their falsification tests.
- `docs/prototype-runbook.md`: exact next-agent commands, data protocol, evidence layout, costs, and limitations.
- `docs/improvement-plan.md`: literature-informed next improvements, implementation status, and remaining approval gates.
- `docs/integrated-runtime-research-plan.md`: proposed Rust-only runtime, Zwinger adapter, device matrix, dataset/baseline/pattern-lab approvals, Apple/PR #6 holds, and layered falsification regime; no implementation or new approval is granted.
- `docs/rust-parity-contract.md`: draft contract for the first Rust step, the scoring core; nothing in it is approved.
- `docs/agent-handoff.md`: reusable GitHub issue/PR template and safety rules for local/remote agent collaboration.
- `src/jepa_ids/`: local data, model, training, metrics, reference, CLI, and evidence-verification code.
- `configs/`: deterministic synthetic, five-arm calibration comparison, nine-arm P0 controls, six-arm Event-P1 controls, CPU representation controls, and gated reference smoke configurations.
- `references/cic-ids2017-smoke.json`: pinned source, hashes, subset selection, features, labels, and source holdouts; CSV data is not committed.
- `references/run-manifests.sha256`: hash of every committed run manifest, kept outside the run folders.
- `scripts/`: isolated bootstrap, Rivet installation, checks, and synthetic/reference smoke helpers.
- `evidence/`: complete measured smoke-run directories and descriptive comparisons, when present.
- `tools/judge.py`: draft judge boundary; it is not an experiment result or an approved judge yet.
- `schemas/`: vendored Rivet schema definitions pinned for repeatable validation.
- `tests/`: standard-library project contracts plus requirement-linked training/evidence tests.
- `locks/`: exact versions and hashes of all Python packages.
- `.github/workflows/verify.yml`: locked Python/CPU-PyTorch setup on Python 3.12 to 3.15, pinned Rivet verification, tests, oracles, and synthetic train/evaluate/compare smoke.
