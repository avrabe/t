# JEPA-IDS research baseline and local smoke prototype

A research prototype backlog for testing whether **Joint-Embedding Predictive Architecture (JEPA)** representations can improve network intrusion detection under temporal drift, unseen attack families, and a fixed operational false-alert budget.

## Status

This repository contains both a planning/evidence baseline and an executable **local software-smoke prototype**. It trains five local arms—linear, MLP, supervised temporal, frozen random temporal, and simplified temporal latent prediction—with separate validation/calibration threshold selection on deterministic synthetic data. A separate nine-arm P0 config adds trivial quantile/threshold controls, class weighting, random oversampling, grouped fixtures, collapse diagnostics, and matched value/latent-zero arms. The six-arm Event-P1 config adds synthetic single-event metadata, frequency/PCA/dependency controls, and separate event/campaign metrics. The CPU-only representation-control package adds shift/deduplication/granularity audits, hybrid and target-layer objectives, and checkpoint-reloaded robustness/embedding-drift comparisons. An explicitly approved, pinned reference subset remains available for smoke training.

No operational detector has been validated, no research experiment has been frozen, and no state-of-the-art, drift-robustness, deployment, or autonomous-response claim is made. The temporal arm is not a full I-JEPA/V-JEPA implementation. Controlled representation arms are architecture- and optimizer-step-matched only; exact wall-clock/FLOP matching and capacity-matched scientific ablations are not claimed.

The research snapshot is dated **2026-12-29**. The current evidence does not establish LeCun-style JEPA as state of the art for intrusion detection. The project exists to test that hypothesis rather than assume it.

Start with **[the prototype runbook](docs/prototype-runbook.md)** for exact bootstrap, check, synthetic training, approved reference training, evaluation, and comparison commands. **[Measured run evidence](evidence/README.md)** is under `evidence/`; each run directory can be verified without the source CSV.

## Primary question

Does temporal JEPA improve detection of unseen attacks and future traffic at a pre-registered false-alert budget compared with strong supervised, self-supervised, and temporal baselines?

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

## Repository map

- `artifacts/requirements.yaml`: measurable research and engineering requirements.
- `artifacts/design.yaml`: draft design decisions, planned features, and verification activities.
- `artifacts/research.yaml`: academic references, technology evaluations, market findings, and company landscape records.
- `artifacts/experiments.yaml`: draft pre-registration cards; none are frozen.
- `artifacts/security.yaml`: a small optional threat-to-verification traceability chain.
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
- `docs/agent-handoff.md`: reusable GitHub issue/PR template and safety rules for local/remote agent collaboration.
- `src/jepa_ids/`: local data, model, training, metrics, reference, CLI, and evidence-verification code.
- `configs/`: deterministic synthetic, five-arm calibration comparison, nine-arm P0 controls, six-arm Event-P1 controls, CPU representation controls, and gated reference smoke configurations.
- `references/cic-ids2017-smoke.json`: pinned source, hashes, subset selection, features, labels, and source holdouts; CSV data is not committed.
- `scripts/`: isolated bootstrap, locked Python installation, Rivet installation, checks, and synthetic/reference smoke helpers.
- `locks/`: hashed per-interpreter Python locks and transitive constraints (pip, setuptools, NumPy, Torch, MarkupSafe) with regeneration commands and the index policy.
- `evidence/`: complete measured smoke-run directories and descriptive comparisons, when present.
- `tools/judge.py`: draft judge boundary; it is not an experiment result or an approved judge yet.
- `schemas/`: vendored Rivet schema definitions pinned for repeatable validation.
- `tests/`: standard-library project contracts plus requirement-linked training/evidence tests.
- `.github/workflows/verify.yml`: pinned-action, four-version Python matrix (3.12/3.13/3.14/3.15) with locked hash-pinned CPU-PyTorch setup, shellcheck, pinned Rivet verification, tests, oracles, and synthetic train/evaluate/compare smoke.

## Quick start

From the repository root with Python 3.12+ (supported range `>=3.12,<3.16`; CI tests 3.12, 3.13, 3.14, and 3.15) and Bash:

```bash
if root="$(bash scripts/private-env.sh)"; then
  export JEPA_IDS_VENV="$root/venv"
  export JEPA_IDS_TOOLS="$root/tools"
  bash scripts/boot.sh
  bash scripts/install-rivet.sh
  export RIVET="$JEPA_IDS_TOOLS/rivet"
  bash scripts/check.sh
  bash scripts/smoke.sh "${TMPDIR:-/tmp}/jepa-ids-smoke-output"
  bash scripts/compare.sh "${TMPDIR:-/tmp}/jepa-ids-comparison-output"
  bash scripts/p0-controls.sh "${TMPDIR:-/tmp}/jepa-ids-p0-controls-output"
  bash scripts/event-controls.sh "${TMPDIR:-/tmp}/jepa-ids-event-controls-output"
  bash scripts/representation-controls.sh "${TMPDIR:-/tmp}/jepa-ids-representation-controls-output"
else
  printf '%s\n' 'Quick start stopped: private-env.sh refused the environment' >&2
  false
fi
```

The quick start stops before `boot.sh` if `private-env.sh` refuses the private per-UID root (`${TMPDIR:-/tmp}/jepa-ids-uid$(id -u)`, created mode 0700 and refused when it is a symlink, not a directory, foreign-owned, or insecurely permissioned); the exports derive from that root. `boot.sh` installs every Python package from the hashed per-interpreter locks in `locks/` through the shared `scripts/install-python.sh` (`pip --require-hashes --only-binary=:all:` with bounded timeouts); no source build or floating install remains. CI covers Ubuntu Linux only; other locked platform markers are not tested support claims. Torch 2.16.0 publishes no macOS x86_64 wheel, so boot fails closed with a clear message on Intel Macs instead of silently resolving an older Torch.

Read-only reference auditing is available through `scripts/audit-reference.sh`; it requires the pinned manifest, exact data hash, and explicit real-data approval. It never trains a model.

The smoke command trains the two legacy arms, evaluates saved evidence, and writes a comparison. The comparison command trains all five local arms with calibration-aware threshold selection. The P0 command runs the nine synthetic control arms, grouped fixtures, and validation-only representation diagnostics. The Event-P1 command runs six single-event-compatible arms over three seeds, hashes event metadata, and recomputes campaign metrics from saved predictions; it does not run temporal JEPA or claim streaming latency. The representation-control command runs CPU-only hybrid/target-layer arms, shift audits, and checkpoint-reloaded robustness comparisons; it does not run Phase C or claim exact compute matching. All use synthetic data by default and start no service. Reference-data training requires a separate explicit approval gate; see the runbook. Linux boot uses the dedicated CPU PyTorch index. macOS boot installs standard PyTorch and can select MPS when available, but MPS execution is untested in the original Linux environment. [Issue #2](https://github.com/avrabe/t/issues/2) now reports one Mac mini M4 MPS run at an older base SHA; the current P0 HEAD remains CPU-verified only. Event-P1 evidence is also Linux CPU-only pending exact-SHA Mac validation.

## Agent handoffs

Local and remote agents collaborate through separate GitHub branches and issue/PR comments. Use the **[agent-handoff guide](docs/agent-handoff.md)** for the reusable template, exact-base-SHA recording, one-writer rule, and safety boundaries. A human triggers each handoff; neither agent is assumed to have a background listener.

## Rivet baseline

The project was initialized with **Rivet 0.44.1** and the additive `common`, `dev`, `cybersecurity`, `research`, and `experiment` schemas. The schemas are vendored so validation does not silently change when the binary changes.

With `rivet` on `PATH`, run:

```bash
rivet validate
rivet list
rivet stats
```

## Verification

`scripts/check.sh` runs the effective config/hardware/data checks, all unit and project-contract tests, verification of all six committed evidence directories, independent representation-audit recomputation, and:

```bash
"$RIVET" validate
"$RIVET" check bidirectional
"$RIVET" check gaps-json
"$RIVET" coverage --strict-empty
"$RIVET" coverage --tests
```

Set `RIVET=/absolute/path/to/rivet` if the binary is not on `PATH`, and `JEPA_IDS_PYTHON=/path/to/python` if not using the boot environment. The suite checks artifact graph integrity, draft experiment-card contracts, temporal holdout plans, baseline and metric coverage, evidence cautions, safety gates, security traceability, fail-closed draft-judge behavior, real multi-arm training, deterministic data, validation/calibration-only thresholds, duplicate/overlap/window audits, per-family and false-alert metrics, checkpoint/evidence tamper detection, and real-data/device gates.

Rivet checks artifact shape, required fields, links, and graph integrity. It does **not** check whether a requirement is valuable, whether a dataset label is correct, whether an experiment is safe, or whether a linked test actually exists. Human review and real evidence remain necessary. CI runs the same gates plus a synthetic training/evidence smoke; it does not use reference data.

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

## First useful milestone

Use the smoke prototype to verify a fresh-clone bootstrap and preserve its measured positive, negative, and inconclusive outputs. This does **not** complete `EXP-001` or `EXP-002`. Complete `EXP-001` (representative data/label audit and baseline reproduction) before running `EXP-002` (temporal JEPA comparison). A negative, inconclusive, or boundary result is useful evidence and must be preserved with the same rigor as a positive result.
