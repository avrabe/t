# Getting started

This repository contains a Rivet-native JEPA-IDS research backlog and a local executable software-smoke prototype. The smoke prototype is not a trained operational detector or a completed research experiment.

## Read first

1. `README.md` for the research question, current status, and non-goals.
2. `docs/prototype-runbook.md` for exact next-agent bootstrap, training, reference-data, evidence, and comparison commands.
3. `docs/improvement-plan.md` for implemented data-quality safeguards and deferred approval gates.
4. `docs/research-landscape.md` for the dated research snapshot and source limitations.
5. `docs/experiment-plan.md` for the proposed split, baseline, metric, and evidence protocol.
6. `docs/idea-backlog.md` for prioritized follow-up hypotheses.

## Fastest local check

From the repository root, with Python 3.12+ (supported range `>=3.12,<3.16`; CI tests 3.12, 3.13, 3.14, and 3.15) and Bash available:

```bash
if root="$(bash scripts/private-env.sh)"; then
  export JEPA_IDS_VENV="$root/venv"
  export JEPA_IDS_TOOLS="$root/tools"
  bash scripts/boot.sh
  bash scripts/install-rivet.sh
  export RIVET="$JEPA_IDS_TOOLS/rivet"
  bash scripts/check.sh
  bash scripts/smoke.sh "${TMPDIR:-/tmp}/jepa-ids-smoke-output"
else
  printf '%s\n' 'Quick start stopped: private-env.sh refused the environment' >&2
  false
fi
```

The environment exports derive from a private per-UID root (`${TMPDIR:-/tmp}/jepa-ids-uid$(id -u)`, mode 0700) only after `private-env.sh` succeeds; the quick start stops before `boot.sh` on refusal. `boot.sh` installs NumPy and PyTorch from the hashed per-interpreter locks in `locks/` via `scripts/install-python.sh` (`pip --require-hashes --only-binary=:all:`); no source build or floating install remains. Torch 2.16.0 has no macOS x86_64 wheel, so Intel Macs fail closed with a clear message.

The last command really trains both smoke arms on deterministic synthetic data, evaluates the hashed run, and writes a comparison. It does not download reference data or start a service. Output directories must be absent or empty. See the runbook for device selection, Apple Silicon MPS limitations, and the explicitly gated reference-data path. Preserved outputs are summarized in `evidence/README.md`.

## Validate the artifact graph

The check script runs the config/hardware check, all unit and project-contract tests, committed-evidence verification, and:

```bash
"$RIVET" validate
"$RIVET" check bidirectional
"$RIVET" check gaps-json
"$RIVET" coverage --strict-empty
"$RIVET" coverage --tests
```

Additional useful inspections are:

```bash
"$RIVET" list
"$RIVET" stats
"$RIVET" list --orphans
```

The schemas are vendored under `schemas/`; do not replace them casually because validation rules are part of the baseline. Rivet checks artifact shape, links, and graph integrity. It does not establish data quality, research value, safety, or model effectiveness.

CI runs shellcheck over the scripts, installs the locked hash-pinned NumPy and CPU PyTorch stack on each of Python 3.12, 3.13, 3.14, and 3.15, verifies the pinned Rivet 0.44.1 binary, runs the same checks, and executes both the legacy synthetic smoke and the five-arm calibration comparison. CI does not download, audit, or train on reference data.

## Work on an idea

1. Find or create the relevant requirement in `artifacts/requirements.yaml`.
2. Add or refine a planned feature and verification activity in `artifacts/design.yaml`.
3. Add supporting academic or technology records in `artifacts/research.yaml` with provenance and limitations.
4. Create a new draft experiment card in `artifacts/experiments.yaml`; do not edit a frozen card.
5. Run `rivet validate` after each meaningful batch and review the graph with `rivet list` and `rivet stats`.

## Experiment safety and evidence gate

All experiment cards remain drafts. The smoke configs and `tools/judge.py` do not approve or complete those experiments. Before freezing a card, commit and review its configurations, representative approved data, duplicate/overlap audits, verified temporal windows, data and split hashes, judge logic, safety constraints, and evidence plan. Never connect a response experiment to live infrastructure.

No dashboard, Git hook, public service, autonomous work loop, or managed training job is required or enabled by this prototype.
