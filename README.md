# JEPA-IDS

A research prototype backlog for testing whether **Joint-Embedding Predictive Architecture (JEPA)** representations can improve network intrusion detection under temporal drift, unseen attack families, and a fixed operational false-alert budget.

## Status

This is a planning and evidence baseline, not a trained detector. No model has been trained, no dataset has been approved or downloaded into this project, no experiment has been frozen, and no detection or response performance is claimed.

The research snapshot is dated **2026-12-28**. The current evidence does not establish LeCun-style JEPA as state of the art for intrusion detection. The project exists to test that hypothesis rather than assume it.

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

## Repository map

- `artifacts/requirements.yaml`: measurable research and engineering requirements.
- `artifacts/design.yaml`: draft design decisions, planned features, and verification activities.
- `artifacts/research.yaml`: academic references, technology evaluations, market findings, and company landscape records.
- `artifacts/experiments.yaml`: draft pre-registration cards; none are frozen.
- `artifacts/security.yaml`: a small optional threat-to-verification traceability chain.
- `docs/research-landscape.md`: GEPA/JEPA terminology, AMI Labs timeline, company approaches, and IDS evidence.
- `docs/experiment-plan.md`: splits, baselines, metrics, evidence package, and decision rules.
- `docs/idea-backlog.md`: prioritized follow-up ideas and their falsification tests.
- `configs/README.md`: status of planned experiment configuration files.
- `tools/judge.py`: draft judge boundary; it is not an experiment result or an approved judge yet.
- `schemas/`: vendored Rivet schema definitions pinned for repeatable validation.
- `tests/test_project.py`: standard-library contract tests with requirement-linked Rivet markers.
- `.github/workflows/verify.yml`: pinned Rivet download, checksum verification, tests, and oracle gates.

## Rivet baseline

The project was initialized with **Rivet 0.44.1** and the additive `common`, `dev`, `cybersecurity`, `research`, and `experiment` schemas. The schemas are vendored so validation does not silently change when the binary changes.

With `rivet` on `PATH`, run:

```bash
rivet validate
rivet list
rivet stats
```

## Verification

Run the requirement-linked contract suite and oracle gates with:

```bash
python3 -m unittest discover -s tests -p 'test_*.py' -v
rivet check bidirectional
rivet check gaps-json
rivet coverage --strict-empty
rivet coverage --tests
```

Set `RIVET=/absolute/path/to/rivet` if the binary is not on `PATH`. The suite checks artifact graph integrity, experiment-card contracts, temporal holdouts, baseline and metric coverage, evidence cautions, safety gates, security traceability, and fail-closed draft-judge behavior. It does not train a model or execute the planned JEPA experiments.

The verified sandbox binary can also be invoked by its absolute path when working in the original setup environment.

Rivet checks artifact shape, required fields, links, and graph integrity. It does **not** check whether a requirement is valuable, whether a dataset label is correct, whether an experiment is safe, or whether a linked test actually exists. Human review and real evidence remain necessary.

## Experiment gate

The cards in `artifacts/experiments.yaml` are intentionally `draft`. Before any card is frozen:

- approve the dataset and its labels;
- commit the exact arm configurations;
- implement and review the judge;
- hash the held-out data and evidence inputs;
- confirm that the split prevents temporal, attack-family, and entity leakage;
- commit the card and configuration, then create the required Git tag through the Rivet workflow.

Do not edit a frozen card. A changed hypothesis or added seed requires a new card linked with `supersedes`.

## First useful milestone

Complete `EXP-001` (data/label audit and baseline reproduction) before running `EXP-002` (temporal JEPA comparison). A negative, inconclusive, or boundary result is useful evidence and must be preserved with the same rigor as a positive result.
