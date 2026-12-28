# JEPA-IDS getting started

This repository is a Rivet-native research backlog for evaluating JEPA representations for network intrusion detection. It contains plans and evidence requirements, not a trained model or a completed experiment.

## Read first

1. `README.md` for the question, status, and non-goals.
2. `docs/research-landscape.md` for the dated research snapshot and source limitations.
3. `docs/experiment-plan.md` for the split, baseline, metric, and evidence protocol.
4. `docs/idea-backlog.md` for prioritized follow-up hypotheses.

## Validate the artifact graph

Install Rivet 0.44.1 or use the verified binary from the original setup environment, then run from the repository root:

```bash
rivet validate
rivet list
rivet stats
rivet list --orphans
rivet check bidirectional
rivet check gaps-json
rivet coverage --strict-empty
rivet coverage --tests
python3 -m unittest discover -s tests -p 'test_*.py' -v
```

If Rivet is not on `PATH`, set `RIVET=/absolute/path/to/rivet` for the unittest command. The expected baseline result is `PASS` with zero warnings, 73 artifacts, zero broken links, zero orphans, nine passing tests, 18 source markers, and no uncovered requirements. The schemas are vendored under `schemas/`; do not replace them casually because validation rules are part of the baseline.

The tests check planning and traceability contracts, not model accuracy. They do not run the draft JEPA experiments or turn the draft judge into evidence. The CI workflow downloads Rivet 0.44.1, verifies its pinned SHA-256, and runs the same test and oracle commands.

## Work on an idea

1. Find or create the relevant requirement in `artifacts/requirements.yaml`.
2. Add or refine a planned feature and verification activity in `artifacts/design.yaml`.
3. Add supporting academic or technology records in `artifacts/research.yaml` with provenance and limitations.
4. Create a new draft experiment card in `artifacts/experiments.yaml`; do not edit a frozen card.
5. Run `rivet validate` after each meaningful batch and review the resulting graph with `rivet list` and `rivet stats`.

## Experiment safety and evidence gate

All current cards are drafts. The files under `configs/` and the judge in `tools/judge.py` are not approved experimental implementations. Before freezing a card, commit and review its configurations, data and split hashes, judge logic, safety constraints, and evidence plan. Never connect a response experiment to live infrastructure.

No dashboard, Git hooks, or public service is required for this baseline.
