# Contributing

## Licence

This project is licensed under Apache-2.0 (see `LICENSE`), copyright Ralf Anton Beier.
The licence covers the project's own code and documentation only — not third-party
data such as CIC-IDS2017, which remains under its own terms.

## Running the checks

From the repository root:

    bash scripts/check.sh

Note: on drift hosts the script exits 2 at the known cross-host
representation-audit step. This is pre-existing and un-waived; do not treat it
as caused by your change, and do not waive it.

## Agent collaboration

Agent collaboration follows `docs/agent-handoff.md`: one writer per branch,
exact base SHAs recorded in every handoff, reviewers comment (they push only
when the owner explicitly requests it), and the owner merges.

## Evidence

Old evidence files are never rewritten. Negative results are preserved.
