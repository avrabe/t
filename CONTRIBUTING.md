# Contributing

## Licence

This project is licensed under Apache-2.0 (see `LICENSE`), copyright Ralf Anton Beier.
The licence covers the project's own code and documentation only — not third-party
data such as CIC-IDS2017, which remains under its own terms.

## Running the checks

From the repository root:

    bash scripts/check.sh

It runs every part even after a failure and ends with one line that says which
part is red. `bash scripts/check.sh audit` runs one part only.

The representation audit recomputes saved model outputs. Processors differ in the
last digits, so scores and embeddings are compared within measured limits
(`LIMITS` in `src/jepa_ids/representation.py`). Decisions and rankings must match
exactly. If this step is red, treat it as a finding; don't widen a limit to get
it green.

## Agent collaboration

Agent collaboration follows `docs/agent-handoff.md`: one writer per branch,
exact base SHAs recorded in every handoff, reviewers comment (they push only
when the owner explicitly requests it), and the owner merges.

## Evidence

Old evidence files are never rewritten. Negative results are preserved.
