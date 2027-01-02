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

## Feature loop: what applies here

The PulseEngine feature loop is written for repositories that ship WebAssembly
components. This one is a Python research prototype, so these steps don't apply.
A pull request needn't list them again, and must not suggest that they ran:

| Step | Why not here | What applies instead |
| --- | --- | --- |
| varve pin | no `varve.toml` | Python packages pinned by hash in `locks/`, Rivet by version and hash in `scripts/install-rivet.sh` |
| spar model, WIT from it | no `.aadl` or `.wit` files | design decisions in `artifacts/` |
| witness (MC/DC) | no Wasm component | unit tests and planted faults; no MC/DC is measured |
| sigil signature | no released artifact | hashes in the run manifests; nothing is signed |

Everything else applies: a requirement in `artifacts/`, a test linked to it with
`# rivet: verifies REQ-…` and seen red without the change, and a green
`scripts/check.sh`. When one of the missing things arrives, its step applies and
its row goes.

## Agent collaboration

Agent collaboration follows `docs/agent-handoff.md`: one writer per branch,
exact base SHAs recorded in every handoff, reviewers comment (they push only
when the owner explicitly requests it), and the owner merges.

## Evidence

Old evidence files are never rewritten. Negative results are preserved.
