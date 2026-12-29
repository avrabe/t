# Release note — v0.2.0-event-p1

12 artifact(s) in scope: 3 delivered, 9 withheld.

## Functionalities provided

### requirement

- `REQ-022` (verified) — Run trivial and resampling controls on grouped synthetic fixtures
- `REQ-023` (verified) — Diagnose collapse and compare matched representation objectives
- `REQ-024` (verified) — Separate event, contextual, and campaign detection evidence

## Limitations in relation to the committed scope

9 artifact(s) were committed to v0.2.0-event-p1 but are NOT release-ready. They ship unverified or not at all:

- `DD-005` (implemented) — Prioritize evaluation controls before larger JEPA variants
- `DD-006` (implemented) — Separate detection unit from arrival unit and label semantics
- `EXP-005` (draft) — Causal dense-event JEPA versus event and campaign controls
- `FEAT-024` (implemented) — Synthetic trivial, threshold, resampling, and grouped-split controls
- `FEAT-025` (implemented) — Validation-only collapse diagnostics and matched objective arms
- `FEAT-026` (implemented) — Synthetic Event-P1 frequency, PCA, and dependency controls
- `VER-017` (implemented) — P0 trivial and resampling control regression tests
- `VER-018` (implemented) — P0 collapse diagnostic and matched-arm regression tests
- `VER-019` (implemented) — Event-P1 metadata, controls, and campaign-metric regression tests

## Result of verification measures

Each delivered artifact is judged by the traceability rules its schema declares for its type. A `verifies` link or source marker is evidence for any type.

Every delivered artifact carries evidence.

- `REQ-022` — 1 link(s), 5 source marker(s); requirement-coverage met, requirement-verification met
- `REQ-023` — 1 link(s), 4 source marker(s); requirement-coverage met, requirement-verification met
- `REQ-024` — 1 link(s), 7 source marker(s); requirement-coverage met, requirement-verification met

## Approval

0 of 3 delivered artifact(s) carry a `reviewed-by` record.

## Not covered by this note

Automotive SPICE 11-03 names these release-note elements. rivet does not yet compute them, so they are declared rather than omitted:

- **application parameters** — not modelled
- **configurations and variants** — the variant subsystem exists but is not wired in here
- **intended area and environment of usage** — not modelled
- **impact to other components linked to the release** — needs the cross-repo externals graph
- **upstream or downstream compatibility** — not modelled
- **copyright and license information** — the cargo-deny licenses gate produces this but it is not read here
- **approval for delivery by responsible roles** — per-artifact reviewers are listed under Approval; a release-level sign-off by a responsible role is not recorded (REQ-333)
- **dependencies to other linked products** — not modelled
