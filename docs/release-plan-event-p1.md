# Event-P1 Rivet release plan

Date: **2026-12-29**
Planning scope: **`v0.2.0-event-p1`**

This is a Rivet readiness plan, not a Git tag, package publication, operational approval, or frozen experiment. No release or tag has been created.

## Lifecycle evidence

- `REQ-022`, `REQ-023`, and `REQ-024` advanced from implemented to **verified** with `rivet verify`; their requirement-linked source markers and verification links are present.
- `FEAT-024`, `FEAT-025`, `FEAT-026`, `VER-017`, `VER-018`, `VER-019`, `DD-005`, and `DD-006` are **implemented**. They were not relabeled verified merely because code exists.
- `EXP-005` remains **draft**. Causal dense-event JEPA, representative-data approval, the sealed holdout, and the Mac CPU/MPS handoff remain open.
- The legacy window hash, temporal checkpoint keys, predictions, and committed evidence remain covered by regression tests.

## Readiness result

The scoped set contains 12 artifacts: **3 verified, 8 implemented, and 1 draft**. `rivet release status v0.2.0-event-p1 --format json` returned exit **1** with `cuttable: false`; this nonzero result was asserted explicitly rather than hidden.

`rivet release notes v0.2.0-event-p1` generated the note but also returned exit **1** because nine artifacts are withheld. That expected nonzero result and the presence of the generated note were asserted explicitly. The unmodified outputs are preserved as:

- `evidence/rivet-release-status-v0.2.0-event-p1.json`
- `evidence/rivet-release-notes-v0.2.0-event-p1.md`

Rivet's phrase “3 delivered” in the generated note means three artifacts meet its ready-status rule. It does **not** mean that this repository published a release.

## Blockers and next actions

1. Review the implemented Event-P1 evidence and keep negative/inconclusive controls visible.
2. Execute the exact-SHA Mac mini CPU/MPS handoff on a separate one-writer branch.
3. Only then propose Phase C causal dense-event JEPA with matched controls under draft EXP-005.
4. Repair representative data, labels, entity/capture/temporal splits, and create an untouched final holdout before any frozen experiment.
5. Complete EXP-001 before EXP-002; EXP-005 does not bypass that order.
6. Re-run Rivet validation, bidirectional/gap/coverage checks, and release status after reviewed evidence changes. Do not cut the scope while EXP-005 or required handoff gates remain open.

## Commands

```bash
rivet release list
rivet release status v0.2.0-event-p1 --format json
rivet release notes v0.2.0-event-p1
```

The latter two commands are expected to exit nonzero while the scope is not cuttable. Automation must capture and assert that result explicitly; do not conceal it with `|| true`.
