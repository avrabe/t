# What can go wrong if someone relies on the detector

This analysis shows how the detector could cause harm, so that the maintainer can decide what must be checked before anyone relies on it.

**Who uses the output today:** the maintainer, to decide whether a method is worth more work. Nobody protects a network with it. The analysis already covers the planned role: the detector observes and reports, a person decides.

It follows STPA: losses, hazards, unsafe control actions, constraints. Attackers are causes of the same hazards, as in STPA-Sec. The entries are in [`artifacts/hazards.yaml`](../artifacts/hazards.yaml); all are drafts.

## Who controls what

This is a sketch of the roles, not a picture of a running system. The person who acts on alerts doesn't exist yet.

```mermaid
flowchart TD
  M["Maintainer with training and evaluation code"]
  D["Detector"]
  P["Person or program that acts on an alert (planned)"]
  N["Watched network and its recorded traffic"]
  A["Attacker"]
  M -->|model and threshold| D
  D -->|scores and metrics| M
  N -->|recorded traffic| M
  N -->|events| D
  D -->|alerts| P
  P -->|investigate, block, close the case| N
  P -.->|which alerts were right, planned| M
  A -.->|attacks, poisoned normal traffic, floods| N
```

## The four hazards, and what checks them

"Checked today" means offline, almost all of it on synthetic data.

| Hazard | What must hold | Checked today | Nothing yet |
|---|---|---|---|
| Silence is read as safety (`HAZ-001`) | The detector says "unknown" when it can't judge (`CONS-001`) | Offline: `evaluate` and the result tables say "unknown" and why if no row was scored, all scores are equal, or one isn't a number | During use: events scored and up to when, stopped detector, missing input, delay |
| Blind, but checks are green (`HAZ-002`) | Tests that can fail show what a model finds (`CONS-002`) | CI: supervised models learned, a planted shortcut is found. Evidence: kill tests of both JEPA comparisons | The JEPA arm's learning, long enough training, real traffic, an attacker who knows the detector |
| | Training traffic has a known origin (`CONS-005`) | Approval flag and pinned hash for real data | Planted traffic in the training data, new model against old |
| Alerts wrong or too many (`HAZ-003`) | A threshold counts only for similar traffic (`CONS-003`) | A threshold that finds too few attacks is refused, if the config sets a minimum | Alert rate during use, changed traffic |
| | The detector only reports, a person decides (`CONS-004`) | A simple guard: a test fails if `src/` imports a way to reach a network or start a program, outside two named places. It finds an honest mistake, not a hidden one | A person who decides, a count of unread alerts |
| Recordings without rules (`HAZ-004`) | Readers, end date, checked deletion (`CONS-006`) | Git ignores the usual recording files outside `evidence/` | Who can read a recording, how long it stays, whether it was deleted |

## What we measured

These causes are not guesses:

- **Trained too briefly, looked fine.** The temporal model already had a perfect PR-AUC after 4 epochs, and nothing warned that 4 were too few for other models: one went from 0.214 to 1.000 with 100 epochs.
- **A control that couldn't find a shortcut.** It gave all 288 rows the same score, because its data had no shortcut to find. It raised no alert.
- **At chance, though the data held the signal.** Under strong noise the detector with 300 labels got 0.195. A rule without labels got 0.644 and 0.658.
- **A threshold that didn't carry over.** Chosen for at most 5 % false alerts, it gave 0 % on the validation data and 17.4 % (4 of 23) on the test data.

Numbers and files: [evidence](../evidence/README.md). **Not measured:** normal traffic that changes over time, poisoned training traffic, floods of alerts, delay, and everything a person does with an alert.

## What the links mean

A requirement linked to a constraint is the place where the constraint belongs. It doesn't mean that the constraint holds. Rivet checks that the links exist, not that the analysis is right or complete.
