# Contract for the first Rust step: the scoring core

Status: **draft. Nothing here is approved, and no Rust code exists yet.** It answers issue #21 and replaces the longer draft in pull request #8. The goal behind it is `REQ-026` in the [runtime plan](integrated-runtime-research-plan.md).

## What the first step is

One function in Rust: a finished, scaled window goes in, a score and a decision come out. It does the same as the Python code for the model `temporal_hybrid` of the saved run `evidence/representation-controls`.

- **Window:** 4 time steps with 8 features, as 32-bit floats. Python has already filled gaps, scaled and clipped.
- **Calculation:** Linear, ReLU, Linear for each time step; mean over the 4 steps; Linear; sigmoid. All in 32 bits.
- **Decision:** the score is converted to 64 bits. Alert if `score >= threshold`. The threshold is the saved 64-bit value and is never rounded or computed again.
- **Weights:** only the six tensors that scoring needs, `encoder.0`, `encoder.2` and `detector`, each with weight and bias. Predictor and target encoder serve training only.
- **Refusal:** wrong number of values, or a value that isn't finite. Then there is an error and no score.

**Why this model:** it has the same scoring path as the other temporal window models, so a second one needs new weights and no new code. The choice says nothing about detection quality.

**Not in this step:** reading CSV, building windows, scaling, model files in YAML, approval files, alert files, Zwinger, other devices, real data. Each needs its own contract. The causal event model of pull request #10 needs the predictor to score and isn't covered.

## How Python and Rust are compared

One CI job runs both programs on the same inputs, in the same run.

1. Python writes the cases: weights, windows and threshold, each number as its exact bits in hexadecimal. So no decimal rounding and no parser comes between the two programs, and the first step needs no Rust packages.
2. Python and Rust each write one score and one decision per case, again as bits.
3. The job compares them and prints `N of N` for scores and for decisions, and the largest score difference.

**It is red if** the Python program is missing or fails, if the number of cases isn't exactly the expected one, if a case is missing on one side, or if Rust refuses a valid case. Saved golden files don't replace the Python run.

## Cases

| Group | Number | Source |
| --- | ---: | --- |
| Saved windows | 288 | seeds 42, 43 and 44 with 96 windows each (validation, calibration, test). Python builds them again from the config; the data hash must match the saved run, and its scores must match `predictions.csv` within the audit's limit |
| Random windows | 1,000 | fixed seed, values evenly from -10 to 10, the range after clipping; the three models take turns |
| Given scores | 9 | for each of the three thresholds: the threshold itself, the next smaller and the next larger 64-bit number |
| Invalid windows | 4 | one value too few, one too many, NaN, infinity |

The expected result is therefore 1,288 of 1,288 scores, 1,288 of 1,288 decisions, 9 of 9 given scores and 4 of 4 refusals.

## Tolerance

> **PROPOSAL, NOT YET APPROVED: a score may differ by at most 5e-7 (absolute).**
>
> The same number is the confirmed limit of the representation audit. That confirmation covers the audit only: the same Python code on different processors. It doesn't cover a second program.

- **Large enough:** a second version of the calculation, written in Python with plain 32-bit additions one after the other, stays within 1.19e-7 of PyTorch on all 288 saved and 1,000 random windows. That is also the largest difference of the Python code between Intel, AMD and Apple processors.
- **Small enough:** 0.001 added to any single weight changes at least one score by 1.79e-6 or more, in all three models.
- **Not known:** both numbers were measured on one Apple processor, and not with Rust. If a correct Rust version is over the limit, that is a finding for the maintainer. The limit isn't widened to get a green run.

**Decisions near the threshold.** Three saved windows, one per seed, lie exactly on their threshold, because the threshold was chosen from these scores (calibration rows 145, 141 and 145). One rounding step there changes the decision, although the score is within the tolerance.

- A different decision is allowed only if the Python score is at most the tolerance away from the threshold. Each such case is printed by name and not counted as equal.
- Every other different decision is red.
- The comparison `>=` itself is tested with the given scores, where no rounding is possible and no exception applies.

## Planted faults

Each fault is put in on purpose, and the job must become red. One that stays green is a hole in the comparison and blocks the step.

| Side | Fault |
| --- | --- |
| Rust | 0.001 added to one weight, for each of the 153 weights of each model in turn |
| Rust | `>=` changed to `>` |
| Rust | ReLU left out |
| Rust | mean replaced by the last time step |
| Rust | two features swapped |
| Rust | weight matrix read in the wrong order |
| Python | 0.001 added to one weight of the reference |
| Python | `>=` changed to `>` |
| Python | reference program missing |
| Harness | one case dropped; no cases at all |

The faults on the Python side show that the comparison notices a change in the reference too, not only in the new program.

## Who keeps the Python scorer, and for how long

- The maintainers of this repository keep it. It is the reference: if the two differ, Python counts until the cause is found.
- It stays at least as long as models are trained in Python, because training, threshold choice and evidence use the same code.
- A change to Python scoring and the matching Rust change belong in one pull request. The comparison keeps running on every pull request.
- Removing it is a decision of its own. It needs accepted parity for every model in use and another independent reference.

## Decisions needed before any code

Needed for this step:

| Question | Proposal |
| --- | --- |
| Is the tolerance of 5e-7 right? | Yes, as a start, with the rule for cases near the threshold |
| Where does the code live? | One Cargo workspace in this repository, the scoring core as a library under `crates/` |
| Which Rust version? | One exact version, pinned in the repository and the same as in the other PulseEngine tools |
| Which packages? | None |

The licence is settled: Apache-2.0, as for the repository.

Not needed yet, and open from pull request #8: the YAML format and its parser version, other packages, the output format of the command, the approval file, and what Zwinger must guarantee. Statements about Zwinger's behaviour in that draft are assumptions until they are linked to its documentation.

## Done

The step is done when the job has run in CI with the full counts above, every planted fault has been seen red, and the maintainer has accepted the result. Until then nobody may say that the Rust version gives the same results. Even then it is a statement about synthetic windows, not about detecting attacks.
