# Read-only representation delta diagnostic

Status: **diagnostic tooling only**. It does not change metric tolerances, threshold tolerances, expected evidence, dependencies, or the representation-audit gate.

## Purpose

`tools/representation_delta.py` separates three comparisons for every arm/seed and family:

1. **Saved scores → expected metrics:** can the current metric code reproduce the committed metrics from the committed scores?
2. **Reloaded scores → saved scores:** does checkpoint reload on this host reproduce the committed scores and decisions?
3. **Reloaded scores → expected metrics:** does the complete reload path reproduce the committed evidence?

This distinguishes metric-code/evidence drift from inference, CPU, BLAS, build-flag, or device drift. A small metric delta and a changed alert decision are reported separately.

## Run

From the repository root:

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python3 tools/representation_delta.py \
  --run-dir evidence/representation-controls \
  --repo-root "$PWD" \
  --output "${TMPDIR:-/tmp}/representation-delta.json"
```

Default stdout is compact: environment, summary, and records with audit errors or score/decision drift. The output file always contains the full report. Use `--full` to print the full report or `--quiet` to suppress stdout.

The tool refuses to write inside the evidence run directory. It verifies the run manifest, regenerated data and split hashes, and the shift audit before inference. Tampered evidence or an operational failure exits 2. Numerical mismatches are reported in the document and do not independently change the existing gate. The committed-report test checks structure, compact reporting, and read-only behavior against both host output and an injected nonzero-drift report; it does not require zero drift. Ordering checks keep the existing representation audit after the diagnostic in local and CI checks.

## Interpret the report

- `saved_to_expected_error_count` above zero implicates the saved-score/metric-code/evidence relationship.
- `recomputed_to_saved_error_count`, `max_abs_score_delta`, or `changed_prediction_count` above zero implicates reload/inference portability.
- `recomputed_to_expected_error_count` with zero saved-to-expected errors isolates the reload path rather than the saved metric computation.
- Nonzero values in both saved-to-expected and reloaded-to-expected require metric/evidence version review as well as hardware review.

Each comparison preserves actual values, expected values, signed and absolute deltas, relative deltas where defined, existing-tolerance results, and the original audit errors. Overall and per-family results are included.

The environment record contains Python, NumPy, and Torch versions; platform and CPU brand/flags; Torch CPU capability and build configuration; NumPy build configuration; and non-secret CI identity fields such as run ID, attempt, job, SHA, and ref. Review reports before publishing them outside the project.

## Current evidence and open question

At integrated base `404ac7d124086e2762376a1f407eb7ee89736e3d`, the local diagnostic checked 24 records and 216 comparisons with zero saved/reloaded metric errors and zero score drift. The base suite passed 47 tests; with the four diagnostic tests, the branch suite passes 51.

PR #8 previous-head [CI run 52561326318](https://github.com/avrabe/t/actions/runs/52561326318) failed four representation-audit comparisons after all 47 tests passed. The Rivet YAML head [CI run 52562417338](https://github.com/avrabe/t/actions/runs/52562417338) then passed. Both used Python 3.12.16, NumPy 2.6.0, and Torch 2.16.0+cpu version strings. This establishes run-to-run environment sensitivity, not a root cause. The failed run’s actual numeric deltas were not logged and cannot be recovered retroactively.

The verify workflow now runs this diagnostic before the existing checks and supports `workflow_dispatch` for bounded, manual same-SHA comparisons. Future reports shall capture the environment and actual deltas instead of guessing from version strings.

## Boundaries

- No tolerance is increased and no expected artifact is edited.
- No Python package or Rust crate is installed by the diagnostic.
- No real data, MPS run, live capture, deployment, or automatic learning is enabled.
- A compact or zero-delta report is not proof of cross-platform correctness; it applies only to the recorded host, build, and evidence SHA.
- Apple measurements remain separate exact-base handoffs on the Mac mini and MacBook. See [issue #2](https://github.com/avrabe/t/issues/2#issuecomment-8191808190).
