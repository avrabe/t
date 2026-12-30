#!/usr/bin/env bash
# chief issue #13: coarse CI learning check on the easy fixture.
#
# verify.yml trains configs/comparison.json (the easy fixture) and runs
# `jepa_ids evaluate` on the fresh output, but nothing asserted a minimum
# result, so a change that stops learning (e.g. a skipped optimizer step)
# left CI green. This script is the one additive CI step that asserts a
# coarse learning result from a run directory's metrics.json:
#
#   * every trained supervised arm (arm name starting with "supervised_")
#     must have test pr_auc_average_precision >= PR_AUC_THRESHOLD, and
#   * the untrained control arm random_temporal (random frozen encoder with
#     only a linear probe) must have test pr_auc_average_precision < PR_AUC_THRESHOLD.
#
# PR_AUC_THRESHOLD is a single stated coarse bound (0.75). On the easy
# fixture the trained supervised arms measure 1.0 and random_temporal
# measures 0.5421216804029304, reproduced exactly on Linux py3.12 (committed
# evidence), macOS py3.12, and macOS py3.15, so 0.75 keeps >= 0.2 headroom on
# both sides while still requiring a real separator (the test base rate is
# 0.5). All supervised arms are asserted, not just one: with the optimizer
# step removed, random-init supervised_mlp measured 0.9757 by luck on this
# tiny fixture while supervised_linear (0.4767) and supervised_temporal
# (0.3222) fell below 0.75, so a single-arm assertion would not go red.
#
# Run this AFTER `jepa_ids evaluate` on the same run directory: evaluate
# verifies metrics.json against predictions.csv and the artifact hashes, and
# this script then asserts the coarse floor on those verified numbers.
# Intended fixture: configs/comparison.json (evidence/synthetic-comparison).
# Relative run-dir arguments are resolved from the repository root.
#
# Exit codes: 0 = pass, 1 = threshold violation, 2 = missing/invalid evidence
# (missing evidence is red, never green).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${JEPA_IDS_VENV:-${TMPDIR:-/tmp}/jepa-ids-venv}"
if [[ -n "${JEPA_IDS_PYTHON:-}" ]]; then
  PYTHON="$JEPA_IDS_PYTHON"
elif [[ -x "$VENV/bin/python" ]]; then
  PYTHON="$VENV/bin/python"
else
  PYTHON="python3"
fi
RUN_DIR="${1:-$ROOT/evidence/synthetic-comparison}"
PR_AUC_THRESHOLD=0.75
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
"$PYTHON" - "$RUN_DIR" "$PR_AUC_THRESHOLD" <<'PY'
import json
import math
import sys
from pathlib import Path

run_dir = Path(sys.argv[1])
threshold = float(sys.argv[2])
metrics_path = run_dir / "metrics.json"


def abort(code, message):
    print(f"learning-check: {message}", file=sys.stderr)
    sys.exit(code)


if not metrics_path.is_file():
    abort(2, f"missing metrics.json in run directory: {metrics_path}")
try:
    metrics = json.loads(metrics_path.read_text())
except (OSError, json.JSONDecodeError) as error:
    abort(2, f"cannot read {metrics_path}: {error}")
records = metrics.get("records")
if not isinstance(records, list) or not records:
    abort(2, f"no arm records found in {metrics_path}")

trained = []
untrained = []
for record in records:
    if not isinstance(record, dict):
        abort(2, f"malformed record in {metrics_path}: {record!r}")
    arm = record.get("arm")
    seed = record.get("seed")
    test = record.get("test")
    value = test.get("pr_auc_average_precision") if isinstance(test, dict) else None
    if (
        not isinstance(arm, str)
        or isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        abort(2, f"record arm={arm!r} seed={seed!r} lacks a finite test pr_auc_average_precision in {metrics_path}")
    entry = (arm, seed, float(value))
    if arm.startswith("supervised_"):
        trained.append(entry)
    elif arm == "random_temporal":
        untrained.append(entry)

if not trained:
    abort(2, f"no trained supervised arm (arm name starting with 'supervised_') in {metrics_path}")
if not untrained:
    abort(2, f"no untrained control arm 'random_temporal' in {metrics_path}")

violations = []
for arm, seed, value in trained:
    ok = value >= threshold
    print(f"trained    arm={arm} seed={seed} test_pr_auc={value:.6f} required >= {threshold} -> {'ok' if ok else 'BELOW'}")
    if not ok:
        violations.append(
            f"trained supervised arm {arm} seed {seed} test PR-AUC {value:.6f} "
            f"is below the stated coarse threshold {threshold}"
        )
for arm, seed, value in untrained:
    ok = value < threshold
    print(f"untrained  arm={arm} seed={seed} test_pr_auc={value:.6f} required < {threshold} -> {'ok' if ok else 'AT/ABOVE'}")
    if not ok:
        violations.append(
            f"untrained control arm {arm} seed {seed} test PR-AUC {value:.6f} "
            f"is not below the stated coarse threshold {threshold}"
        )

if violations:
    for violation in violations:
        print(f"learning-check FAIL: {violation}", file=sys.stderr)
    sys.exit(1)
print(
    f"learning-check PASS: {len(trained)} trained supervised record(s) >= {threshold} "
    f"and {len(untrained)} untrained control record(s) < {threshold} in {metrics_path}"
)
PY
