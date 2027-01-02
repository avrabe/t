#!/usr/bin/env bash
# Fail if a model stopped learning (issue #13).
# Usage: scripts/learning-check.sh RUN_DIR   (a finished configs/comparison.json run)
#
# On this easy synthetic data every supervised arm must reach the threshold on
# the test split, and random_temporal, whose encoder is never trained, must stay
# below it. Trained arms measure 1.0 and random_temporal 0.542; the base rate is
# 0.5. Every supervised arm counts: without training, supervised_mlp once reached
# 0.976 by luck, while the other two fell below 0.5.
# Not covered: temporal_jepa (owner decision, 30 December 2026). If only its
# pretraining or the detector's training breaks, this check stays green.
#
# Run `jepa_ids evaluate` on the same folder first; it checks that metrics.json
# belongs to the saved predictions.
# Exit codes: 0 pass, 1 a model is on the wrong side, 2 missing or invalid result.
set -euo pipefail

PR_AUC_THRESHOLD=0.75
"${JEPA_IDS_PYTHON:-python3}" - "${1:?usage: learning-check.sh RUN_DIR}" "$PR_AUC_THRESHOLD" <<'PY'
import json
import math
import sys
from pathlib import Path

path, threshold = Path(sys.argv[1]) / "metrics.json", float(sys.argv[2])
EXPECTED = {"supervised_linear", "supervised_mlp", "supervised_temporal", "random_temporal"}
try:
    values = [
        (record["arm"], record["seed"], float(record["test"]["pr_auc_average_precision"]))
        for record in json.loads(path.read_text())["records"]
    ]
except (OSError, ValueError, KeyError, TypeError) as error:
    print(f"learning-check: no usable result in {path}: {error!r}", file=sys.stderr)
    sys.exit(2)
missing = EXPECTED - {arm for arm, _, _ in values}
if missing or not all(math.isfinite(value) for _, _, value in values):
    print(f"learning-check: missing arms {sorted(missing)} or a value that isn't finite in {path}", file=sys.stderr)
    sys.exit(2)

failed = False
for arm, seed, value in values:
    if arm not in EXPECTED:
        continue
    trained = arm != "random_temporal"
    good = (value >= threshold) == trained
    failed |= not good
    print(f"{'ok  ' if good else 'FAIL'} {arm} seed {seed}: test PR-AUC {value:.6f}, must be {'>=' if trained else '<'} {threshold}")
print(f"learning-check: {'FAIL' if failed else 'PASS'}")
sys.exit(1 if failed else 0)
PY
