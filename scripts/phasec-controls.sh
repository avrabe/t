#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${JEPA_IDS_VENV:-${TMPDIR:-/tmp}/jepa-ids-venv}"
PYTHON="${JEPA_IDS_PYTHON:-$VENV/bin/python}"
PRIMARY_OUTPUT="${1:-${TMPDIR:-/tmp}/jepa-ids-phasec-primary-output}"
CONTROLS_OUTPUT="${2:-${TMPDIR:-/tmp}/jepa-ids-phasec-controls-output}"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
# Phase C (draft EXP-005) primary causal dense-event JEPA arm and its matched
# controls, trained on byte-identical synthetic dense_event data (same data
# section, hence the same data_sha256). CPU is the default device, as in
# scripts/event-controls.sh (JEPA_IDS_DEVICE may override); MPS is never the
# default. Both output paths must be fresh: the runner fails closed on a
# non-empty output directory. The controls config carries the documented
# zero-floor smoke exception (see configs/README.md); target_fpr 0.05 and the
# calibration threshold source are unchanged from the primary config.
"$PYTHON" -m jepa_ids train --config configs/exp-005/causal-dense-event-jepa.json --output "$PRIMARY_OUTPUT" --device "${JEPA_IDS_DEVICE:-cpu}"
"$PYTHON" -m jepa_ids evaluate --run-dir "$PRIMARY_OUTPUT"
"$PYTHON" -m jepa_ids train --config configs/exp-005/causal-dense-event-controls.json --output "$CONTROLS_OUTPUT" --device "${JEPA_IDS_DEVICE:-cpu}"
"$PYTHON" -m jepa_ids evaluate --run-dir "$CONTROLS_OUTPUT"
"$PYTHON" -m jepa_ids compare --runs "$PRIMARY_OUTPUT" "$CONTROLS_OUTPUT" --output "$CONTROLS_OUTPUT-comparison.md"
printf 'Phase C primary evidence: %s\nPhase C matched-controls evidence: %s\nComparison: %s-comparison.md\n' "$PRIMARY_OUTPUT" "$CONTROLS_OUTPUT" "$CONTROLS_OUTPUT"
