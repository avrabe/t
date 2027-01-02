#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${JEPA_IDS_VENV:-$(bash "$ROOT/scripts/private-env.sh")/venv}"
PYTHON="${JEPA_IDS_PYTHON:-$VENV/bin/python}"
OUTPUT="${1:-${TMPDIR:-/tmp}/jepa-ids-representation-controls-output}"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
"$PYTHON" -m jepa_ids train --config configs/representation-controls.json --output "$OUTPUT" --device cpu
"$PYTHON" -m jepa_ids evaluate --run-dir "$OUTPUT"
"$PYTHON" -m jepa_ids representation-audit --run-dir "$OUTPUT" --repo-root "$ROOT"
"$PYTHON" -m jepa_ids representation-audit --run-dir "$OUTPUT" --repo-root "$ROOT" --check
"$PYTHON" -m jepa_ids compare --runs "$OUTPUT" --output "$OUTPUT-comparison.md"
printf 'Synthetic representation control evidence: %s\nComparison: %s-comparison.md\n' "$OUTPUT" "$OUTPUT"
