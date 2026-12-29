#!/usr/bin/env bash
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
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
"$PYTHON" -m jepa_ids check --config configs/smoke.json --device "${JEPA_IDS_DEVICE:-cpu}"
"$PYTHON" -m jepa_ids check --config configs/event-controls.json --device "${JEPA_IDS_DEVICE:-cpu}"
"$PYTHON" -m jepa_ids check --config configs/representation-controls.json --device cpu
"$PYTHON" -m unittest discover -s tests -p 'test_*.py' -v
"$PYTHON" -m jepa_ids evaluate --run-dir evidence/synthetic-smoke
"$PYTHON" -m jepa_ids evaluate --run-dir evidence/synthetic-comparison
"$PYTHON" -m jepa_ids evaluate --run-dir evidence/reference-smoke
"$PYTHON" -m jepa_ids evaluate --run-dir evidence/p0-controls
"$PYTHON" -m jepa_ids evaluate --run-dir evidence/event-controls
"$PYTHON" -m jepa_ids evaluate --run-dir evidence/representation-controls
"$PYTHON" tools/representation_delta.py --run-dir evidence/representation-controls --repo-root "$ROOT" --output "${TMPDIR:-/tmp}/jepa-ids-representation-delta.json" --quiet
"$PYTHON" -m jepa_ids representation-audit --run-dir evidence/representation-controls --repo-root "$ROOT" --check
"$PYTHON" -m jepa_ids compare \
  --runs evidence/synthetic-smoke evidence/synthetic-comparison evidence/reference-smoke evidence/p0-controls evidence/event-controls evidence/representation-controls \
  --output "${TMPDIR:-/tmp}/jepa-ids-committed-evidence-comparison.md"
if [[ -n "${RIVET:-}" ]]; then
  RIVET_BIN="$RIVET"
elif command -v rivet >/dev/null 2>&1; then
  RIVET_BIN="$(command -v rivet)"
else
  printf 'Rivet is required for the full check. Set RIVET=/absolute/path/to/rivet.\n' >&2
  exit 2
fi
"$RIVET_BIN" validate
"$RIVET_BIN" check bidirectional
"$RIVET_BIN" check gaps-json
"$RIVET_BIN" coverage --strict-empty
"$RIVET_BIN" coverage --tests
