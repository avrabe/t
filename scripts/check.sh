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

# Phase C (draft EXP-005) primary + matched-controls invocation — purely additive,
# appended after every existing step so no existing invocation changes position,
# order, or behavior. Placement rationale: on hosts where the known cross-host
# representation-audit step above exits 2, this block does not run — exactly like
# the existing compare/rivet steps that already follow that audit — so the exit-2
# behavior is neither masked nor reordered. Fresh per-run output directories
# (mktemp -d; the runner also fails closed on non-empty dirs) keep check.sh
# re-runnable, and JEPA_IDS_PYTHON passes check.sh's resolved interpreter through.
PHASE_C_PRIMARY_OUTPUT="$(mktemp -d "${TMPDIR:-/tmp}/jepa-ids-phasec-check-primary.XXXXXX")"
PHASE_C_CONTROLS_OUTPUT="$(mktemp -d "${TMPDIR:-/tmp}/jepa-ids-phasec-check-controls.XXXXXX")"
JEPA_IDS_PYTHON="$PYTHON" "$ROOT/scripts/phasec-controls.sh" "$PHASE_C_PRIMARY_OUTPUT" "$PHASE_C_CONTROLS_OUTPUT"
