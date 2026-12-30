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
# Run-manifest SHA-256 pins recorded outside the evidence directories (chief issue #19).
# Update a pin only together with a reviewed change to that evidence directory.
"$PYTHON" -m jepa_ids evaluate --run-dir evidence/synthetic-smoke --manifest-sha256 3979659f84e9cdc8e6257e8caf15ce7eef9bde9942ccd953d885303c84f5003e
"$PYTHON" -m jepa_ids evaluate --run-dir evidence/synthetic-comparison --manifest-sha256 8919b374133975f7476bff371b6f83281853cbba5ab6446d804c0eea51b971d8
"$PYTHON" -m jepa_ids evaluate --run-dir evidence/reference-smoke --manifest-sha256 832bd0b6e12c5f063bd20e1866218b8587aa262407159d2336ea245eaf45a854
"$PYTHON" -m jepa_ids evaluate --run-dir evidence/p0-controls --manifest-sha256 6a15eb421deca651a1a6186156f61f488dc482a62245113c0cafb18a0eef9fe1
"$PYTHON" -m jepa_ids evaluate --run-dir evidence/event-controls --manifest-sha256 3640db87add5025ece769c118307bdd2d877fac73c48f0603620599d346b81d5
"$PYTHON" -m jepa_ids evaluate --run-dir evidence/representation-controls --manifest-sha256 f65087f54c380ad4a8d330140e64aae880917ddb2e758d0b3f32c6d5f9c62d5d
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
