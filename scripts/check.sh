#!/usr/bin/env bash
# Usage: scripts/check.sh [PART...]
# Parts, in this order: config tests evidence audit compare rivet. Default: all.
# Every command of every part runs, even after a failure. Each part ends with one
# PASS or FAIL line, and the script exits with 1 if any part failed.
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

run() {
  "$@" || part_result=FAIL
}

part_config() {
  run "$PYTHON" -m jepa_ids check --config configs/smoke.json --device "${JEPA_IDS_DEVICE:-cpu}"
  run "$PYTHON" -m jepa_ids check --config configs/event-controls.json --device "${JEPA_IDS_DEVICE:-cpu}"
  run "$PYTHON" -m jepa_ids check --config configs/representation-controls.json --device cpu
}

part_tests() {
  run "$PYTHON" -m unittest discover -s tests -p 'test_*.py' -v
}

part_evidence() {
  local name
  for name in synthetic-smoke synthetic-comparison reference-smoke p0-controls event-controls representation-controls; do
    run "$PYTHON" -m jepa_ids evaluate --run-dir "evidence/$name"
  done
}

part_audit() {
  run "$PYTHON" -m jepa_ids representation-audit --run-dir evidence/representation-controls --repo-root "$ROOT" --check
  JEPA_IDS_PYTHON="$PYTHON" run scripts/learning-check.sh evidence/synthetic-comparison
}

part_compare() {
  run "$PYTHON" -m jepa_ids compare \
    --runs evidence/synthetic-smoke evidence/synthetic-comparison evidence/reference-smoke evidence/p0-controls evidence/event-controls evidence/representation-controls \
    --output "${TMPDIR:-/tmp}/jepa-ids-committed-evidence-comparison.md"
}

part_rivet() {
  local rivet="${RIVET:-}"
  if [[ -z "$rivet" ]] && ! rivet="$(command -v rivet)"; then
    printf 'Rivet is required for the full check. Set RIVET=/absolute/path/to/rivet.\n' >&2
    part_result=FAIL
    return
  fi
  run "$rivet" validate
  run "$rivet" check bidirectional
  run "$rivet" check gaps-json
  run "$rivet" coverage --strict-empty
  run "$rivet" coverage --tests
}

if [[ $# -eq 0 ]]; then
  set -- config tests evidence audit compare rivet
fi
for part in "$@"; do
  case "$part" in
    config|tests|evidence|audit|compare|rivet) ;;
    *) printf 'Unknown part: %s\n' "$part" >&2; exit 2 ;;
  esac
done

summary=""
status=0
for part in "$@"; do
  part_result=PASS
  case "$part" in
    config) part_config ;;
    tests) part_tests ;;
    evidence) part_evidence ;;
    audit) part_audit ;;
    compare) part_compare ;;
    rivet) part_rivet ;;
  esac
  printf 'check.sh %s: %s\n' "$part" "$part_result"
  summary="$summary $part=$part_result"
  if [[ "$part_result" != PASS ]]; then
    status=1
  fi
done
printf 'check.sh summary:%s\n' "$summary"
exit "$status"
