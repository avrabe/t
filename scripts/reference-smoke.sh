#!/usr/bin/env bash
set -euo pipefail

if [[ "${JEPA_IDS_APPROVE_REAL_DATA:-0}" != "1" ]]; then
  printf 'Refusing real-data training. Set JEPA_IDS_APPROVE_REAL_DATA=1 only after reviewing data rights and the local-only smoke scope.\n' >&2
  exit 2
fi
if [[ -z "${JEPA_IDS_APPROVAL_NOTE:-}" ]]; then
  printf 'Refusing real-data training without an explicit approval note. Set JEPA_IDS_APPROVAL_NOTE to the exact approval text being recorded; no default note is filled in.\n' >&2
  exit 2
fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${JEPA_IDS_VENV:-${TMPDIR:-/tmp}/jepa-ids-venv}"
PYTHON="${JEPA_IDS_PYTHON:-$VENV/bin/python}"
WORK="${1:-${TMPDIR:-/tmp}/jepa-ids-reference-work}"
OUTPUT="${2:-${TMPDIR:-/tmp}/jepa-ids-reference-output}"
mkdir -p "$WORK"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
"$PYTHON" -m jepa_ids download-reference --manifest references/cic-ids2017-smoke.json --output "$WORK/cic-full.csv"
"$PYTHON" -m jepa_ids prepare-reference --manifest references/cic-ids2017-smoke.json --input "$WORK/cic-full.csv" --output "$WORK/cic-smoke.csv"
"$PYTHON" -m jepa_ids check --config configs/reference-smoke.json --data "$WORK/cic-smoke.csv" --approve-real-data --approval-note "$JEPA_IDS_APPROVAL_NOTE" --device "${JEPA_IDS_DEVICE:-cpu}"
"$PYTHON" -m jepa_ids train --config configs/reference-smoke.json --data "$WORK/cic-smoke.csv" --approve-real-data --approval-note "$JEPA_IDS_APPROVAL_NOTE" --device "${JEPA_IDS_DEVICE:-cpu}" --output "$OUTPUT"
"$PYTHON" -m jepa_ids evaluate --run-dir "$OUTPUT"
printf 'Reference smoke evidence: %s\nNo live-network response or public service was started.\n' "$OUTPUT"
