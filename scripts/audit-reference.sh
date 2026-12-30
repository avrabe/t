#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  printf 'Usage: bash scripts/audit-reference.sh /path/to/reference.csv [output.json]\n' >&2
  exit 2
fi
if [[ "${JEPA_IDS_APPROVE_REAL_DATA:-0}" != "1" ]]; then
  printf 'Refusing reference audit. Set JEPA_IDS_APPROVE_REAL_DATA=1 only after reviewing data rights and the read-only scope.\n' >&2
  exit 2
fi
if [[ -z "${JEPA_IDS_APPROVAL_NOTE:-}" ]]; then
  printf 'Refusing reference audit without an explicit approval note. Set JEPA_IDS_APPROVAL_NOTE to the exact approval text being recorded; no default note is filled in.\n' >&2
  exit 2
fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${JEPA_IDS_VENV:-${TMPDIR:-/tmp}/jepa-ids-venv}"
PYTHON="${JEPA_IDS_PYTHON:-$VENV/bin/python}"
OUTPUT="${2:-${TMPDIR:-/tmp}/jepa-ids-reference-audit.json}"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
"$PYTHON" -m jepa_ids audit-reference \
  --manifest references/cic-ids2017-smoke.json \
  --data "$1" \
  --output "$OUTPUT" \
  --approve-real-data \
  --approval-note "$JEPA_IDS_APPROVAL_NOTE"
printf 'Read-only reference audit: %s\nNo training or live-network response was started.\n' "$OUTPUT"
