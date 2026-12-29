#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
VENV="${JEPA_IDS_VENV:-${TMPDIR:-/tmp}/jepa-ids-venv}"

if [[ ! -x "$VENV/bin/python" ]]; then
  "$PYTHON" -m venv "$VENV"
fi
"$VENV/bin/python" -m pip install --disable-pip-version-check --upgrade pip
cd "$ROOT"
if [[ "$(uname -s)" == "Darwin" ]]; then
  "$VENV/bin/python" -m pip install --disable-pip-version-check -e '.[training]'
else
  "$VENV/bin/python" -m pip install --disable-pip-version-check -e .
  "$VENV/bin/python" -m pip install --disable-pip-version-check torch --index-url https://download.pytorch.org/whl/cpu
fi
PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$VENV/bin/python" -m jepa_ids hardware
printf 'Bootstrap complete. Python: %s\n' "$VENV/bin/python"
printf 'Run scripts/check.sh next. No service was started.\n'
