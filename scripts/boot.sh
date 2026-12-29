#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
VENV="${JEPA_IDS_VENV:-${TMPDIR:-/tmp}/jepa-ids-venv}"
export PYTHONDONTWRITEBYTECODE=1

if [[ ! -x "$VENV/bin/python" ]]; then
  "$PYTHON" -m venv "$VENV"
fi
"$VENV/bin/python" -m pip install --disable-pip-version-check --upgrade pip
"$VENV/bin/python" -m pip install --disable-pip-version-check 'numpy>=1.26'
if [[ "$(uname -s)" == "Darwin" ]]; then
  "$VENV/bin/python" -m pip install --disable-pip-version-check 'torch>=2.2'
else
  "$VENV/bin/python" -m pip install --disable-pip-version-check torch --index-url https://download.pytorch.org/whl/cpu
fi
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
"$VENV/bin/python" -m jepa_ids hardware
printf 'Bootstrap complete. Python: %s\n' "$VENV/bin/python"
printf 'Run scripts/check.sh next. No service was started.\n'
