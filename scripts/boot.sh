#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
VENV="${JEPA_IDS_VENV:-$(bash "$ROOT/scripts/private-env.sh")/venv}"
export PYTHONDONTWRITEBYTECODE=1

if [[ ! -x "$VENV/bin/python" ]]; then
  "$PYTHON" -m venv "$VENV"
fi
bash "$ROOT/scripts/install-python.sh" "$VENV/bin/python"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
"$VENV/bin/python" -m jepa_ids hardware
printf 'Bootstrap complete. Python: %s\n' "$VENV/bin/python"
printf 'Run scripts/check.sh next. No service was started.\n'
