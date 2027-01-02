#!/usr/bin/env bash
# Shared locked Python installer — the single consumer of locks/ for both CI
# (.github/workflows/verify.yml) and scripts/boot.sh.
#
# Usage: bash scripts/install-python.sh [INTERPRETER]
#   INTERPRETER defaults to ${JEPA_IDS_PYTHON:-python3} and may be a name on
#   PATH or an absolute path (for example a venv's bin/python).
#
# The script interrogates the ACTUAL interpreter, selects
# locks/py<major><minor>.lock, and fails closed with a clear error when the
# interpreter version is outside the supported range (>=3.12,<3.16; locked
# interpreters 3.12/3.13/3.14/3.15), when the platform is unsupported, or when
# the matching lock is missing. Installation always runs with
# `pip --require-hashes --only-binary=:all:` and bounded network timeouts; no
# source build, floating install, or unlocked install is performed anywhere in
# CI or in the scripts.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${1:-${JEPA_IDS_PYTHON:-python3}}"

if ! PYTHON_BIN="$(command -v "$PYTHON" 2>/dev/null)"; then
  printf 'install-python.sh: interpreter not found on PATH: %s\n' "$PYTHON" >&2
  exit 2
fi

PROBE="$("$PYTHON_BIN" -I -c 'import platform, sys; v = sys.version_info; print(v.major, v.minor, platform.system(), platform.machine())' 2>/dev/null)" || {
  printf 'install-python.sh: cannot interrogate interpreter: %s\n' "$PYTHON_BIN" >&2
  exit 2
}
read -r MAJOR MINOR SYSTEM MACHINE <<< "$PROBE"

case "$MAJOR.$MINOR" in
  3.12|3.13|3.14|3.15)
    ;;
  *)
    printf 'install-python.sh: unsupported Python %s.%s from %s. Supported range is >=3.12,<3.16 with locked interpreters 3.12, 3.13, 3.14, and 3.15; no other version is claimed or tested.\n' "$MAJOR" "$MINOR" "$PYTHON_BIN" >&2
    exit 2
    ;;
esac

case "$SYSTEM" in
  Darwin|Linux|Windows)
    ;;
  *)
    printf 'install-python.sh: unsupported platform %s %s from %s. See locks/README.md for artifact and coverage boundaries; only Ubuntu Linux is CI-tested.\n' "$SYSTEM" "$MACHINE" "$PYTHON_BIN" >&2
    exit 2
    ;;
esac

if [[ "$SYSTEM" == "Darwin" && "$MACHINE" == "x86_64" ]]; then
  printf 'install-python.sh: unsupported platform Darwin x86_64: Torch 2.16.0 publishes no macOS x86_64 wheel. Primary artifact-covered platforms are macOS arm64, Linux x86_64/aarch64, and Windows AMD64; other platforms are not tested support claims. Refusing to resolve an older Torch silently.\n' >&2
  exit 2
fi

LOCK="$ROOT/locks/py${MAJOR}${MINOR}.lock"
if [[ ! -f "$LOCK" ]]; then
  printf 'install-python.sh: no lock file for Python %s.%s at %s\n' "$MAJOR" "$MINOR" "$LOCK" >&2
  exit 2
fi

printf 'install-python.sh: interpreter %s (Python %s.%s, %s %s)\n' "$PYTHON_BIN" "$MAJOR" "$MINOR" "$SYSTEM" "$MACHINE"
printf 'install-python.sh: installing hashed lock %s with pip --require-hashes --only-binary=:all:\n' "$LOCK"
"$PYTHON_BIN" -m pip install --disable-pip-version-check --timeout 60 --retries 2 --require-hashes --only-binary=:all: -r "$LOCK"
