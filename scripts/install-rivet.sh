#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="0.44.1"
TOOLS="${JEPA_IDS_TOOLS:-$(bash "$ROOT/scripts/private-env.sh")/tools}"
mkdir -p "$TOOLS"
case "$(uname -s):$(uname -m)" in
  Darwin:arm64)
    ASSET="rivet-v${VERSION}-aarch64-apple-darwin.tar.gz"
    SHA256="84cc3c5d023d2b7124b583f8a0ad9402b682d82250ae4159a9d2b80bbd9d19c5"
    ;;
  Darwin:x86_64)
    printf 'No pinned macOS x86_64 Rivet asset is configured; set RIVET to a verified binary.\n' >&2
    exit 2
    ;;
  Linux:x86_64)
    ASSET="rivet-v${VERSION}-x86_64-unknown-linux-gnu.tar.gz"
    SHA256="917bc604257c3b9d3b7abd57199e2f369b1e2a89364330d65e87c42056547cc6"
    ;;
  Linux:aarch64|Linux:arm64)
    ASSET="rivet-v${VERSION}-aarch64-unknown-linux-gnu.tar.gz"
    SHA256="14e52a7f45f09b1a0b2c8cf6be936fd740314d154f64c080cc16f6278d99fac7"
    ;;
  *)
    printf 'Unsupported platform for the pinned Rivet installer: %s %s\n' "$(uname -s)" "$(uname -m)" >&2
    exit 2
    ;;
esac
ARCHIVE="$TOOLS/$ASSET"
URL="https://github.com/pulseengine/rivet/releases/download/v${VERSION}/${ASSET}"
if [[ ! -f "$ARCHIVE" ]]; then
  curl --fail --location --retry 2 --connect-timeout 30 --max-time 300 --output "$ARCHIVE" "$URL"
fi
if command -v sha256sum >/dev/null 2>&1; then
  printf '%s  %s\n' "$SHA256" "$ARCHIVE" | sha256sum -c -
elif command -v shasum >/dev/null 2>&1; then
  printf '%s  %s\n' "$SHA256" "$ARCHIVE" | shasum -a 256 -c -
else
  printf 'No SHA-256 utility found (need sha256sum or shasum).\n' >&2
  exit 2
fi
tar -xzf "$ARCHIVE" -C "$TOOLS"
RIVET_BIN="$TOOLS/rivet"
if [[ ! -x "$RIVET_BIN" ]]; then
  RIVET_BIN="$(find "$TOOLS" -type f -name rivet -perm -u+x -print -quit)"
fi
if [[ -z "$RIVET_BIN" || ! -x "$RIVET_BIN" ]]; then
  printf 'Rivet executable was not found after extracting %s.\n' "$ASSET" >&2
  exit 2
fi
"$RIVET_BIN" --version
printf 'Set RIVET=%s for scripts/check.sh.\n' "$RIVET_BIN"
