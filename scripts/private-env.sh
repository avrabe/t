#!/usr/bin/env bash
# Private per-UID default root for the jepa-ids environment (default venv and
# tools directory). Executed as a subprocess by the boot/check/install scripts
# only when the explicit JEPA_IDS_VENV / JEPA_IDS_TOOLS overrides are unset:
#
#   VENV="${JEPA_IDS_VENV:-$(bash "$ROOT/scripts/private-env.sh")/venv}"
#
# The default root is "${TMPDIR:-/tmp}/jepa-ids-uid$(id -u)", stable per UID so
# boot and check agree on it. It is created with umask 077 (mode 0700) and
# refused with a nonzero exit and a clear error when it already exists as a
# symlink, as a non-directory, under foreign ownership, or with insecure
# permissions. This stops another local user from pre-creating or reading the
# default environment on a shared machine.
#
# Boundary, stated honestly: this does NOT protect against a same-UID attacker,
# and no such protection is claimed. There is also an unavoidable check-then-use
# window between validation and use.
set -euo pipefail

base="${TMPDIR:-/tmp}"
base="${base%/}"
root="$base/jepa-ids-uid$(id -u)"
uid="$(id -u)"

if [[ -L "$root" ]]; then
  printf 'jepa-ids: refusing private root %s: it is a symlink\n' "$root" >&2
  exit 2
fi
if [[ -e "$root" && ! -d "$root" ]]; then
  printf 'jepa-ids: refusing private root %s: it exists and is not a directory\n' "$root" >&2
  exit 2
fi
if [[ ! -d "$root" ]]; then
  if ! ( umask 077 && mkdir -p "$root" ); then
    printf 'jepa-ids: cannot create private root %s\n' "$root" >&2
    exit 2
  fi
fi

# GNU stat (Linux) uses -c; BSD stat (macOS) uses -f. Probe -c first: it fails
# on BSD stat, and GNU stat always accepts it, so each branch is only reached
# through its own syntax.
if ids="$(stat -c '%u %a' "$root" 2>/dev/null)"; then
  :
elif ids="$(stat -f '%u %Lp' "$root" 2>/dev/null)"; then
  :
else
  printf 'jepa-ids: cannot stat private root %s (need GNU or BSD stat)\n' "$root" >&2
  exit 2
fi
owner="${ids%% *}"
mode="${ids##* }"

if [[ "$owner" != "$uid" ]]; then
  printf 'jepa-ids: refusing private root %s: owned by uid %s, expected %s\n' "$root" "$owner" "$uid" >&2
  exit 2
fi
if [[ "$mode" != "700" ]]; then
  printf 'jepa-ids: refusing private root %s: mode %s is insecure, expected 700\n' "$root" "$mode" >&2
  exit 2
fi

printf '%s\n' "$root"
