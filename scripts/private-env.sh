#!/usr/bin/env bash
# Print the default folder for the Python environment and the tools. It belongs
# to one user, so nobody else on a shared machine can prepare its contents.
# An existing folder is accepted only if it is a real folder, owned by the
# calling user, and closed to everybody else. This doesn't protect against
# other programs of the same user.
set -euo pipefail

root="${TMPDIR:-/tmp}"
root="${root%/}/jepa-ids-uid$(id -u)"
mkdir -m 700 "$root" 2>/dev/null || true
read -r mode _ owner _ <<< "$(ls -ldn "$root" 2>/dev/null)" || true
if [[ ! "${mode:-}" =~ ^drwx--[-S]--- || "$owner" != "$(id -u)" ]]; then
  printf 'Refused: %s must be a folder, not a link, owned by you, with mode 700.\n' "$root" >&2
  exit 2
fi
printf '%s\n' "$root"
