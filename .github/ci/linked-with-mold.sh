#!/usr/bin/env bash
# Fails when a binary was not linked with mold: linked-with-mold.sh <binary>
#
# The runner image sets mold as the linker (safewords/actions-runner-image, in
# ~/.cargo/config.toml). A RUSTFLAGS in a job's environment, or rustflags for
# the same target in this repository's .cargo/config.toml, would quietly undo
# that. Every linker signs its work in the .comment section.
set -euo pipefail
[ "$(uname -s)" = Linux ] || { echo "not Linux: mold does not apply"; exit 0; }
signed=$(readelf -p .comment "$1")
if grep -q mold <<<"$signed"; then
  echo "$1: linked with $(grep -o 'mold [0-9.]*' <<<"$signed" | head -1)"
else
  echo "::error::$1 was not linked with mold" >&2
  echo "$signed" >&2
  exit 1
fi
