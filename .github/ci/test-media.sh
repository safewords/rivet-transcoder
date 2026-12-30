#!/usr/bin/env bash
# The clips of the end-to-end tests (safewords/rivet-test-media), at the commit
# in test-media.rev, into test_media/ (or the directory given). Under
# five megabytes; does nothing when they are there already.
#
# Not a submodule: cargo fetches a git dependency's submodules, and what builds
# on rivet has no use for them.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
dir=${1:-$here/../../test_media}
rev=$(cat "$here/test-media.rev")
if [ "$(git -C "$dir" rev-parse HEAD 2>/dev/null)" = "$rev" ] && [ -d "$dir/.git" ]; then
  exit 0
fi
if [ -d "$dir" ] && [ ! -d "$dir/.git" ] && [ -n "$(ls -A "$dir")" ]; then
  echo "$dir holds files of your own: move them, or name another directory" >&2
  exit 1
fi
git init -q "$dir"
git -C "$dir" fetch -q --depth 1 https://github.com/safewords/rivet-test-media.git "$rev"
git -C "$dir" checkout -q --detach FETCH_HEAD
echo "test media: ${rev:0:12} in $dir"
