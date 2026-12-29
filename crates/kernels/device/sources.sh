#!/usr/bin/env bash
# The sources of a codec's kernels and their checksums: sources.sh h264|hevc|av1,
# or with _enc for an encoder's.
set -euo pipefail
cd "$(dirname "$0")/../.."
codec=${1%_enc}
case $codec in
  h264 | hevc) dir=h26x/src/gpu/$codec ;;
  av1) dir=av1/src/gpu ;;
esac
{
  echo kernels/device/src/lib.rs
  echo "$dir/kernels.rs"
  if [ -d "$dir/kernels" ]; then find "$dir/kernels" -name '*.rs' | LC_ALL=C sort; fi
  if [ "$1" != "$codec" ]; then find "$dir/enc" -path '*/kernels*' -name '*.rs' | LC_ALL=C sort; fi
} | while read -r f; do cksum "$f"; done
