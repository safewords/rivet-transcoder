#!/usr/bin/env bash
# The sources of a codec's PTX and their checksums: sources.sh h264|hevc|av1.
set -euo pipefail
cd "$(dirname "$0")/.."
case $1 in
  h264 | hevc) dir=h26x/src/gpu/$1 ;;
  av1) dir=av1/src/gpu ;;
esac
{
  echo cuda-kernels/src/lib.rs
  echo "$dir/kernels.rs"
  if [ -d "$dir/kernels" ]; then find "$dir/kernels" -name '*.rs' | LC_ALL=C sort; fi
} | while read -r f; do cksum "$f"; done
