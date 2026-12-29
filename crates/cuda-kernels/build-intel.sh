#!/usr/bin/env bash
# Compiles the kernels to SPIR-V for Intel cards, for OpenCL to load:
#   build-intel.sh [h264|hevc|av1][_enc]...   (all six by default)
#
# rustc has no such target. Its IR for NVIDIA is retargeted as text
# (retarget.py, which stops at what it does not know), LLVM's SPIR-V back end
# compiles that, and check_spv.py reads the result back on its own terms.
#
# Needs a rustup toolchain (RIVET_SPV_TOOLCHAIN, default 1.101.0) with
#   rustup target add nvptx64-nvidia-cuda
# an LLVM 22 with the SPIR-V target (LLVM_BIN; the toolchain's own llc has
# none), and python3.
set -euo pipefail
cd "$(dirname "$0")"
tc=${RIVET_SPV_TOOLCHAIN:-1.101.0}
llvm=${LLVM_BIN:-/opt/homebrew/opt/llvm@22/bin}
out=${SPV_OUT:-../codec/src/compute/spv}
target=${CARGO_TARGET_DIR:-target}
bin=$(dirname "$(rustup which --toolchain "$tc" cargo)")
unset CARGO_PROFILE_RELEASE_LTO CARGO_PROFILE_RELEASE_CODEGEN_UNITS RUSTFLAGS
mkdir -p "$out"
tmp=$(mktemp -d)
trap 'rm -r "$tmp"' EXIT
# -disable-lsr: llc's loop strength reduction makes integers of odd widths (i31),
# which its SPIR-V back end then widens WITHOUT a mask. The check below is of the
# machine IR just before it does, so one from anywhere else stops the build too.
# -disable-cgp: CodeGenPrepare has nothing to offer here, and makes OpIAddCarry.
llc() { "$llvm/llc" -mtriple=spirv64v1.2-unknown-unknown -O2 -disable-lsr -disable-cgp -verify-machineinstrs "$@"; }
[ $# -gt 0 ] || set -- h264 hevc av1 h264_enc hevc_enc av1_enc
for c in "$@"; do
  touch src/lib.rs
  PATH="$bin:$PATH" RUSTC_BOOTSTRAP=1 CARGO_TARGET_DIR="$target" cargo rustc -q --release \
    --target nvptx64-nvidia-cuda --features "$c,spirv" -- \
    -A warnings --emit=llvm-ir="$tmp/$c.nv.ll" -C lto=off -C linker=true
  python3 retarget.py "$tmp/$c.nv.ll" "$tmp/$c.ll"
  # No switches: SPIR-V names a block that several cases go to once in a phi,
  # LLVM wants it once per case, and Intel's translator between the two does not
  # make up for it: its compiler then crashes. check_spv.py refuses them.
  "$llvm/opt" -S -passes=lower-switch,verify "$tmp/$c.ll" -o "$tmp/$c.low.ll"
  llc -print-before=spirv-prelegalizer -filetype=obj "$tmp/$c.low.ll" -o "$tmp/$c.spv" 2> "$tmp/$c.mir" \
    || { grep -m5 -E 'ERROR|^\*\*\*' "$tmp/$c.mir" >&2; exit 1; }
  if sed -E 's/"[^"]*"//g; s/[%@][-a-zA-Z$._0-9]+//g' "$tmp/$c.mir" \
    | grep -wE -m3 's(2|3|4|5|6|7|9|1[0-57-9]|2[0-9]|3[013-9]|[45][0-9]|6[0-35-9]|[7-9][0-9]|[1-9][0-9]{2,})' >&2; then
    echo "$c: llc made an integer of an odd width" >&2; exit 1
  fi
  python3 check_spv.py "$tmp/$c.spv"
  python3 -c 'import sys, zlib; open(sys.argv[2], "wb").write(zlib.compress(open(sys.argv[1], "rb").read(), 9))' \
    "$tmp/$c.spv" "$out/$c.spv.z"
  ./sources.sh "$c" > "$out/$c.sources"
  echo "$out/$c.spv.z: $(wc -c < "$tmp/$c.spv") bytes, $(wc -c < "$out/$c.spv.z") compressed"
done
