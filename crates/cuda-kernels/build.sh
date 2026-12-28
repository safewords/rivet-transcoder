#!/usr/bin/env bash
# Compiles the kernels to PTX: build.sh [h264|hevc|av1][_enc]...
# (the decoders' and the encoders' by default).
#
# Needs a rustup toolchain (RIVET_PTX_TOOLCHAIN, default 1.101.0) with
#   rustup target add nvptx64-nvidia-cuda
#   rustup component add llvm-tools
# rustc itself no longer targets cards older than sm_70 (Volta), so it stops
# at bitcode, and the toolchain's own llc (of the same LLVM; an older one
# cannot read the bitcode) writes the PTX for sm_50 (Maxwell), which every
# later card runs too.
set -euo pipefail
cd "$(dirname "$0")"
tc=${RIVET_PTX_TOOLCHAIN:-1.101.0}
out=${PTX_OUT:-../codec/src/decode/cuda/ptx}
target=${CARGO_TARGET_DIR:-target}
bin=$(dirname "$(rustup which --toolchain "$tc" cargo)")
llc=${LLC:-$(find "$("$bin/rustc" --print sysroot)/lib/rustlib" -path '*/bin/llc' | head -1)}
[ -x "$llc" ] || { echo "no llc: rustup component add llvm-tools --toolchain $tc" >&2; exit 1; }
# These would change the bitcode, or keep it from being written.
unset CARGO_PROFILE_RELEASE_LTO CARGO_PROFILE_RELEASE_CODEGEN_UNITS RUSTFLAGS
mkdir -p "$out"
[ $# -gt 0 ] || set -- h264 hevc av1 h264_enc hevc_enc av1_enc
for codec in "$@"; do
  # cargo writes the bitcode only when it compiles, so always compile.
  touch src/lib.rs
  # The features are unstable ones; this lets a stable toolchain use them.
  PATH="$bin:$PATH" RUSTC_BOOTSTRAP=1 CARGO_TARGET_DIR="$target" cargo rustc --release \
    --target nvptx64-nvidia-cuda --features "$codec" -- --emit=llvm-bc="$PWD/$codec.bc" -C lto=off
  "$llc" -march=nvptx64 -mcpu=sm_50 -mattr=+ptx60 -O3 "$codec.bc" -o "$out/$codec.ptx"
  rm -f "$codec.bc"
  # What it was made from: a test of rivet-codec's compares this with the
  # sources, so that a kernel cannot change without its PTX.
  ./sources.sh "$codec" > "$out/$codec.sources"
  echo "$out/$codec.ptx: $(grep -c '^\.visible \.entry' "$out/$codec.ptx") kernels, $(wc -c < "$out/$codec.ptx") bytes"
done
