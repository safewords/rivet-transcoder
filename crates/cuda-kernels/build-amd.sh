#!/usr/bin/env bash
# Compiles the kernels for AMD cards: build-amd.sh [h264|hevc|av1][_enc]...
# (all six by default).
#
# There is no text the driver compiles, as with PTX: each family of chips has
# its own machine code. LLVM's generic targets cover a family each, and the
# families go into one file per codec, in the clang offload bundle format that
# HIP reads and picks from by itself, compressed with zlib. OpenCL on ROCm loads
# the same objects (compute/ocl.rs picks the card's).
#
# Needs a rustup toolchain (RIVET_AMD_TOOLCHAIN, default 1.101.0) with
#   rustup component add rust-src llvm-tools
# and python3.
set -euo pipefail
cd "$(dirname "$0")"
tc=${RIVET_AMD_TOOLCHAIN:-1.101.0}
out=${AMD_OUT:-../codec/src/compute/hip}
target=${CARGO_TARGET_DIR:-target}
# Polaris (RX 400 and 500), which has no generic target; Vega; MI200; MI300; RX 5000; RX 6000; RX 7000; RX 9000.
chips=${RIVET_AMD_CHIPS:-gfx803 gfx9-generic gfx90a gfx9-4-generic gfx10-1-generic gfx10-3-generic gfx11-generic gfx12-generic}
bin=$(dirname "$(rustup which --toolchain "$tc" cargo)")
tools=$(dirname "$(find "$("$bin/rustc" --print sysroot)/lib/rustlib" -path '*/bin/llc' | head -1)")
[ -x "$tools/llc" ] || { echo "no llc: rustup component add llvm-tools --toolchain $tc" >&2; exit 1; }
unset CARGO_PROFILE_RELEASE_LTO CARGO_PROFILE_RELEASE_CODEGEN_UNITS RUSTFLAGS
mkdir -p "$out"
tmp=$(mktemp -d)
trap 'rm -r "$tmp"' EXIT
[ $# -gt 0 ] || set -- h264 hevc av1 h264_enc hevc_enc av1_enc
for codec in "$@"; do
  objects=()
  for chip in $chips; do
    touch src/lib.rs
    PATH="$bin:$PATH" RUSTC_BOOTSTRAP=1 CARGO_TARGET_DIR="$target" RUSTFLAGS="-C target-cpu=$chip" \
      cargo rustc --release -Zbuild-std=core --target amdgcn-amd-amdhsa --features "$codec" \
      -- --emit=llvm-ir="$tmp/$codec.rs.ll" -C lto=off -C linker=true
    python3 global_params.py "$tmp/$codec.rs.ll" "$tmp/$codec.ll"
    # No calls: LLVM does not bound the stack of a kernel that calls through a
    # register, and HIP then guesses at it.
    "$tools/llc" -march=amdgcn -mcpu="$chip" --amdhsa-code-object-version=6 -O3 \
      -amdgpu-function-calls=0 -filetype=obj \
      "$tmp/$codec.ll" -o "$tmp/$codec.o"
    "$tools/rust-lld" -flavor gnu -shared --gc-sections --strip-all "$tmp/$codec.o" -o "$tmp/$chip.so"
    objects+=("$chip=$tmp/$chip.so")
  done
  python3 bundle.py "$out/$codec.bundle.z" "${objects[@]}"
  ./sources.sh "$codec" > "$out/$codec.sources"
done
