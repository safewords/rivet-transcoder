#!/usr/bin/env bash
# rivet's Linux CI, one group per job:
#
#   .github/ci/tests.sh <group>... [--no-run]
#   .github/ci/tests.sh --list
#   .github/ci/tests.sh --affected-by <crate>   the groups that build <crate>
#
# CI runs each group in its own job, in parallel (.github/workflows/ci.yml).
# `--no-run` builds every test binary a group would run and runs nothing: the
# codec repositories call it on a push to their develop, inside a rivet
# checkout at the same path as rivet's CI, so that the shared compile cache
# (sccache, safewords/helm-charts ci-cache) already holds the codec as rivet
# compiles it when rivet's submodule is bumped. That only works if both build
# with the same settings, so every setting the build depends on is HERE, not
# in the workflow: sccache's key includes the compiler arguments and every
# CARGO_* variable.
set -euo pipefail
cd "$(dirname "$0")/../.."

# --release here means release without the fat LTO and the single codegen
# unit of the binary that ships: those make every test binary a whole-program
# optimisation of every codec (minutes each, on one core), and they do not
# change what a test checks. The shipped profile is still built every push
# (the gpu-build job, the binaries the GPU jobs run).
export CARGO_TERM_COLOR=always
export CARGO_PROFILE_RELEASE_LTO=false
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
# Debug and test builds: line tables for backtraces, not full debug info
# (smaller objects to compile, link and cache).
export CARGO_PROFILE_DEV_DEBUG=line-tables-only

NO_RUN=0
SEL=()
AFFECTED_BY=""
while [ $# -gt 0 ]; do
  case "$1" in
    --no-run) NO_RUN=1 ;;
    --list) SEL=(LIST) ;;
    --affected-by) AFFECTED_BY=$2; shift ;;
    *) SEL+=("$1") ;;
  esac
  shift
done

# `t <cargo test args> [-- <test filters>]`: runs the tests, or with --no-run
# builds them (filters dropped).
t() {
  local build=() filters=() past=0 a
  for a in "$@"; do
    if [ "$past" = 1 ]; then filters+=("$a"); elif [ "$a" = -- ]; then past=1; else build+=("$a"); fi
  done
  echo "::group::cargo test ${build[*]}${filters:+ -- ${filters[*]}}"
  if [ "$NO_RUN" = 1 ]; then
    cargo test "${build[@]}" --no-run
  elif [ "${#filters[@]}" -gt 0 ]; then
    cargo test "${build[@]}" -- "${filters[@]}"
  else
    cargo test "${build[@]}"
  fi
  echo "::endgroup::"
}

# The clips of safewords/rivet-test-media, required: without them the tests that
# read real files pass by skipping.
test_media() {
  [ "$NO_RUN" = 1 ] && return
  .github/ci/test-media.sh
  export RIVET_REQUIRE_TEST_MEDIA=1
}

# ---- the groups ---------------------------------------------------------

# Every crate in a repository of its own is tested there, in its own CI: its
# units, its vectors, the outside tools it is checked against. What is here needs
# several of them at once: rivet-codec, which picks a decoder or an encoder, the
# job engine, and whole jobs. A test of one crate alone belongs in its repository.

# The workspace's debug build, and rivet-codec's own unit tests:
# without a card's drivers, and with all of them (they are dlopened, so they build
# and run with no card). Among these: AMD's drivers through stand-ins, and that
# rivet-kernels was compiled from the codecs' source as it is.
group_codec_lib() {
  echo "::group::cargo build --workspace"
  cargo build --workspace --locked
  echo "::endgroup::"
  .github/ci/linked-with-mold.sh "${CARGO_TARGET_DIR:-target}/debug/rivet"
  t -p rivet-codec --lib --features serde --locked
  t -p rivet-codec --lib --features serde,qsv,nvidia,amd --locked
}

# rivet-codec's integration tests: the software encoders and decoders end to
# end (odd sizes, AV1 / H.26x round trips, the native codecs in their
# containers; the GPU ones build to nothing without their features), and
# FLAC / ALAC bit-exact both ways against the flac CLI and Apple's
# alacconvert through rivet's MP4 and Matroska code (mkvmerge) — required.
group_codec_tests() {
  RIVET_REQUIRE_LOSSLESS_ORACLES=1 t -p rivet-codec --release --features serde --locked --tests
  # The decoders and encoders of a card's general cores against the software
  # decoders, their kernels run on the CPU (no runner here has a card).
  t -p rivet-codec --release --features serde,nvidia,amd --locked --test card_decode --test card_encode
  # The same through OpenCL and the kernels' SPIR-V, on Intel's OpenCL for
  # CPUs. It compiles the kernels first, which takes it a while.
  if [ "$NO_RUN" != 1 ]; then
    .github/ci/deps.sh ocl-icd-libopencl1 clinfo
    OPENCL=$(.github/ci/intel-opencl.sh "${RUNNER_TEMP:-/tmp}/intel-opencl")
    OCL_ICD_VENDORS=$OPENCL/vendors
    LD_LIBRARY_PATH="$OPENCL:${LD_LIBRARY_PATH:-}"
    export OCL_ICD_VENDORS LD_LIBRARY_PATH
  fi
  # Its vectorizer is the CPU's own, and most of the time it takes to compile.
  CL_CONFIG_CPU_VECTORIZER_MODE=1 RIVET_COMPUTE=opencl RIVET_OPENCL_ANY=1 RIVET_REQUIRE_CARD=1 \
    t -p rivet-codec --release --features serde,qsv --locked --test card_decode --test card_encode --test card_many -- --nocapture
  # And through Vulkan and its shaders, on Mesa's software device.
  if [ "$NO_RUN" != 1 ]; then
    .github/ci/deps.sh libvulkan1 mesa-vulkan-drivers
  fi
  RIVET_COMPUTE=vulkan RIVET_VULKAN_ANY=1 RIVET_REQUIRE_CARD=1 \
    t -p rivet-codec --release --features serde,qsv --locked --test card_decode --test card_encode -- --nocapture
}

# rivet-transcoder's unit tests. Still images included: every format
# through rivet's own codecs, AVIF through rivet's own AV1 encoder and
# decoder, stills from a clip made by rivet's own H.264 encoder.
group_transcoder_lib() {
  test_media
  t -p rivet-transcoder --lib --features server,batch,ipc,thumbnail,image,ndi --locked
  # The loopback through NDI's runtime, which says SKIP on a runner without one.
  t -p rivet-transcoder --test ndi_loopback --features ndi,batch,server --locked
}

# End-to-end jobs on synthetic sources. Inputs made by rivet's own encoders
# (tests/common/synth.rs): fitted geometry, DTS input, an HLS bitrate
# ladder, every audio codec in every file it goes in (read back and decoded
# by rivet); MediaInfo reading rivet's MP4s and MKVToolNix rivet's WebMs
# (required here); every video codec's output through the job engine,
# demuxed and decoded by rivet with PSNR against the source; the AV1 PSNR /
# SSIM gate on the software encoder. And the rest of the crate's integration
# tests that need no GPU: the AV1 encode / mux / decode chain on a pattern
# (e2e, fidelity_pattern, fidelity_sanity), the binary never writing over its
# input and writing each HLS file whole (output_overwrite), the HTTP API
# (server_api). And whole jobs through the program, from a file of every
# container and codec to every codec, judged by what is seen and heard in the
# output (media_e2e). Only cbr_rates is left out: it is the Intel GPU jobs' (QSV
# rate control) and skips without the card.
group_transcoder_e2e() {
  test_media
  RIVET_REQUIRE_MEDIAINFO=1 RIVET_REQUIRE_MKVTOOLNIX=1 \
    t -p rivet-transcoder --release --locked --features h26x-fallback,av1-sw-fallback,image,server,batch \
      --test fit_e2e --test dts_audio --test hls_rates --test fidelity_mediainfo --test audio_codecs_e2e \
      --test new_codecs_e2e --test fidelity_psnr_ssim --test e2e --test fidelity_pattern \
      --test fidelity_sanity --test output_overwrite --test server_api --test media_e2e
}

ALL=(codec-lib codec-tests transcoder-lib transcoder-e2e)

# The packages each group builds, for --affected-by: `*` is every workspace
# member (codec-lib's `cargo build --workspace`).
declare -A PKGS=(
  [codec-lib]="*"
  [codec-tests]="rivet-codec"
  [transcoder-lib]="rivet-transcoder"
  [transcoder-e2e]="rivet-transcoder"
)
if [ -n "$AFFECTED_BY" ]; then
  for g in "${ALL[@]}"; do
    for p in ${PKGS[$g]}; do
      case "$p" in
        "*") hit=1 ;;
        *) cargo tree --locked -e normal,build,dev -p "$p" -i "$AFFECTED_BY" >/dev/null 2>&1 && hit=1 || hit=0 ;;
      esac
      if [ "$hit" = 1 ]; then echo "$g"; break; fi
    done
  done
  exit 0
fi

if [ "${SEL[0]:-}" = LIST ]; then printf '%s\n' "${ALL[@]}"; exit 0; fi
[ "${#SEL[@]}" -gt 0 ] || { echo "usage: $0 <group>... [--no-run] | all | --list" >&2; exit 2; }
[ "${SEL[0]}" = all ] && SEL=("${ALL[@]}")
for g in "${SEL[@]}"; do
  fn="group_${g//-/_}"
  declare -F "$fn" >/dev/null || { echo "unknown group: $g (groups: ${ALL[*]})" >&2; exit 2; }
  echo "== $g"
  "$fn"
done
