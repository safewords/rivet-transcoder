#!/usr/bin/env bash
# rivet as another project's dependency: a crate outside this workspace, which
# therefore gets none of its `[patch]` sections, with the vendor back ends on
# as the transcoder service has them. It fails when a crate that other crates
# name by its git address is named by its path in `[workspace.dependencies]`:
# the project then gets two copies, whose types and features do not meet.
set -euo pipefail
cd "$(dirname "$0")/../.."
export CARGO_TERM_COLOR=always CARGO_PROFILE_DEV_DEBUG=0
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target}/as-a-dependency"
root=$PWD
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
mkdir "$dir/src"
cat > "$dir/Cargo.toml" <<TOML
[package]
name = "uses-rivet"
version = "0.0.0"
edition = "2024"

[dependencies]
bytes = "1"
rivet = { path = "$root/crates/rivet", package = "rivet-transcoder", features = ["nvidia", "amd", "qsv", "image", "server", "batch"] }
codec = { path = "$root/crates/codec", package = "rivet-codec" }
container = { path = "$root/crates/container", package = "rivet-container" }
TOML
# One type from each side of the seam: rivet's own, and one that comes from a
# crate named by its address.
cat > "$dir/src/lib.rs" <<'RS'
pub fn header(data: &bytes::Bytes) -> Option<codec::frame::PixelFormat> {
    let demuxer = container::streaming::demux_streaming(data).ok()?;
    Some(rivet::spec::encoder_input_format(demuxer.header().info.pixel_format))
}
RS
cp Cargo.lock "$dir/"
cd "$dir"
cargo check
twice=$(sed -n 's/^name = "\(rivet-.*\)"/\1/p' Cargo.lock | sort | uniq -d)
[ -z "$twice" ] || { echo "::error::two copies of: $twice"; exit 1; }
