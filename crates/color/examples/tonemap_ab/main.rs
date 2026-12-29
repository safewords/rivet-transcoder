//! Scalar vs AVX2 tonemap: agreement on a real clip, and paired timing.
//!
//! ```text
//! tonemap_ab <raw yuv420p10le> <width> <height> [pq|hlg] [frames] [reps]
//! ```
//!
//! Reads up to `frames` frames of raw planar 10-bit 4:2:0, little-endian
//! (`nvdec_dump`'s output for an HDR clip, say), runs both paths on every
//! frame and reports the largest per-sample difference and how many samples
//! differ at all. Then times the two: for each rep both paths run over the
//! same frames, alternating which goes first; the report is the median of the
//! per-rep ratios with the spread, after a same-path control (scalar against
//! scalar) that shows the smallest ratio this machine can resolve. One
//! binary, both paths, no environment variable involved.

#[cfg(target_arch = "x86_64")]
mod x86;

fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::main();
    #[cfg(not(target_arch = "x86_64"))]
    eprintln!("this compares the AVX2 path with the scalar one: it needs an x86-64 machine");
}
