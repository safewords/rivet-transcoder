//! 4:4:4 → 4:2:0 chroma downsample: write both filters' output for
//! measurement, and time box vs Lanczos and Lanczos scalar vs AVX2.
//!
//! ```text
//! downsample_ab <raw yuv444p> <width> <height> <out prefix> [frames] [reps]
//! ```
//!
//! Writes `<prefix>_box.yuv` and `<prefix>_lanczos.yuv` (raw yuv420p, same
//! frame count) so a script can compare them against the 4:4:4 source after a
//! round trip. Timing is paired and
//! alternating with a same-path control, as `tonemap_ab` does.

#[cfg(target_arch = "x86_64")]
mod x86;

fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::main();
    #[cfg(not(target_arch = "x86_64"))]
    eprintln!("this compares the AVX2 path with the scalar one: it needs an x86-64 machine");
}
