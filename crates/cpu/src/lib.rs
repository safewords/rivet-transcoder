//! What the CPU can do, and how much of it a piece of work may use.
//!
//! - [`simd`]: the vector level this process runs its kernels at, and how
//!   many threads one picture's rows may be split over.
//! - [`threads`]: a thread budget that a caller sets for the work under it.
//!
//! There are no kernels here. `rivet-color`, `rivet-filter`, `rivet-audio` and
//! `rivet-codec` hold theirs and ask this crate which of them to run.

pub mod simd;
pub mod threads;
