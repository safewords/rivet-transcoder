# rivet-cpu

How **[rivet](https://github.com/safewords/rivet-transcoder)** uses the CPU.
Imported as `cpu`.

- **`cpu::simd`**: the vector level of this machine (`scalar`, AVX2, AVX-512),
  capped by `RIVET_PIPE_MAX_SIMD`, and how many threads one picture's rows may
  be split over (`RIVET_PIPE_THREADS`).
- **`cpu::threads`**: a thread budget. A caller that runs several jobs at once
  sets one, and the code under it stays within it.

It holds no kernels. Those are in the crates that use it: `rivet-color`,
`rivet-filter` and `rivet-audio`, and `rivet-codec` for the thread budget.

[How the crates fit together](https://github.com/safewords/rivet-transcoder/blob/develop/docs/crates.md)
