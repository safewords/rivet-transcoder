# rivet-hip

Runs [rivet's kernels](https://github.com/safewords/rivet-kernels) on AMD's cards
through HIP, ROCm's runtime. Imported as `hip`.

It is one `gpu::driver::Driver`: how to load `libamdhip64`, how the cards are
numbered, and machine code as the form of the kernels. The rest (memory, copies,
launches) is `gpu::driver::ComputeDevice` in
[rivet-gpu](https://github.com/safewords/rivet-gpu), the same for every card.

HIP runs few of the cards people have; the others go through
[rivet-opencl](https://github.com/safewords/rivet-opencl).

It needs ROCm's runtime (6 or 7) at run time, and nothing at build time. **It has
not run on a real AMD card yet**: the tests, in rivet-codec, use the stand-in for
ROCm's library in `src/standin.rs` (the feature `stand-in`).

**Not AMF.** That is the card's fixed-function encoder and decoder, in
[rivet-amf](https://github.com/safewords/rivet-amf).

## Licence

See [LICENSE.md](LICENSE.md) and [NOTICE](NOTICE).
