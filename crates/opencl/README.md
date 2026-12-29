# rivet-opencl

Runs [rivet's kernels](https://github.com/safewords/rivet-kernels) on Intel's and
AMD's cards through OpenCL. Imported as `opencl`.

It is one `gpu::driver::Driver`: how to load the OpenCL loader, how the cards are
found, and which form of the kernels each takes. The rest (memory, copies,
launches) is `gpu::driver::ComputeDevice` in
[rivet-gpu](https://github.com/safewords/rivet-gpu), the same for every card.

| Card | Driver | Kernels |
|---|---|---|
| Intel | `intel-opencl-icd` | SPIR-V |
| AMD | Mesa's, `mesa-opencl-icd` with `RUSTICL_ENABLE=radeonsi` | SPIR-V |
| AMD | ROCm's, `rocm-opencl-runtime` | machine code (the feature `amd`) |

It needs a loader and one of those at run time, and nothing at build time. It is
proven on an Intel Arc A310. **It has not run on a real AMD card yet**: the
tests, in rivet-codec, use the stand-in in `src/standin.rs` (the feature
`stand-in`).

**Not QSV.** That is an Intel card's fixed-function encoder and decoder, in
[rivet-qsv](https://github.com/safewords/rivet-qsv).

## Licence

See [LICENSE.md](LICENSE.md) and [NOTICE](NOTICE).
