# rivet-cuda

Runs [rivet's kernels](https://github.com/safewords/rivet-kernels) on NVIDIA's
cards through CUDA. Imported as `cuda`.

It is one `gpu::driver::Driver`: how to load libcuda, how the cards are numbered,
and PTX as the form of the kernels. The rest (memory, copies, launches) is
`gpu::driver::ComputeDevice` in
[rivet-gpu](https://github.com/safewords/rivet-gpu), the same for every card.

```rust,ignore
let device = gpu::driver::ComputeDevice::new(&cuda::DRIVER, 0, "av1_enc")?;
```

It needs the NVIDIA driver at run time, and nothing at build time.

**Not NVENC or NVDEC.** Those are the card's fixed-function encoder and decoder,
in [rivet-nvenc](https://github.com/safewords/rivet-nvenc), and share only the
card with this.

## Licence

See [LICENSE.md](LICENSE.md) and [NOTICE](NOTICE).
