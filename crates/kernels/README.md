# rivet-kernels

rivet's GPU kernels for H.264, HEVC and AV1, compiled for the cards that run
them. Imported as `kernels`.

| Folder | Form | For | Loaded by | Made by |
|---|---|---|---|---|
| `src/ptx` | PTX, which the driver compiles | NVIDIA | [rivet-cuda](https://github.com/safewords/rivet-cuda) | `device/build.sh` |
| `src/amd` | machine code, one object for each family of chips | AMD | [rivet-hip](https://github.com/safewords/rivet-hip), [rivet-opencl](https://github.com/safewords/rivet-opencl) | `device/build-amd.sh` |
| `src/spirv` | SPIR-V, which the driver compiles | Intel, AMD through Mesa | [rivet-opencl](https://github.com/safewords/rivet-opencl) | `device/build-intel.sh` |

The drivers call this crate; it calls none of them, and no codec.

## Where the source is

The kernels are plain Rust in the codecs that use them, `src/gpu` of
[rivet-h26x](https://github.com/safewords/rivet-h26x-codecs) and of
[rivet-av1](https://github.com/safewords/rivet-av1), since a codec also runs
them on the CPU in its tests. `device/` is a crate for cards alone that takes
those files in by path and gives each kernel an entry point.

So only a rebuild needs the codecs. It looks for them beside this repository, as
they are in rivet-transcoder:

```text
crates/
  av1/       rivet-av1
  h26x/      rivet-h26x-codecs
  kernels/   this repository
```

## Rebuilding

After a kernel's source has changed, in `crates/kernels/device`:

```sh
./build.sh av1 av1_enc        # NVIDIA
./build-amd.sh av1 av1_enc    # AMD: about eight minutes for all six
./build-intel.sh av1 av1_enc  # Intel
```

Each script says at its top what it needs. Without names it builds all six. To
be quicker, run one name in each of several shells, each with its own
`CARGO_TARGET_DIR`.

Beside each result a `.sources` file has the checksums of what it was made from.
A test of rivet-codec's compares them with the codecs' source, so a kernel
cannot change without its builds. That test is not here because this repository
does not have the source.

## Features

`ptx`, `amd` and `spirv` choose what is compiled in; a program carries only the
forms its drivers load. `sources` adds the checksums, for the test.

## Licence

See [LICENSE.md](LICENSE.md) and [NOTICE](NOTICE).
