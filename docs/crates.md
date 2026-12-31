# The crates: who depends on whom, and why

A guide for people changing rivet. [architecture.md](architecture.md) says what
each crate does; this page says why the lines between them run where they do,
and explains the ones that look odd at first.

An arrow always means "has this crate in its `Cargo.toml`". `A --> B`: A calls
B, and B knows nothing of A.

| Directory | Package | Imported as |
|---|---|---|
| `crates/rivet` | `rivet-transcoder` | `rivet` |
| `crates/codec` | `rivet-codec` | `codec` |
| `crates/transcribe` | `rivet-transcribe` | `transcribe` |
| `crates/container` | `rivet-container` | `container` |
| `crates/png` | `rivet-png` | `rpng` |
| `crates/<name>` | `rivet-<name>` | `<name>` |

`rivet-transcoder`, `rivet-codec` and `rivet-transcribe` are in this
repository. Every other crate is a repository of its own, a
[submodule](#submodules) here — including `rivet-container`,
`rivet-cmaf`, `rivet-quality` and `rivet-bitstream`.

## From the top

```mermaid
flowchart TD
    T["rivet-transcoder<br/>jobs, scheduling, CLI, HTTP"]
    T --> C["rivet-codec<br/>picks a decoder or an encoder"]
    T --> K["rivet-container<br/>reads and writes files"]
    T -. "image, thumbnail" .-> S["still images:<br/>next graph"]
    T -. "ndi" .-> ND["rivet-ndi"]
    C --> F["rivet-frame<br/>shared types"]
    K --> F
    C --> H["rivet-h26x"]
    C --> V["rivet-av1<br/>rivet-vp8<br/>rivet-vp9<br/>rivet-mpeg2<br/>rivet-mpeg4<br/>rivet-prores"]
    C --> A["rivet-audio<br/>rivet-color<br/>rivet-filter"]
    C -. "nvidia, amd, qsv" .-> D["drivers for cards:<br/>see below"]
    A -- "rivet-audio" --> VO["rivet-vorbis"]
    K -- "SPS parser only" --> H
    K -- "Ogg pages, packet durations" --> VO
```

Dotted lines are optional, each behind the feature named on it.

A video job goes: `rivet-container` takes the file apart, `rivet-codec`
decodes, `rivet-transcoder` filters and shares out the work, `rivet-codec`
encodes, `rivet-container` writes the file. `rivet-codec` and
`rivet-container` never call each other. `rivet-transcoder` passes the data
between them, as `rivet-frame`'s types.

## Why `rivet-transcoder` calls some codec crates itself

Video and audio go through `rivet-codec`, always. It is there to choose: which
card, fixed function or general cores or CPU, what to fall back to, and one
`Decoder` and `Encoder` trait over all of them.

Still images have none of that to choose, so
[`crates/rivet/src/image/`](../crates/rivet/src/image/mod.rs) calls their crates
directly. A picture is one whole file in and one block of RGBA out, with
transparency, orientation and a colour profile that video frames do not carry.
The crates are optional, behind the `image` feature.

```mermaid
flowchart LR
    T["rivet-transcoder<br/>src/image, src/avif.rs"]
    T -- "JPEG, PNG, WebP: in and out" --> I["rivet-jpeg<br/>rivet-png<br/>rivet-webp"]
    T -- "GIF, BMP, TIFF, JPEG XL: in" --> J["rivet-gif<br/>rivet-bmp<br/>rivet-tiff<br/>rivet-jpegxl"]
    T -- "AVIF: out" --> AV["rivet-av1"]
    T -- "AVIF, HEIC: in" --> C["rivet-codec"]
    C --> AV
    C --> H["rivet-h26x"]
    I -- "rivet-webp only: lossy WebP is a VP8 key frame" --> VP["rivet-vp8"]
```

AVIF and HEIC are where the two meet. Each is a video codec's key frame in a
HEIF file:

- **Read:** `src/image/heif.rs` opens the file, and `rivet-codec` decodes the
  picture, on a card if there is one. That is a choice, so it goes through the
  crate that chooses.
- **Written:** `src/avif.rs` calls `rivet-av1` directly. It is always the CPU
  encoder, with still-picture settings, so there is nothing to choose.
  Thumbnails are written this way too, which is why the `thumbnail` feature
  brings in `rivet-av1`.

Two more that skip `rivet-codec`, or seem to:

- `rivet-ndi` is not a codec. It receives and sends live pictures over a
  network, so it stands beside `rivet-container`.
- `rivet-png` also serves two small things: `rivet-filter` reads the logo of
  the `overlay` filter with it, and `rivet-kernels` unpacks the compiled kernels,
  which are stored with the same compression PNG uses.

## Why some crates need `rivet-frame` and others do not

`rivet-frame` holds the types rivet's own layers hand each other: `VideoFrame`,
`StreamInfo`, `PixelFormat`, `ColorMetadata`, `EncodedPacket`. It depends on
`bytes` and nothing else.

**The rule: a crate that speaks rivet's types needs it. A crate that only
speaks its own format does not.**

| Crate | `rivet-frame`? | Because |
|---|:---:|---|
| `rivet-codec`, `rivet-backend` | yes | The traits take and return `VideoFrame` and `EncodedPacket` |
| `rivet-nvenc`, `rivet-amf`, `rivet-qsv` | yes | The card is given a whole picture |
| `rivet-cuda`, `rivet-hip`, `rivet-opencl`, `rivet-vulkan` | no | The card is given buffers and numbers |
| `rivet-vulkan-video` | no | The card is given slices, by `rivet-h26x`, which has the picture |
| `rivet-container` | yes | It returns `StreamInfo` and is given packets to write |
| `rivet-bitstream`, `rivet-cmaf` | yes | A sample entry states the colour, as `ColorMetadata` |
| `rivet-color`, `rivet-filter`, `rivet-quality`, `rivet-hooks` | yes | They work on, or hand out, a `VideoFrame` |
| `rivet-cpu`, `rivet-audio`, `rivet-metadata` | no | They never see a picture |
| `rivet-av1`, `rivet-h26x`, every other codec | no | Each is a library of its own, with its own types |
| `rivet-transcoder` | through `rivet-codec` | `codec::frame` is `rivet-frame`, re-exported |

The codecs stay free of it so that they can be used without rivet:
`rivet-av1` and `rivet-h26x` are also what the browser players are built on.
Someone has to translate, and that is `rivet-codec`: `av1_sw.rs`,
`h26x_sw.rs` and the other `*_sw.rs` files in `src/decode` and `src/encode`
turn a `VideoFrame` into the codec's own picture and back.

> `rivet-av1` has a module called `frame` and a type called `Frame`. They are
> its own, and have nothing to do with `rivet-frame`.

It is a crate, rather than a module of `rivet-codec`, because of
`rivet-container`. A browser can use the container code, but `rivet-codec`
loads graphics drivers and does not build for WebAssembly. With the types
outside it, `rivet-container` does not need `rivet-codec`.

## What came out of the three big crates

Work that needs no knowledge of the rest is a crate of its own. The crate it
came from re-exports it, so the old paths still work, and turns on its
features.

| Crate | Holds | Still found at |
|---|---|---|
| `rivet-cpu` | The SIMD level and the thread budget | `codec::simd`, `codec::threads` |
| `rivet-color` | Scaling, colour conversion, bit depth, tone mapping | `codec::colorspace`, `codec::tonemap` |
| `rivet-filter` | The video filters and denoisers | `codec::filter` |
| `rivet-audio` | One interface over the audio codecs; resampling, remixing | `codec::audio` |
| `rivet-quality` | PSNR and SSIM between two pictures | `codec::quality` |
| `rivet-metadata` | Location, device, dates and tags in files | `container::metadata` |
| `rivet-bitstream` | Coded streams as MP4 carries them: parameter sets, sync headers, sample entries, edit lists | `container::{aac_asc, ac3_sync, dts_sync, edit, language, mpeg_es, nal_mux, reorder, vpx}`, `container::AudioInfo` |
| `rivet-cmaf` | Segments, HLS playlists, segmented WebVTT, where the files go | `container::{cmaf, hls, webvtt, output_fs, atomic}` |
| `rivet-hooks` | What a user plugs into a job | `rivet::hooks` |

```mermaid
flowchart TD
    T["rivet-transcoder"] --> C["rivet-codec"]
    T --> K["rivet-container"]
    T --> HO["rivet-hooks"]
    HO --> A
    HO --> F
    C --> CO["rivet-color"]
    C --> FI["rivet-filter"]
    C --> A["rivet-audio"]
    C --> Q["rivet-quality"]
    Q --> F
    K --> M["rivet-metadata"]
    K --> B["rivet-bitstream"]
    K --> CM["rivet-cmaf"]
    CM --> B
    CM --> F
    B --> F
    CO --> CPU["rivet-cpu"]
    FI --> CPU
    A --> CPU
    C --> CPU
    CO --> F["rivet-frame"]
    FI --> F
    FI -- "logos" --> P["rivet-png"]
    A --> AC["rivet-aac, rivet-ac3<br/>rivet-dts, rivet-opus<br/>rivet-mp3, rivet-vorbis<br/>rivet-lossless"]
```

Three things that look odd:

- **The MP3 frame header is in `rivet-metadata`.** Encoders leave their name
  between MP3 frames, so finding it means reading the headers.
  `rivet-container`, which reads and writes the files, takes it from there.
- **`rivet-bitstream` writes MP4 boxes.** It knows no file format, but a
  sample entry (`avc1` with its `avcC`, `mp4a` with its `esds`) is a codec's
  configuration in the form MP4 and CMAF share, so both writers take it there.
- **`rivet-hooks` does not know a file format.** Its set of hooks is
  `Hooks<S>`, and `S` says what a file's first bytes look like.
  `rivet::hooks::Hooks` is that set with rivet's own formats.

## Two ways to use a card

A graphics card offers two separate things, and rivet treats them separately:

- **Fixed function:** the card has a circuit for the codec. We hand it a
  picture or a stream and get the result. NVENC, NVDEC, AMF and QSV, each the
  vendor's own library; and Vulkan Video, which reaches the same decoder with the
  card's ordinary driver, if a switch asks for it.
- **General cores:** we run our own codec's code on the card, for what the
  circuit does not take. CUDA, HIP, OpenCL and Vulkan. Off unless a `RIVET_*` switch,
  or the encoder's name, asks for it.

```mermaid
flowchart TD
    C["rivet-codec<br/>decode/mod.rs<br/>encode/mod.rs"]
    C -- "1. fixed function" --> N["rivet-nvenc<br/>rivet-amf<br/>rivet-qsv"]
    N --> D1["the vendor's driver:<br/>the whole codec is in the card"]
    C -- "1b. the same decoder through Vulkan, if switched on" --> H["rivet-h26x<br/>headers and references, on the CPU"]
    H --> V["rivet-vulkan-video"]
    V --> D1
    C -- "2. general cores, if switched on" --> G["compute/mod.rs:<br/>puts a codec and a driver together"]
    G --> L["rivet-av1<br/>rivet-h26x<br/>headers and entropy coding, on the CPU"]
    G --> R["rivet-cuda<br/>rivet-hip<br/>rivet-opencl<br/>rivet-vulkan"]
    R --> D2["the vendor's driver:<br/>runs our kernels"]
    C -- "3. CPU" --> S["*_sw.rs"]
    S --> L2["rivet-av1<br/>rivet-h26x<br/>all on the CPU"]
```

That is the usual order. A job that names an encoder, or a spec that says how
to spread the work over cards, comes first, and encoding falls back to the CPU
only with the `*-fallback` features.

So **NVENC does not use `rivet-av1`**: NVIDIA's circuit is a complete AV1
encoder. CUDA does use it, because there the codec is ours. The same split
explains the types: fixed function takes a whole `VideoFrame`, while the
general cores only see buffers and numbers.

## The drivers for fixed function

```mermaid
flowchart TD
    C["rivet-codec"] -- "nvidia" --> NV["rivet-nvenc<br/>NVENC and NVDEC"]
    C -- "amd" --> AM["rivet-amf"]
    C -- "qsv" --> QS["rivet-qsv"]
    C --> B["rivet-backend"]
    NV --> B
    AM --> B
    QS --> B
    NV --> G["rivet-gpu"]
    AM --> G
    QS --> G
    B --> F["rivet-frame"]
    B --> G
```

`rivet-backend` says what an encoder and a decoder are: the `Encoder` and
`Decoder` traits, `EncoderConfig`, and `tuning`, which turns a quality target
into each vendor's numbers. A driver implements the traits. `rivet-codec`
implements them for the CPU codecs, and picks.

`rivet-backend` is not a part of `rivet-codec`, because then a driver would
depend on the crate that depends on it. It is not a part of `rivet-frame`,
because `rivet-container` needs the types and no encoder.

(The drivers use `rivet-frame` themselves too; the arrow is left out.)

## The drivers for general cores

```mermaid
flowchart TD
    C["rivet-codec"] -- "nvidia" --> CU["rivet-cuda"]
    C -- "amd" --> HI["rivet-hip"]
    C -- "amd, qsv" --> OC["rivet-opencl"]
    C -- "amd, nvidia, qsv" --> VK["rivet-vulkan"]
    C --> AV["rivet-av1<br/>rivet-h26x"]
    CU -- "PTX" --> KE["rivet-kernels"]
    HI -- "AMD machine code" --> KE
    OC -- "SPIR-V, AMD machine code" --> KE
    CU --> G["rivet-gpu"]
    HI --> G
    OC --> G
    AV --> G
```

**No driver depends on a codec, and no codec on a driver.** They meet in
`rivet-codec`, through `rivet-gpu`:

- `gpu::Device` is a small trait: make a buffer, copy, run this kernel.
  `rivet-av1` and `rivet-h26x` are written against it and take whatever
  implements it. With `rivet-gpu`'s default features off, as they have it, it
  has no dependencies.
- `gpu::HostDevice` implements it on the CPU. The codecs' tests use it, so all
  but the vendor's compiler can be tested without a card.
- `gpu::driver::ComputeDevice` implements it on a card: memory, staging of
  copies, pacing of launches. It is one for all vendors, over a table of
  functions, a `gpu::driver::Driver`.
- `rivet-cuda`, `rivet-hip`, `rivet-opencl` and `rivet-vulkan` are each such a table: how the
  library is loaded, how the cards are numbered, which form of the kernels it
  takes. That is why they are small. A new way to run kernels is one more.
- `gpu::cards` is the list of the machine's cards, for everybody.

## Why `rivet-kernels` is the way it is

A **kernel** is a function that runs on the card. Ours are ordinary Rust, in the
codec they belong to: `crates/av1/src/gpu` and `crates/h26x/src/gpu`.
`rivet-kernels` has them compiled, for all three vendors, and has the build that
does it, in `device/`:

```mermaid
flowchart LR
    SRC["rivet-av1<br/>rivet-h26x<br/>kernel source, src/gpu"] -. "read by path,<br/>only to rebuild" .-> B["rivet-kernels<br/>device/"]
    B -- "build.sh" --> P["src/ptx"]
    B -- "build-amd.sh" --> H["src/amd"]
    B -- "build-intel.sh" --> I["src/spirv"]
    B -- "build-intel.sh" --> M["src/mesa"]
    B -- "build-intel.sh" --> V["src/vulkan"]
    P --> CU["rivet-cuda"]
    H --> HI["rivet-hip"]
    H --> OC["rivet-opencl"]
    I --> OC
    M --> OC
    V --> VK["rivet-vulkan"]
```

- **The drivers depend on it, not the reverse.** A driver needs something to
  run; the kernels are files and do not care who runs them.
- **It is one crate, not a part of each driver,** because every form comes from
  the same source, and OpenCL needs three of them: SPIR-V for Intel's cards,
  [another form of it](codec-decode.md#mesas-opencl) for AMD's through Mesa, and
  AMD's machine code through ROCm.
- **It does not depend on the codecs.** Their source is what it compiles, so
  only a rebuild needs them. What it makes is committed: building it takes
  special compiler targets and tools, and nobody who builds rivet should need
  them.
- **`device/` is a crate for cards only,** outside the workspace (`exclude` in
  the root `Cargo.toml`). It holds hardly any code: it includes the codecs'
  files by path and adds the entry points, so the card runs what the tests ran.
- **A test keeps the results honest, and it is in `rivet-codec`.** Next to each
  result is a `.sources` file with the checksums of what it was made from.
  Change a kernel, even its comments, and `compute::tests` of `rivet-codec`
  fails until the build scripts have been run. It is there because that is where
  both the codecs and the kernels are.

## Submodules

`rivet-transcoder`, `rivet-codec` and `rivet-transcribe` are in this repository. Every other crate is a repository of its own, a submodule
here, on the branch `develop`. A change to one is therefore two commits: one in
its repository, then one here that moves the pointer.

A change to a kernel is three: the codec, then `rivet-kernels` with the rebuilt
kernels, then the two pointers here, together. The test above fails for one
without the other.

A crate that needs a sibling names it by its git address, so that it builds and
is tested alone. The `[patch]` sections at the end of the root `Cargo.toml` point
all of those to the submodules, or there would be two copies.

`[patch]` counts only in the workspace that is being built. A project that
depends on rivet gets none of it, so `[workspace.dependencies]` names each of
those crates by its git address too, and never by its path: with a path, the
project gets the submodule and the repository side by side, and does not
compile. `.github/ci/as-a-dependency.sh` builds such a project. That project
takes those crates from the head of `develop` when it first resolves them and
keeps them by its `Cargo.lock`, not by the submodule pointers here.

**Tests go with the crate.** Each repository's CI tests that crate. The CI here
tests how they work together; see [testing.md](testing.md#the-gate).

## Where does my change go?

| To change | Go to |
|---|---|
| How a codec reads or writes its format | That codec's crate |
| Which decoder or encoder is picked | `crates/codec/src/decode/mod.rs`, `encode/mod.rs` |
| What every encoder is told, or how quality becomes a vendor's number | `rivet-backend` |
| How NVENC, AMF or QSV is called | `rivet-nvenc`, `rivet-amf`, `rivet-qsv` |
| How a card's own decoder is called through Vulkan | `rivet-vulkan-video`; what it is told, `src/gpu/fixed.rs` in `rivet-h26x` |
| How CUDA, HIP, OpenCL or Vulkan is called | `rivet-cuda`, `rivet-hip`, `rivet-opencl`, `rivet-vulkan` |
| What those three share; how cards are found | `rivet-gpu` |
| What runs on a card's general cores | `src/gpu` in `rivet-av1` or `rivet-h26x`, then rebuild `rivet-kernels` |
| Scaling, colour, tone mapping | `rivet-color` |
| A video filter | `rivet-filter` |
| Audio decoding, encoding, resampling | `rivet-audio`, or the codec's crate |
| Tags, dates, EXIF | `rivet-metadata` |
| A file format | `rivet-container` |
| Segments, playlists and segmented subtitles | `rivet-cmaf` |
| What an MP4 says of a codec, parameter sets | `rivet-bitstream` |
| How a picture is scored (PSNR, SSIM) | `rivet-quality` |
| A still-image format | Its crate, then `crates/rivet/src/image` |
| What a user can plug into a job | `rivet-hooks` |
| How work is shared between cards | `crates/rivet/src/multigpu` |
