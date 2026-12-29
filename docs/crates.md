# The crates: who depends on whom, and why

A guide for people changing rivet. [architecture.md](architecture.md) says what
each crate does; this page says why the lines between them run where they do,
and explains the ones that look odd at first.

**[Today](#today)** is the code as it is. **[Planned](#planned-the-drivers-in-crates-of-their-own)**
is a split that has been decided and not made; nothing in it exists yet.

An arrow always means "has this crate in its `Cargo.toml`". `A --> B`: A calls
B, and B knows nothing of A.

| Directory | Package | Imported as |
|---|---|---|
| `crates/rivet` | `rivet-transcoder` | `rivet` |
| `crates/codec` | `rivet-codec` | `codec` |
| `crates/container` | `rivet-container` | `container` |
| `crates/frame` | `rivet-frame` | `frame` |
| `crates/png` | `rivet-png` | `rpng` |
| `crates/<name>` | `rivet-<name>` | `<name>` |

## Today

### From the top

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
    A -- "rivet-audio" --> VO["rivet-vorbis"]
    C --> P["rivet-png"]
    K -- "SPS parser only" --> H
    K -- "Ogg pages, packet durations" --> VO
```

Dotted lines are optional, each behind the feature named on it.

A video job goes: `rivet-container` takes the file apart, `rivet-codec`
decodes, `rivet-transcoder` filters and shares out the work, `rivet-codec`
encodes, `rivet-container` writes the file. `rivet-codec` and
`rivet-container` never call each other. `rivet-transcoder` passes the data
between them, as `rivet-frame`'s types.

### Why `rivet-transcoder` calls some codec crates itself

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
  the `overlay` filter with it, and `rivet-codec` unpacks the compiled kernels,
  which are stored with the same compression PNG uses.

### Why some crates need `rivet-frame` and others do not

`rivet-frame` holds the types rivet's own layers hand each other: `VideoFrame`,
`StreamInfo`, `PixelFormat`, `ColorMetadata`, `EncodedPacket`. It depends on
`bytes` and nothing else.

**The rule: a crate that speaks rivet's types needs it. A crate that only
speaks its own format does not.**

| Crate | `rivet-frame`? | Because |
|---|:---:|---|
| `rivet-codec` | yes | Its traits take and return `VideoFrame` and `EncodedPacket` |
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

### What came out of the three big crates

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

### Two ways to use a card

A graphics card offers two separate things, and rivet treats them separately:

- **Fixed function:** the card has a circuit for the codec. We hand it a
  picture or a stream and get the result. NVENC, NVDEC, AMF and QSV.
- **General cores:** we run our own codec's code on the card, for what the
  circuit does not take. CUDA, HIP and OpenCL. Off unless a `RIVET_*` switch,
  or the encoder's name, asks for it.

```mermaid
flowchart TD
    C["rivet-codec<br/>decode/mod.rs<br/>encode/mod.rs"]
    C -- "1. fixed function" --> N["encode/nvenc<br/>decode/nvdec<br/>encode/amf<br/>decode/amf_dec.rs<br/>encode/qsv<br/>decode/qsv_dec.rs"]
    N --> D1["the vendor's driver:<br/>the whole codec is in the card"]
    C -- "2. general cores, if switched on" --> G["compute"]
    G --> L["rivet-av1<br/>rivet-h26x<br/>headers and entropy coding, on the CPU"]
    G --> D2["the vendor's driver:<br/>runs our kernels"]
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

### Why the codecs do not know about CUDA

`rivet-av1` and `rivet-h26x` do not depend on a driver. Each defines a small
trait, `Device` (`src/gpu/device.rs`): make a buffer, copy, run this kernel.
`rivet-codec` hands them something that implements it
(`compute::ComputeDevice`), over a table of functions filled in for CUDA, HIP
or OpenCL. The codec's tests hand it `HostDevice`, which runs the same kernels
on the CPU, so all of it but the vendor's compiler can be tested without a card.

The trait is in both codecs today, nearly word for word. The planned
`rivet-gpu` ends that.

### Why `cuda-kernels` is the way it is

A **kernel** is a function that runs on the card. Ours are ordinary Rust, in the
codec they belong to: `crates/av1/src/gpu` and `crates/h26x/src/gpu`.
`crates/cuda-kernels` is the build that compiles those files for cards. Despite
the name, it does so for all three vendors:

```mermaid
flowchart LR
    SRC["rivet-av1<br/>rivet-h26x<br/>kernel source, src/gpu"] --> B["crates/cuda-kernels"]
    B -- "build.sh" --> P["ptx/ for NVIDIA"]
    B -- "build-amd.sh" --> H["hip/ for AMD"]
    B -- "build-intel.sh" --> I["spv/ for Intel"]
    P --> C["rivet-codec: src/compute<br/>compiled in"]
    H --> C
    I --> C
```

- **No crate depends on it.** It is run by hand when a kernel changes, and its
  results are committed under `crates/codec/src/compute`. Building it takes
  special compiler targets and tools, and nobody who builds rivet should need
  them.
- **It is outside the workspace** (`exclude` in the root `Cargo.toml`), since it
  builds for graphics cards only.
- **It holds hardly any code.** `src/lib.rs` includes the codecs' files by path
  and adds the entry points, so the card runs what the tests ran.
- **A test keeps the results honest.** Next to each is a `.sources` file with
  the checksums of what it was made from. Change a kernel, even its comments,
  and `rivet-codec`'s tests fail until the build scripts have been run.
- **OpenCL uses two of the three.** On Intel it loads the `spv/` files; on AMD,
  the machine code in `hip/`.

### Submodules

Every codec crate is a repository of its own, a submodule here, on the branch
`develop`. `rivet-transcoder`, `rivet-codec`, `rivet-container` and
`rivet-frame` are in this one. A change to a codec is therefore two commits:
one in its repository, then one here that moves the pointer. A kernel change
also needs the rebuilt kernels, in that second commit.

`rivet-webp` depends on `rivet-vp8` by its git address, so that it builds
alone. The root `Cargo.toml` has a `[patch]` that points it to `crates/vp8`,
or there would be two copies.

### Where does my change go?

| To change | Go to |
|---|---|
| How a codec reads or writes its format | That codec's repository |
| Which decoder or encoder is picked | `crates/codec/src/decode/mod.rs`, `encode/mod.rs` |
| How NVENC, AMF or QSV is called | `crates/codec/src/encode/{nvenc,amf,qsv}`, `src/decode` |
| How CUDA, HIP or OpenCL is called | `crates/codec/src/compute` |
| What runs on a card's general cores | `src/gpu` in `crates/av1` or `crates/h26x`, then rebuild |
| Colour, scaling, tone mapping | `crates/color` |
| A video filter | `crates/filter` |
| How a picture is scored (PSNR, SSIM) | `crates/quality` |
| How an audio codec is called, resampling | `crates/audio` |
| A file format | `crates/container` |
| Segments and playlists | `crates/cmaf` |
| What an MP4 says of a codec, parameter sets | `crates/bitstream` |
| Tags, EXIF, dates | `crates/metadata` |
| What a hook is given or may answer | `crates/hooks` |
| A still-image format | Its crate, then `crates/rivet/src/image` |
| How work is shared between cards | `crates/rivet/src/multigpu` |

## Planned: the drivers in crates of their own

> **Not built yet.** This is where the crates are going, so that a change today
> does not lean the other way.

`rivet-codec` holds every vendor's driver code. Each driver becomes a crate,
and `rivet-codec` only picks. First the general cores:

```mermaid
flowchart TD
    C["rivet-codec"] --> CU["rivet-cuda"]
    C --> HI["rivet-hip"]
    C --> OC["rivet-opencl"]
    C --> AV["rivet-av1<br/>rivet-h26x"]
    CU --> KE["rivet-kernels"]
    HI --> KE
    OC --> KE
    CU --> G["rivet-gpu"]
    HI --> G
    OC --> G
    AV --> G
```

And the fixed function:

```mermaid
flowchart TD
    C["rivet-codec"] --> NV["rivet-nvenc<br/>(NVENC and NVDEC)"]
    C --> AM["rivet-amf"]
    C --> QS["rivet-qsv"]
    C --> F["rivet-frame"]
    NV --> F
    AM --> F
    QS --> F
    NV --> G["rivet-gpu"]
    AM --> G
    QS --> G
    F --> G
```

| New crate | Holds |
|---|---|
| `rivet-gpu` | The `Device` trait, once; the list of cards; what the drivers share |
| `rivet-kernels` | The compiled kernels for every vendor, and today's `cuda-kernels` build |
| `rivet-cuda`, `rivet-hip`, `rivet-opencl` | How to run a kernel through that driver |
| `rivet-nvenc`, `rivet-amf`, `rivet-qsv` | How to call that vendor's circuits |

- **The drivers depend on `rivet-kernels`, not the reverse.** A driver needs
  something to run; the kernels are files and do not care who runs them.
- **It is one crate, not a part of `rivet-cuda`,** because the kernels for all
  vendors come from the same source, and OpenCL needs both Intel's and AMD's.
- **`rivet-kernels` does not depend on the codecs to be used,** only to be
  rebuilt: their source is what it compiles.
- **`rivet-nvenc`, `rivet-amf` and `rivet-qsv` need `rivet-frame`; `rivet-cuda`,
  `rivet-hip` and `rivet-opencl` do not.** It is the rule from above. The first
  three are given whole pictures, the others buffers.
- **No driver depends on a codec, and no codec on a driver.** They meet in
  `rivet-codec`, through the trait in `rivet-gpu`.
- `rivet-frame` and `rivet-container` move to repositories of their own as well.
  `rivet-codec` and `rivet-transcoder` stay here.
