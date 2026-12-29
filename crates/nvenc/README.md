# rivet-nvenc

NVIDIA's video circuits, NVENC and NVDEC, for
**[rivet](https://github.com/safewords/rivet-transcoder)**. Imported as `nvenc`.

- **`nvenc::NvencEncoder`**: AV1 (Ada and newer) and H.265, 8 and 10 bits, and
  H.264, 8 bits.
- **`nvenc::NvdecDecoder`**: H.264, HEVC, AV1, VP8, VP9, MPEG-2 and MPEG-4
  Part 2, 4:2:0, up to 12 bits.

They are an `Encoder` and a `Decoder` of `rivet-backend`. The driver is loaded
at run time (`libcuda`, `libnvidia-encode`, `libnvcuvid`, or their Windows
DLLs): there is no SDK to install, and it builds on Linux, Windows and macOS.

What a card's circuits refuse is not handled here. `rivet-codec` tries the next
way, and rivet's codecs on CUDA cores are not part of this crate.

[How the crates fit together](https://github.com/safewords/rivet-transcoder/blob/develop/docs/crates.md)
