# rivet-filter

The video filters of **[rivet](https://github.com/safewords/rivet-transcoder)**.
Imported as `filter`.

- **Geometry:** `crop`, `pad`, `hflip`, `vflip`, `rotate`.
- **Pixels:** `brightness`, `contrast`, `saturation`, `grayscale`, `invert`.
- **`overlay`:** a PNG logo with transparency.
- **`denoise`:** spatial ones, `nlmeans`, the temporal `hqdn3d`, and with the
  feature `dpir` a deep one, which needs a model file.

`filter::parse_chain` reads a chain from text, and `filter::FilterChain` runs it
frame by frame on `rivet-frame`'s `VideoFrame`.

Features: `serde`, `dpir`, `dpir-cuda`, `dpir-cudnn`. All are off by default.

[How the crates fit together](https://github.com/safewords/rivet-transcoder/blob/develop/docs/crates.md)
