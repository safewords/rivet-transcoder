# rivet-color

Colour and size of the pictures in
**[rivet](https://github.com/safewords/rivet-transcoder)**. Imported as
`color`.

- **`color::colorspace`**: scaling, crop and pad, chroma layouts to 4:2:0,
  BT.601 to BT.709, bit depth, and SDR placed in an HDR signal (`SdrToHdr`).
- **`color::tonemap`**: HDR (PQ, HLG, BT.2020) to 8-bit SDR BT.709.

Every kernel has a scalar form, and AVX2 or AVX-512 ones where they pay. All of
them write the same bytes.

It works on `rivet-frame`'s `VideoFrame`. It is not a filter: what a user asks
for by name (crop, denoise, overlay) is in `rivet-filter`.

[How the crates fit together](https://github.com/safewords/rivet-transcoder/blob/develop/docs/crates.md)
