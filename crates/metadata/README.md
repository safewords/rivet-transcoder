# rivet-metadata

What a media file says about where, when and with what it was made. For
**[rivet](https://github.com/safewords/rivet-transcoder)**. Imported as
`metadata`.

- **`metadata::read`** finds location, device, capture time and descriptive
  tags in MP4 / MOV, Matroska, AVI, JPEG, PNG, WebP, TIFF, HEIF, FLAC and MP3.
- **`metadata::Keep`** says which of them an output may carry, and how exactly.
- **`metadata::write`** puts the kept ones into an MP4, Matroska, FLAC or MP3
  file.
- **`metadata::scrub`** clears encoder names from copied audio.

It does not read or write the media itself: that is `rivet-container`, which
uses this crate. It builds for WebAssembly.

[How the crates fit together](https://github.com/safewords/rivet-transcoder/blob/develop/docs/crates.md)
