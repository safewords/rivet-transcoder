# rivet-quality

What an encode cost the picture, for
**[rivet](https://github.com/safewords/rivet-transcoder)**. Imported as
`quality`.

PSNR and SSIM between two `VideoFrame`s of the same size and format, or
between two planes of 8-bit samples. They rank the settings of an encoder on
one clip; they do not model what a viewer notices.

`rivet-codec` re-exports it as `codec::quality`.

[How the crates fit together](https://github.com/safewords/rivet-transcoder/blob/develop/docs/crates.md)
