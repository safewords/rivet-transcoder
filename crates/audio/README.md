# rivet-audio

The audio side of **[rivet](https://github.com/safewords/rivet-transcoder)**.
Imported as `audio`.

- **`AudioDecoder`, `AudioEncoder`** and `create_decoder`, `create_encoder`:
  one interface over AAC, AC-3, E-AC-3, DTS, Opus, MP3, Vorbis, FLAC and ALAC.
- **`audio::resample`**: sample-rate conversion with no delay.
- **`audio::remix`**: from one channel layout to another.
- **`audio::filter`**: the channel map a user can ask for.

The codecs themselves are crates of their own (`rivet-aac`, `rivet-opus`, ...).
This one adapts them. Samples are interleaved `f32`. It reads no files: packets
come from `rivet-container`.

[How the crates fit together](https://github.com/safewords/rivet-transcoder/blob/develop/docs/crates.md)
