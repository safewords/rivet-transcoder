# rivet-bitstream

What a container has to know about the coded audio and video it carries, for
**[rivet](https://github.com/safewords/rivet-transcoder)**. Imported as
`bitstream`. It opens no file and decodes nothing, and it builds for
`wasm32-unknown-unknown`.

| Module | Holds |
|---|---|
| `annexb`, `nal_mux` | H.264 and H.265: NAL units, parameter sets, Annex B to length-prefixed and back |
| `obu` | The AV1 sequence header |
| `vpx`, `mpeg_es` | The VP8 / VP9 configuration, the MPEG-2 and MPEG-4 stream headers |
| `aac_asc`, `ac3_sync`, `dts_sync` | AAC's `AudioSpecificConfig`; the sync frames of AC-3, E-AC-3 and DTS |
| `reorder`, `edit` | Decode order against display order; where a track starts and what is trimmed |
| `subtitle`, `language` | Timed text cues; language codes |
| `boxes`, `sample_entry` | The MP4 box writer, and the sample description of every codec |

`AudioInfo` is what a muxer is told about a sound track.

`rivet-container` (whole files, in and out) and `rivet-cmaf` (segments and
playlists) are built on it.

[How the crates fit together](https://github.com/safewords/rivet-transcoder/blob/develop/docs/crates.md)
