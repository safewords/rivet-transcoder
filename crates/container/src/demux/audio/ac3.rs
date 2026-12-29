//! AC-3 / E-AC-3 helpers for MP4 audio extraction.
//!
//! Box-walking primitives live in `demux/mod.rs` and are reached via
//! `super::super::` (super = audio, `super::super` = demux).

/// Walk every `trak` looking for one whose `stsd` contains an `ac-3`
/// sample entry (ETSI TS 102 366 §F.2). Returns the body bytes of the
/// contained `dac3` box (without the 8-byte box header) or None.
pub(super) fn extract_mp4_ac3_dac3_body(data: &[u8]) -> Option<Vec<u8>> {
    extract_mp4_audio_config_body(data, *b"ac-3", *b"dac3")
}

/// Walk every `trak` looking for one whose `stsd` contains an `ec-3`
/// sample entry (ETSI TS 102 366 §F.5). Returns the body bytes of the
/// contained `dec3` box (without the 8-byte box header) or None.
pub(super) fn extract_mp4_eac3_dec3_body(data: &[u8]) -> Option<Vec<u8>> {
    extract_mp4_audio_config_body(data, *b"ec-3", *b"dec3")
}

/// Generic walker — find an audio sample-entry of `entry_fourcc`, return
/// the body of the named codec-config child (`dac3` / `dec3` / `ddts`)
/// inside. Mirrors `extract_mp4_opus_dops_body`'s shape but parameterised
/// on the entry / config 4-cc pair.
pub(super) fn extract_mp4_audio_config_body(
    data: &[u8],
    entry_fourcc: [u8; 4],
    cfg_fourcc: [u8; 4],
) -> Option<Vec<u8>> {
    // The entry is read as the sound description it is (version 0, 1 or 2,
    // the config at its level or inside `wave`): see `qt`.
    super::qt::audio_entry_config(data, entry_fourcc, cfg_fourcc)
}
