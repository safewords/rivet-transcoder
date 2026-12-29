//! FLAC and ALAC out: the audio-only MP4 file (`.m4a`) and the native FLAC
//! stream (`.flac`). Their sample entries are
//! in [`bitstream::sample_entry`].

use super::audio_track::build_audio_trak;
use super::sample_table::AudioBuildPlan;
use crate::AudioInfo;
use crate::edit::TrackEdit;
use anyhow::{Context, Result, bail};
use bitstream::boxes::{BoxBuilder, build_edts};

/// The checks [`crate::mux::Av1Mp4Muxer::check_audio`] makes of a FLAC or
/// ALAC track.
pub(super) fn check_lossless(info: &AudioInfo, flac: bool) -> Result<()> {
    if !(1..=8).contains(&info.channels) {
        bail!(
            "audio mux: {} supports 1..=8 channels; got {}",
            if flac { "FLAC" } else { "ALAC" },
            info.channels
        );
    }
    if flac {
        let p = &info.codec_private;
        if p.len() < 4 + 34 || p[0] & 0x7F != 0 || p[1..4] != [0, 0, 34] {
            bail!("audio mux: FLAC codec_private must be the metadata blocks, STREAMINFO first");
        }
    } else if info.codec_private.len() != 24 {
        bail!(
            "audio mux: ALAC codec_private (the magic cookie) must be 24 bytes; got {}",
            info.codec_private.len()
        );
    }
    if info.timescale != info.sample_rate {
        bail!(
            "audio mux: a lossless track's timescale is its sample rate ({}), got {}",
            info.sample_rate,
            info.timescale
        );
    }
    Ok(())
}

/// An audio-only MP4 (`.m4a`): `ftyp`, `moov` with the one track, then
/// `mdat` — the header first, so it plays while it downloads. `samples` are
/// (packet, duration in `info.timescale` ticks); `edit` places them as
/// [`Av1Mp4Muxer::set_audio_edit`](crate::mux::Av1Mp4Muxer::set_audio_edit)
/// does.
///
/// # Errors
///
/// When an MP4 cannot carry the track (see
/// [`Av1Mp4Muxer::check_audio`](crate::mux::Av1Mp4Muxer::check_audio)) or
/// `samples` is empty.
pub fn write_audio_mp4(
    info: &AudioInfo,
    samples: &[(Vec<u8>, u32)],
    edit: TrackEdit,
) -> Result<Vec<u8>> {
    crate::mux::Av1Mp4Muxer::check_audio(info)?;
    if samples.is_empty() {
        bail!("audio mux: no audio samples to write");
    }
    let ts = info.timescale;
    let total: u64 = samples.iter().map(|(_, d)| u64::from(*d)).sum();
    // About a second of audio per chunk.
    let per_chunk = {
        let mean = (total / samples.len() as u64).max(1);
        (u64::from(ts) / mean).clamp(1, 200) as usize
    };
    let plan = AudioBuildPlan {
        info: info.clone(),
        sample_sizes: samples.iter().map(|(p, _)| p.len() as u32).collect(),
        durations: samples.iter().map(|(_, d)| *d).collect(),
        total_duration_in_own_ts: total,
        total_duration_in_movie_ts: total,
        samples_per_chunk: per_chunk as u32,
    };
    let edts = (!edit.is_identity()).then(|| {
        let presented = edit
            .duration
            .unwrap_or(total.saturating_sub(edit.media_time));
        (
            build_edts(edit.delay, edit.media_time, presented),
            edit.delay + presented,
        )
    });
    let duration = edts.as_ref().map_or(total, |(_, d)| *d);
    let payload: u64 = samples.iter().map(|(p, _)| p.len() as u64).sum();
    let ftyp = {
        let mut b = BoxBuilder::new(*b"ftyp");
        b.extend(b"M4A ");
        b.u32(0);
        b.extend(b"M4A ");
        b.extend(b"mp42");
        b.extend(b"isom");
        b.finish()
    };
    let use_co64 = ftyp.len() as u64 + payload + (1 << 20) > u64::from(u32::MAX);
    let mdat_header: u64 = if payload + 8 > u64::from(u32::MAX) {
        16
    } else {
        8
    };
    let chunk_starts: Vec<usize> = (0..samples.len()).step_by(per_chunk).collect();
    let build_moov = |mdat_start: u64| -> Vec<u8> {
        let mut offsets = Vec::with_capacity(chunk_starts.len());
        let mut at = mdat_start + mdat_header;
        let mut next = 0usize;
        for (i, (p, _)) in samples.iter().enumerate() {
            if chunk_starts.get(next) == Some(&i) {
                offsets.push(at);
                next += 1;
            }
            at += p.len() as u64;
        }
        let trak = build_audio_trak(
            &plan,
            duration,
            &offsets,
            use_co64,
            edts.as_ref().map(|(e, _)| e.as_slice()),
        );
        let mut mvhd = BoxBuilder::new(*b"mvhd");
        mvhd.u8(0);
        mvhd.extend(&[0, 0, 0]);
        mvhd.u32(0); // creation_time
        mvhd.u32(0); // modification_time
        mvhd.u32(ts);
        mvhd.u32(duration.min(u64::from(u32::MAX)) as u32);
        mvhd.u32(0x0001_0000); // rate 1.0
        mvhd.u16(0x0100); // volume 1.0
        mvhd.u16(0);
        mvhd.u32(0);
        mvhd.u32(0);
        bitstream::boxes::write_unity_matrix(&mut mvhd);
        for _ in 0..6 {
            mvhd.u32(0);
        }
        mvhd.u32(3); // next_track_ID (the audio track is 2)
        let mut moov = BoxBuilder::new(*b"moov");
        moov.extend(&mvhd.finish());
        moov.extend(&trak);
        moov.finish()
    };
    // The chunk offsets depend on the moov's size, which does not depend on
    // their values: size it once, then write it for real.
    let moov_len = build_moov(0).len() as u64;
    let moov = build_moov(ftyp.len() as u64 + moov_len);
    let mut out = Vec::with_capacity(ftyp.len() + moov.len() + payload as usize + 16);
    out.extend_from_slice(&ftyp);
    out.extend_from_slice(&moov);
    if mdat_header == 16 {
        out.extend_from_slice(&1u32.to_be_bytes());
        out.extend_from_slice(b"mdat");
        out.extend_from_slice(&(payload + 16).to_be_bytes());
    } else {
        out.extend_from_slice(&((payload + 8) as u32).to_be_bytes());
        out.extend_from_slice(b"mdat");
    }
    for (p, _) in samples {
        out.extend_from_slice(p);
    }
    Ok(out)
}

/// Seek points every this many seconds of a native FLAC stream.
const SEEK_POINT_SECONDS: u64 = 10;

/// A native FLAC stream: `fLaC`, the metadata blocks (STREAMINFO from
/// `blocks`, a SEEKTABLE with a point every ten seconds on a frame start,
/// and a `VORBIS_COMMENT` with an empty vendor string and no comments), then
/// the frames. `frames` are (frame, samples in it), in order.
///
/// # Errors
///
/// When `blocks` does not open with a STREAMINFO block that has a sample rate,
/// or a seek point's frame is over 65535 samples.
pub fn write_native_flac(blocks: &[u8], frames: &[(Vec<u8>, u32)]) -> Result<Vec<u8>> {
    write_native_flac_with_vendor(blocks, frames, b"")
}

/// [`write_native_flac`] with `vendor` as the `VORBIS_COMMENT` vendor string,
/// for a caller that wants its files to name what wrote them.
///
/// # Errors
///
/// When `blocks` does not open with a STREAMINFO block that has a sample rate,
/// or a seek point's frame is over 65535 samples.
pub fn write_native_flac_with_vendor(
    blocks: &[u8],
    frames: &[(Vec<u8>, u32)],
    vendor: &[u8],
) -> Result<Vec<u8>> {
    if blocks.len() < 4 + 34 || blocks[0] & 0x7F != 0 {
        bail!("FLAC: the metadata blocks must open with STREAMINFO");
    }
    let streaminfo = &blocks[4..4 + 34];
    let rate = (u64::from(streaminfo[10]) << 12)
        | (u64::from(streaminfo[11]) << 4)
        | (u64::from(streaminfo[12]) >> 4);
    if rate == 0 {
        bail!("FLAC: STREAMINFO sample rate is 0");
    }
    // Seek points: the first frame at or after each multiple of the interval.
    let mut points: Vec<(u64, u64, u16)> = Vec::new();
    let (mut sample, mut offset) = (0u64, 0u64);
    for (f, n) in frames {
        let due = points.len() as u64 * SEEK_POINT_SECONDS * rate;
        if sample >= due {
            points.push((
                sample,
                offset,
                u16::try_from(*n).context("FLAC frame over 65535 samples")?,
            ));
        }
        sample += u64::from(*n);
        offset += f.len() as u64;
    }
    let mut out = Vec::with_capacity(offset as usize + 256);
    out.extend_from_slice(b"fLaC");
    out.extend_from_slice(&[0, 0, 0, 34]); // STREAMINFO, not last
    out.extend_from_slice(streaminfo);
    out.push(3); // SEEKTABLE
    out.extend_from_slice(&((points.len() * 18) as u32).to_be_bytes()[1..]);
    for (s, o, n) in &points {
        out.extend_from_slice(&s.to_be_bytes());
        out.extend_from_slice(&o.to_be_bytes());
        out.extend_from_slice(&n.to_be_bytes());
    }
    let comment_len = 4 + vendor.len() + 4;
    out.push(0x80 | 4); // VORBIS_COMMENT, last
    out.extend_from_slice(&(comment_len as u32).to_be_bytes()[1..]);
    out.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
    out.extend_from_slice(vendor);
    out.extend_from_slice(&0u32.to_le_bytes()); // no comments
    for (f, _) in frames {
        out.extend_from_slice(f);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flac_info() -> AudioInfo {
        let mut blocks = vec![0x80, 0, 0, 34];
        let mut si = [0u8; 34];
        si[0..4].copy_from_slice(&[0x10, 0, 0x10, 0]);
        // 96000 Hz, 2 channels, 24 bits.
        let packed: u64 = (96_000u64 << 44) | (1 << 41) | (23 << 36);
        si[10..18].copy_from_slice(&packed.to_be_bytes());
        blocks.extend_from_slice(&si);
        AudioInfo::flac(96_000, 2, blocks)
    }

    #[test]
    fn an_audio_only_mp4_reads_back() {
        let info = flac_info();
        let samples: Vec<(Vec<u8>, u32)> =
            (0..50).map(|i| (vec![i as u8; 100 + i], 4096)).collect();
        let file = write_audio_mp4(&info, &samples, TrackEdit::default()).unwrap();
        let track = crate::demux::audio::lossless::extract_mp4_lossless(&file).expect("reads back");
        assert_eq!(track.codec, "flac");
        assert_eq!(track.timescale, 96_000);
        assert_eq!(track.samples.len(), 50);
        assert_eq!(track.samples[7], samples[7].0);
        assert!(track.durations.iter().all(|&d| d == 4096));
    }

    #[test]
    fn a_native_stream_gets_seek_points_on_frame_starts() {
        let info = flac_info();
        let frames: Vec<(Vec<u8>, u32)> = (0..600).map(|_| (vec![0u8; 1000], 4096)).collect();
        let file = write_native_flac(&info.codec_private, &frames).unwrap();
        assert_eq!(&file[..4], b"fLaC");
        assert_eq!(file[4 + 4 + 34], 3, "SEEKTABLE follows STREAMINFO");
        let n = u32::from_be_bytes([0, file[43], file[44], file[45]]) as usize / 18;
        // 600 frames of 4096 at 96 kHz is 25.6 s: points at 0, 10 and 20 s.
        assert_eq!(n, 3);
        let second = &file[46 + 18..46 + 36];
        let sample = u64::from_be_bytes(second[..8].try_into().unwrap());
        assert!(sample >= 960_000 && sample % 4096 == 0, "{sample}");
    }
}
