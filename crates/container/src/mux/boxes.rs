use super::audio_track::build_audio_trak;
use super::sample_table::AudioBuildPlan;
use super::subtitle_track::{SUBTITLE_TRACK_ID, SubtitleBuildPlan, build_subtitle_trak};
use super::video_track::build_video_trak;
use bitstream::boxes::{BoxBuilder, write_unity_matrix};
use frame::{ColorMetadata, VideoCodec};

// ---- Generic box infrastructure -----------------------------------------------

// ---- ftyp / moov / mvhd -------------------------------------------------------

/// Build `ftyp` for AV1-in-MP4 with Apple-device compatibility.
///
/// Per AV1-ISOBMFF v1.3.0 §2.1, an AV1-bearing ISOBMFF file SHALL list
/// `av01` in its `compatible_brands`. Apple's `QuickTime` / iOS Safari
/// stack additionally requires a structural ISOBMFF brand: `iso6`
/// (ISO/IEC 14496-12 sixth edition — covers `co64`, `mehd` v1, etc.)
/// is the right choice here because the muxer's co64 / large-mdat
/// extensions need the v6 spec scope to be conformant. `mp42`
/// (ISO/IEC 14496-14 second edition) is the conventional brand
/// downstream players key off when deciding AAC / mp4a parsing rules,
/// so we list it as well.
///
/// `major_brand` is set to `iso6` so a strict parser that rejects an
/// `isom`/`mp41`-major file with a co64 box (mp41 predates the v6
/// definition) accepts the output.
pub(super) fn build_ftyp(codec: VideoCodec, quicktime: bool) -> Vec<u8> {
    let mut b = BoxBuilder::new(*b"ftyp");
    if quicktime {
        // A QuickTime movie: major and only compatible brand `qt  ` (the
        // QuickTime File Format), minor version 512 as for the MP4 below.
        b.extend(b"qt  ");
        b.u32(512);
        b.extend(b"qt  ");
        return b.finish();
    }
    b.extend(b"iso6"); // major_brand (v6 of 14496-12; covers co64/largesize)
    b.u32(512); // minor_version (matches FFmpeg / mp4box convention)
    b.extend(b"iso6"); // compatible: structural baseline
    b.extend(b"iso2"); // compatible: 14496-12 second edition (legacy parsers)
    // codec brand: av01 (AV1-ISOBMFF §2.1, REQUIRED) / avc1 (H.264) / hvc1
    // (H.265). VP8 / VP9 and MPEG-2 / MPEG-4 Part 2 have no brand of their
    // own: `iso6` covers their sample entries.
    if codec.is_web_set() {
        b.extend(codec.sample_entry_fourcc().as_bytes());
    }
    b.extend(b"mp41"); // compatible: classic 14496-14 (older players)
    b.extend(b"mp42"); // compatible: 14496-14 second edition (AAC parsing rules)
    b.finish()
}

/// Video-only back-compat wrapper, used by existing tests. New code flows
/// through `build_moov_any` which handles the 1-trak / 2-trak case
/// uniformly.
#[cfg(test)]
pub(super) fn build_moov(
    width: u32,
    height: u32,
    timescale: u32,
    duration: u64,
    frame_duration: u32,
    sample_sizes: &[u32],
    keyframe_indices: &[u32],
    config_obus: &[u8],
    chunk_offsets: &[u64],
    samples_per_chunk: u32,
    use_co64: bool,
) -> Vec<u8> {
    build_moov_any(
        width,
        height,
        timescale,
        timescale,
        duration,
        duration,
        frame_duration,
        sample_sizes,
        keyframe_indices,
        None,
        config_obus,
        chunk_offsets,
        samples_per_chunk,
        None,
        &[],
        &[],
        &[],
        use_co64,
        &ColorMetadata::default(),
        None,
        None,
    )
}

/// Build moov with video trak plus optional audio trak. `movie_timescale`
/// governs mvhd; `video_timescale` is video mdhd's own clock. When audio is
/// present we pin both movie and video to the same 90 kHz reference so
/// durations don't need a per-trak rate rescale.
pub(super) fn build_moov_any(
    width: u32,
    height: u32,
    video_timescale: u32,
    movie_timescale: u32,
    movie_duration: u64,
    video_duration_in_video_ts: u64,
    frame_duration: u32,
    sample_sizes: &[u32],
    keyframe_indices: &[u32],
    composition_offsets: Option<&[i32]>,
    config_obus: &[u8],
    video_chunk_offsets: &[u64],
    video_spc: u32,
    audio_plan: Option<&AudioBuildPlan>,
    audio_chunk_offsets: &[u64],
    subtitle_plans: &[SubtitleBuildPlan],
    // One chunk offset per subtitle plan, parallel to `subtitle_plans`.
    subtitle_chunk_offsets: &[u64],
    use_co64: bool,
    color_metadata: &ColorMetadata,
    // `(edts, tkhd duration in movie ticks)` for a track with an edit list:
    // a track header states the edit's presentation length, not the media's.
    // `None` writes the track exactly as before edits existed.
    video_edit: Option<(&[u8], u64)>,
    audio_edit: Option<(&[u8], u64)>,
) -> Vec<u8> {
    // Track IDs are assigned in write order: video=1, audio=2, subtitles=3...
    // `next_track_ID` is one past the highest actually written.
    let next_track_id: u32 = if !subtitle_plans.is_empty() {
        SUBTITLE_TRACK_ID + subtitle_plans.len() as u32
    } else if audio_plan.is_some() {
        3
    } else {
        2
    };
    let mvhd = build_mvhd_v2(movie_timescale, movie_duration, next_track_id);
    // Video track duration expressed in movie timescale.
    let video_duration_movie: u64 = if video_timescale == movie_timescale {
        video_duration_in_video_ts
    } else {
        (u128::from(video_duration_in_video_ts) * u128::from(movie_timescale)
            / u128::from(video_timescale.max(1))) as u64
    };
    let video_trak = build_video_trak(
        width,
        height,
        video_timescale,
        video_edit.map_or(video_duration_movie, |(_, presented)| presented),
        video_duration_in_video_ts,
        frame_duration,
        sample_sizes,
        keyframe_indices,
        composition_offsets,
        config_obus,
        video_chunk_offsets,
        video_spc,
        use_co64,
        color_metadata,
        video_edit.map(|(edts, _)| edts),
    );

    let mut b = BoxBuilder::new(*b"moov");
    b.extend(&mvhd);
    b.extend(&video_trak);
    if let Some(plan) = audio_plan {
        let audio_trak = build_audio_trak(
            plan,
            audio_edit.map_or(plan.total_duration_in_movie_ts, |(_, presented)| presented),
            audio_chunk_offsets,
            use_co64,
            audio_edit.map(|(edts, _)| edts),
        );
        b.extend(&audio_trak);
    }
    for (i, plan) in subtitle_plans.iter().enumerate() {
        let duration_movie = (u128::from(plan.total_duration()) * u128::from(movie_timescale)
            / u128::from(plan.timescale.max(1))) as u64;
        b.extend(&build_subtitle_trak(
            plan,
            SUBTITLE_TRACK_ID + i as u32,
            width,
            height,
            duration_movie,
            &subtitle_chunk_offsets[i..=i],
            use_co64,
        ));
    }
    b.finish()
}

fn build_mvhd_v2(timescale: u32, duration: u64, next_track_id: u32) -> Vec<u8> {
    let mut b = BoxBuilder::new(*b"mvhd");
    b.u8(0); // version
    b.extend(&[0, 0, 0]); // flags
    b.u32(0); // creation_time
    b.u32(0); // modification_time
    b.u32(timescale);
    b.u32(duration as u32);
    b.u32(0x00010000); // rate 1.0
    b.u16(0x0100); // volume 1.0
    b.u16(0); // reserved
    b.u32(0); // reserved
    b.u32(0);
    write_unity_matrix(&mut b);
    for _ in 0..6 {
        b.u32(0);
    } // pre_defined
    b.u32(next_track_id);
    b.finish()
}
