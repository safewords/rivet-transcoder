use anyhow::{Context, Result, bail};
use bytes::Bytes;
use container::demux::AudioTrack;
use container::streaming;

use super::audio::{AudioRequest, PreparedAudio, prepare_audio};
use crate::spec::{AudioChannels, OutputSpec};

/// One clip of a [splice](super::run_splice_job): an input plus an optional
/// `[start, end)` trim window in seconds (either bound `None` = open).
#[derive(Clone)]
pub struct Clip {
    pub input: Bytes,
    pub start: Option<f64>,
    pub end: Option<f64>,
}

impl Clip {
    /// A whole clip, no trim.
    pub fn new(input: impl Into<Bytes>) -> Self {
        Self {
            input: input.into(),
            start: None,
            end: None,
        }
    }

    /// A clip trimmed to `[start, end)` seconds (either bound `None` = open).
    pub fn trimmed(input: impl Into<Bytes>, start: Option<f64>, end: Option<f64>) -> Self {
        Self {
            input: input.into(),
            start,
            end,
        }
    }
}

/// Convert a trim time (seconds) to a half-open source frame index at `fps`
/// (`ceil`, so `[start,end)` is exact for non-integer fps). `None` → `None`.
pub(super) fn trim_frame(sec: Option<f64>, fps: f64) -> Option<u64> {
    sec.map(|s| (s.max(0.0) * fps).ceil() as u64)
}

/// Trim a prepared audio track to the window `[start, end)` seconds, dropping
/// packets outside it. Kept packets retain their explicit durations, so the
/// muxer re-times them from zero — aligning with the trimmed, rebased video.
/// Cut points land on packet boundaries (≤ ~20 ms), which is fine for A/V sync.
/// `None`/`None` returns the track unchanged.
pub(super) fn trim_audio(
    audio: Option<&PreparedAudio>,
    start: Option<f64>,
    end: Option<f64>,
) -> Option<PreparedAudio> {
    trim_audio_to_video(audio, (0, 1), start, end)
}

/// [`trim_audio`] for a spliced clip after the first. Its video joins the
/// clip before with no late start of its own — only the first clip's can be
/// written — so its audio has to join where its pictures start:
/// `video_delay` (`(ticks, ticks per second)`, the clip's late video start)
/// into the audio's presentation. The window moves by that much,
/// `[video_delay + start, video_delay + end)`, and is cut on the presentation
/// exactly; the join then places the cut on the nearest packet boundary
/// ([`PreparedAudio::extend`]). A transport stream cut mid-GOP starts its
/// video a second after its audio: without this the clip's audio ran that far
/// ahead of its pictures.
pub(super) fn trim_audio_to_video(
    audio: Option<&PreparedAudio>,
    video_delay: (u64, u32),
    start: Option<f64>,
    end: Option<f64>,
) -> Option<PreparedAudio> {
    let a = audio?;
    let video_start =
        container::edit::rescale_round(video_delay.0, a.info.timescale, video_delay.1);
    if start.is_none() && end.is_none() && video_start == 0 {
        return Some(a.clone());
    }
    let ticks_per_sec = f64::from(a.info.timescale.max(1));
    let start_tick = video_start + (start.unwrap_or(0.0).max(0.0) * ticks_per_sec) as u64;
    let end_tick = end.map(|e| video_start + (e.max(0.0) * ticks_per_sec) as u64);
    if !a.edit.is_identity() || video_start > 0 {
        // The track carries an edit (priming, a source trim, a late start), or
        // is cut where its video starts: its samples sit on the presentation
        // through the edit, so the trim window is a window on that
        // presentation — cut exactly, by the same arithmetic that applied the
        // source's edit.
        let durations: Vec<u32> = a.samples.iter().map(|(_, d)| *d).collect();
        let total: u64 = durations.iter().map(|&d| u64::from(d)).sum();
        let window = a.edit.window(total, start_tick, end_tick);
        let preroll = container::edit::AudioPreroll::for_codec(&a.info.codec, a.info.timescale);
        let cut = container::edit::cut_audio_packets(&durations, &window, preroll);
        return Some(PreparedAudio {
            info: a.info.clone(),
            samples: a.samples[cut.packets].to_vec(),
            handling: a.handling.clone(),
            encoder: a.encoder.clone(),
            file_header: None,
            edit: cut.edit,
        });
    }
    let mut acc: u64 = 0;
    let mut kept = Vec::new();
    for (payload, dur) in &a.samples {
        let sample_start = acc;
        acc += u64::from(*dur);
        if sample_start < start_tick {
            continue;
        }
        if end_tick.is_some_and(|et| sample_start >= et) {
            break;
        }
        kept.push((payload.clone(), *dur));
    }
    Some(PreparedAudio {
        info: a.info.clone(),
        samples: kept,
        handling: a.handling.clone(),
        encoder: a.encoder.clone(),
        file_header: None,
        edit: container::edit::TrackEdit::default(),
    })
}

/// Whether `b`'s packets can follow `a`'s in one track, which has one codec,
/// one layout, one clock and one decoder configuration.
fn follows(a: &PreparedAudio, b: &PreparedAudio) -> bool {
    let (a, b) = (&a.info, &b.info);
    // What a decoder is set up with. The other codecs' packets carry it, and
    // their boxes only describe it; an ALAC cookie's sizes and rates after
    // its first twelve bytes are the stream's own.
    let alike = match a.codec.as_str() {
        "aac" => a.asc_bytes == b.asc_bytes,
        "vorbis" => a.codec_private == b.codec_private,
        "alac" => a.codec_private.get(..12) == b.codec_private.get(..12),
        _ => true,
    };
    alike
        && a.codec == b.codec
        && a.sample_rate == b.sample_rate
        && a.timescale == b.timescale
        && a.channels == b.channels
}

/// The clips' audio again, all of it in one codec and layout, when what
/// `prepared` holds cannot be joined packet after packet: two codecs (the
/// second's packets went into the first's track, and nothing could decode
/// them), two layouts, or a clip with no sound before one that has it (whose
/// sound was then heard that much early). Every track is decoded and encoded
/// alike, in the fewest channels any of them has, and a clip without one is
/// silent for its `seconds`. `None` when they join as they are.
pub(super) fn alike(
    clips: &[Clip],
    prepared: &[Option<&PreparedAudio>],
    seconds: &[f64],
    spec: &OutputSpec,
    request: AudioRequest<'_>,
) -> Result<Option<Vec<PreparedAudio>>> {
    let heard = |a: Option<&PreparedAudio>| a.is_some_and(PreparedAudio::has_samples);
    // Nothing is joined after the last clip with sound.
    let Some(last) = prepared.iter().rposition(|a| heard(*a)) else {
        return Ok(None);
    };
    let first = prepared.iter().copied().flatten().find(|a| a.has_samples());
    let first = first.expect("one has sound");
    if prepared[..=last]
        .iter()
        .all(|a| a.is_some_and(|a| a.has_samples() && follows(first, a)))
    {
        return Ok(None);
    }
    let sources = clips[..=last]
        .iter()
        .map(|c| streaming::demux_streaming_shared(c.input.clone()))
        .collect::<Result<Vec<_>>>()?;
    let layouts = || prepared[..=last].iter().flatten().map(|a| a.info.channels);
    let fewest = layouts().min().expect("one has sound");
    let mut request = AudioRequest {
        recode: true,
        ..request
    };
    if layouts().any(|n| n != fewest) {
        request.channels = if fewest == 1 {
            AudioChannels::Mono
        } else {
            AudioChannels::Stereo
        };
    }
    tracing::info!(
        clips = last + 1,
        first = %first.handling,
        "splice: the clips' audio cannot share a track as it is; decoding all of it to one codec"
    );
    let mut out: Vec<PreparedAudio> = Vec::with_capacity(last + 1);
    for (i, (source, seconds)) in sources.iter().zip(seconds).enumerate() {
        let silence;
        let (track, edit, gaps) = if let Some(track) = source.audio() {
            (track, source.audio_edit(), source.audio_gaps())
        } else {
            silence = silent(*seconds, first.info.sample_rate, fewest);
            (&silence, None, &[][..])
        };
        let audio = prepare_audio(Some(track), edit, gaps, request)
            .with_context(|| format!("preparing audio for splice clip {i}"))?
            .with_context(|| format!("splice clip {i} came out without audio"))?;
        if let Some(a) = out.first().filter(|a| !follows(a, &audio)) {
            bail!(
                "splice clip {i}'s audio comes out as {} at {} Hz in {} channels and the first \
                 clip's as {} at {} Hz in {}: one track cannot hold both. `--audio opus` \
                 (`audio={}` was asked for) gives every clip the same",
                audio.info.codec,
                audio.info.sample_rate,
                audio.info.channels,
                a.info.codec,
                a.info.sample_rate,
                a.info.channels,
                spec.audio.as_str(),
            );
        }
        out.push(audio);
    }
    Ok(Some(out))
}

/// `seconds` of silence, as the 16-bit PCM track of a clip that has none.
fn silent(seconds: f64, sample_rate: u32, channels: u16) -> AudioTrack {
    const PACKET: u32 = 1024;
    let total = (seconds.max(0.0) * f64::from(sample_rate)).round() as u64;
    let durations: Vec<u32> = (0..total)
        .step_by(PACKET as usize)
        .map(|at| u64::from(PACKET).min(total - at) as u32)
        .collect();
    AudioTrack {
        codec: "pcm_s16le".into(),
        samples: durations
            .iter()
            .map(|&d| vec![0; d as usize * 2 * usize::from(channels)])
            .collect(),
        sample_rate,
        channels,
        asc: Vec::new(),
        codec_private: Vec::new(),
        timescale: sample_rate,
        durations,
    }
}
