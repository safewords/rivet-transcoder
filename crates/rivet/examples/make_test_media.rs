//! Makes the clips of safewords/rivet-test-media, the material of
//! `tests/media_e2e.rs`, and their `manifest.json`.
//!
//! ```text
//! cargo run --release --features h26x-fallback,av1-sw-fallback \
//!     --example make_test_media -- OUT_DIR FOOTAGE
//! ```
//!
//! `FOOTAGE` is a file rivet reads with at least five seconds of Big Buck
//! Bunny in it. Every byte of every clip is written by this workspace's own
//! encoders and muxers. The clips are two seconds at most: what a clip is
//! for is its format, and a hundred jobs over them have to stay quick.

#[path = "../tests/common/marks.rs"]
mod marks;
#[path = "../tests/common/synth.rs"]
mod synth;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use bytes::Bytes;
use codec::frame::ProresProfile;
use rivet::job::RungArtifact;
use rivet::settings::TranscodeSettings;
use serde_json::{Value, json};

const SECONDS: f64 = 2.0;

/// The video and the audio codec of a clip, as rivet names them.
type Codecs = (&'static str, &'static str);

struct Out {
    dir: PathBuf,
    clips: Vec<Value>,
}

impl Out {
    /// Write a clip made to hold `codecs`, and describe it as rivet's probe
    /// reads it back, with `more` on top.
    fn add(&mut self, file: &str, bytes: &[u8], (video, audio): Codecs, what: &str, more: &Value) {
        std::fs::write(self.dir.join(file), bytes).unwrap_or_else(|e| panic!("{file}: {e}"));
        let info = rivet::probe_bytes(bytes).unwrap_or_else(|e| panic!("{file}: {e:#}"));
        let heard = info.audio.as_ref().map_or("none", |a| a.codec.as_str());
        assert_eq!((info.video_codec.as_str(), heard), (video, audio), "{file}");
        let video = (info.video_codec != "none").then(|| {
            json!({
                "codec": info.video_codec,
                "width": info.width,
                "height": info.height,
                "sample_aspect": [info.sample_aspect.0, info.sample_aspect.1],
                "rotation": info.rotation_degrees,
                "frame_rate": (info.frame_rate * 1000.0).round() / 1000.0,
                "frames": count_frames(bytes),
                "pixel_format": format!("{:?}", decoded_format(bytes)),
            })
        });
        let audio = info.audio.as_ref().map(
            |a| json!({ "codec": a.codec, "sample_rate": a.sample_rate, "channels": a.channels }),
        );
        let mut clip = json!({
            "file": file,
            "what": what,
            "container": info.container,
            "video": video,
            "audio": audio,
        });
        for (k, v) in more.as_object().expect("an object") {
            clip[k] = v.clone();
        }
        println!("{file}: {} bytes, {clip}", bytes.len());
        self.clips.push(clip);
    }

    /// A clip rivet must refuse.
    fn broken(&mut self, file: &str, bytes: &[u8], what: &str) {
        std::fs::write(self.dir.join(file), bytes).unwrap_or_else(|e| panic!("{file}: {e}"));
        println!("{file}: {} bytes, broken", bytes.len());
        self.clips
            .push(json!({ "file": file, "what": what, "broken": true }));
    }
}

fn count_frames(bytes: &[u8]) -> u64 {
    let mut demux = container::streaming::demux_streaming(bytes).expect("demux");
    let mut n = 0;
    while demux.next_video_sample().expect("a sample").is_some() {
        n += 1;
    }
    n
}

/// The format the first picture decodes to: what the clip holds, whatever its
/// container or rivet's probe says.
fn decoded_format(bytes: &[u8]) -> codec::frame::PixelFormat {
    let mut demux = container::streaming::demux_streaming(bytes).expect("demux");
    let header = demux.header().clone();
    let mut dec = codec::decode::create_decoder(&header.codec, header.info).expect("a decoder");
    while let Some(sample) = demux.next_video_sample().expect("a sample") {
        dec.push_sample(&sample.data).expect("decodes");
        if let Some(picture) = dec.decode_next().expect("decodes") {
            return picture.format;
        }
    }
    dec.finish().expect("decodes");
    dec.decode_next()
        .expect("decodes")
        .expect("a picture")
        .format
}

/// The one file `settings` make of `source`.
fn job(source: &[u8], settings: &str) -> Vec<u8> {
    job_of(source, settings, None)
}

/// [`job`] on the seconds `cut` of `source`.
fn job_of(source: &[u8], settings: &str, cut: Option<(f64, f64)>) -> Vec<u8> {
    let info = rivet::probe_bytes(source).expect("probe");
    let mut spec = TranscodeSettings::parse_kv_line(settings)
        .and_then(|s| s.into_spec(info.width, info.height))
        .unwrap_or_else(|e| panic!("{settings}: {e:#}"));
    if let Some((start, end)) = cut {
        spec = spec.with_trim(Some(start), Some(end));
    }
    let out = rivet::run_job_blocking(source, &spec, None, Arc::new(rivet::fn_sink(|_| {})))
        .unwrap_or_else(|e| panic!("{settings}: {e:#}"));
    match &out.rungs[0].artifact {
        RungArtifact::File(b) => b.clone(),
        other => panic!("{settings}: a single file, not {other:?}"),
    }
}

fn marked(w: u32, h: u32, fps: u32) -> impl Iterator<Item = Vec<u8>> {
    let frames = (SECONDS * f64::from(fps)) as u64;
    (0..frames).map(move |t| marks::picture(w, h, t, f64::from(fps)))
}

fn coded(w: u32, h: u32, fps: u32, qp: u8) -> Vec<synth::Coded> {
    let cfg = synth::H264 {
        qp,
        ..synth::H264::new(w, h, fps)
    };
    synth::encode_h264(&cfg, marked(w, h, fps))
}

/// The marked clip as an AVI: H.264 at `qp` and the sound as PCM.
fn avi(w: u32, h: u32, fps: u32, qp: u8) -> Vec<u8> {
    let pcm: Vec<i16> = marks::sound(SECONDS)
        .iter()
        .map(|s| (s * 32767.0).round() as i16)
        .collect();
    synth::avi(&coded(w, h, fps, qp), w, h, (fps, 1), &pcm)
}

/// A file's audio track, to put in one of synth's containers.
fn track(file: Vec<u8>) -> synth::AudioTrack {
    let t = container::streaming::demux_audio(Bytes::from(file))
        .expect("demux")
        .expect("an audio track")
        .track;
    synth::AudioTrack {
        info: container::AudioInfo {
            codec: t.codec,
            sample_rate: t.sample_rate,
            channels: t.channels,
            timescale: t.timescale,
            asc_bytes: t.asc,
            codec_private: t.codec_private,
        },
        frames: t.samples.into_iter().zip(t.durations).collect(),
    }
}

/// `aac` access units with an ADTS header each (ISO/IEC 13818-7 6.2), as a
/// transport stream carries them: AAC-LC, 48 kHz, stereo.
fn adts(aac: &synth::AudioTrack) -> Vec<(Vec<u8>, u32)> {
    aac.frames
        .iter()
        .map(|(data, duration)| {
            let len = data.len() + 7;
            let mut unit = vec![
                0xFF,
                0xF1,
                1 << 6 | 3 << 2,
                2 << 6 | (len >> 11) as u8,
                (len >> 3) as u8,
                (len << 5) as u8 | 0x1F,
                0xFC,
            ];
            unit.extend(data);
            (unit, *duration)
        })
        .collect()
}

/// `mp4`, whose first track's matrix is made a quarter turn clockwise: what a
/// phone held upright writes.
fn quarter_turn(mp4: &[u8], stored_height: u32) -> Vec<u8> {
    let at = mp4.windows(4).position(|w| w == b"tkhd").expect("a tkhd") + 4;
    assert_eq!(mp4[at], 0, "a version 0 tkhd");
    // version and flags, five 32-bit fields, reserved, layer to volume
    let matrix = at + 4 + 20 + 16;
    let one = 0x0001_0000i32;
    let words = [
        0,
        one,
        0,
        -one,
        0,
        0,
        stored_height as i32 * one,
        0,
        0x4000_0000,
    ];
    let mut out = mp4.to_vec();
    for (i, word) in words.iter().enumerate() {
        out[matrix + 4 * i..matrix + 4 * i + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// The upright `w x h` picture as a camera on its side stores it, `h x w`:
/// a quarter turn clockwise gives it back.
fn on_its_side(upright: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(upright.len());
    let mut at = 0;
    for (w, h) in [(w, h), (w / 2, h / 2), (w / 2, h / 2)] {
        let plane = &upright[at..at + w * h];
        for y in 0..w {
            out.extend((0..h).map(|x| plane[x * w + (w - 1 - y)]));
        }
        at += w * h;
    }
    out
}

/// MPEG-2 pictures as a program stream (ISO/IEC 13818-1 2.5), a pack each.
fn program_stream(video: &[synth::Coded]) -> Vec<u8> {
    let pack = [0, 0, 1, 0xBA, 0x44, 0, 4, 0, 4, 1, 0x01, 0x89, 0xC3, 0xF8];
    let mut out = Vec::new();
    for c in video {
        // A PES packet's length has sixteen bits: a large picture takes more.
        for part in c.data.chunks(60_000) {
            let len = 3 + part.len();
            out.extend(pack);
            out.extend([0, 0, 1, 0xE0, (len >> 8) as u8, len as u8, 0x80, 0, 0]);
            out.extend(part);
        }
    }
    out.extend([0, 0, 1, 0xB9]);
    out
}

/// The marked clip as `ProRes` in a `QuickTime` movie, its colour drawn at the
/// profile's own 4:2:2 or 4:4:4. A 4444 clip has an alpha plane too, opaque on
/// the left half and clear on the right, over a picture that is whole under it.
fn prores_mov(profile: ProresProfile, w: u32, h: u32, fps: u32, sound: &str) -> Vec<u8> {
    let kind = match profile {
        ProresProfile::Hq => prores::Profile::Hq,
        ProresProfile::P4444 => prores::Profile::P4444,
        other => panic!("{other:?} is not among the clips"),
    };
    let (chroma, drawn) = match kind.chroma() {
        prores::ChromaFormat::Yuv422 => (prores::ChromaFormat::Yuv422, h26x::ChromaFormat::Yuv422),
        prores::ChromaFormat::Yuv444 => (prores::ChromaFormat::Yuv444, h26x::ChromaFormat::Yuv444),
    };
    let encoder = prores::Encoder::new(prores::Config::new(kind));
    let codec = codec::frame::VideoCodec::ProRes(profile);
    let mut mux = container::mux::Av1Mp4Muxer::new_with_codec(w, h, f64::from(fps), codec)
        .expect("the muxer");
    mux.set_quicktime(true);
    let file = job(&avi(32, 32, 24, 30), &format!("mode=audio audio={sound}"));
    let edit = container::streaming::demux_audio(Bytes::from(file.clone()))
        .expect("demux")
        .and_then(|a| a.edit);
    let audio = track(file);
    mux.with_audio(audio.info).expect("the audio track");
    // AAC's lead-in, which the movie's edit list hides as the file's did.
    if let Some(e) = edit {
        mux.set_audio_edit(container::edit::TrackEdit {
            delay: e.delay,
            media_time: e.media_start,
            duration: e.media_end.map(|end| end - e.media_start),
        });
    }
    let mut at = 0u64;
    for (data, duration) in &audio.frames {
        mux.add_audio_sample(data, at, *duration)
            .expect("an audio sample");
        at += u64::from(*duration);
    }
    for t in 0..(SECONDS * f64::from(fps)) as u64 {
        let mut frame = prores::Frame::new(w, h, chroma, 8).expect("a frame");
        let picture = marks::picture_in(w, h, t, f64::from(fps), drawn);
        frame.data = picture.into_iter().map(u16::from).collect();
        frame.metadata.color_primaries = 1;
        frame.metadata.transfer_characteristic = 1;
        frame.metadata.matrix_coefficients = 1;
        if profile == ProresProfile::P4444 {
            // Eight columns of soft edge: alpha is coded without loss, and a
            // slope across the picture is ten times the picture itself.
            let row = (0..w).map(|x| (w / 2 + 4).saturating_sub(x).min(8) as u16 * 255 / 8);
            frame.alpha = Some((0..h).flat_map(|_| row.clone()).collect());
        }
        mux.add_packet(codec::encode::EncodedPacket {
            data: Bytes::from(encoder.encode(&frame).expect("a picture")),
            pts: t,
            is_keyframe: true,
        })
        .expect("a video sample");
    }
    mux.finalize().expect("finalize the movie").to_vec()
}

/// The clips that carry the marks, one per format rivet reads.
fn formats(out: &mut Out) {
    let (w, h, fps) = (320, 180, 24);
    let marks = || json!({ "marks": true, "audio_marks": true });
    let silent = || json!({ "marks": true });
    // What the rest are transcoded from: close to the drawing itself.
    let master = avi(w, h, fps, 8);
    for (file, codecs, what, settings) in [
        (
            "h264_aac.mp4",
            ("h264", "aac"),
            "H.264 and AAC-LC in MP4: the common upload",
            "codec=h264 audio=aac",
        ),
        (
            "hevc_aac.mp4",
            ("h265", "aac"),
            "HEVC Main and AAC-LC in MP4",
            "codec=h265 audio=aac",
        ),
        (
            "av1_opus.mp4",
            ("av1", "opus"),
            "AV1 Main and Opus in MP4",
            "codec=av1 audio=opus",
        ),
        (
            "vp9_opus.webm",
            ("vp9", "opus"),
            "VP9 and Opus in WebM",
            "codec=vp9 audio=opus",
        ),
        (
            "vp8_vorbis.webm",
            ("vp8", "vorbis"),
            "VP8 and Vorbis in WebM",
            "codec=vp8 audio=vorbis",
        ),
        (
            "mpeg4_mp3.mp4",
            ("mpeg4", "mp3"),
            "MPEG-4 Part 2 and MP3 in MP4",
            "codec=mpeg4 audio=mp3",
        ),
        (
            "prores_alac.mov",
            ("prores", "alac"),
            "ProRes 422 Proxy and ALAC in a QuickTime movie",
            "codec=prores-proxy audio=alac",
        ),
        (
            "mpeg2_ac3.mov",
            ("mpeg2", "ac3"),
            "MPEG-2 and AC-3 in a QuickTime movie",
            "codec=mpeg2 container=mov audio=ac3",
        ),
        (
            "hevc10_eac3.mp4",
            ("h265", "eac3"),
            "HEVC Main 10 and E-AC-3 in MP4",
            "codec=h265 bit-depth=10bit audio=eac3",
        ),
        (
            "av1_10bit_flac.mp4",
            ("av1", "flac"),
            "AV1 Main at 10 bits and FLAC in MP4",
            "codec=av1 bit-depth=10bit audio=flac",
        ),
    ] {
        out.add(file, &job(&master, settings), codecs, what, &marks());
    }
    out.add(
        "hevc_hdr10.mp4",
        &job(&master, "codec=h265 color=hdr10 audio=drop"),
        ("h265", "none"),
        "HEVC Main 10, BT.2020 and PQ, no sound",
        &json!({ "marks": true, "hdr": "pq" }),
    );
    out.add(
        "prores_hq_aac.mov",
        &prores_mov(ProresProfile::Hq, w, h, fps, "aac"),
        ("prores", "aac"),
        "ProRes 422 HQ, 4:2:2 at 10 bits, and AAC-LC: what an editor exports",
        &marks(),
    );
    out.add(
        "prores_4444_alac.mov",
        &prores_mov(ProresProfile::P4444, w, h, fps, "alac"),
        ("prores", "alac"),
        "ProRes 4444, 4:4:4 at 12 bits with an alpha plane, and ALAC",
        &json!({ "marks": true, "audio_marks": true, "alpha": true }),
    );
    out.add(
        "h264_pcm.avi",
        &avi(w, h, fps, 22),
        ("h264", "pcm_s16le"),
        "H.264 and 16-bit PCM in AVI",
        &marks(),
    );

    let video = coded(w, h, fps, 22);
    let mut aac = track(job(&master, "mode=audio audio=aac"));
    // Matroska's CodecPrivate for A_AAC is the AudioSpecificConfig.
    aac.info.codec_private.clone_from(&aac.info.asc_bytes);
    // The first access unit is the encoder's lead-in. An MP4's edit list hides
    // it; synth's Matroska and transport streams have nothing to say so with.
    aac.frames.remove(0);
    let ac3 = track(job(&master, "mode=audio audio=ac3"));
    out.add(
        "h264_aac.mkv",
        &synth::mkv(
            &video,
            w,
            h,
            fps,
            None,
            Some(&synth::MkvAudio {
                codec_id: "A_AAC",
                track: &aac,
            }),
        ),
        ("h264", "aac"),
        "H.264 and AAC-LC in Matroska",
        &marks(),
    );
    out.add(
        "h264_aac.ts",
        &synth::ts_av(
            &video,
            0x1B,
            fps,
            Some(&synth::TsAudio {
                stream_type: 0x0F,
                stream_id: 0xC0,
                rate: marks::RATE,
                units: &adts(&aac),
            }),
        ),
        ("h264", "aac"),
        "H.264 and AAC in ADTS in an MPEG transport stream",
        &marks(),
    );
    let mpeg2 = synth::encode_mpeg2(w, h, fps, 1, marked(w, h, fps));
    out.add(
        "mpeg2_ac3.ts",
        &synth::ts_av(
            &mpeg2,
            0x02,
            fps,
            Some(&synth::TsAudio {
                stream_type: 0x81,
                stream_id: 0xBD,
                rate: marks::RATE,
                units: &ac3.frames,
            }),
        ),
        ("mpeg2", "ac3"),
        "MPEG-2 and AC-3 in an MPEG transport stream: broadcast",
        &marks(),
    );
    out.add(
        "mpeg2.mpg",
        &program_stream(&mpeg2),
        ("mpeg2", "none"),
        "MPEG-2 in an MPEG program stream, no sound: a DVD's",
        &silent(),
    );
}

/// The clips whose shape or timing is what matters.
fn shapes(out: &mut Out) {
    let marks = || json!({ "marks": true, "audio_marks": true });
    let silent = || json!({ "marks": true });
    let h264 = "codec=h264 audio=aac";
    out.add(
        "h264_aac_640x360.mp4",
        &job(&avi(640, 360, 24, 8), h264),
        ("h264", "aac"),
        "640x360: large enough for the transcoder's video ladder",
        &marks(),
    );
    out.add(
        "h264_60fps.mp4",
        &job(&avi(320, 180, 60, 8), h264),
        ("h264", "aac"),
        "60 frames a second",
        &marks(),
    );
    let ntsc = {
        let pcm: Vec<i16> = marks::sound(SECONDS)
            .iter()
            .map(|s| (s * 32767.0).round() as i16)
            .collect();
        let video = coded(320, 180, 30, 8);
        synth::avi(&video, 320, 180, (30_000, 1001), &pcm)
    };
    out.add(
        "h264_ntsc.mp4",
        &job(&ntsc, h264),
        ("h264", "aac"),
        "30000/1001 frames a second",
        &marks(),
    );
    out.add(
        "h264_portrait.mp4",
        &job(&avi(180, 320, 24, 8), h264),
        ("h264", "aac"),
        "taller than wide",
        &marks(),
    );

    let sideways = synth::H264 {
        qp: 22,
        ..synth::H264::new(320, 180, 24)
    };
    let pictures = marked(180, 320, 24).map(|p| on_its_side(&p, 180, 320));
    let stored = synth::encode_h264(&sideways, pictures);
    out.add(
        "h264_rotated.mp4",
        &quarter_turn(&synth::mp4(&stored, 320, 180, 24, None, None), 180),
        ("h264", "none"),
        "stored on its side with a quarter turn in the track header: a phone's",
        &silent(),
    );
    out.add(
        "h264_anamorphic.mp4",
        &synth::mp4(&coded(240, 180, 24, 22), 240, 180, 24, None, Some((4, 3))),
        ("h264", "none"),
        "samples wider than tall: 240x180 shown as 320x180",
        &silent(),
    );
    out.add(
        "h264_odd.mp4",
        &synth::mp4(&coded(321, 181, 24, 22), 321, 181, 24, None, None),
        ("h264", "none"),
        "an odd width and height",
        &silent(),
    );
    out.add(
        "h264_silent.mp4",
        &synth::mp4(&coded(320, 180, 24, 22), 320, 180, 24, None, None),
        ("h264", "none"),
        "no sound",
        &silent(),
    );
}

/// What a browser records: committed in rivet-container, whose README says how
/// it was made.
fn browser(out: &mut Out) {
    let recording =
        include_bytes!("../../container/tests/fixtures/fragmented/chromium_mediarecorder_h264.mp4");
    out.add(
        "h264_browser.mp4",
        recording,
        ("h264", "none"),
        "Chromium's MediaRecorder: fragments, frames of uneven length, a header that \
         says 0.05 s",
        &json!({}),
    );
}

fn sound(out: &mut Out) {
    let master = avi(32, 32, 24, 30);
    for (file, codecs, what, settings) in [
        (
            "sound.mp3",
            ("none", "mp3"),
            "MP3 alone",
            "mode=audio audio=mp3",
        ),
        (
            "sound.m4a",
            ("none", "aac"),
            "AAC-LC alone",
            "mode=audio audio=aac",
        ),
        (
            "sound.flac",
            ("none", "flac"),
            "FLAC alone",
            "mode=audio audio=flac",
        ),
        (
            "sound.opus",
            ("none", "opus"),
            "Opus alone, in Ogg",
            "mode=audio audio=opus",
        ),
        (
            "sound.ogg",
            ("none", "vorbis"),
            "Vorbis alone, in Ogg",
            "mode=audio audio=vorbis",
        ),
    ] {
        out.add(
            file,
            &job(&master, settings),
            codecs,
            what,
            &json!({ "audio_marks": true }),
        );
    }
}

fn footage(out: &mut Out, path: &Path) {
    let film = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let licence = || {
        json!({ "licence": "CC-BY-3.0",
            "credit": "Big Buck Bunny, (c) 2008 Blender Foundation, peach.blender.org" })
    };
    let cut = Some((3.0, 3.0 + SECONDS));
    out.add(
        "bbb_h264_360p_short.mp4",
        &job_of(
            &film,
            "codec=h264 crf=26 gop=12 audio=aac audio-bitrate=96000 rung=640x360",
            cut,
        ),
        ("h264", "aac"),
        "a film: camera movement, texture, music",
        &licence(),
    );
    out.add(
        "bbb_vp9_180p_short.webm",
        &job_of(&film, "codec=vp9 audio=opus rung=320x180", cut),
        ("vp9", "opus"),
        "the same film small, VP9 and Opus",
        &licence(),
    );
}

fn broken(out: &mut Out) {
    let good = std::fs::read(out.dir.join("h264_aac.mp4")).expect("made above");
    out.broken("empty.mp4", b"", "no bytes at all");
    let noise: Vec<u8> = {
        let mut rng = synth::Rng::new(3);
        (0..512)
            .flat_map(|_| rng.next_u64().to_le_bytes())
            .collect()
    };
    out.broken("noise.mp4", &noise, "random bytes named .mp4");
    // Its index is at its front, so what arrived plays: rivet salvages it.
    std::fs::write(out.dir.join("cut_short.mp4"), &good[..good.len() / 2]).expect("written");
    out.clips.push(json!({
        "file": "cut_short.mp4",
        "what": "h264_aac.mp4 cut in half: an upload that stopped",
        "cut_short": true,
    }));
    let moov = good.windows(4).position(|w| w == b"moov").expect("a moov");
    let mut lost = good.clone();
    lost[moov..moov + 4].copy_from_slice(b"free");
    out.broken("no_index.mp4", &lost, "h264_aac.mp4 whose moov is gone");
}

fn main() {
    let mut args = std::env::args().skip(1);
    let (Some(dir), Some(film)) = (args.next(), args.next()) else {
        panic!("usage: make_test_media OUT_DIR FOOTAGE");
    };
    std::fs::create_dir_all(&dir).expect("the output directory");
    let mut out = Out {
        dir: dir.into(),
        clips: Vec::new(),
    };
    formats(&mut out);
    shapes(&mut out);
    browser(&mut out);
    sound(&mut out);
    footage(&mut out, Path::new(&film));
    broken(&mut out);
    let manifest = json!({
        "flashes": marks::FLASHES,
        "flash_frames": marks::FLASH_FRAMES,
        "clips": out.clips,
    });
    let text = serde_json::to_string_pretty(&manifest).expect("JSON");
    std::fs::write(out.dir.join("manifest.json"), text + "\n").expect("manifest.json");
}
