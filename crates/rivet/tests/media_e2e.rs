//! Whole jobs, from a file on disk to a file on disk, through the `rivet`
//! program: its command line, its HTTP API, its pipe and its batch manifest,
//! over the clips of safewords/rivet-test-media.
//!
//! A clip that carries marks (`common::marks`) is judged by what is in its
//! pictures and its sound: every frame there once and in order, the flash
//! seen when the beep is heard, the channels and the colours where they
//! belong. So an output is held to what the clip was drawn as, and not only
//! to what rivet decodes it to. Footage is compared with its source (PSNR).
//! Outputs are read back with rivet's software decoders where there is one.
//!
//! What one codec or one container does on its own is tested in its own
//! repository. Here is what they do together.
//!
//! The clips are fetched by `.github/ci/test-media.sh` into `test_media/`
//! (`RIVET_TEST_MEDIA` names another directory). Without them every test here
//! says SKIP and passes; with `RIVET_REQUIRE_TEST_MEDIA=1`, as in CI, it
//! fails. `RIVET_E2E_BIN` runs another `rivet`, and `RIVET_E2E_ARGS` adds
//! arguments to every transcode (`--encode family:intel` on the GPU jobs).

mod common;

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};

use bytes::Bytes;
use codec::encode::codes_odd_sizes;
use codec::frame::{PixelFormat, VideoCodec, VideoFrame};
use common::marks;
use container::streaming::{demux_audio, demux_streaming};
use serde_json::Value;

// ---- the clips --------------------------------------------------------------

/// The manifest's clips, or `None` (skip) without them.
fn clips() -> Option<Vec<Value>> {
    let path = common::test_media_dir().join("manifest.json");
    let Ok(text) = std::fs::read(&path) else {
        assert!(
            std::env::var_os("RIVET_REQUIRE_TEST_MEDIA").is_none(),
            "RIVET_REQUIRE_TEST_MEDIA is set and {} is not there: run .github/ci/test-media.sh",
            path.display()
        );
        eprintln!("SKIP: no {} (.github/ci/test-media.sh)", path.display());
        return None;
    };
    let manifest: Value = serde_json::from_slice(&text).expect("manifest.json");
    // The clips were drawn by the code that reads them here.
    assert_eq!(manifest["flashes"], serde_json::json!(marks::FLASHES));
    let clips = manifest["clips"].as_array().expect("clips").clone();
    assert!(clips.len() > 30, "only {} clips", clips.len());
    Some(clips)
}

fn path(clip: &str) -> PathBuf {
    common::test_media_dir().join(clip)
}

fn name(clip: &Value) -> &str {
    clip["file"].as_str().expect("file")
}

fn is(clip: &Value, flag: &str) -> bool {
    clip[flag] == true
}

/// The clips with a picture that rivet is to read.
fn with_video(clips: &[Value]) -> impl Iterator<Item = &Value> {
    clips.iter().filter(|c| c["video"].is_object())
}

/// Every check of a loop, then one failure that names each clip that failed:
/// a decoder that breaks usually breaks several.
fn each<'a>(items: impl Iterator<Item = &'a Value>, check: impl Fn(&Value) + Sync) {
    let items: Vec<&Value> = items.collect();
    assert!(!items.is_empty(), "no clip to check");
    let failed: Vec<&str> = items
        .iter()
        .filter(|clip| {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| check(clip))).is_err()
        })
        .map(|clip| name(clip))
        .collect();
    assert!(
        failed.is_empty(),
        "{} of {} clips failed (each above): {failed:?}",
        failed.len(),
        items.len()
    );
}

// ---- the program ------------------------------------------------------------

fn program() -> Command {
    let bin =
        std::env::var_os("RIVET_E2E_BIN").unwrap_or_else(|| env!("CARGO_BIN_EXE_rivet").into());
    let mut c = Command::new(bin);
    c.env("NO_COLOR", "1");
    c
}

/// What the GPU jobs add to every transcode.
fn extra() -> Vec<String> {
    std::env::var("RIVET_E2E_ARGS")
        .unwrap_or_default()
        .split_whitespace()
        .map(str::to_owned)
        .collect()
}

fn on_a_card() -> bool {
    !extra().is_empty()
}

fn said(o: &Output) -> String {
    format!(
        "{}\nstdout: {}\nstderr: {}",
        o.status,
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    )
}

/// `rivet transcode INPUT -o OUTPUT ARGS`, which must work.
fn transcode(input: &Path, output: &Path, args: &str) {
    let o = program()
        .arg("transcode")
        .arg(input)
        .arg("-o")
        .arg(output)
        .args(args.split_whitespace())
        .args(extra())
        .output()
        .expect("rivet runs");
    assert!(
        o.status.success(),
        "rivet transcode {} {args}: {}",
        input.display(),
        said(&o)
    );
}

/// [`transcode`] of a clip, and the output's bytes.
fn made(clip: &str, ext: &str, args: &str) -> Vec<u8> {
    let dir = tempfile::tempdir().expect("a directory");
    let out = dir.path().join(format!("out.{ext}"));
    transcode(&path(clip), &out, args);
    std::fs::read(&out).expect("the output")
}

/// A clip that cannot become what `args` ask for: said so, with `why`, and
/// nothing left behind.
fn assert_refused(clip: &str, ext: &str, args: &str, why: &str) {
    let dir = tempfile::tempdir().expect("a directory");
    let out = dir.path().join(format!("out.{ext}"));
    let o = program()
        .arg("transcode")
        .arg(path(clip))
        .arg("-o")
        .arg(&out)
        .args(args.split_whitespace())
        .args(extra())
        .output()
        .expect("rivet runs");
    assert!(!o.status.success(), "{}", said(&o));
    assert!(said(&o).contains(why), "{}", said(&o));
    let left: Vec<_> = std::fs::read_dir(dir.path()).expect("it").collect();
    assert!(left.is_empty(), "{left:?}");
}

// ---- reading an output back -------------------------------------------------

struct Picture {
    at: f64,
    w: u32,
    h: u32,
    format: PixelFormat,
    luma: Vec<f64>,
    chroma: [Vec<f64>; 2],
    chroma_dims: (u32, u32),
}

struct Sound {
    codec: String,
    rate: u32,
    channels: usize,
    pcm: Vec<f32>,
    /// Silence before it, in seconds.
    delay: f64,
}

struct Film {
    codec: String,
    transfer: codec::frame::TransferFn,
    pictures: Vec<Picture>,
    sound: Option<Sound>,
}

fn picture(f: &VideoFrame, at: f64) -> Picture {
    let bits = codec::colorspace::planar_bit_depth(f.format).unwrap_or(8);
    let samples: Vec<f64> = if bits == 8 {
        f.data.iter().map(|&v| f64::from(v)).collect()
    } else {
        let scale = f64::from(1u32 << (bits - 8));
        f.data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f64::from(u16::from_le_bytes(b)) / scale)
            .collect()
    };
    let n = (f.width * f.height) as usize;
    let (luma, chroma) = samples.split_at(n);
    let (cb, cr) = chroma.split_at(chroma.len() / 2);
    let cw = if cb.len() == n {
        f.width
    } else {
        f.width.div_ceil(2)
    };
    Picture {
        at,
        w: f.width,
        h: f.height,
        format: f.format,
        luma: luma.to_vec(),
        chroma: [cb.to_vec(), cr.to_vec()],
        chroma_dims: (cw, cb.len() as u32 / cw),
    }
}

/// A software decoder for what is in the file, so that a card's output is not
/// read back by the card.
fn decoder(codec: &str, info: codec::frame::StreamInfo) -> Box<dyn codec::decode::Decoder> {
    use codec::decode::{av1_sw::Av1Decoder, h26x_sw::H26xDecoder, vp9_sw::Vp9Decoder};
    match codec {
        "h264" | "h265" => Box::new(H26xDecoder::new(info).expect("a decoder")),
        "av1" => Box::new(Av1Decoder::new(info).expect("a decoder")),
        "vp9" => Box::new(Vp9Decoder::new(info).expect("a decoder")),
        other => codec::decode::create_decoder(other, info).expect("a decoder"),
    }
}

fn hear(file: Bytes) -> Option<Sound> {
    let src = demux_audio(file).expect("rivet demuxes the file")?;
    let t = src.track;
    let private = if t.codec == "aac" {
        &t.asc
    } else {
        &t.codec_private
    };
    let extra = (!private.is_empty()).then_some(private.as_slice());
    let mut dec = codec::audio::create_decoder(&t.codec, extra, t.sample_rate, t.channels as u8)
        .expect("a decoder");
    let (mut pcm, mut rate, mut channels) = (Vec::new(), t.sample_rate, usize::from(t.channels));
    let mut take = |frames: Vec<codec::audio::AudioFrame>| {
        for f in frames {
            (rate, channels) = (f.sample_rate, usize::from(f.channels));
            pcm.extend(f.samples);
        }
    };
    for p in &t.samples {
        take(dec.decode(p, 0).expect("every audio packet decodes"));
    }
    take(dec.flush().expect("flush"));
    let mut delay = 0.0;
    if let Some(e) = src.edit {
        let samples = |ticks: u64| (ticks * u64::from(rate) / u64::from(t.timescale)) as usize;
        if let Some(end) = e.media_end {
            pcm.truncate(samples(end) * channels);
        }
        pcm.drain(..(samples(e.media_start) * channels).min(pcm.len()));
        delay = e.delay as f64 / f64::from(t.timescale);
    }
    Some(Sound {
        codec: t.codec,
        rate,
        channels,
        pcm,
        delay,
    })
}

fn watch(file: &[u8]) -> (String, codec::frame::TransferFn, Vec<Picture>) {
    let mut demux =
        demux_streaming(file).unwrap_or_else(|e| panic!("rivet demuxes the file: {e:#}"));
    let header = demux.header().clone();
    let mut dec = decoder(&header.codec, header.info.clone());
    let (mut times, mut pictures) = (Vec::new(), Vec::new());
    while let Some(s) = demux.next_video_sample().expect("a sample") {
        times.push(header.pts_seconds(s.pts_ticks));
        dec.push_sample(&s.data).expect("every picture decodes");
        while let Some(f) = dec.decode_next().expect("every picture decodes") {
            pictures.push(picture(&f, 0.0));
        }
    }
    dec.finish().expect("the stream ends");
    while let Some(f) = dec.decode_next().expect("every picture decodes") {
        pictures.push(picture(&f, 0.0));
    }
    // Decoded pictures come out in the order they are shown.
    times.sort_by(f64::total_cmp);
    assert_eq!(times.len(), pictures.len(), "a picture for every sample");
    for (p, t) in pictures.iter_mut().zip(times) {
        p.at = t;
    }
    (header.codec, header.info.color_metadata.transfer, pictures)
}

fn read(file: &[u8]) -> Film {
    let (codec, transfer, pictures) = watch(file);
    Film {
        codec,
        transfer,
        pictures,
        sound: hear(Bytes::copy_from_slice(file)),
    }
}

// ---- the checks -------------------------------------------------------------

/// The numbers in the pictures.
fn numbers(film: &Film) -> Vec<u64> {
    film.pictures
        .iter()
        .map(|p| marks::frame_number(&p.luma, p.w, p.h))
        .collect()
}

/// The pictures come at an even `fps`, from the file's start.
fn assert_even(film: &Film, fps: f64) {
    for (i, p) in film.pictures.iter().enumerate() {
        let want = i as f64 / fps;
        assert!(
            (p.at - want).abs() < 0.003,
            "picture {i} is shown at {:.4} s, want {want:.4} s",
            p.at
        );
    }
}

/// The beeps are heard at `at`, and the channels are the right way round.
fn assert_beeps(sound: &Sound, at: &[f64]) {
    let heard: Vec<f64> = marks::beeps(&sound.pcm, sound.channels, sound.rate)
        .iter()
        .map(|t| t + sound.delay)
        .collect();
    assert_eq!(heard.len(), at.len(), "beeps at {heard:?}, want {at:?}");
    for (heard, want) in heard.iter().zip(at) {
        assert!(
            (heard - want).abs() < 0.015,
            "a beep at {heard:.4} s, want {want:.4} s"
        );
    }
    if sound.channels == 2 {
        for (channel, hz) in marks::TONES_HZ.into_iter().enumerate() {
            let own = marks::level(&sound.pcm, 2, channel, sound.rate, hz);
            let other = marks::level(&sound.pcm, 2, 1 - channel, sound.rate, hz);
            assert!(
                own > 0.015 && own > 4.0 * other,
                "{hz} Hz is {own:.3} on channel {channel} and {other:.3} on the other"
            );
        }
    }
}

/// The flashes of the picture and the beeps of the sound are at the same
/// instants, whatever those are.
fn assert_in_step(film: &Film) {
    let mut seen = Vec::new();
    let mut before = false;
    for p in &film.pictures {
        let now = marks::is_flash(&p.luma, p.w, p.h);
        if now && !before {
            seen.push(p.at);
        }
        before = now;
    }
    assert!(!seen.is_empty(), "no flash in the pictures");
    let sound = film.sound.as_ref().expect("a sound track");
    let heard: Vec<f64> = marks::beeps(&sound.pcm, sound.channels, sound.rate)
        .iter()
        .map(|t| t + sound.delay)
        .collect();
    assert_eq!(
        seen.len(),
        heard.len(),
        "flashes at {seen:?}, beeps at {heard:?}"
    );
    for (seen, heard) in seen.iter().zip(&heard) {
        // Half a frame at 24 a second is 21 ms: a flash falls on a frame.
        assert!(
            (seen - heard).abs() < 0.022,
            "the flash is seen at {seen:.4} s and heard at {heard:.4} s"
        );
    }
}

/// The colour bars are the colours they were drawn in.
fn assert_colours(film: &Film) {
    // Cb and Cr of the 75% bars, BT.601, as `synth::test_pattern` draws them;
    // the first and the last have none.
    const CB: [f64; 8] = [128.0, 44.0, 156.0, 72.0, 184.0, 100.0, 212.0, 128.0];
    const CR: [f64; 8] = [128.0, 142.0, 44.0, 58.0, 198.0, 212.0, 114.0, 128.0];
    let p = &film.pictures[film.pictures.len() / 2];
    for (plane, want) in p.chroma.iter().zip([CB, CR]) {
        let got = marks::bar_colours(plane, p.chroma_dims.0, p.chroma_dims.1);
        for (bar, (got, want)) in got.iter().zip(want).enumerate() {
            assert!(
                (got - want).abs() < 14.0,
                "bar {bar} is {got:.0}, drawn as {want:.0} (all: {got:?})",
            );
        }
    }
}

/// A whole marked clip came through: every picture once and in order, on
/// time, in colour, in step with its sound.
fn assert_whole(film: &Film, clip: &Value) {
    let video = &clip["video"];
    let frames = video["frames"].as_u64().expect("frames");
    assert_eq!(
        numbers(film),
        (0..frames).collect::<Vec<_>>(),
        "the pictures"
    );
    assert_even(film, video["frame_rate"].as_f64().expect("frame_rate"));
    if clip["hdr"].is_null() {
        assert_colours(film);
    }
    if is(clip, "audio_marks") {
        assert_beeps(film.sound.as_ref().expect("a sound track"), &marks::FLASHES);
        assert_in_step(film);
    } else {
        assert!(film.sound.is_none(), "a sound track from nowhere");
    }
}

/// The size a clip comes out at: its own, upright and in square samples, and
/// even in H.264 and H.265 (and on a card), which rivet writes no odd size in.
fn size_of(clip: &Value, codec: &str) -> (u32, u32) {
    // A build for a card evens what the card may encode, with or without one.
    let evened = match codec {
        "h264" | "h265" => true,
        "av1" => !codes_odd_sizes(VideoCodec::Av1),
        "vp9" => !codes_odd_sizes(VideoCodec::Vp9),
        _ => false,
    };
    let odd = u32::from(evened || on_a_card());
    let n = |k: &str| clip["video"][k].as_u64().expect(k) as u32 & !odd;
    (n("width"), n("height"))
}

fn psnr(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "pictures of two sizes");
    let mse = a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f64>() / a.len() as f64;
    10.0 * (255.0f64 * 255.0 / mse.max(1e-9)).log10()
}

/// Each picture of `film` against the same picture of the clip, in dB.
fn psnr_of_each(film: &Film, clip: &str) -> Vec<f64> {
    let source = watch(&std::fs::read(path(clip)).expect("the clip")).2;
    assert_eq!(film.pictures.len(), source.len(), "one picture for each");
    film.pictures
        .iter()
        .zip(&source)
        .map(|(a, b)| psnr(&a.luma, &b.luma))
        .collect()
}

// ---- every clip in ----------------------------------------------------------

#[test]
fn probe_reads_every_clip_as_the_manifest_has_it() {
    let Some(clips) = clips() else { return };
    each(
        clips
            .iter()
            .filter(|c| !is(c, "broken") && !is(c, "cut_short")),
        |clip| {
            let o = program()
                .args(["probe", "--json"])
                .arg(path(name(clip)))
                .output()
                .expect("rivet runs");
            assert!(o.status.success(), "{}", said(&o));
            let text = String::from_utf8_lossy(&o.stdout);
            let line = text
                .lines()
                .rfind(|l| l.starts_with('{'))
                .expect("a line of JSON");
            let got: Value = serde_json::from_str(line).expect("JSON");
            assert_eq!(got["container"], clip["container"], "{line}");
            assert_eq!(got["audio"], clip["audio"], "{line}");
            let video = &clip["video"];
            if video.is_null() {
                assert_eq!(got["video_codec"], "none", "{line}");
                return;
            }
            assert_eq!(got["video_codec"], video["codec"], "{line}");
            for k in ["width", "height", "pixel_format"] {
                assert_eq!(got[k], video[k], "{k}: {line}");
            }
            let rate = got["frame_rate"].as_f64().expect("frame_rate");
            let want = video["frame_rate"].as_f64().expect("frame_rate");
            assert!((rate - want).abs() < 0.01, "{line}");
            // A program stream and a transport stream state no length.
            let length = got["duration"].as_f64().expect("duration");
            if is(clip, "marks") && length > 0.0 {
                assert!((length - 2.0).abs() < 0.1, "{line}");
            }
        },
    );
}

// ---- the matrix: every format in, to every format out -----------------------

/// Each clip with a picture (every video codec and container rivet reads) to
/// `codec` in an `ext` file with `sound`, and the marked ones held to their
/// marks. One test for each output, so that a failure names its cell: the
/// output by the test, the inputs by [`each`].
fn every_clip_to(ext: &str, codec: &str, sound: &str, args: &str) {
    // On a card only what it encodes: rivet's others have no circuit there.
    if on_a_card() && !matches!(codec, "av1" | "h264" | "h265" | "vp9") {
        return;
    }
    let Some(clips) = clips() else { return };
    each(with_video(&clips), |clip| {
        // A browser's recording has no steady rate, and MPEG-2 names its
        // rate from a list of eight: refused, and the only cell that is.
        let rate = clip["video"]["frame_rate"].as_f64().expect("frame_rate");
        if codec == "mpeg2" && ![24.0, 29.97, 60.0].contains(&rate) {
            assert_refused(name(clip), ext, args, "frame rate");
            return;
        }
        let film = if ext == "hls" {
            let dir = tempfile::tempdir().expect("a directory");
            let out = dir.path().join("hls");
            transcode(&path(name(clip)), &out, args);
            read_package(&out)
        } else {
            read(&made(name(clip), ext, args))
        };
        assert_eq!(film.codec, codec);
        let p = &film.pictures[0];
        if clip["video"]["sample_aspect"] == serde_json::json!([1, 1]) {
            assert_eq!((p.w, p.h), size_of(clip, codec), "the size");
        } else {
            // Square samples now: as wide as it was shown, for its height.
            let shape = f64::from(p.w) / f64::from(p.h);
            assert!((shape - 16.0 / 9.0).abs() < 0.02, "{}x{}", p.w, p.h);
        }
        for (depth, format) in [
            ("8bit", PixelFormat::Yuv420p),
            ("10bit", PixelFormat::Yuv420p10le),
        ] {
            if args.contains(depth) {
                assert_eq!(p.format, format, "the depth");
            }
        }
        if let Some(track) = &film.sound {
            assert_eq!(track.codec, sound, "the sound's codec");
        }
        if is(clip, "marks") {
            assert_whole(&film, clip);
        } else {
            let frames = clip["video"]["frames"].as_u64();
            assert_eq!(Some(film.pictures.len() as u64), frames, "the pictures");
            assert_eq!(film.sound.is_some(), clip["audio"].is_object(), "the sound");
        }
    });
}

macro_rules! every_clip_to {
    ($($test:ident: $ext:literal, $codec:literal, $sound:literal, $args:literal;)*) => {$(
        #[test]
        fn $test() {
            every_clip_to($ext, $codec, $sound, $args);
        }
    )*};
}

// Every video codec rivet writes, in each file it goes in, and between them
// every sound codec a video's file takes.
every_clip_to! {
    every_clip_to_av1_opus_mp4: "mp4", "av1", "opus", "--codec av1 --audio opus";
    every_clip_to_av1_10bit_flac_mp4: "mp4", "av1", "flac", "--codec av1 --pixel-format 10bit --audio flac";
    every_clip_to_h264_aac_mp4: "mp4", "h264", "aac", "--codec h264 --pixel-format 8bit --audio aac";
    every_clip_to_h264_aac_mov: "mov", "h264", "aac", "--codec h264 --container mov --pixel-format 8bit --audio aac";
    every_clip_to_h265_eac3_mp4: "mp4", "h265", "eac3", "--codec h265 --pixel-format 8bit --audio eac3";
    every_clip_to_h265_10bit_ac3_mp4: "mp4", "h265", "ac3", "--codec h265 --pixel-format 10bit --audio ac3";
    every_clip_to_vp9_vorbis_webm: "webm", "vp9", "vorbis", "--codec vp9 --audio vorbis";
    every_clip_to_vp9_opus_mp4: "mp4", "vp9", "opus", "--codec vp9 --container mp4 --audio opus";
    every_clip_to_vp8_opus_webm: "webm", "vp8", "opus", "--codec vp8 --pixel-format 8bit --audio opus";
    every_clip_to_mpeg4_mp3_mp4: "mp4", "mpeg4", "mp3", "--codec mpeg4 --pixel-format 8bit --audio mp3";
    every_clip_to_mpeg2_aac_mov: "mov", "mpeg2", "aac", "--codec mpeg2 --container mov --pixel-format 8bit --audio aac";
    every_clip_to_prores_alac_mov: "mov", "prores", "alac", "--codec prores-422 --audio alac";
    every_clip_to_av1_opus_hls: "hls", "av1", "opus", "--mode hls --segment-seconds 1 --codec av1 --audio opus";
    every_clip_to_h264_aac_hls: "hls", "h264", "aac", "--mode hls --segment-seconds 1 --codec h264 --pixel-format 8bit --audio aac";
    every_clip_to_h264_eac3_hls: "hls", "h264", "eac3", "--mode hls --segment-seconds 1 --codec h264 --pixel-format 8bit --audio eac3";
    every_clip_to_h265_flac_hls: "hls", "h265", "flac", "--mode hls --segment-seconds 1 --codec h265 --pixel-format 8bit --audio flac";
    every_clip_to_vp9_alac_hls: "hls", "vp9", "alac", "--mode hls --segment-seconds 1 --codec vp9 --audio alac";
}

/// The same for sound: every codec of the clips, alone or beside a picture,
/// to every codec rivet writes, each in a file of sound alone.
#[test]
fn every_sound_to_every_codec() {
    let Some(clips) = clips() else { return };
    each(clips.iter().filter(|c| is(c, "audio_marks")), |clip| {
        let mut failed = Vec::new();
        for (ext, codec) in [
            ("m4a", "aac"),
            ("m4a", "opus"),
            ("ogg", "opus"),
            ("ogg", "vorbis"),
            ("mp3", "mp3"),
            ("flac", "flac"),
            ("m4a", "alac"),
            ("m4a", "ac3"),
            ("m4a", "eac3"),
        ] {
            let ok = std::panic::catch_unwind(|| {
                let args = format!("--mode audio --audio {codec}");
                let sound = hear(made(name(clip), ext, &args).into()).expect("a sound track");
                assert_eq!(sound.codec, codec);
                assert_beeps(&sound, &marks::FLASHES);
            });
            if ok.is_err() {
                failed.push(format!("{codec} in .{ext}"));
            }
        }
        assert!(failed.is_empty(), "{} to {failed:?}", name(clip));
    });
}

/// Footage keeps its quality, in every codec meant for people to watch.
#[test]
fn footage_keeps_its_quality() {
    if clips().is_none() {
        return;
    }
    let source = "bbb_h264_360p_short.mp4";
    let mut failed = Vec::new();
    // An Arc A310's HEVC is softer than rivet's own at the default quality, in
    // every picture and in none by itself (35.9 dB against 38.2, for a file a
    // tenth larger; the worst 33.2 dB).
    let h265 = if on_a_card() { 32.0 } else { 34.0 };
    for (codec, ext, floor) in [
        ("av1", "mp4", 32.0),
        ("h264", "mp4", 34.0),
        ("h265", "mp4", h265),
        ("vp9", "webm", 32.0),
    ] {
        let file = made(source, ext, &format!("--codec {codec}"));
        let each = psnr_of_each(&read(&file), source);
        let worst = each.iter().copied().fold(f64::INFINITY, f64::min);
        let mean = each.iter().sum::<f64>() / each.len() as f64;
        eprintln!(
            "{codec}: {} bytes, {mean:.2} dB, the worst picture {worst:.2} dB; each: {each:.1?}",
            file.len()
        );
        if worst < floor {
            failed.push((codec, worst));
        }
    }
    assert!(failed.is_empty(), "under the floor: {failed:?}");
}

// ---- the job's options ------------------------------------------------------

/// The files a media playlist names, its init segment first, and how long it
/// says each segment is.
fn playlist(path: &Path) -> (Vec<Vec<u8>>, Vec<f64>) {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let dir = path.parent().expect("a directory");
    let file = |uri: &str| std::fs::read(dir.join(uri)).unwrap_or_else(|e| panic!("{uri}: {e}"));
    assert!(text.trim_end().ends_with("#EXT-X-ENDLIST"), "{text}");
    let (mut files, mut lengths) = (Vec::new(), Vec::new());
    for line in text.lines() {
        if let Some(map) = line.strip_prefix("#EXT-X-MAP:") {
            let uri = map.split("URI=\"").nth(1).and_then(|u| u.split('"').next());
            files.push(file(uri.expect("a URI")));
        } else if let Some(length) = line.strip_prefix("#EXTINF:") {
            lengths.push(length.split(',').next().unwrap().parse().expect("seconds"));
        } else if !line.is_empty() && !line.starts_with('#') {
            files.push(file(line));
        }
    }
    (files, lengths)
}

/// Each segment decoded by itself behind the init, as by a player that starts
/// there: `lengths` says how many pictures it holds, and together they are
/// `numbers`, so none was lost, doubled or put in another segment.
fn assert_each_segment_stands_alone(files: &[Vec<u8>], lengths: &[f64], fps: f64, all: &[u64]) {
    let (init, segments) = files.split_first().expect("an init segment");
    assert_eq!(segments.len(), lengths.len(), "a length for each segment");
    let mut seen = Vec::new();
    for (i, (segment, length)) in segments.iter().zip(lengths).enumerate() {
        let (_, _, pictures) = watch(&[init.as_slice(), segment].concat());
        assert_eq!(
            pictures.len(),
            (length * fps).round() as usize,
            "segment {i}, said to be {length} s"
        );
        let from = seen.len();
        seen.extend(
            pictures
                .iter()
                .map(|p| marks::frame_number(&p.luma, p.w, p.h)),
        );
        assert_eq!(seen[from..], all[from..seen.len()], "segment {i} alone");
    }
    assert_eq!(seen, all, "the segments together");
}

/// The one rendition of a package and its sound, put together, with each
/// segment checked by itself.
fn read_package(dir: &Path) -> Film {
    let master = std::fs::read_to_string(dir.join("master.m3u8")).expect("master.m3u8");
    let sound = master
        .lines()
        .find(|l| l.starts_with("#EXT-X-MEDIA:") && l.contains("TYPE=AUDIO"))
        .and_then(|l| l.split("URI=\"").nth(1)?.split('"').next())
        .and_then(|uri| hear(playlist(&dir.join(uri)).0.concat().into()));
    let mut uris = master
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty());
    let uri = uris.next().expect("a rendition");
    assert!(uris.next().is_none(), "more than one: {master}");
    let (files, _) = playlist(&dir.join(uri));
    let (codec, transfer, pictures) = watch(&files.concat());
    let (init, segments) = files.split_first().expect("an init segment");
    let alone: Vec<Picture> = segments
        .iter()
        .flat_map(|segment| watch(&[init.as_slice(), segment].concat()).2)
        .collect();
    assert_eq!(alone.len(), pictures.len(), "pictures in the segments");
    for (i, (alone, whole)) in alone.iter().zip(&pictures).enumerate() {
        assert!(
            alone.luma == whole.luma && alone.chroma == whole.chroma,
            "picture {i} is another when its segment is decoded alone"
        );
    }
    Film {
        codec,
        transfer,
        pictures,
        sound,
    }
}

/// An HLS ladder: each rendition whole, all of them cut at the same instants,
/// the sound in a rendition of its own and in step with every picture.
fn hls_ladder(codec: &str) {
    let Some(clips) = clips() else { return };
    let source = "h264_aac_640x360.mp4";
    let clip = clips.iter().find(|c| name(c) == source).expect("the clip");
    let dir = tempfile::tempdir().expect("a directory");
    let out = dir.path().join("hls");
    transcode(
        &path(source),
        &out,
        &format!("--mode hls --codec {codec} --rung 640x360 --rung 320x180 --segment-seconds 1"),
    );
    let master = std::fs::read_to_string(out.join("master.m3u8")).expect("master.m3u8");
    let sound = master
        .lines()
        .find(|l| l.starts_with("#EXT-X-MEDIA:") && l.contains("TYPE=AUDIO"))
        .and_then(|l| l.split("URI=\"").nth(1)?.split('"').next())
        .unwrap_or_else(|| panic!("no audio rendition: {master}"));
    let sound = playlist(&out.join(sound)).0.concat();
    let mut cuts = Vec::new();
    let mut sizes = Vec::new();
    let mut lines = master.lines();
    while let Some(line) = lines.next() {
        if !line.starts_with("#EXT-X-STREAM-INF:") {
            continue;
        }
        let uri = lines.next().expect("a URI after EXT-X-STREAM-INF");
        let (files, lengths) = playlist(&out.join(uri));
        let (carried, transfer, pictures) = watch(&files.concat());
        let film = Film {
            codec: carried,
            transfer,
            pictures,
            sound: hear(Bytes::from(sound.clone())),
        };
        assert_eq!(film.codec, codec);
        let (w, h) = (film.pictures[0].w, film.pictures[0].h);
        assert!(line.contains(&format!("RESOLUTION={w}x{h}")), "{line}");
        sizes.push((w, h));
        assert_whole(&film, clip);
        let fps = clip["video"]["frame_rate"].as_f64().expect("frame_rate");
        assert_each_segment_stands_alone(&files, &lengths, fps, &numbers(&film));
        assert!(
            (lengths.iter().sum::<f64>() - 2.0).abs() < 0.05,
            "{lengths:?}"
        );
        cuts.push(lengths);
    }
    sizes.sort_unstable();
    assert_eq!(sizes, [(320, 180), (640, 360)], "{master}");
    assert!(cuts[0].len() >= 2, "one segment: {cuts:?}");
    assert_eq!(cuts[0], cuts[1], "the renditions are cut alike");
}

#[test]
fn an_av1_hls_ladder() {
    hls_ladder("av1");
}

#[test]
fn an_h264_hls_ladder() {
    hls_ladder("h264");
}

/// The same jobs many times at once make the same bytes each time. Encoding a
/// ladder shares decoded pictures between rungs and cuts the work into chunks;
/// what depended on which thread was first would show as a copy that differs.
#[test]
fn the_same_job_many_times_at_once_makes_the_same_files() {
    // A card's encoder is not held to the same bytes each time.
    if on_a_card() || clips().is_none() {
        return;
    }
    let files = |dir: &Path| {
        let (mut found, mut dirs) = (std::collections::BTreeMap::new(), vec![dir.to_owned()]);
        while let Some(at) = dirs.pop() {
            for entry in std::fs::read_dir(at).expect("the output") {
                let path = entry.expect("an entry").path();
                if path.is_dir() {
                    dirs.push(path);
                } else {
                    let bytes = std::fs::read(&path).expect("a file");
                    found.insert(path.strip_prefix(dir).expect("inside").to_owned(), bytes);
                }
            }
        }
        found
    };
    let input = path("h264_aac_640x360.mp4");
    let mut failed = Vec::new();
    for args in [
        "--mode hls --codec h264 --segment-seconds 1",
        "--mode hls --codec av1 --segment-seconds 1",
        "--codec h265",
        "--codec av1",
    ] {
        let args = format!("{args} --rung 640x360 --rung 320x180");
        let made: Vec<_> = std::thread::scope(|s| {
            let runs: Vec<_> = (0..6)
                .map(|_| {
                    s.spawn(|| {
                        let dir = tempfile::tempdir().expect("a directory");
                        let out = dir.path().join("out");
                        transcode(&input, &out, &args);
                        files(&out)
                    })
                })
                .collect();
            runs.into_iter().map(|r| r.join().expect("a run")).collect()
        });
        assert!(made[0].len() >= 2, "{args}: {:?}", made[0].keys());
        for (i, copy) in made.iter().enumerate().skip(1) {
            if *copy != made[0] {
                failed.push(format!("{args}: copy {i}"));
            }
        }
    }
    assert!(failed.is_empty(), "not the first copy's bytes: {failed:?}");
}

/// The master playlist's rungs as files of their own.
#[test]
fn a_ladder_of_files() {
    let Some(clips) = clips() else { return };
    let source = "h264_aac_640x360.mp4";
    let clip = clips.iter().find(|c| name(c) == source).expect("the clip");
    let dir = tempfile::tempdir().expect("a directory");
    let out = dir.path().join("files");
    transcode(
        &path(source),
        &out,
        "--codec h264 --rung 640x360 --rung 320x180",
    );
    let mut sizes: Vec<(u32, u32)> = std::fs::read_dir(&out)
        .expect("the directory")
        .map(|e| {
            let film = read(&std::fs::read(e.expect("a file").path()).expect("a file"));
            assert_whole(&film, clip);
            (film.pictures[0].w, film.pictures[0].h)
        })
        .collect();
    sizes.sort_unstable();
    assert_eq!(sizes, [(320, 180), (640, 360)]);
}

#[test]
fn a_trim_keeps_the_pictures_and_the_sound_it_names() {
    if clips().is_none() {
        return;
    }
    // A flash at 0.5 s: 0.25 s into what is kept. Frames 6 to 29.
    let args = "--codec h264 --trim-start 0.25 --trim-end 1.25";
    let film = read(&made("h264_aac.mp4", "mp4", args));
    assert_eq!(numbers(&film), (6..30).collect::<Vec<_>>());
    assert_even(&film, 24.0);
    assert_beeps(film.sound.as_ref().expect("sound"), &[0.25]);
    assert_in_step(&film);
}

/// Two clips of two codecs, two containers and two sound codecs, joined; and
/// one with no sound before one that has it.
#[test]
fn a_splice_joins_clips_that_differ() {
    if clips().is_none() {
        return;
    }
    for (first, second, beeps) in [
        ("h264_aac.mp4", "vp9_opus.webm", &[0.5, 1.5, 2.5, 3.5][..]),
        ("h264_silent.mp4", "h264_aac.mp4", &[2.5, 3.5]),
    ] {
        let dir = tempfile::tempdir().expect("a directory");
        let out = dir.path().join("joined.mp4");
        let o = program()
            .args(["splice", "--codec", "h264", "-o"])
            .arg(&out)
            .arg(path(first))
            .arg(path(second))
            .output()
            .expect("rivet runs");
        assert!(o.status.success(), "{}", said(&o));
        let film = read(&std::fs::read(&out).expect("the output"));
        assert_eq!(numbers(&film), (0..48).chain(0..48).collect::<Vec<_>>());
        assert_even(&film, 24.0);
        assert_beeps(film.sound.as_ref().expect("sound"), beeps);
    }
}

/// An upload that stopped half way: what arrived of it, from the start.
#[test]
fn a_file_cut_short_gives_what_is_in_it() {
    if clips().is_none() {
        return;
    }
    let film = read(&made("cut_short.mp4", "mp4", "--codec h264"));
    let seen = numbers(&film);
    assert!((12..48).contains(&seen.len()), "{} pictures", seen.len());
    // A picture shown later comes before the ones coded from it, so the last
    // few may have gaps between them; none before that.
    let whole = seen.len() - 4;
    assert_eq!(seen[..whole], (0..whole as u64).collect::<Vec<_>>());
    assert!(seen.is_sorted(), "{seen:?}");
    assert_beeps(film.sound.as_ref().expect("sound"), &[0.5]);
}

#[test]
fn a_frame_rate_cap_drops_every_other_picture() {
    if clips().is_none() {
        return;
    }
    let film = read(&made("h264_60fps.mp4", "mp4", "--codec h264 --max-fps 30"));
    assert_eq!(numbers(&film), (0..60).map(|n| 2 * n).collect::<Vec<_>>());
    assert_even(&film, 30.0);
    assert_in_step(&film);
}

/// A job that names no depth keeps the source's in AV1, H.265 and VP9, and
/// makes 8 bits in the codecs whose 10-bit files few play or that have none:
/// every deep SDR clip (`ProRes` and HEVC, 4:2:0, 4:2:2 and 4:4:4) and an 8-bit
/// one to each.
#[test]
fn a_job_that_names_no_depth_keeps_the_sources_where_it_plays() {
    let Some(clips) = clips() else { return };
    let deep = |c: &Value| c["video"]["pixel_format"] != "Yuv420p";
    let sdr = |c: &&Value| c["hdr"].is_null() && (deep(c) || name(c) == "h264_aac.mp4");
    assert!(with_video(&clips).filter(sdr).filter(|c| deep(c)).count() >= 5);
    each(with_video(&clips).filter(sdr), |clip| {
        for (codec, ext, keeps) in [
            ("av1", "mp4", true),
            ("h265", "mp4", true),
            ("vp9", "webm", true),
            ("h264", "mp4", false),
            ("vp8", "webm", false),
            ("mpeg4", "mp4", false),
            ("mpeg2", "mov", false),
        ] {
            if on_a_card() && !matches!(codec, "av1" | "h264" | "h265" | "vp9") {
                continue;
            }
            let container = if codec == "mpeg2" {
                " --container mov"
            } else {
                ""
            };
            let film = read(&made(
                name(clip),
                ext,
                &format!("--codec {codec}{container}"),
            ));
            let want = if keeps && deep(clip) {
                PixelFormat::Yuv420p10le
            } else {
                PixelFormat::Yuv420p
            };
            assert_eq!(film.pictures[0].format, want, "{} to {codec}", name(clip));
            assert_whole(&film, clip);
        }
    });
}

/// HDR stays HDR when it is asked to, at ten bits, and is made SDR when not.
#[test]
fn hdr_is_kept_or_tone_mapped() {
    use codec::frame::TransferFn;
    if clips().is_none() {
        return;
    }
    let kept = read(&made(
        "hevc_hdr10.mp4",
        "mp4",
        "--codec h265 --color passthrough",
    ));
    assert_eq!(kept.transfer, TransferFn::St2084);
    assert_eq!(kept.pictures[0].format, PixelFormat::Yuv420p10le);
    let mapped = read(&made(
        "hevc_hdr10.mp4",
        "mp4",
        "--codec h264 --pixel-format 8bit",
    ));
    assert_ne!(mapped.transfer, TransferFn::St2084);
    assert_eq!(mapped.pictures[0].format, PixelFormat::Yuv420p);
}

// ---- what is not a video ----------------------------------------------------

/// A file rivet cannot read is refused with a reason, quickly, and leaves
/// nothing where the output would be.
#[test]
fn a_broken_file_is_refused_and_leaves_nothing() {
    let Some(clips) = clips() else { return };
    each(clips.iter().filter(|c| is(c, "broken")), |clip| {
        let dir = tempfile::tempdir().expect("a directory");
        let o = program()
            .arg("transcode")
            .arg(path(name(clip)))
            .arg("-o")
            .arg(dir.path().join("out.mp4"))
            .output()
            .expect("rivet runs");
        // An exit code, and not a signal or a panic (101).
        assert!(matches!(o.status.code(), Some(1..=100)), "{}", said(&o));
        let stderr = String::from_utf8_lossy(&o.stderr);
        assert!(stderr.contains("error"), "{}", said(&o));
        assert!(!stderr.contains("panicked"), "{}", said(&o));
        let left: Vec<_> = std::fs::read_dir(dir.path())
            .expect("it")
            .flatten()
            .collect();
        assert!(left.is_empty(), "left behind: {left:?}");
    });
}

// ---- the other ways in ------------------------------------------------------

#[test]
fn a_pipe_takes_a_clip_in_and_gives_the_output_back() {
    let Some(clips) = clips() else { return };
    let clip = clips
        .iter()
        .find(|c| name(c) == "h264_aac.mp4")
        .expect("it");
    let input = std::fs::File::open(path("h264_aac.mp4")).expect("the clip");
    let o = program()
        .arg("pipe")
        .stdin(input)
        .output()
        .expect("rivet runs");
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert_whole(&read(&o.stdout), clip);
}

#[cfg(feature = "batch")]
#[test]
fn a_batch_makes_every_job_and_goes_on_past_one_that_fails() {
    let Some(clips) = clips() else { return };
    let dir = tempfile::tempdir().expect("a directory");
    let manifest = serde_json::json!({
        "defaults": { "codec": "h264" },
        "jobs": [
            { "input": path("vp9_opus.webm"), "output": dir.path().join("one.mp4") },
            { "input": path("noise.mp4"), "output": dir.path().join("bad.mp4") },
            { "input": path("mpeg2_ac3.ts"), "output": dir.path().join("two.mp4") },
        ],
    });
    let file = dir.path().join("jobs.json");
    std::fs::write(&file, manifest.to_string()).expect("the manifest");
    let o = program()
        .arg("batch")
        .arg(&file)
        .output()
        .expect("rivet runs");
    assert!(!o.status.success(), "a job failed: {}", said(&o));
    for (out, source) in [("one.mp4", "vp9_opus.webm"), ("two.mp4", "mpeg2_ac3.ts")] {
        let clip = clips.iter().find(|c| name(c) == source).expect("it");
        let bytes = std::fs::read(dir.path().join(out)).expect("the output");
        assert_whole(&read(&bytes), clip);
    }
    assert!(!dir.path().join("bad.mp4").exists());
}

/// Stills at two instants of a clip are the pictures shown then.
#[cfg(feature = "image")]
#[test]
fn stills_are_the_pictures_shown_at_their_instants() {
    if clips().is_none() {
        return;
    }
    let dir = tempfile::tempdir().expect("a directory");
    let o = program()
        .arg("image")
        .arg(path("av1_opus.mp4"))
        .args(["--format", "png", "--frames-at", "0.5,1.25", "-o"])
        .arg(dir.path())
        .output()
        .expect("rivet runs");
    assert!(o.status.success(), "{}", said(&o));
    let mut files: Vec<_> = std::fs::read_dir(dir.path())
        .expect("the directory")
        .map(|e| e.expect("a file").path())
        .collect();
    files.sort();
    let seen: Vec<(u64, bool)> = files
        .iter()
        .map(|f| {
            let png = rpng::decode(&std::fs::read(f).expect("a still"))
                .expect("a PNG")
                .image;
            let (w, h) = (png.width, png.height);
            let bytes = png.data.len() / (w * h) as usize;
            // Black, white and grey only where the marks are: green is enough.
            let green = usize::from(bytes >= 3);
            let luma: Vec<f64> = png
                .data
                .chunks_exact(bytes)
                .map(|p| f64::from(p[green]))
                .collect();
            (
                marks::frame_number(&luma, w, h),
                marks::is_flash(&luma, w, h),
            )
        })
        .collect();
    assert_eq!(seen, [(12, true), (30, false)]);
}

#[cfg(feature = "server")]
mod server {
    use super::*;

    /// `rivet serve` on a port of its own. Killed when dropped.
    struct Server {
        child: Child,
        addr: String,
    }

    impl Drop for Server {
        fn drop(&mut self) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }

    impl Server {
        fn start() -> Self {
            let free = std::net::TcpListener::bind("127.0.0.1:0").expect("a port");
            let addr = free.local_addr().expect("its address").to_string();
            drop(free);
            let child = program()
                .args(["serve", "--addr", &addr])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .expect("rivet serve");
            let server = Self { child, addr };
            for _ in 0..200 {
                if std::net::TcpStream::connect(&server.addr).is_ok() {
                    return server;
                }
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            panic!("rivet serve did not listen on {}", server.addr);
        }

        /// One request on a connection of its own: the status and the body.
        fn ask(&self, method: &str, path: &str, body: &[u8]) -> (u16, Vec<u8>) {
            let mut s = std::net::TcpStream::connect(&self.addr).expect("a connection");
            write!(
                s,
                "{method} {path} HTTP/1.0\r\nhost: rivet\r\ncontent-length: {}\r\n\r\n",
                body.len()
            )
            .expect("the request");
            s.write_all(body).expect("the body");
            let mut answer = Vec::new();
            s.read_to_end(&mut answer).expect("the answer");
            let split = answer
                .windows(4)
                .position(|w| w == b"\r\n\r\n")
                .expect("a head");
            let head = String::from_utf8_lossy(&answer[..split]).into_owned();
            let status = head.split(' ').nth(1).and_then(|s| s.parse().ok());
            (status.expect("a status"), answer.split_off(split + 4))
        }

        fn json(&self, method: &str, path: &str, body: &[u8]) -> (u16, Value) {
            let (status, body) = self.ask(method, path, body);
            (status, serde_json::from_slice(&body).unwrap_or_default())
        }

        /// The job's status once it has ended.
        fn ended(&self, id: &str) -> Value {
            for _ in 0..1200 {
                let (status, job) = self.json("GET", &format!("/v1/jobs/{id}"), b"");
                assert_eq!(status, 200, "{job}");
                if !matches!(job["status"].as_str(), Some("queued" | "running")) {
                    return job;
                }
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            panic!("job {id} did not end");
        }
    }

    #[test]
    fn clips_posted_to_the_http_api_come_back_whole() {
        let Some(clips) = clips() else { return };
        let server = Server::start();
        // At once: each job's output is its own clip's.
        let jobs: Vec<(&str, String)> = ["h264_aac.mp4", "hevc_aac.mp4", "h264_60fps.mp4"]
            .into_iter()
            .map(|file| {
                let body = std::fs::read(path(file)).expect("the clip");
                let (status, job) = server.json("POST", "/v1/transcode?codec=h264", &body);
                assert_eq!(status, 202, "{file}: {job}");
                (file, job["job_id"].as_str().expect("an id").to_owned())
            })
            .collect();
        for (file, id) in &jobs {
            let job = server.ended(id);
            assert_eq!(job["status"], "completed", "{file}: {job}");
            let label = job["artifacts"][0]["label"].as_str().expect("a label");
            let (status, bytes) =
                server.ask("GET", &format!("/v1/jobs/{id}/artifacts/{label}"), b"");
            assert_eq!(status, 200, "{file}");
            let clip = clips.iter().find(|c| name(c) == *file).expect("it");
            assert_whole(&read(&bytes), clip);
        }
        let (status, _) = server.json("POST", "/v1/transcode", &[7; 4096]);
        assert_eq!(status, 400, "what is not media");
        let lost = std::fs::read(path("no_index.mp4")).expect("it");
        let (status, _) = server.json("POST", "/v1/transcode", &lost);
        assert_eq!(status, 400, "a file without its index");
        assert_eq!(server.json("GET", "/v1/health", b"").0, 200);
    }
}
