//! The hooks where the engine runs them. What a hook set does by itself is
//! tested in `rivet-hooks`.

use std::sync::Arc;

use anyhow::Result;
use bytes::Bytes;
use codec::frame::PixelFormat;

use super::*;

/// A source hook from a closure.
struct Src<F>(F);
impl<F: Fn(&SourceEvent) -> HookOutcome + Send + Sync> SourceHook for Src<F> {
    fn on_source(&self, _: &HookContext, e: &SourceEvent) -> Result<HookOutcome> {
        Ok((self.0)(e))
    }
}

/// Notes each stage it is called at, at whichever kind it is registered as.
#[cfg(feature = "image")]
#[derive(Clone, Default)]
struct Counter(Arc<std::sync::Mutex<Vec<Stage>>>);

#[cfg(feature = "image")]
macro_rules! counts {
    ($($trait:ident::$method:ident($event:ty) => $stage:ident),* $(,)?) => {
        $(impl $trait for Counter {
            fn $method(&self, _: &HookContext, _: &$event) -> Result<HookOutcome> {
                self.0.lock().unwrap().push(Stage::$stage);
                Ok(HookOutcome::proceed())
            }
        })*
    };
}

#[cfg(feature = "image")]
counts! {
    SourceHook::on_source(SourceEvent) => Source,
    ProbeHook::on_probe(ProbeEvent) => Probe,
    DecodedFrameHook::on_decoded_frame(FrameEvent) => DecodedFrame,
    StillHook::on_still(StillEvent) => Still,
    ArtifactHook::on_artifact(ArtifactEvent) => Artifact,
    CompletedHook::on_completed(CompletedEvent) => Completed,
}

fn read_test_media(name: &str) -> Option<Bytes> {
    let dir = match std::env::var_os("RIVET_TEST_MEDIA") {
        Some(dir) => std::path::PathBuf::from(dir),
        None => std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()?
            .parent()?
            .join("test_media"),
    };
    std::fs::read(dir.join(name)).ok().map(Bytes::from)
}

// -- the pipeline ------------------------------------------------------------

#[tokio::test(flavor = "multi_thread")]
async fn a_source_rejection_stops_run_job_before_anything_is_parsed() {
    let hooks = Hooks::new()
        .source(
            "gate",
            Src(|_: &SourceEvent| HookOutcome::reject("refused")),
        )
        .session("j", JobKind::Transcode);
    let spec = crate::OutputSpec::default().with_hooks(hooks.clone());
    let err = crate::job::run_job(
        Bytes::from_static(b"not media"),
        &spec,
        None,
        Arc::new(crate::progress::NullSink),
    )
    .await
    .unwrap_err();
    assert_eq!(rejection_of(&err).unwrap().reason, "refused");
    assert!(hooks.report().is_rejected());
}

#[tokio::test(flavor = "multi_thread")]
async fn probe_hooks_see_the_demuxed_source() {
    struct Gate;
    impl ProbeHook for Gate {
        fn on_probe(&self, _: &HookContext, p: &ProbeEvent) -> Result<HookOutcome> {
            let m = &p.media;
            Ok(HookOutcome::reject(format!(
                "{} {}x{}",
                m.video_codec.as_deref().unwrap_or("?"),
                m.width,
                m.height
            )))
        }
    }

    let Some(input) = read_test_media("bbb_h264_360p_short.mp4") else {
        eprintln!("test media missing; skipped");
        return;
    };
    let hooks = Hooks::new()
        .probe("probe-gate", Gate)
        .session("j", JobKind::Transcode);
    let spec =
        crate::OutputSpec::single_file(vec![crate::Rung::new(640, 360)]).with_hooks(hooks.clone());
    let err = crate::job::run_job(input, &spec, None, Arc::new(crate::progress::NullSink))
        .await
        .unwrap_err();
    let r = rejection_of(&err).unwrap_or_else(|| panic!("not a rejection: {err:#}"));
    assert_eq!(r.kind, HookKind::Probe);
    assert!(r.reason.starts_with("h264 "), "{}", r.reason);
}

#[test]
fn the_decode_pump_feeds_decoded_and_encoder_frame_hooks_separately() {
    struct EncoderFormat;
    impl EncoderFrameHook for EncoderFormat {
        fn sampling(&self) -> FrameSampling {
            FrameSampling::all().max_frames(5)
        }
        fn on_encoder_frame(&self, _: &HookContext, f: &FrameEvent) -> Result<HookOutcome> {
            assert_eq!(f.frame.format, PixelFormat::Yuv420p);
            Ok(HookOutcome::proceed())
        }
    }

    let Some(input) = read_test_media("bbb_h264_360p_short.mp4") else {
        eprintln!("test media missing; skipped");
        return;
    };
    let hooks = Hooks::new()
        .decoded_frames(
            "source-fp",
            PerceptualFingerprint::new(&[PerceptualAlgorithm::PHash]),
        )
        .encoder_frames("encoder-format", EncoderFormat)
        .session("j", JobKind::Transcode);
    let demuxer = container::streaming::demux_streaming_shared(input.clone()).unwrap();
    let header = demuxer.header().clone();
    drop(demuxer);
    let spec = crate::OutputSpec::default().with_hooks(hooks.clone());
    let filters = Arc::new(codec::filter::FilterChain::prepare(&[]).unwrap());
    let cfg = crate::decode_pump::DecodePumpConfig::for_source(&header, &spec, filters, None);
    let rt = tokio::runtime::Runtime::new().unwrap();
    let (tx, mut rx) = tokio::sync::mpsc::channel(8);
    let drain = rt.spawn(async move { while rx.recv().await.is_some() {} });
    let frames = crate::decode_pump::run_shared_decode_pump_blocking(
        cfg,
        input,
        vec![tx],
        rt.handle().clone(),
    )
    .unwrap();
    rt.block_on(drain).unwrap();

    let report = hooks.report();
    let fps = header.info.frame_rate;
    let expected = (0..frames)
        .filter(|&i| FrameSampling::default().selects(i, fps))
        .count();
    let hashed: Vec<&HookRecord> = report.by_hook("source-fp").collect();
    assert_ne!(hashed.len(), 0);
    assert_eq!(
        hashed.len(),
        expected,
        "one hash a second of {frames} frames at {fps}"
    );
    assert!(
        hashed
            .iter()
            .all(|r| r.stage == Stage::DecodedFrame && r.annotation("phash").is_some())
    );
    assert_eq!(report.by_hook("encoder-format").count(), 5);
    assert!(report.errors().next().is_none());
}

#[cfg(feature = "image")]
#[test]
fn the_image_job_runs_its_kinds() {
    let rgba: Vec<u8> = (0..32u32)
        .flat_map(|y| (0..48u32).flat_map(move |x| [(x * 5) as u8, (y * 7) as u8, 90, 255]))
        .collect();
    let png = rpng::encode(&rpng::Image::from_rgba8(48, 32, rgba).unwrap()).unwrap();
    let all = Counter::default();
    let hooks = Hooks::new()
        .source("src", all.clone())
        .probe("probe", all.clone())
        .decoded_frames("dec", all.clone())
        .stills("still", all.clone())
        .artifacts("art", all.clone())
        .completed("done", all.clone())
        .source(
            "source-digest",
            SourceDigest::new(&[DigestAlgorithm::Sha256]),
        )
        .artifacts(
            "artifact-digest",
            ArtifactDigest::new(&[DigestAlgorithm::Sha256]).kinds(&[ArtifactKind::Image]),
        );
    let spec = crate::image::ImageSpec {
        formats: vec![crate::image::ImageFormat::Png],
        ..Default::default()
    };
    let out = crate::image::run_image_job_with_hooks(&Bytes::from(png), &spec, &hooks).unwrap();
    let stages = all.0.lock().unwrap().clone();
    // An image is a still, not a decoded video frame.
    assert_eq!(
        stages,
        vec![
            Stage::Source,
            Stage::Probe,
            Stage::Still,
            Stage::Artifact,
            Stage::Completed
        ]
    );
    assert_eq!(
        out.hooks.annotations("sha256").count(),
        2,
        "the source and the one image"
    );
}

// -- what this engine adds ----------------------------------------------------

#[test]
fn a_source_event_names_the_formats_rivet_reads() {
    let labels = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen = Arc::clone(&labels);
    let hooks = Hooks::new()
        .source(
            "label",
            Src(move |e: &SourceEvent| {
                seen.lock().unwrap().push(e.sniffed.clone());
                HookOutcome::proceed()
            }),
        )
        .session("j", JobKind::Transcode);
    for bytes in [
        &b"\0\0\0\x18ftypisom\0\0\0\0isom"[..],
        b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR",
        b"plain text, not media",
    ] {
        hooks.emit_source(0, &Bytes::from_static(bytes)).unwrap();
    }
    let png = if cfg!(feature = "image") {
        "png"
    } else {
        "unknown"
    };
    assert_eq!(*labels.lock().unwrap(), ["mp4", png, "unknown"]);
}
