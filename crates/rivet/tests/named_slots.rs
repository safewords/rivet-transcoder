//! A job whose caller says what encodes: it runs on exactly that, whatever
//! cards the host has and whether or not the build falls back to the CPU.

mod common;

use std::sync::Arc;

use rivet::codec::encode::EncoderConfig;
use rivet::codec::frame::VideoCodec;
use rivet::measure::{Clip, decode_speed, try_encoder};
use rivet::{EncodeSlot, OutputSpec, Rung, RungArtifact, VideoCodecPolicy, fn_sink};

#[test]
fn shares_of_the_cpu_encode_a_ladder_and_a_file() {
    let input = common::synth::clip(320, 180, 24, 2.0, 8, 0, false);
    for codec in [VideoCodecPolicy::H264, VideoCodecPolicy::H265] {
        for hls in [true, false] {
            let rungs = vec![Rung::new(320, 180), Rung::new(160, 90)];
            let spec = if hls {
                OutputSpec::hls(rungs, 1.0)
            } else {
                OutputSpec::single_file(rungs)
            }
            .with_video_codec(codec)
            .encode_on(vec![EncodeSlot::Software { threads: 2 }; 2]);
            let work = tempfile::tempdir().unwrap();
            let root = work.path().join("out");
            let out = rivet::run_job_blocking(
                &input,
                &spec,
                hls.then_some(root.as_path()),
                Arc::new(fn_sink(|_| {})),
            )
            .unwrap_or_else(|e| panic!("{codec:?} hls={hls}: {e:#}"));
            assert_eq!(out.rungs.len(), 2, "{codec:?} hls={hls}");
            for rung in &out.rungs {
                assert_eq!(rung.frames, 48, "{codec:?} hls={hls}");
                match &rung.artifact {
                    RungArtifact::File(bytes) => assert!(!hls && !bytes.is_empty()),
                    RungArtifact::HlsRendition { .. } => assert!(hls),
                    other => panic!("{other:?}"),
                }
            }
        }
    }
}

/// A source is tried on a card that is not there, and the CPU, which would
/// decode it, does not answer for it.
#[test]
fn only_the_card_asked_about_answers() {
    let input = common::synth::clip(320, 180, 24, 2.0, 8, 0, false);
    let clip = Clip::start_of(&input.clone().into(), 12).unwrap();
    assert_eq!(clip.codec(), "h264");
    assert!(decode_speed(&clip, 250).is_err());
    assert!(Clip::start_of(&bytes::Bytes::from_static(b"no video"), 12).is_err());

    let config = EncoderConfig {
        width: 322,
        height: 182,
        codec: VideoCodec::H265,
        ..EncoderConfig::default()
    };
    try_encoder(&EncodeSlot::Software { threads: 2 }, &config).unwrap();
}
