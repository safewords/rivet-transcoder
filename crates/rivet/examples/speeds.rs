//! What each card of this machine and its CPU encode and decode, in frames a
//! second: what a program that chooses its hardware by speed has to go by.
//!
//! ```text
//! cargo run --release --example speeds --features nvidia,amd,qsv -- 1280x720 archive
//! ```

use codec::encode::tuning::SpeedTier;
use codec::encode::{EncoderConfig, card_backends};
use codec::frame::{PixelFormat, VideoCodec};
use rivet::gpu_pool::EncodeSlot;
use rivet::measure::{decode_speed, encode_clip, encode_speed, test_frames};

fn main() -> anyhow::Result<()> {
    let size = std::env::args().nth(1).unwrap_or_else(|| "1280x720".into());
    let parsed = size
        .split_once('x')
        .and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)));
    let Some((width, height)) = parsed else {
        anyhow::bail!("'{size}' is not WIDTHxHEIGHT");
    };
    // The effort: which is faster can depend on it.
    let tier = match std::env::args().nth(2).as_deref() {
        None | Some("standard") => SpeedTier::Standard,
        Some("draft") => SpeedTier::Draft,
        Some("archive") => SpeedTier::Archive,
        Some(other) => anyhow::bail!("'{other}' is not draft, standard or archive"),
    };
    let cards = codec::gpu::detect_gpus();
    let plan = rivet::multigpu::host_software_pool_plan();
    let cpu = vec![
        EncodeSlot::Software {
            threads: plan.threads
        };
        plan.slots
    ];
    let say = |fps: anyhow::Result<f64>| match fps {
        Ok(fps) => format!("{fps:.1}"),
        Err(e) => format!("no ({e:#})"),
    };
    println!(
        "{width}x{height}, {tier:?}, {} x {} threads",
        plan.slots, plan.threads
    );
    for format in [PixelFormat::Yuv420p, PixelFormat::Yuv420p10le] {
        let frames = test_frames(width, height, format, 48);
        for codec in [VideoCodec::H264, VideoCodec::H265, VideoCodec::Av1] {
            let config = EncoderConfig {
                width,
                height,
                frame_rate: 30.0,
                codec,
                pixel_format: format,
                tier,
                ..EncoderConfig::default()
            };
            let label = codec.label();
            println!(
                "encode {label} {format:?} cpu: {}",
                say(encode_speed(&cpu, &config, &frames))
            );
            for card in &cards {
                for backend in card_backends(card.vendor, codec) {
                    let slot = EncodeSlot::Card {
                        card: card.clone(),
                        backend: Some(backend),
                    };
                    println!(
                        "encode {label} {format:?} gpu {} {} {backend:?}: {}",
                        card.index,
                        card.name,
                        say(encode_speed(&[slot], &config, &frames))
                    );
                }
            }
            let clip = encode_clip(codec, &frames)?;
            let able = codec::decode::decode_capable_gpu_indices(clip.codec());
            for card in cards.iter().filter(|c| able.contains(&c.index)) {
                println!(
                    "decode {label} {format:?} gpu {} {}: {}",
                    card.index,
                    card.name,
                    say(decode_speed(&clip, card.index))
                );
            }
        }
    }
    Ok(())
}
