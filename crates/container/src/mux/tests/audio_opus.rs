// Opus + dOps box layout, multichannel surround (family 1), Opus
// sample-entry validation, stsd dispatcher, and Apple `chan` box.

use crate::AudioInfo;
use crate::mux::Av1Mp4Muxer;
use bitstream::sample_entry::build_mp4a;

/// Build an `OpusHead` body for an N-channel surround layout per
/// RFC 7845 §5.1. Layout matches what Squad-28's
/// `OpusEncoder::extra_data()` emits and what an MKV/WebM
/// `CodecPrivate` carries verbatim. All multi-byte fields LE.
fn opus_head_surround(
    channels: u8,
    pre_skip: u16,
    input_sample_rate: u32,
    streams: u8,
    coupled: u8,
    mapping: &[u8],
) -> Vec<u8> {
    assert_eq!(mapping.len(), channels as usize);
    let mut h = Vec::with_capacity(11 + 2 + channels as usize);
    h.push(1u8); // Version
    h.push(channels);
    h.extend_from_slice(&pre_skip.to_le_bytes());
    h.extend_from_slice(&input_sample_rate.to_le_bytes());
    h.extend_from_slice(&0i16.to_le_bytes()); // OutputGain
    h.push(1u8); // ChannelMappingFamily=1
    h.push(streams);
    h.push(coupled);
    h.extend_from_slice(mapping);
    h
}

fn opus_info_5_1() -> AudioInfo {
    // RFC 7845 §5.1.1.2 5.1 layout: streams=4, coupled=2,
    // mapping = [0, 4, 1, 2, 3, 5]. PreSkip=312 (typical libopus
    // lookahead).
    let cp = opus_head_surround(6, 312, 48_000, 4, 2, &[0, 4, 1, 2, 3, 5]);
    AudioInfo {
        codec: "opus".into(),
        sample_rate: 48_000,
        channels: 6,
        timescale: 48_000,
        asc_bytes: Vec::new(),
        codec_private: cp,
    }
}

/// `with_audio()` family=1 validation: stream count + coupled +
/// mapping must all be sane. Each negative case below is rejected
/// loudly with a clear error message.
#[test]
fn with_audio_rejects_family_1_with_truncated_codec_private() {
    let mut muxer = Av1Mp4Muxer::new(640, 480, 30.0).unwrap();
    let mut info = opus_info_5_1();
    // Truncate so the channel-mapping table is missing.
    info.codec_private.truncate(13); // header + 2 stream/coupled, no mapping
    let Err(err) = muxer.with_audio(info) else {
        panic!("truncated family=1 codec_private must reject")
    };
    let msg = format!("{err}");
    assert!(
        msg.contains("≥") && msg.contains("preamble"),
        "error message must explain the size requirement; got: {msg}"
    );
}

#[test]
fn with_audio_rejects_family_1_with_zero_streams() {
    let mut muxer = Av1Mp4Muxer::new(640, 480, 30.0).unwrap();
    let mut info = opus_info_5_1();
    // Zero out StreamCount byte (offset 11).
    info.codec_private[11] = 0;
    let r = muxer.with_audio(info);
    assert!(r.is_err(), "StreamCount = 0 must reject");
}

#[test]
fn with_audio_rejects_family_1_with_coupled_exceeding_streams() {
    let mut muxer = Av1Mp4Muxer::new(640, 480, 30.0).unwrap();
    let mut info = opus_info_5_1();
    // Make CoupledCount > StreamCount (offset 12 vs 11).
    info.codec_private[11] = 2;
    info.codec_private[12] = 5;
    let r = muxer.with_audio(info);
    assert!(r.is_err(), "CoupledCount > StreamCount must reject");
}

#[test]
fn with_audio_rejects_family_1_with_mapping_index_out_of_range() {
    let mut muxer = Av1Mp4Muxer::new(640, 480, 30.0).unwrap();
    let mut info = opus_info_5_1();
    // Streams=4, coupled=2 → max valid mapping index = 5. Set first
    // mapping byte to 99 to force the out-of-range branch.
    info.codec_private[13] = 99;
    let r = muxer.with_audio(info);
    assert!(r.is_err(), "ChannelMapping out-of-range must reject");
}

#[test]
fn with_audio_rejects_family_0_with_5_1_channels() {
    let mut muxer = Av1Mp4Muxer::new(640, 480, 30.0).unwrap();
    // Build a hand-crafted family-0 head but claim 6 channels.
    // Family 0 only supports 1..=2 channels per RFC 7845 §5.1.1.
    let mut head = Vec::with_capacity(11);
    head.push(1u8);
    head.push(6u8);
    head.extend_from_slice(&312u16.to_le_bytes());
    head.extend_from_slice(&48_000u32.to_le_bytes());
    head.extend_from_slice(&0i16.to_le_bytes());
    head.push(0u8); // family=0
    let info = AudioInfo {
        codec: "opus".into(),
        sample_rate: 48_000,
        channels: 6,
        timescale: 48_000,
        asc_bytes: Vec::new(),
        codec_private: head,
    };
    let r = muxer.with_audio(info);
    assert!(r.is_err(), "family=0 + 6 channels must reject");
}

#[test]
fn with_audio_accepts_5_1_opus() {
    let mut muxer = Av1Mp4Muxer::new(640, 480, 30.0).unwrap();
    let info = opus_info_5_1();
    muxer
        .with_audio(info)
        .expect("5.1 Opus with valid family=1 trailer must accept");
}

#[test]
fn with_audio_rejects_9_channel_opus() {
    let mut muxer = Av1Mp4Muxer::new(640, 480, 30.0).unwrap();
    // 9 channels has no defined family-1 layout.
    let mut head = Vec::with_capacity(11 + 2 + 9);
    head.push(1u8);
    head.push(9u8);
    head.extend_from_slice(&312u16.to_le_bytes());
    head.extend_from_slice(&48_000u32.to_le_bytes());
    head.extend_from_slice(&0i16.to_le_bytes());
    head.push(1u8); // family=1
    head.push(5);
    head.push(3);
    head.extend_from_slice(&[0u8, 1, 2, 3, 4, 5, 6, 7, 0]);
    let info = AudioInfo {
        codec: "opus".into(),
        sample_rate: 48_000,
        channels: 9,
        timescale: 48_000,
        asc_bytes: Vec::new(),
        codec_private: head,
    };
    let r = muxer.with_audio(info);
    assert!(
        r.is_err(),
        "9-channel Opus must reject (no family-1 layout above 8)"
    );
}

/// A plain AAC-LC ASC at 48 kHz for `channelConfiguration` `cfg`:
/// AOT=2 (5 bits) | SFI=3 (4) | cfg (4) | `GASpecificConfig` 000 (3).
fn asc_for_configuration(cfg: u8) -> Vec<u8> {
    let bits: u16 = (2 << 11) | (3 << 7) | ((u16::from(cfg) & 0x0F) << 3);
    bits.to_be_bytes().to_vec()
}

/// An AAC-LC ASC at 48 kHz described by a PCE (`channelConfiguration = 0`),
/// written here bit by bit from ISO/IEC 14496-3 (1.6.2.1 `AudioSpecificConfig`,
/// 4.4.1.1 `program_config_element`) rather than by rivet's own PCE writer:
/// `front` / `side` / `back` as `S` (single channel) / `P` (pair) in listed
/// order, `lfe` LFE elements, element tags numbered per kind in that order, a
/// comment field, and an SBR sync extension (0x2B7, SBR absent) after it.
/// Every arrangement below is one an encoder was seen to write (`FFmpeg`'s,
/// 2026-09): except for `2.1` (a front pair and an LFE) the front pair comes
/// before the centre, and `5.1(side)`, `6.1` and `7.1(wide)` carry no LFE
/// element but a single side channel.
fn front_pair_first_asc(layout: &str) -> Vec<u8> {
    fn put(bits: &mut Vec<u8>, v: u32, n: u32) {
        (0..n).rev().for_each(|i| bits.push(((v >> i) & 1) as u8));
    }
    let (front, side, back, lfe) = match layout {
        "2.1" => ("P", "", "", 1),
        "3.1" => ("PS", "", "", 1),
        "4.1" => ("PS", "S", "S", 0),
        "5.0(side)" => ("PS", "P", "", 0),
        "5.1(side)" => ("PS", "S", "P", 0),
        "6.0" => ("PS", "P", "S", 0),
        "hexagonal" => ("PS", "", "PS", 0),
        "6.1" => ("PS", "S", "PS", 0),
        "7.0" => ("PS", "P", "P", 0),
        "7.1(wide)" => ("PS", "S", "PP", 0),
        "octagonal" => ("PS", "P", "PS", 0),
        other => panic!("no arrangement for {other}"),
    };
    let mut bits: Vec<u8> = Vec::new();
    put(&mut bits, 2, 5); // audioObjectType: AAC LC
    put(&mut bits, 3, 4); // samplingFrequencyIndex: 48 kHz
    put(&mut bits, 0, 4); // channelConfiguration: in the PCE
    put(&mut bits, 0, 3); // frameLengthFlag, dependsOnCoreCoder, extensionFlag
    put(&mut bits, 0, 4); // element_instance_tag
    put(&mut bits, 1, 2); // object_type: LC
    put(&mut bits, 3, 4); // sampling_frequency_index
    for n in [front.len(), side.len(), back.len()] {
        put(&mut bits, n as u32, 4);
    }
    put(&mut bits, lfe, 2);
    put(&mut bits, 0, 3); // num_assoc_data_elements
    put(&mut bits, 0, 4); // num_valid_cc_elements
    put(&mut bits, 0, 3); // mono / stereo / matrix mixdown absent
    let (mut cpe, mut sce) = (0u32, 0u32);
    for c in [front, side, back].concat().chars() {
        let pair = c == 'P';
        put(&mut bits, u32::from(pair), 1);
        let tag = if pair { &mut cpe } else { &mut sce };
        put(&mut bits, *tag, 4);
        *tag += 1;
    }
    for t in 0..lfe {
        put(&mut bits, t, 4);
    }
    bits.resize(bits.len().div_ceil(8) * 8, 0); // byte_alignment()
    let comment = b"rivet test";
    put(&mut bits, comment.len() as u32, 8);
    for &c in comment {
        put(&mut bits, u32::from(c), 8);
    }
    put(&mut bits, 0x2B7, 11); // syncExtensionType
    put(&mut bits, 5, 5); // extensionAudioObjectType: SBR
    put(&mut bits, 0, 1); // sbrPresentFlag
    bits.resize(bits.len().div_ceil(8) * 8, 0);
    bits.chunks(8)
        .map(|b| b.iter().fold(0u8, |a, &x| a << 1 | x))
        .collect()
}

/// Every AAC layout of one to eight channels is taken, 3.0, 4.0 and 5.0 and a
/// PCE 2.1 among them. The gate used to take 1, 2, 6, 7 and 8 only, and a
/// 3.0/4.0/5.0/2.1 source came out video-only. 22.2 is still refused.
#[test]
fn with_audio_takes_every_aac_layout_up_to_eight_channels() {
    let aac = |channels: u16, asc_bytes: Vec<u8>| AudioInfo {
        codec: "aac".into(),
        sample_rate: 48_000,
        channels,
        timescale: 48_000,
        asc_bytes,
        codec_private: Vec::new(),
    };
    for (cfg, channels) in [
        (1u8, 1u16),
        (2, 2),
        (3, 3),
        (4, 4),
        (5, 5),
        (6, 6),
        (7, 8),
        (11, 7),
        (12, 8),
        (14, 8),
    ] {
        let info = aac(channels, asc_for_configuration(cfg));
        Av1Mp4Muxer::check_audio(&info)
            .unwrap_or_else(|e| panic!("channelConfiguration {cfg}: {e:#}"));
        let mut muxer = Av1Mp4Muxer::new(640, 480, 30.0).unwrap();
        muxer
            .with_audio(info)
            .unwrap_or_else(|e| panic!("channelConfiguration {cfg}: {e:#}"));
    }
    let two_one = aac(3, front_pair_first_asc("2.1"));
    Av1Mp4Muxer::check_audio(&two_one).expect("a PCE 2.1 is taken");
    assert!(
        build_mp4a(&two_one).windows(4).any(|w| w == b"chan"),
        "2.1 carries its DVD_4 tag"
    );
    let e =
        Av1Mp4Muxer::check_audio(&aac(24, asc_for_configuration(13))).expect_err("22.2 is refused");
    assert!(format!("{e:#}").contains("got 24 channels"), "{e:#}");
}
