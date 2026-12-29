// Video-track tests: ftyp brands, av01 sample entry, colr/nclx,
// HDR atoms (mdcv + clli), H.273 transfer-code coverage, and the avcC
// high-profile extension against GStreamer h264parse's records.

use super::super::boxes::{build_ftyp, build_moov_any};
use super::{find_fourcc, hdr10_mastering_display};
use bitstream::sample_entry::build_mdcv;
use frame::{ColorMetadata, VideoCodec};

/// AV1-ISOBMFF v1.3.0 §2.1 mandates `av01` in `compatible_brands`. Apple
/// `QuickTime` / iOS Safari additionally need a structural ISOBMFF brand
/// (`iso6` covers co64 / largesize from 14496-12 sixth edition). `mp42`
/// is conventional for AAC parsing rules.
#[test]
fn ftyp_lists_av01_and_iso6_and_mp42_brands() {
    let ftyp = build_ftyp(VideoCodec::Av1, false);
    // major_brand at offset 8..12 (after size + 'ftyp')
    assert_eq!(&ftyp[8..12], b"iso6", "major_brand should be iso6");
    // After major(4) + minor(4) the compatible_brands list runs to end.
    let compat = &ftyp[16..];
    let brands: Vec<&[u8]> = compat.as_chunks::<4>().0.iter().map(|c| &c[..]).collect();
    assert!(
        brands.contains(&b"av01".as_ref()),
        "compatible_brands must list av01 per AV1-ISOBMFF §2.1; got {brands:?}"
    );
    assert!(
        brands.contains(&b"iso6".as_ref()),
        "compatible_brands must list iso6 (14496-12 v6 — covers co64/largesize)"
    );
    assert!(
        brands.contains(&b"mp42".as_ref()),
        "compatible_brands should list mp42 for AAC parsing rules"
    );
}

/// The box this crate writes is the box this crate reads: the demuxer's
/// `mdcv` parser (which reads the SEI order, G B R) gives back exactly
/// the struct the muxer was handed. Until the writer followed the same
/// order a file re-muxed through rivet came out with its red and green
/// primaries swapped — and ffprobe read the original the same wrong way.
#[test]
fn mdcv_round_trips_through_the_demuxers_own_reader() {
    let md = hdr10_mastering_display();
    let mdcv = build_mdcv(&md);
    let read = crate::demux::hdr::parse_mp4_mdcv(&mdcv[8..]).expect("24-byte body");
    assert_eq!(read.primaries_r_x, md.primaries_r_x, "red x");
    assert_eq!(read.primaries_g_x, md.primaries_g_x, "green x");
    assert_eq!(read.primaries_b_x, md.primaries_b_x, "blue x");
    assert_eq!(read, md);
}

/// When `mastering_display` is None, the av01 sample entry must omit
/// the `mdcv` box entirely. SDR sources should produce a moov with
/// no `mdcv` 4cc anywhere.
#[test]
fn mdcv_omitted_when_none() {
    let cm = ColorMetadata::default(); // None, None
    let sample_sizes = vec![100u32; 30];
    let chunk_offsets: Vec<u64> = vec![1000];
    let config_obus = vec![0x0Au8, 0x03, 0x00, 0x00, 0x00];
    let moov = build_moov_any(
        1920,
        1080,
        90_000,
        90_000,
        30 * 3000,
        30 * 3000,
        3000,
        &sample_sizes,
        &[],
        None,
        &config_obus,
        &chunk_offsets,
        30,
        None,
        &[],
        &[],
        &[],
        false,
        &cm,
        None,
        None,
    );
    assert!(
        find_fourcc(&moov, *b"mdcv").is_none(),
        "SDR (mastering_display=None) moov must NOT contain mdcv box"
    );
}

/// When `content_light_level` is None, the av01 sample entry must omit
/// the `clli` box entirely.
#[test]
fn clli_omitted_when_none() {
    let cm = ColorMetadata::default();
    let sample_sizes = vec![100u32; 30];
    let chunk_offsets: Vec<u64> = vec![1000];
    let config_obus = vec![0x0Au8, 0x03, 0x00, 0x00, 0x00];
    let moov = build_moov_any(
        1920,
        1080,
        90_000,
        90_000,
        30 * 3000,
        30 * 3000,
        3000,
        &sample_sizes,
        &[],
        None,
        &config_obus,
        &chunk_offsets,
        30,
        None,
        &[],
        &[],
        &[],
        false,
        &cm,
        None,
        None,
    );
    assert!(
        find_fourcc(&moov, *b"clli").is_none(),
        "SDR (content_light_level=None) moov must NOT contain clli box"
    );
}
