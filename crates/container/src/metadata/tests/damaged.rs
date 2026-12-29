//! Damaged and hostile files: a length, offset or count the file cannot back
//! gives this crate's own error, or leaves what holds it alone.

use super::*;

/// What the still writers put in: any TIFF will do.
const TIFF: &[u8] = b"MM\0*\0\0\0\x08\0\0\0\0\0\0";

fn still_error(file: &[u8]) -> String {
    write::still(file, TIFF, 16, 16).unwrap_err().to_string()
}

/// Kept metadata whose capture time goes into `mvhd`.
fn a_time() -> Metadata {
    Metadata {
        capture_time: Some("2024-05-01T10:34:56Z".into()),
        ..Metadata::default()
    }
}

/// 2024-05-01T10:34:56Z, as [`a_time`] is written.
const A_TIME: [u8; 4] = QT_2024_05_01.to_be_bytes();

fn ftyp() -> Vec<u8> {
    bx(*b"ftyp", b"isom\0\0\0\0isom")
}

/// `ftyp` and a `moov` of `children`.
fn mp4_of(children: &[&[u8]]) -> Vec<u8> {
    cat(&[&ftyp(), &bx(*b"moov", &cat(children))])
}

/// An AVIF-like file: `ftyp`, then a `meta` of `pitm`, `iinf` and `iloc` with
/// these bodies, then `rest` inside the `meta`.
fn heif_of(primary: u32, iinf: &[u8], iloc: &[u8], rest: &[u8]) -> Vec<u8> {
    let pitm = cat(&[&[1, 0, 0, 0], &primary.to_be_bytes()]);
    let meta = cat(&[
        &[0, 0, 0, 0],
        &hdlr(*b"pict"),
        &bx(*b"pitm", &pitm),
        &bx(*b"iinf", iinf),
        &bx(*b"iloc", iloc),
        rest,
    ]);
    cat(&[&bx(*b"ftyp", b"avif\0\0\0\0avif"), &bx(*b"meta", &meta)])
}

/// `iinf` version 0 with no entries.
const NO_ITEMS: &[u8] = &[0, 0, 0, 0, 0, 0];

/// `iloc` version 0 with one item, item 1: `sizes` is its two bytes of field
/// widths, `fields` its base offset, extent count and extents.
fn iloc_of(sizes: [u8; 2], fields: &[&[u8]]) -> Vec<u8> {
    cat(&[&[0, 0, 0, 0], &sizes, &[0, 1, 0, 1, 0, 0], &cat(fields)])
}

#[test]
fn an_aac_fill_element_with_an_escape_of_zero_is_fourteen_bytes() {
    // FIL (3 bits), count 15 (4), escape 0 (8), then 14 bytes of EXT_FILL.
    let mut frame = vec![(6 << 5) | (15 << 1), 0, 0];
    frame.extend_from_slice(b"Lavc61.19.100");
    frame.extend_from_slice(&[0x21, 0x10]);
    let mut expect = frame.clone();
    // Bits 15 to 127 are the element's payload.
    expect[2..16].fill(0);
    assert!(scrub::aac_frame(&mut frame));
    assert_eq!(frame, expect);
}

#[test]
fn a_jpeg_whose_app0_does_not_fit_is_an_error() {
    let mut past_the_end = vec![0xFF, 0xD8, 0xFF, 0xE0, 0xFF, 0xFF];
    past_the_end.extend_from_slice(b"JFIF\0");
    let mut no_length = jpeg_with_exif();
    no_length[4..6].fill(0);
    for file in [&past_the_end[..], &past_the_end[..4], &no_length] {
        assert_eq!(still_error(file), "JPEG: the APP0 segment does not fit");
    }
}

#[test]
fn a_png_whose_ihdr_does_not_fit_is_an_error() {
    let png = |len: u32| {
        cat(&[
            b"\x89PNG\r\n\x1a\n",
            &len.to_be_bytes(),
            b"IHDR",
            &[0; 13 + 4],
        ])
    };
    assert!(write::still(&png(13), TIFF, 16, 16).is_ok());
    for len in [14, u32::MAX] {
        assert_eq!(still_error(&png(len)), "PNG: the IHDR chunk does not fit");
    }
}

#[test]
fn a_webp_that_ends_in_its_vp8x_header_is_an_error() {
    let file = b"RIFF\x0c\0\0\0WEBPVP8X\x0a\0\0\0";
    assert_eq!(still_error(file), "WebP: the VP8X chunk ends early");
}

#[test]
fn a_short_mvhd_is_an_error() {
    for (version, len) in [(0, 11), (1, 19)] {
        let mut body = vec![0u8; len];
        body[0] = version;
        let file = mp4_of(&[&bx(*b"mvhd", &body)]);
        let err = write::mp4(&file, &a_time()).unwrap_err().to_string();
        assert_eq!(err, "mvhd: too short for its times", "version {version}");
    }
}

#[test]
fn an_mvhd_with_a_64_bit_size_gets_its_times() {
    let short = mvhd(0);
    let long = cat(&[
        &1u32.to_be_bytes(),
        b"mvhd",
        &(short.len() as u64 + 8).to_be_bytes(),
        &short[8..],
    ]);
    let written = write::mp4(&mp4_of(&[&long]), &a_time()).unwrap();
    let at = written.windows(4).position(|w| w == b"mvhd").unwrap() - 4;
    assert_eq!(written[at..at + 16], long[..16], "the box header");
    assert_eq!(written[at + 20..at + 24], A_TIME);
    assert_eq!(written[at + 24..at + 28], A_TIME);
}

/// A `moov` whose one track has only this chunk-offset box, then a `free`.
fn mp4_with_offsets(kind: [u8; 4], count: u32, entries: &[u8], free: &[u8]) -> Vec<u8> {
    let offsets = bx(kind, &cat(&[&[0; 4], &count.to_be_bytes(), entries]));
    let stbl = bx(*b"stbl", &cat(&[&offsets, &bx(*b"free", free)]));
    let trak = bx(*b"trak", &bx(*b"mdia", &bx(*b"minf", &stbl)));
    mp4_of(&[&mvhd(0), &trak])
}

#[test]
fn a_chunk_offset_count_past_its_box_leaves_the_next_box_alone() {
    let mark = [0x7Fu8; 32];
    for kind in [*b"stco", *b"co64"] {
        let file = mp4_with_offsets(kind, 1000, &[0; 8], &mark);
        let written = write::mp4(&file, &a_time()).unwrap();
        assert!(
            written.windows(mark.len()).any(|w| w == mark),
            "{} ran into the box after it",
            String::from_utf8_lossy(&kind)
        );
    }
}

#[test]
fn a_64_bit_chunk_offset_that_would_wrap_is_an_error() {
    let file = mp4_with_offsets(*b"co64", 1, &u64::MAX.to_be_bytes(), &[]);
    let err = write::mp4(&file, &a_time()).unwrap_err().to_string();
    assert_eq!(err, "chunk offset past 64 bits after writing metadata");
}

#[test]
fn a_heif_whose_iinf_is_short_or_full_is_an_error() {
    let iloc = iloc_of([0x44, 0], &[&[0, 0]]);
    let mut full = 0xFFFFu16.to_be_bytes().to_vec();
    full.splice(0..0, [0; 4]);
    for (iinf, expect) in [
        (&[0, 0][..], "HEIF: iinf too short"),
        (&[0, 0, 0, 0, 0], "HEIF: iinf too short"),
        (&[1, 0, 0, 0, 0, 0], "HEIF: iinf too short"),
        (&full, "HEIF: iinf has no room for another item"),
        (
            &[1, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF],
            "HEIF: iinf has no room for another item",
        ),
    ] {
        assert_eq!(still_error(&heif_of(1, iinf, &iloc, &[])), expect);
    }
}

#[test]
fn a_heif_with_no_item_id_left_is_an_error() {
    // iloc version 2, no items; the primary item has the last id there is.
    let iloc = [2, 0, 0, 0, 0x44, 0, 0, 0, 0, 0];
    let file = heif_of(u32::MAX, NO_ITEMS, &iloc, &[]);
    assert_eq!(still_error(&file), "HEIF: no item id left");
}

#[test]
fn a_heif_iloc_field_wider_than_64_bits_is_an_error() {
    for sizes in [[0xF4, 0], [0x4F, 0], [0x44, 0xF0]] {
        let iloc = iloc_of(sizes, &[&[0; 15], &[0, 0], &[0; 4]]);
        assert_eq!(
            still_error(&heif_of(1, NO_ITEMS, &iloc, &[])),
            "HEIF: an iloc field is wider than 64 bits",
            "{sizes:02x?}"
        );
    }
}

#[test]
fn a_heif_iloc_offset_that_does_not_fit_is_an_error() {
    let max = [0xFF; 8];
    let one = [0, 1];
    // Base and extent offset together past 64 bits; a base and an extent
    // offset that pass it once moved; a 32-bit offset that passes 32 bits.
    for iloc in [
        iloc_of([0x88, 0x80], &[&max, &one, &max, &[0; 8]]),
        iloc_of([0x88, 0x80], &[&max, &one, &[0; 8], &[0; 8]]),
        iloc_of([0x88, 0x00], &[&one, &max, &[0; 8]]),
        iloc_of([0x44, 0x00], &[&one, &max[..4], &[0; 4]]),
    ] {
        assert_eq!(
            still_error(&heif_of(1, NO_ITEMS, &iloc, &[])),
            "HEIF: an iloc offset does not fit its field"
        );
    }
}

#[test]
fn a_heif_meta_that_shrinks_still_lines_up() {
    // Bytes after the last box of the meta are not carried over: the new meta
    // is smaller than the old, and what follows it moves back.
    let picture = [0x5A; 16];
    let build = |offset: u32| {
        let iloc = iloc_of(
            [0x44, 0],
            &[&[0, 1], &offset.to_be_bytes(), &16u32.to_be_bytes()],
        );
        let head = heif_of(1, NO_ITEMS, &iloc, &[0xFF; 200]);
        cat(&[&head, &bx(*b"mdat", &picture)])
    };
    let file = build((build(0).len() - picture.len()) as u32);
    let written = write::still(&file, TIFF, 16, 16).unwrap();
    assert!(written.len() < file.len());
    let at = written.windows(4).position(|w| w == b"iloc").unwrap() + 4;
    // Version 0, item 1: its offset is 16 bytes into the body.
    let offset = be32(&written, at + 14).unwrap() as usize;
    assert_eq!(written[offset..offset + 16], picture);
}

#[test]
fn a_heif_item_larger_than_the_file_is_not_put_together() {
    // An Exif item of three extents, each the whole file.
    let infe = bx(*b"infe", b"\x02\0\0\0\0\x01\0\0Exif\0");
    let iinf = cat(&[&[0, 0, 0, 0, 0, 1], &infe]);
    let iloc = iloc_of([0, 0], &[&3u16.to_be_bytes()]);
    let file = heif_of(1, &iinf, &iloc, &[]);
    assert_eq!(isobmff::heif_item(&iloc, 1, &file, &[]), None);
    let once = iloc_of([0, 0], &[&1u16.to_be_bytes()]);
    assert_eq!(isobmff::heif_item(&once, 1, &file, &[]), Some(file.clone()));
    assert!(read(&file).is_empty());
}

#[test]
fn a_heif_item_offset_past_64_bits_is_no_item() {
    let max = [0xFF; 8];
    let iloc = iloc_of([0x88, 0x80], &[&max, &[0, 1], &max, &[0; 8]]);
    assert_eq!(isobmff::heif_item(&iloc, 1, &[0; 64], &[]), None);
}

#[test]
fn heif_extents_of_no_size_are_not_walked() {
    // 65,535 items of 65,535 extents each, none of which takes a byte.
    let mut iloc = vec![0, 0, 0, 0, 0, 0, 0xFF, 0xFF];
    iloc.extend([0, 1, 0, 0, 0xFF, 0xFF].repeat(0xFFFF));
    assert_eq!(isobmff::heif_item(&iloc, 2, &[0; 64], &[]), None);
}

/// A sound track whose sample table is these boxes.
fn sound(stbl: &[&[u8]]) -> Vec<u8> {
    let minf = bx(*b"minf", &bx(*b"stbl", &cat(stbl)));
    let mdia = bx(*b"mdia", &cat(&[&hdlr(*b"soun"), &minf]));
    mp4_of(&[&bx(*b"trak", &mdia)])
}

fn table(kind: [u8; 4], words: &[u32]) -> Vec<u8> {
    let words: Vec<u8> = words.iter().flat_map(|w| w.to_be_bytes()).collect();
    bx(kind, &cat(&[&[0; 4], &words]))
}

#[test]
fn a_chunk_offset_near_the_top_of_64_bits_is_read_past() {
    let file = sound(&[
        &table(*b"stsz", &[16, 2]),
        &table(*b"stsc", &[1, 1, 2, 1]),
        &table(*b"co64", &[1, u32::MAX, u32::MAX]),
    ]);
    assert!(read(&file).is_empty());
}

#[test]
fn sample_counts_no_table_backs_are_not_walked() {
    // Four thousand million samples of one size in one chunk, by a table that
    // says it has as many runs: a file of two hundred bytes.
    let file = sound(&[
        &table(*b"stsz", &[1, u32::MAX]),
        &table(*b"stsc", &[u32::MAX, 1, u32::MAX, 1]),
        &table(*b"stco", &[1, 0]),
    ]);
    assert!(read(&file).is_empty());
}

#[test]
fn an_mvhd_time_past_63_bits_is_no_panic() {
    let mut body = vec![0u8; 108];
    body[0] = 1;
    body[4] = 0x80;
    let m = read(&mp4_of(&[&bx(*b"mvhd", &body)]));
    assert!(m.categories().contains(Category::CaptureTime));
}

#[test]
fn matroska_tags_nested_without_end_are_read_to_a_depth() {
    const SIMPLE_TAG: u32 = 0x67C8;
    let named = cat(&[&ebml(0x45A3, b"TITLE"), &ebml(0x4487, b"Harbour")]);
    // Each level is a 2-byte id and an 8-byte size around the last, built from
    // the inside out in one buffer.
    let nested = |depth: usize| {
        let mut len = named.len();
        let mut heads = Vec::with_capacity(depth);
        for _ in 0..depth {
            let mut head = [0x67, 0xC8, 1, 0, 0, 0, 0, 0, 0, 0];
            head[3..].copy_from_slice(&(len as u64).to_be_bytes()[1..]);
            heads.push(head);
            len += head.len();
        }
        let mut out = heads.iter().rev().flatten().copied().collect::<Vec<u8>>();
        out.extend_from_slice(&named);
        let tags = ebml(0x1254_C367, &ebml(0x7373, &out));
        cat(&[&ebml(0x1A45_DFA3, b""), &ebml(0x1853_8067, &tags)])
    };
    assert_eq!(nested(1), {
        let tags = ebml(0x1254_C367, &ebml(0x7373, &ebml(SIMPLE_TAG, &named)));
        cat(&[&ebml(0x1A45_DFA3, b""), &ebml(0x1853_8067, &tags)])
    });
    let title = |file: &[u8]| read(file).descriptive.get("title").cloned();
    assert_eq!(title(&nested(8)).as_deref(), Some("Harbour"));
    assert_eq!(title(&nested(200_000)), None);
}

/// A capture time as some file wrote it.
fn taken(t: &str) -> Metadata {
    Metadata {
        capture_time: Some(t.into()),
        ..Metadata::default()
    }
}

#[test]
fn an_offset_whose_minutes_are_not_digits_is_dropped() {
    assert_eq!(
        normalize_date("2024-05-01T12:34:56+021\u{e9}"),
        "2024-05-01T12:34:56"
    );
}

#[test]
fn a_date_with_a_character_across_its_tenth_byte_is_judged() {
    let policy = Keep {
        capture_time: TimeKeep::Date,
        ..Keep::default()
    };
    let found = taken("May 2024 \u{e9}t\u{e9}").violations(policy, &[]);
    assert_eq!(found.len(), 1, "{found:?}");
}

#[test]
fn a_date_with_a_character_across_its_nineteenth_byte_is_not_written_to_exif() {
    let tiff = exif::build(&taken("2024-05-01T12:34:5\u{e9}")).unwrap();
    let mut back = Metadata::default();
    exif::read_tiff(&tiff, &mut back);
    assert_eq!(back.capture_time, None);
}
