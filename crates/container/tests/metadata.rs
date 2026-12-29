//! Kept metadata in the MP4s this crate writes: they carry none of their own,
//! and one that has been given some still plays the same. (What is found and
//! written is tested in `rivet-metadata`, on a copy of the file made here.)

use container::metadata::{
    Categories, Category, Device, Keep, Location, Metadata, TimedTrack, TimedTrackKind, read, write,
};
use container::streaming::demux_streaming_shared;

/// This crate's own MP4: an H.264 track of filler slices.
fn rivet_mp4() -> Vec<u8> {
    use frame::{EncodedPacket, VideoCodec};
    let unhex = |s: &str| {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect::<Vec<u8>>()
    };
    let sps = unhex("676e001ea6cd940a02ff970110000003001000000303c0f162d960");
    let pps = unhex("68ebe1b2c8b0");
    let au = |nals: &[&[u8]]| -> bytes::Bytes {
        nals.iter()
            .flat_map(|n| [&[0u8, 0, 0, 1][..], n].concat())
            .collect::<Vec<u8>>()
            .into()
    };
    let mut muxer =
        container::mux::Av1Mp4Muxer::new_with_codec(640, 360, 30.0, VideoCodec::H264).unwrap();
    muxer
        .add_packet(EncodedPacket {
            data: au(&[&sps, &pps, &[0x65, 0x88, 0x84, 0x00]]),
            pts: 0,
            is_keyframe: true,
        })
        .unwrap();
    for i in 1..4u64 {
        muxer
            .add_packet(EncodedPacket {
                data: au(&[&[0x41, 0x9a, 0x02, 0x03]]),
                pts: i,
                is_keyframe: false,
            })
            .unwrap();
    }
    muxer.finalize().unwrap().to_vec()
}

/// What a phone puts in, a timed location track included.
fn from_a_phone() -> Metadata {
    Metadata {
        location: Some(Location::coordinates(37.3349, -122.009, Some(10.0))),
        device: Device {
            make: Some("Apple".into()),
            model: Some("iPhone 15 Pro".into()),
            ..Device::default()
        },
        capture_time: Some("2024-05-01T12:34:56+02:00".into()),
        timed_tracks: vec![TimedTrack {
            kind: TimedTrackKind::Location,
            label: "Apple location track".into(),
            categories: Categories::NONE.with(Category::Location),
        }],
        ..Metadata::default()
    }
}

fn samples(file: &[u8]) -> (u32, Vec<Vec<u8>>) {
    let mut demuxer = demux_streaming_shared(bytes::Bytes::copy_from_slice(file)).unwrap();
    let width = demuxer.header().info.width;
    let mut all = Vec::new();
    while let Some(s) = demuxer.next_video_sample().unwrap() {
        all.push(s.data);
    }
    (width, all)
}

#[test]
fn this_crates_mp4_output_carries_nothing() {
    let m = read(&rivet_mp4());
    assert!(m.is_empty(), "{m:?}");
}

#[test]
fn keeping_nothing_writes_nothing() {
    let out = rivet_mp4();
    let written = write::mp4(&out, &from_a_phone().kept(Keep::NONE)).unwrap();
    assert_eq!(written, out);
}

#[test]
fn the_media_still_lines_up_with_each_kept_category() {
    let out = rivet_mp4();
    let before = samples(&out);
    assert_eq!((before.0, before.1.len()), (640, 4));
    for policy in ["location", "device", "capture_time", "all"] {
        let policy = Keep::parse(policy).unwrap();
        let written = write::mp4(&out, &from_a_phone().kept(policy)).unwrap();
        let back = read(&written);
        let expect = policy
            .categories()
            .minus(Categories::NONE.with(Category::Descriptive));
        assert_eq!(back.categories(), expect, "keep {policy}: {back:?}");
        // The samples are where the moved chunk offsets say.
        assert_eq!(samples(&written), before, "keep {policy}");
    }
}
