//! What the elementary-stream readers refuse, and their names. Reading real
//! streams needs an encoder and a decoder: rivet-codec's `elementary_streams`
//! test does it.

use crate::sniff::{ContainerKind, sniff_container};
use crate::streaming::demux_streaming;

const W: u32 = 176;
const H: u32 = 144;

/// An IVF file (the `WebM` project's layout): `DKIF`, version 0, header length
/// 32, the fourcc, the size, the time base as rate and scale, the frame
/// count; each frame behind its 32-bit size and 64-bit timestamp.
fn ivf(fourcc: [u8; 4], frames: &[Vec<u8>], rate: u32, scale: u32, step: u64) -> Vec<u8> {
    let mut f = b"DKIF".to_vec();
    f.extend(0u16.to_le_bytes());
    f.extend(32u16.to_le_bytes());
    f.extend(fourcc);
    f.extend((W as u16).to_le_bytes());
    f.extend((H as u16).to_le_bytes());
    f.extend(rate.to_le_bytes());
    f.extend(scale.to_le_bytes());
    f.extend((frames.len() as u32).to_le_bytes());
    f.extend([0; 4]);
    for (i, frame) in frames.iter().enumerate() {
        f.extend((frame.len() as u32).to_le_bytes());
        f.extend((i as u64 * step).to_le_bytes());
        f.extend(frame);
    }
    f
}

#[test]
fn an_ivf_of_another_codec_is_refused_by_name() {
    let file = ivf(*b"XYZ1", &[vec![1, 2, 3]], 30, 1, 1);
    assert_eq!(sniff_container(&file), ContainerKind::Ivf);
    let err = demux_streaming(&file).err().expect("refused").to_string();
    assert!(err.contains("XYZ1"), "{err}");
}

#[test]
fn the_elementary_stream_labels() {
    for (kind, label) in [
        (ContainerKind::H264Es, "h264"),
        (ContainerKind::HevcEs, "hevc"),
        (ContainerKind::Ivf, "ivf"),
        (ContainerKind::Av1Obu, "obu"),
        (ContainerKind::MpegVideoEs, "m2v"),
    ] {
        assert_eq!(kind.label(), label);
        assert_eq!(
            kind.is_video_elementary_stream(),
            kind != ContainerKind::Ivf
        );
    }
    assert!(!ContainerKind::IsoBmff.is_video_elementary_stream());
}

#[test]
fn noise_is_no_elementary_stream() {
    // Start codes around bytes that are no NAL unit of either codec.
    let mut junk = vec![0, 0, 0, 1, 0x80, 1, 2, 3];
    junk.extend([0, 0, 1, 0xff, 0xee, 0, 0, 1, 0x41, 0x55]);
    assert_eq!(sniff_container(&junk), ContainerKind::Unknown);
    // A text file, zeros.
    assert_eq!(sniff_container(&[0u8; 400]), ContainerKind::Unknown);
    assert_eq!(
        super::sniff(b"0000 0001 is not a start code, it is text"),
        None
    );
}
