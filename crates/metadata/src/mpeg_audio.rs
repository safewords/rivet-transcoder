//! MPEG audio frame headers (ISO/IEC 11172-3, 13818-3): how a bare `.mp3` file
//! is recognised, and where in its frames an encoder can have left its name
//! ([`crate::scrub`]). `rivet-container`, which reads and writes the files,
//! takes them from here.

/// MPEG audio version, from the header's two version bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Version {
    /// ISO/IEC 11172-3: 32 / 44.1 / 48 kHz.
    Mpeg1,
    /// ISO/IEC 13818-3 low sampling frequencies: 16 / 22.05 / 24 kHz.
    Mpeg2,
    /// The unofficial 8 / 11.025 / 12 kHz extension.
    Mpeg25,
}

/// One frame header (§2.4.1.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameHeader {
    pub version: Version,
    /// 1, 2 or 3.
    pub layer: u8,
    /// Whether a 16-bit CRC follows the header.
    pub protected: bool,
    pub bitrate_kbps: u32,
    pub sample_rate: u32,
    pub padding: bool,
    /// 0 stereo, 1 joint stereo, 2 dual channel, 3 mono.
    pub mode: u8,
}

const BITRATES_V1: [[u32; 15]; 3] = [
    [
        0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448,
    ],
    [
        0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384,
    ],
    [
        0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320,
    ],
];
const BITRATES_V2: [[u32; 15]; 3] = [
    [
        0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256,
    ],
    [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
    [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
];

/// The bitrates, in kbit/s, that a header of `version` and `layer` (1 to 3) can
/// name, by index. Index 0 is free format.
///
/// # Panics
///
/// `layer` is not 1, 2 or 3.
#[must_use]
pub fn bitrates(version: Version, layer: u8) -> &'static [u32; 15] {
    let table = if version == Version::Mpeg1 {
        &BITRATES_V1
    } else {
        &BITRATES_V2
    };
    &table[usize::from(layer - 1)]
}

impl FrameHeader {
    /// The header at the start of `b`, or `None` when `b` does not open with
    /// a valid one (a reserved version, layer, rate or bitrate index, or free
    /// format, whose frame length the header does not give).
    #[must_use]
    pub fn parse(b: &[u8]) -> Option<Self> {
        if b.len() < 4 || b[0] != 0xFF || b[1] & 0xE0 != 0xE0 {
            return None;
        }
        let version = match (b[1] >> 3) & 3 {
            3 => Version::Mpeg1,
            2 => Version::Mpeg2,
            0 => Version::Mpeg25,
            _ => return None,
        };
        let layer = match (b[1] >> 1) & 3 {
            3 => 1,
            2 => 2,
            1 => 3,
            _ => return None,
        };
        let index = usize::from(b[2] >> 4);
        if index == 0 || index == 15 {
            return None;
        }
        let base = [44_100, 48_000, 32_000, 0][usize::from((b[2] >> 2) & 3)];
        if base == 0 {
            return None;
        }
        let sample_rate = match version {
            Version::Mpeg1 => base,
            Version::Mpeg2 => base / 2,
            Version::Mpeg25 => base / 4,
        };
        Some(Self {
            version,
            layer,
            protected: b[1] & 1 == 0,
            bitrate_kbps: bitrates(version, layer)[index],
            sample_rate,
            padding: (b[2] >> 1) & 1 == 1,
            mode: b[3] >> 6,
        })
    }

    /// Bytes in the frame, header included (§2.4.3.1).
    #[must_use]
    pub fn frame_len(&self) -> usize {
        let (br, sr, pad) = (
            self.bitrate_kbps as usize * 1000,
            self.sample_rate as usize,
            usize::from(self.padding),
        );
        match (self.layer, self.version) {
            (1, _) => (12 * br / sr + pad) * 4,
            (3, Version::Mpeg2 | Version::Mpeg25) => 72 * br / sr + pad,
            _ => 144 * br / sr + pad,
        }
    }

    /// PCM samples per channel the frame decodes to.
    #[must_use]
    pub fn samples(&self) -> u32 {
        match (self.layer, self.version) {
            (1, _) => 384,
            (3, Version::Mpeg2 | Version::Mpeg25) => 576,
            _ => 1152,
        }
    }

    #[must_use]
    pub fn channels(&self) -> u16 {
        if self.mode == 3 { 1 } else { 2 }
    }

    /// The pipeline's codec label: `mp3` for Layer III, `mp2` for I and II
    /// (which the same decoder reads, and which no browser plays).
    #[must_use]
    pub fn codec(&self) -> &'static str {
        if self.layer == 3 { "mp3" } else { "mp2" }
    }
}

/// Whether `data` looks like a bare MPEG audio file: an `ID3v2` tag, or two
/// frame headers that agree where the first says the second is.
#[must_use]
pub fn sniff(data: &[u8]) -> bool {
    if data.len() >= 10 && &data[..3] == b"ID3" {
        return true;
    }
    FrameHeader::parse(data).is_some_and(|h| {
        let next = h.frame_len();
        data.len() > next + 4
            && FrameHeader::parse(&data[next..])
                .is_some_and(|n| n.sample_rate == h.sample_rate && n.layer == h.layer)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headers_parse_every_version_and_layer() {
        // MPEG-1 Layer III, 128 kbps, 44.1 kHz, joint stereo, no CRC.
        let h = FrameHeader::parse(&[0xFF, 0xFB, 0x90, 0x44]).unwrap();
        assert_eq!(
            (
                h.version,
                h.layer,
                h.bitrate_kbps,
                h.sample_rate,
                h.channels()
            ),
            (Version::Mpeg1, 3, 128, 44_100, 2)
        );
        assert_eq!(
            (h.frame_len(), h.samples(), h.protected, h.codec()),
            (417, 1152, false, "mp3")
        );
        // Padded: one byte more.
        assert_eq!(
            FrameHeader::parse(&[0xFF, 0xFB, 0x92, 0x44])
                .unwrap()
                .frame_len(),
            418
        );
        // MPEG-2 Layer III, 64 kbps, 22.05 kHz, mono: 576 samples, 72·br/sr.
        let h = FrameHeader::parse(&[0xFF, 0xF3, 0x80, 0xC0]).unwrap();
        assert_eq!(
            (
                h.version,
                h.sample_rate,
                h.channels(),
                h.samples(),
                h.frame_len()
            ),
            (Version::Mpeg2, 22_050, 1, 576, 208)
        );
        // MPEG-2.5 Layer III at 8 kHz.
        assert_eq!(
            FrameHeader::parse(&[0xFF, 0xE3, 0x88, 0xC0])
                .unwrap()
                .sample_rate,
            8_000
        );
        // MPEG-1 Layer II, 192 kbps, 48 kHz: 576 bytes, codec mp2.
        let h = FrameHeader::parse(&[0xFF, 0xFD, 0xA4, 0x00]).unwrap();
        assert_eq!(
            (
                h.layer,
                h.bitrate_kbps,
                h.frame_len(),
                h.samples(),
                h.codec()
            ),
            (2, 192, 576, 1152, "mp2")
        );
        // Layer I frames are 4-byte slots.
        assert_eq!(
            FrameHeader::parse(&[0xFF, 0xFF, 0x10, 0x00])
                .unwrap()
                .frame_len(),
            32 * 12 * 1000 / 44_100 * 4
        );
        // Reserved version / layer / rate, free format, bad index.
        for bad in [
            [0xFF, 0xEB, 0x90, 0],
            [0xFF, 0xF9, 0x90, 0],
            [0xFF, 0xFB, 0x9C, 0],
            [0xFF, 0xFB, 0x00, 0],
            [0xFF, 0xFB, 0xF0, 0],
            [0xFE, 0xFB, 0x90, 0],
        ] {
            assert_eq!(FrameHeader::parse(&bad), None, "{bad:02X?}");
        }
    }
}
