//! Writing ISO base media boxes (ISO/IEC 14496-12): the builder every box is
//! made with, and the two pieces more than one writer needs.

pub fn write_unity_matrix(b: &mut BoxBuilder) {
    b.u32(0x00010000);
    b.u32(0);
    b.u32(0);
    b.u32(0);
    b.u32(0x00010000);
    b.u32(0);
    b.u32(0);
    b.u32(0);
    b.u32(0x40000000);
}

pub struct BoxBuilder {
    buf: Vec<u8>,
}

impl BoxBuilder {
    #[must_use]
    pub fn new(box_type: [u8; 4]) -> Self {
        let mut buf = Vec::with_capacity(64);
        buf.extend_from_slice(&[0, 0, 0, 0]); // size placeholder
        buf.extend_from_slice(&box_type);
        Self { buf }
    }

    pub fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }
    pub fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_be_bytes());
    }
    pub fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_be_bytes());
    }
    pub fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_be_bytes());
    }
    pub fn extend(&mut self, v: &[u8]) {
        self.buf.extend_from_slice(v);
    }

    /// Current byte length of the buffer (header + payload written so far).
    /// Used by the CMAF muxer to record the position of `trun.data_offset`
    /// so it can be patched once the moof's final size is known.
    #[must_use]
    pub fn current_len(&self) -> usize {
        self.buf.len()
    }

    #[must_use]
    pub fn finish(mut self) -> Vec<u8> {
        let size = self.buf.len() as u32;
        self.buf[0..4].copy_from_slice(&size.to_be_bytes());
        self.buf
    }
}

/// mvhd v2: takes `next_track_ID`. When audio is present we increment past
/// the audio track ID, otherwise past the video track ID (existing
/// behaviour: `next_track_ID=2`). Original `build_mvhd` fed 2 hard-coded.
/// `edts` holding one `elst` (ISO/IEC 14496-12 §8.6.6) for a track that
/// presents from `media_time` (track ticks) for `segment_duration` (movie
/// ticks; 0 = to the end of the media, the form for a fragmented track whose
/// length is not known when the header is written), after `delay` movie ticks
/// of nothing (`0` = no empty edit). Version 1 only when a value needs it, so
/// the common box is the 12-bytes-per-entry form every reader knows.
///
/// The reader is `demux::mp4::edit_list::parse_elst`; the tests round-trip
/// through it.
#[must_use]
pub fn build_edts(delay: u64, media_time: u64, segment_duration: u64) -> Vec<u8> {
    let mut entries: Vec<(u64, i64)> = Vec::with_capacity(2);
    if delay > 0 {
        entries.push((delay, -1));
    }
    entries.push((segment_duration, media_time as i64));
    let wide = entries
        .iter()
        .any(|&(d, t)| d > u64::from(u32::MAX) || t > i64::from(i32::MAX));
    let mut elst = BoxBuilder::new(*b"elst");
    elst.u8(u8::from(wide));
    elst.extend(&[0, 0, 0]);
    elst.u32(entries.len() as u32);
    for (d, t) in entries {
        if wide {
            elst.u64(d);
            elst.u64(t as u64);
        } else {
            elst.u32(d as u32);
            elst.u32(t as i32 as u32);
        }
        elst.u16(1); // media_rate_integer
        elst.u16(0); // media_rate_fraction
    }
    let mut edts = BoxBuilder::new(*b"edts");
    edts.extend(&elst.finish());
    edts.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn box_builder_sizes_correctly() {
        let mut b = BoxBuilder::new(*b"test");
        b.u32(0xDEADBEEF);
        let out = b.finish();
        assert_eq!(out.len(), 12);
        assert_eq!(&out[4..8], b"test");
        assert_eq!(u32::from_be_bytes([out[0], out[1], out[2], out[3]]), 12);
    }
}
