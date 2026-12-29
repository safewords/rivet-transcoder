//! What a decoder implements, [`Decoder`], and the layouts of the pictures
//! that the hardware ones hand back.

use anyhow::Result;
use frame::{StreamInfo, VideoFrame};

pub trait Decoder: Send {
    fn stream_info(&self) -> &StreamInfo;

    /// Feed one Annex-B (or codec-native — AV1 OBU, VP9 superframe) sample
    /// into the decoder. Implementations may buffer internally until
    /// `finish` is called or may decode eagerly and buffer produced
    /// frames. Pull frames via `decode_next` at any point.
    ///
    /// # Errors
    ///
    /// When the sample does not decode, the stream is one the decoder does not
    /// take, or `finish` was called before.
    fn push_sample(&mut self, data: &[u8]) -> Result<()>;

    /// Signal end-of-stream. After this, no more `push_sample` calls;
    /// `decode_next` drains remaining frames.
    ///
    /// # Errors
    ///
    /// When what is still held does not decode.
    fn finish(&mut self) -> Result<()>;

    /// The next decoded frame in display order, or `None` when there is none
    /// yet.
    ///
    /// # Errors
    ///
    /// When the next frame could not be decoded or read back.
    fn decode_next(&mut self) -> Result<Option<VideoFrame>>;
}

/// Deinterleave an NV12 frame (Y plane + interleaved UV plane, each with its
/// own row stride) into a tightly-packed `Yuv420p` buffer (Y, then U, then V).
/// A shared NV12 deinterleave helper for the GPU decode paths.
#[must_use]
pub fn nv12_planes_to_yuv420p(
    y: &[u8],
    y_stride: usize,
    uv: &[u8],
    uv_stride: usize,
    width: usize,
    height: usize,
) -> Vec<u8> {
    // Chroma of an odd-sized 4:2:0 picture is ceil(n / 2), as everywhere
    // else in the pipeline (the P010 path below). This was `width / 2`: a
    // 351-wide 8-bit picture got 175-wide chroma planes, short of what
    // every consumer of the frame reads (QSV VP9 351x287 on an Arc A750:
    // luma exact, chroma wrong).
    let cw = width.div_ceil(2);
    let ch = height.div_ceil(2);
    let mut out = Vec::with_capacity(width * height + 2 * cw * ch);
    for row in 0..height {
        let off = row * y_stride;
        out.extend_from_slice(&y[off..off + width]);
    }
    // U then V, deinterleaved from the UV plane.
    let mut u_plane = Vec::with_capacity(cw * ch);
    let mut v_plane = Vec::with_capacity(cw * ch);
    for row in 0..ch {
        let off = row * uv_stride;
        let r = &uv[off..off + cw * 2];
        for c in 0..cw {
            u_plane.push(r[2 * c]);
            v_plane.push(r[2 * c + 1]);
        }
    }
    out.extend_from_slice(&u_plane);
    out.extend_from_slice(&v_plane);
    out
}

/// Deinterleave host **P010** planes (Y `u16` + interleaved UV `u16`, 10-bit in
/// the HIGH bits) into a packed `Yuv420p10le` buffer (Y, U, V planar, 10-bit in
/// the LOW bits — `>> 6`). Shared by the AMD/Intel GPU decode paths.
#[must_use]
pub fn p010_planes_to_yuv420p10le(
    y: &[u8],
    y_stride: usize,
    uv: &[u8],
    uv_stride: usize,
    width: usize,
    height: usize,
) -> Vec<u8> {
    let cw = width.div_ceil(2);
    let ch = height.div_ceil(2);
    let mut out = Vec::with_capacity((width * height + 2 * cw * ch) * 2);
    let rd = |buf: &[u8], off: usize| -> u16 {
        if off + 1 < buf.len() {
            u16::from_le_bytes([buf[off], buf[off + 1]]) >> 6
        } else {
            0
        }
    };
    for row in 0..height {
        let base = row * y_stride;
        for col in 0..width {
            out.extend_from_slice(&rd(y, base + col * 2).to_le_bytes());
        }
    }
    for row in 0..ch {
        let base = row * uv_stride;
        for col in 0..cw {
            out.extend_from_slice(&rd(uv, base + col * 4).to_le_bytes());
        }
    }
    for row in 0..ch {
        let base = row * uv_stride;
        for col in 0..cw {
            out.extend_from_slice(&rd(uv, base + col * 4 + 2).to_le_bytes());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An odd-sized NV12 picture: chroma ceil(w / 2) x ceil(h / 2).
    #[test]
    fn nv12_chroma_of_an_odd_picture_is_rounded_up() {
        // 3x3 luma (stride 4), chroma 2x2 interleaved (stride 4).
        let y: Vec<u8> = (0..12).collect();
        let uv: Vec<u8> = vec![100, 200, 101, 201, 102, 202, 103, 203];
        let out = nv12_planes_to_yuv420p(&y, 4, &uv, 4, 3, 3);
        assert_eq!(out.len(), 9 + 2 * 4);
        assert_eq!(&out[..9], &[0, 1, 2, 4, 5, 6, 8, 9, 10]);
        assert_eq!(&out[9..13], &[100, 101, 102, 103]);
        assert_eq!(&out[13..], &[200, 201, 202, 203]);
    }
}
