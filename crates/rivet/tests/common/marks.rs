//! A clip that can be checked without its source: every picture says which
//! one it is, and what is seen is timed with what is heard.
//!
//! - The bottom eighth of the picture is the frame's number, eight cells of
//!   black or white, most significant bit first ([`frame_number`]). A frame
//!   dropped, repeated or out of order shows.
//! - The top quarter is black, and white for two frames at each of
//!   [`FLASHES`] ([`is_flash`]).
//! - The sound beeps at the same instants ([`sound`]): a 1 kHz tone for 80 ms
//!   on both channels, over a quiet 440 Hz on the left and 660 Hz on the
//!   right, so swapped channels show too.
//! - Between them are the colour bars of [`super::synth::test_pattern`]
//!   ([`bar_colours`] reads them back).
//!
//! The marks are blocks of the picture's size over eight, so they survive
//! scaling and a coarse quantiser. `examples/make_test_media.rs` draws them
//! into safewords/rivet-test-media; `tests/media_e2e.rs` reads them.

#![allow(dead_code)]

use h26x::ChromaFormat;

use super::synth;

/// When the picture flashes and the sound beeps, in seconds.
pub const FLASHES: [f64; 2] = [0.5, 1.5];
/// Frames a flash lasts.
pub const FLASH_FRAMES: u64 = 2;
pub const RATE: u32 = 48_000;
const BEEP_SECONDS: f64 = 0.08;
const BEEP_HZ: f64 = 1000.0;
/// The quiet tone of the left and of the right channel.
pub const TONES_HZ: [f64; 2] = [440.0, 660.0];

fn first_flash_frame(at: f64, fps: f64) -> u64 {
    (at * fps).round() as u64
}

/// Whether frame `t` of a clip at `fps` is one of a flash.
pub fn flashes_at(t: u64, fps: f64) -> bool {
    FLASHES.iter().any(|&at| {
        let first = first_flash_frame(at, fps);
        (first..first + FLASH_FRAMES).contains(&t)
    })
}

/// Picture `t` (planar 8-bit 4:2:0, limited range).
pub fn picture(w: u32, h: u32, t: u64, fps: f64) -> Vec<u8> {
    picture_in(w, h, t, fps, ChromaFormat::Yuv420)
}

/// [`picture`] with its colour drawn at `chroma`'s own sampling.
pub fn picture_in(w: u32, h: u32, t: u64, fps: f64, chroma: ChromaFormat) -> Vec<u8> {
    let mut p = synth::test_pattern(w, h, t, chroma);
    let (wu, hu) = (w as usize, h as usize);
    let (cw, ch) = synth::chroma_dims(w, h, chroma);
    let top = if flashes_at(t, fps) { 235 } else { 16 };
    for y in (0..hu / 4).chain(hu - hu / 8..hu) {
        for x in 0..wu {
            let cell = (x * 8 / wu) as u64;
            p[y * wu + x] = if y < hu / 4 {
                top
            } else if t >> (7 - cell) & 1 == 1 {
                235
            } else {
                16
            };
        }
    }
    for plane in 0..2 {
        for y in (0..ch / 4).chain(ch - ch / 8..ch) {
            let at = wu * hu + plane * cw * ch + y * cw;
            p[at..at + cw].fill(128);
        }
    }
    p
}

/// `seconds` of the sound: interleaved stereo at [`RATE`], in `[-1, 1]`.
pub fn sound(seconds: f64) -> Vec<f32> {
    let n = (seconds * f64::from(RATE)).round() as usize;
    let mut pcm = Vec::with_capacity(2 * n);
    for i in 0..n {
        let s = i as f64 / f64::from(RATE);
        let tone = |hz: f64| (std::f64::consts::TAU * hz * s).sin();
        let beep = FLASHES
            .iter()
            .any(|&at| (at..at + BEEP_SECONDS).contains(&s));
        for hz in TONES_HZ {
            let beep = if beep { 0.5 * tone(BEEP_HZ) } else { 0.0 };
            pcm.push((0.05 * tone(hz) + beep) as f32);
        }
    }
    pcm
}

/// The mean of `luma` (8-bit scale, `w` wide) over a rectangle given in
/// shares of the picture.
fn mean(luma: &[f64], w: u32, h: u32, (x0, x1): (f64, f64), (y0, y1): (f64, f64)) -> f64 {
    let span = |a: f64, b: f64, n: u32| {
        let a = (a * f64::from(n)) as usize;
        a..((b * f64::from(n)) as usize).max(a + 1)
    };
    let (mut sum, mut n) = (0.0, 0u32);
    for y in span(y0, y1, h) {
        for x in span(x0, x1, w) {
            sum += luma[y * w as usize + x];
            n += 1;
        }
    }
    sum / f64::from(n)
}

/// The number the picture carries.
pub fn frame_number(luma: &[f64], w: u32, h: u32) -> u64 {
    (0..8).fold(0, |number, cell| {
        let x = f64::from(cell) / 8.0;
        let white = mean(luma, w, h, (x + 0.03, x + 0.095), (0.91, 0.965)) > 125.0;
        number << 1 | u64::from(white)
    })
}

/// Whether the picture is one of a flash.
pub fn is_flash(luma: &[f64], w: u32, h: u32) -> bool {
    mean(luma, w, h, (0.1, 0.9), (0.06, 0.19)) > 125.0
}

/// The colour of each bar, as the mean of the middle of it in `plane` (Cb or
/// Cr of a 4:2:0 picture, `cw x ch`, 8-bit scale).
pub fn bar_colours(plane: &[f64], cw: u32, ch: u32) -> [f64; 8] {
    std::array::from_fn(|bar| {
        let x = bar as f64 / 8.0;
        mean(plane, cw, ch, (x + 0.03, x + 0.095), (0.32, 0.43))
    })
}

/// When each beep starts, in seconds: where a 5 ms stretch first carries the
/// beep's level after 100 ms without it.
pub fn beeps(pcm: &[f32], channels: usize, rate: u32) -> Vec<f64> {
    let left: Vec<f32> = pcm.iter().step_by(channels).copied().collect();
    let step = rate as usize / 1000;
    let mut found: Vec<f64> = Vec::new();
    let mut last_loud = f64::NEG_INFINITY;
    for at in (0..left.len().saturating_sub(5 * step)).step_by(step) {
        let part = &left[at..at + 5 * step];
        let rms =
            (part.iter().map(|&s| f64::from(s).powi(2)).sum::<f64>() / part.len() as f64).sqrt();
        if rms > 0.18 {
            let now = at as f64 / f64::from(rate);
            if now - last_loud > 0.1 {
                found.push(now + 0.0025);
            }
            last_loud = now;
        }
    }
    found
}

/// The level of `hz` in every `channels`th sample from `channel`.
pub fn level(pcm: &[f32], channels: usize, channel: usize, rate: u32, hz: f64) -> f64 {
    let (mut re, mut im, mut n) = (0.0, 0.0, 0.0);
    for (i, &s) in pcm.iter().skip(channel).step_by(channels).enumerate() {
        let a = std::f64::consts::TAU * hz * i as f64 / f64::from(rate);
        re += f64::from(s) * a.cos();
        im += f64::from(s) * a.sin();
        n += 1.0;
    }
    2.0 * f64::hypot(re, im) / n
}
