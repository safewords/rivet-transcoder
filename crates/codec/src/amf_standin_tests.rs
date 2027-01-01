//! AMF encode and decode, and the choice between a card's ways, with stand-ins
//! for AMD's libraries (`rivet-amf`'s `stand_in`, and
//! `compute/ocl_standin.rs`).
//!
//! The stand-in calls back here for the coding, which rivet's software does.
//! So what comes out is known, and everything between is tested: the tables,
//! the pictures' layout, the queue, the end of a stream, key frames, times,
//! what is given back, and which card is used. What a real chip makes of it is
//! not.
#![cfg(all(unix, feature = "amd"))]

use std::ffi::{CStr, c_char, c_void};

use bytes::Bytes;

use ::amf::stand_in::{AMF, VULKAN, open_vulkan_card};

use crate::compute::hip_tests::{clip, with_stand_ins};
use crate::decode::amf_dec::{self, AmfDecoder};
use crate::decode::{self, Decoder};
use crate::encode::amf::AmfEncoder;
use crate::encode::tuning::RateMode;
use crate::encode::{self, EncodedPacket, Encoder, EncoderConfig};
use crate::frame::{ColorSpace, PixelFormat, StreamInfo, TransferFn, VideoCodec, VideoFrame};
use crate::gpu::{GpuDevice, GpuVendor, STAND_IN_CARDS};

/// As `rivet-amf`'s `stand_in/amf.rs` has it.
#[repr(C)]
struct Hooks {
    open: unsafe extern "C" fn(*const c_char, i32, i32, i32) -> *mut c_void,
    push: unsafe extern "C" fn(*mut c_void, *const u8, usize, i32),
    finish: unsafe extern "C" fn(*mut c_void),
    pull: unsafe extern "C" fn(*mut c_void, *mut Made) -> i32,
    close: unsafe extern "C" fn(*mut c_void),
}
#[repr(C)]
struct Made {
    data: *const u8,
    len: usize,
    key: i32,
    picture: u64,
}

enum Coder {
    Encoder(Box<dyn Encoder>, EncoderConfig, u64),
    Decoder(Box<dyn Decoder>),
}
struct Open {
    coder: Coder,
    last: Bytes,
}

fn config(codec: VideoCodec, format: PixelFormat, w: u32, h: u32) -> EncoderConfig {
    EncoderConfig {
        width: w,
        height: h,
        frame_rate: 30.0,
        pixel_format: format,
        codec,
        threads: 1,
        ..Default::default()
    }
}
fn info(codec: &str, format: PixelFormat, w: u32, h: u32) -> StreamInfo {
    StreamInfo {
        codec: codec.into(),
        width: w,
        height: h,
        frame_rate: 30.0,
        duration: 0.0,
        pixel_format: format,
        color_space: ColorSpace::Bt709,
        total_frames: 0,
        bitrate: 0,
        color_metadata: crate::frame::ColorMetadata::default(),
    }
}
fn software_encoder(c: &EncoderConfig) -> Box<dyn Encoder> {
    match c.codec {
        VideoCodec::Av1 => Box::new(encode::av1_sw::Av1Encoder::new(c.clone()).unwrap()),
        _ => Box::new(encode::h26x_sw::H26xEncoder::new(c.clone()).unwrap()),
    }
}
fn software_decoder(i: StreamInfo) -> Box<dyn Decoder> {
    match i.codec.as_str() {
        "av1" => Box::new(decode::av1_sw::Av1Decoder::new(i).unwrap()),
        "vp9" => Box::new(decode::vp9_sw::Vp9Decoder::new(i).unwrap()),
        _ => Box::new(decode::h26x_sw::H26xDecoder::new(i).unwrap()),
    }
}

unsafe extern "C" fn open(id: *const c_char, format: i32, w: i32, h: i32) -> *mut c_void {
    let id = unsafe { CStr::from_ptr(id) }.to_str().unwrap();
    let format = match format {
        10 => PixelFormat::Yuv420p10le,
        _ => PixelFormat::Yuv420p,
    };
    let (w, h) = (w as u32, h as u32);
    let coder = match id {
        "AMFVideoEncoderVCE_AVC" | "AMFVideoEncoderHW_HEVC" | "AMFVideoEncoderHW_AV1" => {
            let codec = match id {
                "AMFVideoEncoderVCE_AVC" => VideoCodec::H264,
                "AMFVideoEncoderHW_HEVC" => VideoCodec::H265,
                _ => VideoCodec::Av1,
            };
            let config = config(codec, format, w, h);
            Coder::Encoder(software_encoder(&config), config, 0)
        }
        _ => {
            let codec = match id {
                "AMFVideoDecoderUVD_H264_AVC" => "h264",
                "AMFVideoDecoderHW_H265_HEVC" => "hevc",
                "AMFVideoDecoderHW_VP9" => "vp9",
                _ => "av1",
            };
            Coder::Decoder(software_decoder(info(codec, format, w, h)))
        }
    };
    let last = Bytes::new();
    Box::into_raw(Box::new(Open { coder, last })).cast()
}
unsafe extern "C" fn push(p: *mut c_void, data: *const u8, len: usize, key: i32) {
    let open = unsafe { &mut *p.cast::<Open>() };
    let data = unsafe { std::slice::from_raw_parts(data, len) };
    match &mut open.coder {
        Coder::Encoder(e, c, n) => {
            if key == 1 {
                e.force_keyframe_next().unwrap();
            }
            let data = Bytes::copy_from_slice(data);
            let (w, h) = (c.width, c.height);
            let frame = VideoFrame::new(data, w, h, c.pixel_format, ColorSpace::Bt709, *n);
            e.send_frame(&frame).unwrap();
            *n += 1;
        }
        Coder::Decoder(d) => d.push_sample(data).unwrap(),
    }
}
unsafe extern "C" fn finish(p: *mut c_void) {
    match unsafe { &mut (*p.cast::<Open>()).coder } {
        Coder::Encoder(e, ..) => e.flush().unwrap(),
        Coder::Decoder(d) => d.finish().unwrap(),
    }
}
unsafe extern "C" fn pull(p: *mut c_void, out: *mut Made) -> i32 {
    let open = unsafe { &mut *p.cast::<Open>() };
    let (data, key, picture) = match &mut open.coder {
        Coder::Encoder(e, ..) => match e.receive_packet().unwrap() {
            Some(p) => (p.data, p.is_keyframe, p.pts),
            None => return 0,
        },
        Coder::Decoder(d) => match d.decode_next().unwrap() {
            Some(f) => (f.data, false, 0),
            None => return 0,
        },
    };
    open.last = data;
    unsafe {
        *out = Made {
            data: open.last.as_ptr(),
            len: open.last.len(),
            key: i32::from(key),
            picture,
        };
    }
    1
}
unsafe extern "C" fn close(p: *mut c_void) {
    drop(unsafe { Box::from_raw(p.cast::<Open>()) });
}

struct StandIn {
    kept: extern "C" fn() -> isize,
    misuse: extern "C" fn() -> usize,
    last: extern "C" fn(i32) -> i64,
}
impl StandIn {
    fn new() -> Self {
        // SAFETY: the stand-in's own functions, with these signatures.
        unsafe {
            let lib = libloading::Library::new("libamfrt64.so.1").unwrap();
            let hooks = Hooks {
                open,
                push,
                finish,
                pull,
                close,
            };
            (*lib.get::<extern "C" fn(Hooks)>(b"standin_hooks").unwrap())(hooks);
            let made = Self {
                kept: *lib.get(b"standin_kept").unwrap(),
                misuse: *lib.get(b"standin_misuse").unwrap(),
                last: *lib.get(b"standin_last").unwrap(),
            };
            std::mem::forget(lib);
            made
        }
    }
    fn clean(&self) {
        assert_eq!((self.misuse)(), 0, "the runtime's rules were broken");
        assert_eq!((self.kept)(), 0, "not given back");
    }
    fn rate_control(&self) -> i64 {
        (self.last)(0)
    }
    fn card(&self) -> i64 {
        (self.last)(1)
    }
}

/// Cards in these slots, as the system lists them.
fn cards(slots: &[(GpuVendor, &str)]) -> Vec<GpuDevice> {
    let mut nth = [0; 3];
    let made = slots.iter().zip(0..).map(|(&(vendor, slot), index)| {
        let mine = &mut nth[vendor as usize];
        *mine += 1;
        GpuDevice {
            vendor,
            name: format!("stand-in {index}"),
            index,
            vendor_index: *mine - 1,
            generation: String::new(),
            pci_id: String::new(),
            vram_mib: 0,
            serial: None,
            host_pci_address: slot.into(),
            vendor_id_hex: String::new(),
        }
    });
    made.collect()
}

/// Encodes with a key frame asked for at frame 3.
fn packets(mut e: Box<dyn Encoder>, frames: &[VideoFrame]) -> Vec<EncodedPacket> {
    let mut out = Vec::new();
    for (i, f) in frames.iter().enumerate() {
        if i == 3 {
            e.force_keyframe_next().unwrap();
        }
        e.send_frame(f).unwrap();
        while let Some(p) = e.receive_packet().unwrap() {
            out.push(p);
        }
    }
    e.flush().unwrap();
    while let Some(p) = e.receive_packet().unwrap() {
        out.push(p);
    }
    out
}
fn pictures(mut d: Box<dyn Decoder>, samples: &[Bytes]) -> Vec<(u32, u32, u64, Bytes)> {
    let mut out = Vec::new();
    let mut take = |d: &mut Box<dyn Decoder>| {
        while let Some(f) = d.decode_next().unwrap() {
            out.push((f.width, f.height, f.pts, f.data));
        }
    };
    for s in samples {
        d.push_sample(s).unwrap();
        take(&mut d);
    }
    d.finish().unwrap();
    take(&mut d);
    out
}
const DEEP: PixelFormat = PixelFormat::Yuv420p10le;
const EIGHT: PixelFormat = PixelFormat::Yuv420p;

/// AMF's encoder and decoder on a card against software, sample for sample.
fn round_trip(s: &StandIn, codec: VideoCodec, format: PixelFormat, (w, h): (u32, u32), card: u32) {
    let label = match codec {
        VideoCodec::H264 => "h264",
        VideoCodec::H265 => "hevc",
        _ => "av1",
    };
    let what = format!("{label} {format:?} {w}x{h} on {card}");
    // More than the queue holds, so that it fills.
    let frames = clip(9, w as usize, h as usize, format);
    let config = config(codec, format, w, h);
    let want = packets(software_encoder(&config), &frames);
    let amf = AmfEncoder::new(config, card).unwrap_or_else(|e| panic!("{what}: {e:#}"));
    assert_eq!(s.card(), i64::from(card), "{what}");
    let got = packets(Box::new(amf), &frames);
    let brief = |p: &EncodedPacket| (p.pts, p.is_keyframe, p.data.len());
    assert_eq!(
        got.iter().map(brief).collect::<Vec<_>>(),
        want.iter().map(brief).collect::<Vec<_>>(),
        "{what}"
    );
    assert!(
        got.iter().zip(&want).all(|(g, w)| g.data == w.data),
        "{what}"
    );
    assert!(got[0].is_keyframe && got.iter().any(|p| p.pts == 3 && p.is_keyframe));

    let samples: Vec<Bytes> = got.into_iter().map(|p| p.data).collect();
    let info = info(label, format, w, h);
    let want = pictures(software_decoder(info.clone()), &samples);
    assert_eq!(want.len(), frames.len(), "{what}");
    let amf = AmfDecoder::new(info, card).unwrap_or_else(|e| panic!("{what}: {e:#}"));
    let got = pictures(Box::new(amf), &samples);
    assert_eq!(got.len(), want.len(), "{what}");
    for (g, w) in got.iter().zip(&want) {
        assert_eq!((g.0, g.1, g.2), (w.0, w.1, w.2), "{what}");
        assert!(g.3 == w.3, "{what}: picture {}", g.2);
    }
    s.clean();
}

const OPENCL: (&str, &str) = (opencl::STAND_IN, "libOpenCL.so.1");

#[test]
fn a_new_card_does_every_codec_through_amf() {
    let name = "amf_standin_tests::on_a_new_card";
    with_stand_ins(&[AMF], name, &[("STANDIN_AMF", "navi33")]);
}
#[test]
#[ignore = "run by a_new_card_does_every_codec_through_amf"]
fn on_a_new_card() {
    let s = StandIn::new();
    let one = cards(&[(GpuVendor::Amd, "0000:04:00.0")]);
    STAND_IN_CARDS.set(one).unwrap();
    // No Vulkan of rivet's own is needed for one card: there is none here.
    for size in [(176, 144), (180, 100)] {
        for (codec, format) in [
            (VideoCodec::H264, EIGHT),
            (VideoCodec::H265, EIGHT),
            (VideoCodec::H265, DEEP),
            (VideoCodec::Av1, EIGHT),
            (VideoCodec::Av1, DEEP),
        ] {
            round_trip(&s, codec, format, size, 0);
            // Quality VBR, but for ten-bit HEVC, which is at a constant QP.
            let constant = (codec, format) == (VideoCodec::H265, DEEP);
            assert_eq!(s.rate_control(), if constant { 0 } else { 4 });
        }
    }
    assert!((s.last)(2) > 0, "the queue never filled");

    // A VP9 sample may hold two pictures: its rest is asked for by nothing.
    let vp9 = EncoderConfig {
        codec: VideoCodec::Vp9,
        ..config(VideoCodec::Vp9, EIGHT, 176, 144)
    };
    let frames = clip(7, 176, 144, EIGHT);
    let vp9 = encode::vp9_sw::Vp9Encoder::new(vp9).unwrap();
    let samples: Vec<Bytes> = packets(Box::new(vp9), &frames)
        .into_iter()
        .map(|p| p.data)
        .collect();
    let info = info("vp9", EIGHT, 176, 144);
    let want = pictures(software_decoder(info.clone()), &samples);
    let got = pictures(Box::new(AmfDecoder::new(info, 0).unwrap()), &samples);
    assert!(got == want, "vp9");

    // A constant rate is one.
    let mut cbr = config(VideoCodec::H264, EIGHT, 176, 144);
    cbr.overrides.bitrate = Some(2_000_000);
    cbr.overrides.rate_mode = Some(RateMode::Constant);
    drop(AmfEncoder::new(cbr, 0).unwrap());
    assert_eq!(s.rate_control(), 1);
    assert!(AmfEncoder::new(config(VideoCodec::H264, DEEP, 176, 144), 0).is_err());
    assert_eq!(amf_dec::probe_decode_caps(), ["h264", "hevc", "vp9", "av1"]);
    s.clean();
}

#[test]
fn an_old_card_does_what_it_can_through_amf() {
    let name = "amf_standin_tests::on_an_old_card";
    // First with nothing switched on, and then with OpenCL behind it.
    with_stand_ins(&[AMF], name, &[("STANDIN_AMF", "polaris12")]);
    with_stand_ins(
        &[AMF, OPENCL],
        name,
        &[
            ("STANDIN_AMF", "polaris12"),
            ("STANDIN_OPENCL", "rusticl"),
            ("STANDIN_CHIP", "polaris12"),
            ("RIVET_OPENCL_ENCODE", "1"),
            ("RIVET_OPENCL_DECODE", "1"),
        ],
    );
}
#[test]
#[ignore = "run by an_old_card_does_what_it_can_through_amf"]
fn on_an_old_card() {
    let s = StandIn::new();
    let one = cards(&[(GpuVendor::Amd, "0000:04:00.0")]);
    STAND_IN_CARDS.set(one.clone()).unwrap();
    for codec in [VideoCodec::H264, VideoCodec::H265] {
        round_trip(&s, codec, EIGHT, (176, 144), 0);
        // It has no quality VBR, so rivet started again without.
        assert_eq!(s.rate_control(), 0);
    }
    // A constant rate that is refused is not made into something else, and
    // what the chip has no encoder for is an error.
    for (codec, format) in [
        (VideoCodec::H265, DEEP),
        (VideoCodec::Av1, EIGHT),
        (VideoCodec::Av1, DEEP),
    ] {
        assert!(AmfEncoder::new(config(codec, format, 176, 144), 0).is_err());
    }
    // Its H.264 encoder writes the range and no other colour: SDR may go
    // without, and HDR may not.
    let coloured = |transfer, full_range| {
        let mut c = config(VideoCodec::H264, EIGHT, 176, 144);
        c.color_metadata.colour_primaries = 6;
        c.color_metadata.matrix_coefficients = 6;
        c.color_metadata.transfer = transfer;
        c.color_metadata.full_range = full_range;
        AmfEncoder::new(c, 0).map(drop)
    };
    coloured(TransferFn::Bt709, true).unwrap();
    assert!(coloured(TransferFn::St2084, false).is_err());
    // It makes a decoder for what the chip lacks, which would take nothing.
    assert!(AmfDecoder::new(info("av1", EIGHT, 176, 144), 0).is_err());
    s.clean();
    assert_eq!(amf_dec::probe_decode_caps(), ["h264", "hevc"]);

    // The choice, as a job makes it: AMF where it can, and what it cannot by
    // the switches.
    let on = std::env::var_os("RIVET_OPENCL_ENCODE").is_some();
    let launches = on.then(|| crate::compute::hip_tests::hook("libOpenCL.so.1"));
    let count = || launches.map_or(0, |(launches, _)| launches());
    assert!(encode::encode_capable_at(&one[0], VideoCodec::H264, false));
    assert_eq!(
        decode::decode_capable_gpu_indices("av1").len(),
        usize::from(on)
    );
    assert_eq!(decode::decode_capable_gpu_indices("hevc"), [0]);
    let pinned = |codec| EncoderConfig {
        gpu_vendor: Some(GpuVendor::Amd),
        gpu_index: Some(0),
        ..config(codec, EIGHT, 176, 144)
    };
    let frames = clip(5, 176, 144, EIGHT);
    let before = count();
    let h264 = encode::select_encoder(pinned(VideoCodec::H264), None).unwrap();
    packets(h264, &frames);
    assert_eq!(count(), before, "H.264 is AMF's");
    let av1 = encode::select_encoder(pinned(VideoCodec::Av1), None);
    assert_eq!(av1.is_ok(), on, "{:?}", av1.err());
    let software = config(VideoCodec::Av1, EIGHT, 176, 144);
    let samples: Vec<Bytes> = match encode::select_encoder(pinned(VideoCodec::Av1), None) {
        Ok(av1) => packets(av1, &frames),
        Err(_) => packets(software_encoder(&software), &frames),
    }
    .into_iter()
    .map(|p| p.data)
    .collect();
    assert_eq!(count() > before, on, "AV1 is OpenCL's");
    let info = info("av1", EIGHT, 176, 144);
    let want = pictures(software_decoder(info.clone()), &samples);
    // Asked for the card and nothing else, the CPU does not step in.
    let alone = decode::create_decoder_on_card_only("av1", info.clone(), 0);
    assert_eq!(alone.is_ok(), on, "{:?}", alone.err());
    let before = count();
    let shown = decode::create_decoder_on("av1", info, Some(0)).unwrap();
    assert_eq!(pictures(shown, &samples), want);
    assert_eq!(count() > before, on, "AV1 is OpenCL's");
    s.clean();
}

#[test]
fn a_runtime_that_decodes_wrongly_is_not_decoded_with() {
    let name = "amf_standin_tests::on_an_old_runtime";
    let env = [("STANDIN_AMF", "polaris12"), ("STANDIN_AMF_RELEASE", "32")];
    with_stand_ins(&[AMF], name, &env);
}
#[test]
#[ignore = "run by a_runtime_that_decodes_wrongly_is_not_decoded_with"]
fn on_an_old_runtime() {
    let s = StandIn::new();
    let one = cards(&[(GpuVendor::Amd, "0000:04:00.0")]);
    STAND_IN_CARDS.set(one.clone()).unwrap();
    assert_eq!(amf_dec::probe_decode_caps(), [""; 0]);
    let refused = AmfDecoder::new(info("h264", EIGHT, 176, 144), 0).err();
    assert!(refused.unwrap().to_string().contains("1.4.32"));
    assert!(encode::encode_capable_at(&one[0], VideoCodec::H264, false));
    drop(AmfEncoder::new(config(VideoCodec::H264, EIGHT, 176, 144), 0).unwrap());
    // And the setup check says so, with what to do about it.
    let said = crate::setup::problems();
    let about = (said.iter())
        .find(|p| p.problem.contains("1.4.32"))
        .unwrap();
    assert!(
        about.warning && about.gpu == Some(one[0].index),
        "{about:?}"
    );
    assert!(
        about.fix.contains("RIVET_VULKAN_VIDEO_DECODE=1"),
        "{about:?}"
    );
    assert!(
        !said.iter().any(|p| p.problem.contains("no encoder")),
        "{said:?}"
    );
    s.clean();
}

#[test]
fn a_card_without_a_runtime_is_a_problem_with_a_fix() {
    let name = "amf_standin_tests::on_a_host_without_a_runtime";
    with_stand_ins(&[], name, &[("RIVET_OPENCL_DECODE", "1")]);
}
#[test]
#[ignore = "run by a_card_without_a_runtime_is_a_problem_with_a_fix"]
fn on_a_host_without_a_runtime() {
    let one = cards(&[(GpuVendor::Amd, "0000:04:00.0")]);
    STAND_IN_CARDS.set(one).unwrap();
    let said = crate::setup::problems();
    if !::amf::is_installed() {
        let amf = (said.iter()).find(|p| p.problem.contains("AMF is not installed"));
        assert!(
            amf.is_some_and(|p| p.warning && p.fix.contains("install AMF")),
            "{said:?}"
        );
    }
    let on = (said.iter()).find(|p| p.problem.contains("RIVET_OPENCL_DECODE is on"));
    assert!(on.is_some_and(|p| p.warning), "{said:?}");
}

#[test]
fn a_host_with_several_cards_uses_the_one_asked_for() {
    with_stand_ins(
        &[AMF, VULKAN],
        "amf_standin_tests::on_several_cards",
        &[
            ("STANDIN_AMF", "polaris12,navi33"),
            (
                "STANDIN_VULKAN",
                "8086@00:02.0=9,1002@43:00.0=1,1002@04:00.0=0",
            ),
        ],
    );
}
#[test]
#[ignore = "run by a_host_with_several_cards_uses_the_one_asked_for"]
fn on_several_cards() {
    let s = StandIn::new();
    let (kept, misuse) = unsafe {
        type Count = extern "C" fn() -> usize;
        let lib = libloading::Library::new("libvulkan.so.1").unwrap();
        let kept: Count = *lib.get(b"standin_vulkan_kept").unwrap();
        let misuse: Count = *lib.get(b"standin_vulkan_misuse").unwrap();
        std::mem::forget(lib);
        (kept, misuse)
    };
    let two = cards(&[
        (GpuVendor::Amd, "0000:04:00.0"),
        (GpuVendor::Amd, "0000:43:00.0"),
    ]);
    STAND_IN_CARDS.set(two.clone()).unwrap();
    round_trip(&s, VideoCodec::H264, EIGHT, (176, 144), 0);
    round_trip(&s, VideoCodec::H264, EIGHT, (176, 144), 1);
    round_trip(&s, VideoCodec::Av1, DEEP, (176, 144), 1);
    // Each card for what it has, and the host for what some card has.
    assert!(!amf_dec::card_supports("av1", 0) && amf_dec::card_supports("av1", 1));
    assert_eq!(amf_dec::probe_decode_caps(), ["h264", "hevc", "vp9", "av1"]);
    assert_eq!(decode::decode_capable_gpu_indices("av1"), [1]);
    assert_eq!(decode::decode_capable_gpu_indices("h264"), [0, 1]);
    // A job for the old card that it refuses goes to its neighbour.
    let av1 = EncoderConfig {
        gpu_vendor: Some(GpuVendor::Amd),
        gpu_index: Some(0),
        ..config(VideoCodec::Av1, EIGHT, 176, 144)
    };
    drop(encode::select_encoder(av1, None).unwrap());
    assert_eq!(s.card(), 1);
    // A card that Vulkan does not show is an error, and not another card.
    let e = open_vulkan_card("0000:05:00.0");
    assert!(e.err().unwrap().to_string().contains("05:00.0"));
    s.clean();
    assert_eq!((misuse(), kept()), (0, 0), "Vulkan");
}

/// An Arc beside an AMD card that has no AMF runtime.
#[cfg(feature = "qsv")]
#[test]
fn an_arc_s_decode_block_comes_before_an_amd_card_s_general_cores() {
    with_stand_ins(
        &[OPENCL],
        "amf_standin_tests::on_an_arc_and_an_amd_card",
        &[
            ("STANDIN_OPENCL", "rusticl"),
            ("STANDIN_CHIP", "polaris12"),
            ("RIVET_OPENCL_DECODE", "1"),
        ],
    );
}
#[cfg(feature = "qsv")]
#[test]
#[ignore = "run by an_arc_s_decode_block_comes_before_an_amd_card_s_general_cores"]
fn on_an_arc_and_an_amd_card() {
    /// Keeps the messages of what is logged.
    #[derive(Clone, Default)]
    struct Log(std::sync::Arc<std::sync::Mutex<Vec<String>>>);
    impl tracing::field::Visit for Log {
        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
            if field.name() == "message" {
                self.0.lock().unwrap().push(format!("{value:?}"));
            }
        }
    }
    impl tracing::Subscriber for Log {
        fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
            true
        }
        fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }
        fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
        fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
        fn event(&self, event: &tracing::Event<'_>) {
            event.record(&mut self.clone());
        }
        fn enter(&self, _: &tracing::span::Id) {}
        fn exit(&self, _: &tracing::span::Id) {}
    }
    let _ = crate::compute::hip_tests::hook("libOpenCL.so.1");
    let two = cards(&[
        (GpuVendor::Amd, "0000:04:00.0"),
        (GpuVendor::Intel, "0000:00:02.0"),
    ]);
    STAND_IN_CARDS.set(two).unwrap();
    let log = Log::default();
    let _on = tracing::subscriber::set_default(log.clone());
    let info = info("av1", EIGHT, 176, 144);
    drop(decode::create_decoder_on("av1", info.clone(), None).unwrap());
    let said = std::mem::take(&mut *log.0.lock().unwrap());
    let at = |what: &str| said.iter().position(|m| m.contains(what));
    let arc = at("QSV decoder engaged").expect("the Arc was not tried");
    assert!(
        at("general cores (").is_none_or(|amd| arc < amd),
        "{said:?}"
    );
    // The AMD card, when it is the one asked for.
    drop(decode::create_decoder_on("av1", info, Some(0)).unwrap());
    let said = log.0.lock().unwrap();
    assert!(
        said.iter().any(|m| m.contains("general cores (")),
        "{said:?}"
    );
}
