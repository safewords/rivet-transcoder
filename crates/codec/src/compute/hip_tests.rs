//! Decoding and encoding on AMD's cards through HIP and through `OpenCL`, with
//! `hip_standin.rs` and `ocl_standin.rs` for the drivers.
//!
//! All but AMD's own parts is as on a card: the library is found and loaded by
//! name, the card by its PCI address, the kernels in what is committed. The
//! kernels' bodies then run on the CPU. What it cannot show is that the
//! machine code and the SPIR-V do as they do; that needs a card.

use std::collections::HashMap;
use std::ffi::{CStr, c_char};
#[cfg(unix)]
use std::process::Command;
use std::sync::Mutex;

use bytes::Bytes;

use super::*;
use crate::frame::{ColorSpace, PixelFormat, VideoFrame};

type Body = unsafe fn(*const u8, u32);

/// The CPU's body of every kernel launched so far, by name.
static BODIES: Mutex<Option<HashMap<&'static str, Body>>> = Mutex::new(None);

/// What the device was asked to run: the driver is only told the name.
pub(super) fn launched(name: &'static str, body: Body) {
    let mut bodies = BODIES.lock().unwrap_or_else(|p| p.into_inner());
    bodies.get_or_insert_default().insert(name, body);
}

unsafe extern "C" fn run(name: *const c_char, params: usize, first: u32, count: u32) {
    let name = unsafe { CStr::from_ptr(name) }.to_str().unwrap();
    let body = BODIES.lock().unwrap().as_ref().unwrap()[name];
    // Last item first: a launch has no order.
    for i in (0..count).rev() {
        unsafe { body(params as *const u8, first + i) };
    }
}

/// Compiles the stand-ins (source under `src` or by its full path, name of the
/// library), and runs the ignored test `name` in a process whose loader finds
/// them. Rivet's own switches and the cards of this machine are not the test's.
#[cfg(unix)]
pub(crate) fn with_stand_ins(libraries: &[(&str, &str)], name: &str, env: &[(&str, &str)]) {
    static NTH: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let nth = NTH.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("rivet-standin-{}-{nth}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let rustc = std::env::var_os("CARGO")
        .map(|c| std::path::PathBuf::from(c).with_file_name("rustc"))
        .filter(|r| r.exists())
        .unwrap_or_else(|| "rustc".into());
    for (source, library) in libraries {
        let built = Command::new(&rustc)
            .args(["--edition", "2024", "--crate-type", "cdylib"])
            .args(["-Copt-level=2", "-A", "nonstandard_style", "-o"])
            .arg(dir.join(library))
            .arg(std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src")).join(source))
            .output()
            .expect("rustc");
        let err = String::from_utf8_lossy(&built.stderr);
        assert!(built.status.success(), "{source}: {err}");
    }
    let mut child = Command::new(std::env::current_exe().unwrap());
    for (key, _) in std::env::vars_os() {
        let key_text = key.to_string_lossy();
        if key_text.starts_with("RIVET_") || key_text.starts_with("TRANSCODE_") {
            child.env_remove(&key);
        }
    }
    let ran = child
        .args(["--exact", "--ignored", "--nocapture", name])
        .env("LD_LIBRARY_PATH", &dir)
        .env("DYLD_LIBRARY_PATH", &dir)
        .envs(env.iter().copied())
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let out = String::from_utf8_lossy(&ran.stdout);
    let err = String::from_utf8_lossy(&ran.stderr);
    assert!(
        ran.status.success() && out.contains("1 passed"),
        "{name} {env:?}: {}\n{out}\n{err}",
        ran.status
    );
}

/// Runs [`through_the_stand_in`] with HIP's.
#[test]
#[cfg(unix)]
fn hip_decodes_and_encodes_through_a_stand_in() {
    with_stand_ins(
        &[("compute/hip_standin.rs", "libamdhip64.so.7")],
        "compute::hip_tests::through_the_stand_in",
        &[("RIVET_HIP_DECODE", "1")],
    );
}

/// ROCm's `OpenCL` and Mesa's, on the chips they are for.
#[test]
#[cfg(unix)]
fn opencl_decodes_and_encodes_on_amd_through_a_stand_in() {
    std::thread::scope(|s| {
        for (driver, chip) in [
            ("rocm", "gfx1100"),
            ("rocm", "gfx803"),
            ("rusticl", "polaris12"),
        ] {
            s.spawn(move || {
                with_stand_ins(
                    &[("compute/ocl_standin.rs", "libOpenCL.so.1")],
                    "compute::hip_tests::opencl_through_the_stand_in",
                    &[
                        ("STANDIN_OPENCL", driver),
                        ("STANDIN_CHIP", chip),
                        ("RIVET_OPENCL_DECODE", "1"),
                    ],
                );
            });
        }
    });
}

/// An RX 550 with both drivers installed, where ROCm's has no code for the
/// chip; and a driver that gives no shared memory.
#[test]
#[cfg(unix)]
fn opencl_uses_the_driver_that_can_run_the_card() {
    with_stand_ins(
        &[("compute/ocl_standin.rs", "libOpenCL.so.1")],
        "compute::hip_tests::opencl_picks_a_driver",
        &[("STANDIN_OPENCL", "both"), ("STANDIN_CHIP", "gfx801")],
    );
}

/// The same with a ROCm that knows the chip and refuses the code: Mesa's
/// driver does the work.
#[test]
#[cfg(unix)]
fn opencl_goes_on_to_the_next_driver() {
    with_stand_ins(
        &[("compute/ocl_standin.rs", "libOpenCL.so.1")],
        "compute::hip_tests::opencl_starts_on_the_second_driver",
        &[
            ("STANDIN_OPENCL", "both"),
            ("STANDIN_CHIP", "gfx1100"),
            ("STANDIN_BUILD", "fails-on-rocm"),
        ],
    );
}

pub(crate) fn clip(n: usize, w: usize, h: usize, format: PixelFormat) -> Vec<VideoFrame> {
    let deep = format == PixelFormat::Yuv420p10le;
    let frame = |t: usize| {
        let mut out = Vec::new();
        for (p, (w, h)) in [(w, h), (w / 2, h / 2), (w / 2, h / 2)]
            .into_iter()
            .enumerate()
        {
            for (y, x) in (0..h).flat_map(|y| (0..w).map(move |x| (y, x))) {
                // A slope that moves, and a block that moves over it.
                let (bx, by) = ((t * 5 + 9) % w, (t * 3 + 7) % h);
                let inside = (bx..bx + w / 4).contains(&x) && (by..by + h / 4).contains(&y);
                let v = (x * 2 + y + t * 3 + p * 40) % 160 + 40 + 50 * usize::from(inside);
                if deep {
                    out.extend_from_slice(&((v * 4 + (x ^ y) % 4) as u16).to_le_bytes());
                } else {
                    out.push(v as u8);
                }
            }
        }
        let bytes = Bytes::from(out);
        let (w, h) = (w as u32, h as u32);
        VideoFrame::new(bytes, w, h, format, ColorSpace::Bt709, t as u64)
    };
    (0..n).map(frame).collect()
}

fn encoded(mut e: Box<dyn Encoder>, frames: &[VideoFrame]) -> Vec<Bytes> {
    let mut out = Vec::new();
    for f in frames {
        e.send_frame(f).unwrap();
        while let Some(p) = e.receive_packet().unwrap() {
            out.push(p.data);
        }
    }
    e.flush().unwrap();
    while let Some(p) = e.receive_packet().unwrap() {
        out.push(p.data);
    }
    out
}

fn decoded(mut d: Box<dyn Decoder>, packets: &[Bytes]) -> Vec<Bytes> {
    let mut out = Vec::new();
    for p in packets {
        d.push_sample(p).unwrap();
        while let Some(f) = d.decode_next().unwrap() {
            out.push(f.data);
        }
    }
    d.finish().unwrap();
    while let Some(f) = d.decode_next().unwrap() {
        out.push(f.data);
    }
    out
}

fn card(pci: &str) -> GpuDevice {
    GpuDevice {
        vendor: GpuVendor::Amd,
        name: "stand-in".into(),
        index: 0,
        vendor_index: 0,
        generation: String::new(),
        pci_id: String::new(),
        vram_mib: 0,
        serial: None,
        host_pci_address: pci.into(),
        vendor_id_hex: String::new(),
    }
}

/// Hands the stand-in what runs a kernel, and takes its counters: launches so
/// far, and what was not given back. The library stays loaded.
pub(crate) fn hook(library: &str) -> (extern "C" fn() -> i64, extern "C" fn() -> usize) {
    // SAFETY: the stand-in's own functions, with these signatures.
    unsafe {
        type Launch = unsafe extern "C" fn(*const c_char, usize, u32, u32);
        let lib = libloading::Library::new(library).unwrap();
        (*lib.get::<extern "C" fn(Launch)>(b"standin_launch").unwrap())(run);
        let launches = *lib.get(b"standin_launches").unwrap();
        let kept = *lib.get(b"standin_kept").unwrap();
        std::mem::forget(lib);
        (launches, kept)
    }
}

#[test]
#[ignore = "run by hip_decodes_and_encodes_through_a_stand_in, with a stand-in for ROCm"]
fn through_the_stand_in() {
    let (launches, kept) = hook("libamdhip64.so.7");
    assert!(Runtime::Hip.decodes() && !Runtime::Hip.encodes());

    // The card is found by its slot, not by the order of the system's list.
    assert_eq!(Runtime::Hip.ordinal(&card("04:00.0")).unwrap(), 1);
    assert_eq!(Runtime::Hip.ordinal(&card("43:00.0")).unwrap(), 0);
    let e = Runtime::Hip.ordinal(&card("05:00.0")).unwrap_err();
    assert!(e.to_string().contains("05:00.0"), "{e:#}");
    let e = Context::on(Runtime::Hip, 7).err().unwrap();
    assert!(format!("{e:#}").contains("hipDeviceGet"), "{e:#}");
    assert!(format!("{e:#}").contains("hipErrorInvalidDevice"), "{e:#}");

    // Card 1: HIP's threads start out on card 0.
    every_codec(Runtime::Hip, 1, launches);
    assert_eq!(kept(), 0, "left on the card");
}

#[test]
#[ignore = "run by opencl_decodes_and_encodes_on_amd_through_a_stand_in"]
fn opencl_through_the_stand_in() {
    let (launches, kept) = hook("libOpenCL.so.1");
    assert!(Runtime::OpenCl.decodes() && !Runtime::OpenCl.encodes());
    assert!(!Runtime::Hip.decodes());
    let at = |pci| Runtime::OpenCl.ordinal(&card(pci));
    let (first, second) = (at("43:00.0").unwrap(), at("04:00.0").unwrap());
    assert_ne!(first, second);
    assert!(at("05:00.0").unwrap_err().to_string().contains("05:00.0"));
    // Windows does not say where a card is: by its place among AMD's.
    assert_eq!(at("").unwrap(), first);

    // Two at once on one card, whose buffers come and go in one context.
    std::thread::scope(|s| {
        for _ in 0..2 {
            s.spawn(|| every_codec(Runtime::OpenCl, second, launches));
        }
    });
    assert_eq!(kept(), 0, "left on the card");
}

#[test]
#[ignore = "run by opencl_uses_the_driver_that_can_run_the_card"]
fn opencl_picks_a_driver() {
    let _ = hook("libOpenCL.so.1");
    // ROCm's are cards 0 and 1, Mesa's 2 and 3.
    assert_eq!(Runtime::OpenCl.ordinal(&card("43:00.0")).unwrap(), 2);
    assert_eq!(Runtime::OpenCl.ordinal(&card("04:00.0")).unwrap(), 3);
    assert_eq!(Runtime::OpenCl.ordinal(&card("")).unwrap(), 2);
    // Without Mesa's there is none, and the error says what is wrong.
    unsafe { std::env::set_var("STANDIN_OPENCL", "rocm") };
    let e = Runtime::OpenCl.ordinal(&card("04:00.0")).unwrap_err();
    assert!(e.to_string().contains("gfx801"), "{e:#}");
    unsafe { std::env::set_var("STANDIN_OPENCL", "nosvm") };
    let e = Runtime::OpenCl.ordinal(&card("04:00.0")).unwrap_err();
    assert!(e.to_string().contains("shared virtual memory"), "{e:#}");
}

#[test]
#[ignore = "run by opencl_goes_on_to_the_next_driver"]
fn opencl_starts_on_the_second_driver() {
    let (_, kept) = hook("libOpenCL.so.1");
    let card = card("04:00.0");
    assert_eq!(Runtime::OpenCl.ordinal(&card).unwrap(), 1);
    let config = EncoderConfig {
        width: 176,
        height: 144,
        pixel_format: PixelFormat::Yuv420p,
        codec: VideoCodec::H264,
        ..Default::default()
    };
    let start = |at| Ok((at, encoder(Runtime::OpenCl, config.clone(), at)?));
    let (at, encoder) = Runtime::OpenCl.start(&card, start).unwrap();
    assert_eq!(at, 3);
    drop(encoder);
    assert_eq!(kept(), 0, "left on the card");
}

/// Every codec at both depths on a card against the same on the CPU: packets
/// when encoding, pictures when decoding.
fn every_codec(runtime: Runtime, ordinal: u32, launches: extern "C" fn() -> i64) {
    for (codec, label) in [
        (VideoCodec::H264, "h264"),
        (VideoCodec::H265, "hevc"),
        (VideoCodec::Av1, "av1"),
    ] {
        for format in [PixelFormat::Yuv420p, PixelFormat::Yuv420p10le] {
            let what = format!("{label} {format:?}");
            let frames = clip(5, 176, 144, format);
            let config = EncoderConfig {
                width: 176,
                height: 144,
                frame_rate: 30.0,
                pixel_format: format,
                codec,
                threads: 1,
                ..Default::default()
            };
            let host: Box<dyn Encoder> = match codec {
                VideoCodec::Av1 => Box::new(
                    encode::av1_sw::Av1Encoder::on_device(
                        config.clone(),
                        Arc::new(|| Ok(Box::new(av1::gpu::device::HostDevice::new(2)) as _)),
                    )
                    .unwrap(),
                ),
                _ => Box::new(
                    encode::h26x_sw::H26xEncoder::on_device(
                        config.clone(),
                        Arc::new(|| Ok(Box::new(h26x::gpu::device::HostDevice::new(2)) as _)),
                    )
                    .unwrap(),
                ),
            };
            let want = encoded(host, &frames);
            let before = launches();
            let got = encoded(encoder(runtime, config, ordinal).unwrap(), &frames);
            assert!(launches() > before, "{what}: nothing encoded on the card");
            assert!(got == want, "{what}: packets");

            let info = StreamInfo {
                codec: label.into(),
                width: 176,
                height: 144,
                frame_rate: 30.0,
                duration: 0.0,
                pixel_format: format,
                color_space: ColorSpace::Bt709,
                total_frames: 0,
                bitrate: 0,
                color_metadata: crate::frame::ColorMetadata::default(),
            };
            let software: Box<dyn Decoder> = match codec {
                VideoCodec::Av1 => Box::new(decode::av1_sw::Av1Decoder::new(info.clone()).unwrap()),
                _ => Box::new(decode::h26x_sw::H26xDecoder::new(info.clone()).unwrap()),
            };
            let want = decoded(software, &got);
            assert_eq!(want.len(), frames.len(), "{what}");
            let before = launches();
            let shown = decoded(decoder(runtime, label, info, 1, ordinal).unwrap(), &got);
            assert!(launches() > before, "{what}: nothing decoded on the card");
            assert!(shown == want, "{what}: pictures");
        }
    }
}
