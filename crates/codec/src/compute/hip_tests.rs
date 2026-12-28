//! Decoding and encoding through HIP, with `hip_standin.rs` for AMD's runtime.
//!
//! All but AMD's own parts is as on a card: the library is found and loaded by
//! name, the card by its PCI address, the kernels in the committed bundle. The
//! kernels' bodies then run on the CPU. What it cannot show is that the
//! machine code in the bundle does as they do; that needs a card.

use std::collections::HashMap;
use std::ffi::{CStr, c_char};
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

/// Compiles the stand-in and runs [`through_the_stand_in`] in a process whose
/// loader finds it.
#[test]
#[cfg(unix)]
fn hip_decodes_and_encodes_through_a_stand_in() {
    let dir = std::env::temp_dir().join(format!("rivet-hip-standin-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let rustc = std::env::var_os("CARGO")
        .map(|c| std::path::PathBuf::from(c).with_file_name("rustc"))
        .filter(|r| r.exists())
        .unwrap_or_else(|| "rustc".into());
    let built = Command::new(rustc)
        .args([
            "--edition",
            "2024",
            "--crate-type",
            "cdylib",
            "-Copt-level=2",
        ])
        .args(["-A", "nonstandard_style", "-o"])
        .arg(dir.join("libamdhip64.so.7"))
        .arg(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/src/compute/hip_standin.rs"
        ))
        .output()
        .expect("rustc");
    let err = String::from_utf8_lossy(&built.stderr);
    assert!(built.status.success(), "{err}");
    let ran = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "--ignored", "--nocapture"])
        .arg("compute::hip_tests::through_the_stand_in")
        .env("LD_LIBRARY_PATH", &dir)
        .env("DYLD_LIBRARY_PATH", &dir)
        .env("RIVET_HIP_DECODE", "1")
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let out = String::from_utf8_lossy(&ran.stdout);
    let err = String::from_utf8_lossy(&ran.stderr);
    assert!(
        ran.status.success() && out.contains("1 passed"),
        "{out}\n{err}"
    );
}

fn clip(n: usize, w: usize, h: usize, format: PixelFormat) -> Vec<VideoFrame> {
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
                let v = (x * 2 + y + t * 3 + p * 40) % 160 + 40 + 50 * inside as usize;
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

#[test]
#[ignore = "run by hip_decodes_and_encodes_through_a_stand_in, with a stand-in for ROCm"]
fn through_the_stand_in() {
    // SAFETY: the stand-in's own functions; `hip.rs` keeps it loaded.
    let lib = unsafe { libloading::Library::new("libamdhip64.so.7") }.unwrap();
    let (launches, kept) = unsafe {
        type Launch = unsafe extern "C" fn(*const c_char, usize, u32, u32);
        (*lib.get::<extern "C" fn(Launch)>(b"standin_launch").unwrap())(run);
        (
            *lib.get::<extern "C" fn() -> i64>(b"standin_launches")
                .unwrap(),
            *lib.get::<extern "C" fn() -> usize>(b"standin_kept")
                .unwrap(),
        )
    };
    assert!(Runtime::Hip.decodes() && !Runtime::Hip.encodes());

    // The card is found by its slot, not by the order of the system's list.
    let card = |pci: &str| GpuDevice {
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
    };
    assert_eq!(Runtime::Hip.ordinal(&card("04:00.0")).unwrap(), 1);
    assert_eq!(Runtime::Hip.ordinal(&card("43:00.0")).unwrap(), 0);
    let e = Runtime::Hip.ordinal(&card("05:00.0")).unwrap_err();
    assert!(e.to_string().contains("05:00.0"), "{e:#}");
    let e = Context::on(Runtime::Hip, 7).err().unwrap();
    assert!(format!("{e:#}").contains("hipDeviceGet"), "{e:#}");
    assert!(format!("{e:#}").contains("hipErrorInvalidDevice"), "{e:#}");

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
            // Card 1: HIP's threads start out on card 0.
            let got = encoded(encoder(Runtime::Hip, config, 1).unwrap(), &frames);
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
                color_metadata: Default::default(),
            };
            let software: Box<dyn Decoder> = match codec {
                VideoCodec::Av1 => Box::new(decode::av1_sw::Av1Decoder::new(info.clone()).unwrap()),
                _ => Box::new(decode::h26x_sw::H26xDecoder::new(info.clone()).unwrap()),
            };
            let want = decoded(software, &got);
            assert_eq!(want.len(), frames.len(), "{what}");
            let before = launches();
            let shown = decoded(decoder(Runtime::Hip, label, info, 1, 1).unwrap(), &got);
            assert!(launches() > before, "{what}: nothing decoded on the card");
            assert!(shown == want, "{what}: pictures");
        }
    }
    assert_eq!(kept(), 0, "left on the card");
}
