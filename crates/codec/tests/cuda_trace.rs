//! Finds the first launch after which a card's memory is not what the same
//! kernels make on the CPU: what to run when `cuda_encode` says that a packet
//! is not the host's.
//!
//! ```sh
//! TRACE=av1 cargo test --release -p rivet-codec --features nvidia --test cuda_trace -- --ignored --nocapture
//! ```
//!
//! `TRACE` is `h264`, `hevc` or `av1`; `TRACE_SIZE=322x182`, `TRACE_DEEP=1`
//! and `TRACE_FRAMES=3` say what is encoded, and `TRACE_SKIP=av1_enc_pack`
//! names kernels whose output may differ in its order. New memory is zeroed on both, so
//! a kernel that reads what nothing wrote is not what this finds.
#![cfg(feature = "nvidia")]

use std::collections::{BTreeMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use codec::decode::cuda::CudaDevice;
use codec::encode::{Encoder, EncoderConfig, av1_sw::Av1Encoder, cuda, h26x_sw::H26xEncoder};
use codec::frame::{ColorSpace, PixelFormat, VideoCodec, VideoFrame};

/// What one launch left: its kernel, and each buffer's hash by the number of
/// its allocation.
struct Step {
    what: String,
    bufs: BTreeMap<usize, (usize, u64)>,
}

#[derive(Default)]
struct Log {
    steps: Vec<Step>,
    /// Allocations that hold addresses (parameter blocks), which differ.
    params: HashSet<usize>,
    /// The contents of the buffers wanted, after the launch wanted.
    want: Option<(usize, usize)>,
    got: Vec<u8>,
}

macro_rules! traced {
    ($name:ident, $m:path) => {
        mod $name {
            use super::*;
            use device::{Buf, Device, DeviceResult, Kernel, Read};
            use $m as device;

            pub struct Traced {
                pub inner: Box<dyn Device>,
                pub log: Arc<Mutex<Log>>,
                pub live: BTreeMap<usize, Buf>,
                pub next: usize,
            }

            impl Device for Traced {
                fn alloc(&mut self, len: usize) -> DeviceResult<Buf> {
                    let b = self.inner.alloc(len)?;
                    self.inner.fill(b, 0, len, 0)?;
                    self.live.insert(self.next, b);
                    self.next += 1;
                    Ok(b)
                }
                fn free(&mut self, b: Buf) {
                    self.live.retain(|_, l| l.ptr != b.ptr);
                    self.inner.free(b)
                }
                fn upload(&mut self, d: Buf, o: usize, data: &[u8]) -> DeviceResult<()> {
                    self.inner.upload(d, o, data)
                }
                fn fill(&mut self, d: Buf, o: usize, l: usize, v: u8) -> DeviceResult<()> {
                    self.inner.fill(d, o, l, v)
                }
                fn download(&mut self, s: Buf, o: usize, out: &mut [u8]) -> DeviceResult<()> {
                    self.inner.download(s, o, out)
                }
                fn read(&mut self, s: Buf, o: usize, l: usize) -> DeviceResult<Read> {
                    self.inner.read(s, o, l)
                }
                fn take(&mut self, r: Read, out: &mut [u8]) -> DeviceResult<()> {
                    self.inner.take(r, out)
                }
                fn finish(&mut self) -> DeviceResult<()> {
                    self.inner.finish()
                }
                fn run(&mut self, k: &Kernel, p: Buf, first: u32, n: u32) -> DeviceResult<()> {
                    self.inner.run(k, p, first, n)?;
                    let mut log = self.log.lock().unwrap();
                    let mut bufs = BTreeMap::new();
                    for (&i, &b) in &self.live {
                        if (b.ptr..b.ptr + b.len as u64).contains(&p.ptr) {
                            log.params.insert(i);
                        }
                        let mut v = vec![0; b.len];
                        self.inner.download(b, 0, &mut v)?;
                        let mut h = DefaultHasher::new();
                        v.hash(&mut h);
                        bufs.insert(i, (b.len, h.finish()));
                        if log.want == Some((log.steps.len(), i)) {
                            log.got = v;
                        }
                    }
                    let what = format!("{} items {first}+{n}", k.name);
                    log.steps.push(Step { what, bufs });
                    Ok(())
                }
            }

            pub fn wrap(inner: Box<dyn Device>, log: &Arc<Mutex<Log>>) -> Box<dyn Device> {
                Box::new(Traced {
                    inner,
                    log: log.clone(),
                    live: BTreeMap::new(),
                    next: 0,
                })
            }
        }
    };
}
traced!(h26x_device, h26x::gpu::device);
traced!(av1_device, av1::gpu::device);

fn frames(n: usize, w: usize, h: usize, deep: bool) -> Vec<VideoFrame> {
    let format = if deep {
        PixelFormat::Yuv420p10le
    } else {
        PixelFormat::Yuv420p
    };
    (0..n)
        .map(|t| {
            let mut out = Vec::new();
            for p in 0..3 {
                let (w, h) = if p == 0 {
                    (w, h)
                } else {
                    (w.div_ceil(2), h.div_ceil(2))
                };
                for y in 0..h {
                    for x in 0..w {
                        let (u, v) = (x + 3 * t, y + t);
                        let moving = (x + 400 - 5 * t) % 160 < 40 && y % 90 < 40;
                        let base = (u / 3 + v / 2 + 40 * p) % 180 + if moving { 40 } else { 0 };
                        let s = base + (((u * 7) ^ (v * 13)) & 15);
                        if deep {
                            out.extend_from_slice(&((s * 4) as u16).to_le_bytes());
                        } else {
                            out.push(s as u8);
                        }
                    }
                }
            }
            VideoFrame::new(
                Bytes::from(out),
                w as u32,
                h as u32,
                format,
                ColorSpace::Bt709,
                t as u64,
            )
        })
        .collect()
}

/// Encodes, on the card or the host, and gives what every launch left.
fn trace(codec: VideoCodec, on_card: bool, want: Option<(usize, usize)>) -> Arc<Mutex<Log>> {
    let var = |n: &str| std::env::var(n).ok();
    let size = var("TRACE_SIZE").unwrap_or("322x182".into());
    let (w, h) = size.split_once('x').expect("WxH");
    let (w, h): (usize, usize) = (w.parse().unwrap(), h.parse().unwrap());
    let n = var("TRACE_FRAMES").map_or(3, |v| v.parse().unwrap());
    let clip = frames(n, w, h, var("TRACE_DEEP").is_some());
    let log = Arc::new(Mutex::new(Log {
        want,
        ..Default::default()
    }));
    let config = EncoderConfig {
        width: w as u32,
        height: h as u32,
        pixel_format: clip[0].format,
        codec,
        threads: 1,
        ..Default::default()
    };
    let l = log.clone();
    let ptx = cuda::kernels(codec).unwrap();
    let encoder: anyhow::Result<Box<dyn Encoder>> = if codec == VideoCodec::Av1 {
        Av1Encoder::on_device(
            config,
            Arc::new(move || {
                let d: Box<dyn av1::gpu::device::Device> = if on_card {
                    Box::new(CudaDevice::new(0, ptx)?)
                } else {
                    Box::new(av1::gpu::device::HostDevice::new(8))
                };
                Ok(av1_device::wrap(d, &l))
            }),
        )
        .map(|e| Box::new(e) as _)
    } else {
        H26xEncoder::on_device(
            config,
            Arc::new(move || {
                let d: Box<dyn h26x::gpu::device::Device> = if on_card {
                    Box::new(CudaDevice::new(0, ptx)?)
                } else {
                    Box::new(h26x::gpu::device::HostDevice::new(8))
                };
                Ok(h26x_device::wrap(d, &l))
            }),
        )
        .map(|e| Box::new(e) as _)
    };
    let mut encoder = encoder.unwrap();
    for f in &clip {
        if let Err(e) = encoder.send_frame(f) {
            println!("(card: {on_card}) {e:#}");
            return log;
        }
    }
    if let Err(e) = encoder.flush() {
        println!("(card: {on_card}) {e:#}");
    }
    log
}

#[test]
#[ignore = "a tool for a card, see the top of the file"]
fn where_a_card_first_differs() {
    let codec = match std::env::var("TRACE").as_deref() {
        Ok("h264") => VideoCodec::H264,
        Ok("av1") => VideoCodec::Av1,
        _ => VideoCodec::H265,
    };
    // `TRACE_DUMP=138:0:file`: what buffer 0 holds after launch 138.
    if let Ok(d) = std::env::var("TRACE_DUMP") {
        let mut d = d.splitn(3, ':');
        let mut n = || d.next().unwrap().to_owned();
        let want = (n().parse().unwrap(), n().parse().unwrap());
        let log = trace(codec, true, Some(want));
        std::fs::write(n(), &log.lock().unwrap().got).unwrap();
        return;
    }
    let (host, card) = (trace(codec, false, None), trace(codec, true, None));
    let (host, card) = (host.lock().unwrap(), card.lock().unwrap());
    println!(
        "{} launches, {} on the card",
        host.steps.len(),
        card.steps.len()
    );
    let mut skipped = HashSet::new();
    for (i, (h, c)) in host.steps.iter().zip(&card.steps).enumerate() {
        assert_eq!(h.what, c.what, "launch {i}");
        let wrong: Vec<usize> = h
            .bufs
            .iter()
            .filter(|(n, v)| {
                !host.params.contains(n) && !skipped.contains(*n) && c.bufs.get(n) != Some(v)
            })
            .map(|(n, _)| *n)
            .collect();
        if wrong.is_empty() {
            continue;
        }
        println!("launch {i}, {}: buffers {wrong:?} differ", h.what);
        // What a kernel puts in the order its items happen to run.
        let skip = std::env::var("TRACE_SKIP").unwrap_or_default();
        if skip.split(',').any(|k| h.what.split(' ').next() == Some(k)) {
            skipped.extend(wrong);
            continue;
        }
        for &b in wrong.iter().take(4) {
            let (x, y) = (
                trace(codec, false, Some((i, b))),
                trace(codec, true, Some((i, b))),
            );
            let (x, y) = (x.lock().unwrap(), y.lock().unwrap());
            let at: Vec<usize> = (0..x.got.len()).filter(|&k| x.got[k] != y.got[k]).collect();
            println!(
                "buffer {b}, {} bytes: {} differ, from {} to {}",
                x.got.len(),
                at.len(),
                at[0],
                at[at.len() - 1]
            );
            for &k in at.iter().step_by(at.len().div_ceil(5)) {
                let s = k & !15;
                let e = (s + 32).min(x.got.len());
                println!(
                    "  at {s}: host {:02x?}\n  at {s}: card {:02x?}",
                    &x.got[s..e],
                    &y.got[s..e]
                );
            }
        }
        return;
    }
    println!("the same after every launch");
}
