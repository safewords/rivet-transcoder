//! The device against a stand-in for the CUDA driver.
//!
//! The stand-in keeps a stream as a list of work and does none of it before
//! something waits, which is the least a driver promises: whatever this
//! crate assumes finished that a card may not have reached yet shows as
//! wrong data here. "Device" memory is ordinary memory, and a "kernel" is a
//! Rust function found by name.
//!
//! What it cannot show is that a card runs the PTX as the host runs the same
//! source; that needs a card.

use std::cell::RefCell;
use std::collections::HashSet;
use std::ffi::{CStr, c_char, c_void};

use super::api::*;
use super::device::{Context, CudaDevice, Ptx};

type Work = Box<dyn FnOnce()>;

#[derive(Default)]
struct Driver {
    current: Vec<usize>,
    stream: Vec<Work>,
    memory: HashSet<u64>,
    pinned: HashSet<usize>,
    events: HashSet<usize>,
    out_of_memory_after: Option<usize>,
    misuse: Vec<String>,
}

thread_local! {
    static DRIVER: RefCell<Driver> = RefCell::default();
}

fn with<T>(f: impl FnOnce(&mut Driver) -> T) -> T {
    DRIVER.with(|d| f(&mut d.borrow_mut()))
}

/// Queues work, noting a call made with no context current.
fn queue(what: &str, w: Work) -> CUresult {
    with(|d| {
        if d.current.is_empty() {
            d.misuse.push(format!("{what} without a context"));
        }
        d.stream.push(w);
    });
    0
}

fn run_stream() {
    for w in with(|d| std::mem::take(&mut d.stream)) {
        w();
    }
}

#[repr(C)]
struct AddParams {
    dst: *mut u32,
    add: u64,
}

/// `dst[item] += add`, the stand-in's one kernel.
unsafe fn add(params: *const AddParams, item: u32) {
    unsafe {
        let p = &*params;
        *p.dst.add(item as usize) += p.add as u32;
    }
}

unsafe extern "C" fn ok_init(_: u32) -> CUresult {
    0
}
unsafe extern "C" fn device_get(dev: *mut CUdevice, ordinal: i32) -> CUresult {
    unsafe { *dev = ordinal };
    if ordinal == 0 { 0 } else { 101 }
}
unsafe extern "C" fn ctx_create(ctx: *mut CUcontext, _: u32, _: CUdevice) -> CUresult {
    unsafe { *ctx = 0x1000 as CUcontext };
    with(|d| d.current.push(0x1000));
    0
}
unsafe extern "C" fn ctx_destroy(_: CUcontext) -> CUresult {
    0
}
unsafe extern "C" fn ctx_push(ctx: CUcontext) -> CUresult {
    with(|d| d.current.push(ctx as usize));
    0
}
unsafe extern "C" fn ctx_pop(_: *mut CUcontext) -> CUresult {
    with(|d| d.current.pop());
    0
}
unsafe extern "C" fn module_load(
    module: *mut CUmodule,
    image: *const c_void,
    n: u32,
    options: *mut i32,
    values: *mut *mut c_void,
) -> CUresult {
    unsafe {
        *module = 0x2000 as CUmodule;
        if CStr::from_ptr(image.cast()).to_bytes() == b"bad" {
            assert_eq!((n, *options), (2, JIT_ERROR_LOG_BUFFER));
            let log = b"line 1: nonsense\0";
            std::ptr::copy_nonoverlapping(log.as_ptr(), (*values).cast(), log.len());
            return 218;
        }
    }
    0
}
unsafe extern "C" fn module_function(
    f: *mut CUfunction,
    _: CUmodule,
    name: *const c_char,
) -> CUresult {
    if unsafe { CStr::from_ptr(name) }.to_bytes() != b"add" {
        return 500;
    }
    unsafe { *f = add as unsafe fn(*const AddParams, u32) as CUfunction };
    0
}
unsafe extern "C" fn func_attribute(v: *mut i32, _: i32, _: CUfunction) -> CUresult {
    unsafe { *v = 1024 };
    0
}
unsafe extern "C" fn stream_create(s: *mut CUstream, _: u32) -> CUresult {
    unsafe { *s = 0x3000 as CUstream };
    0
}
unsafe extern "C" fn stream_ok(_: CUstream) -> CUresult {
    0
}
unsafe extern "C" fn stream_sync(_: CUstream) -> CUresult {
    run_stream();
    0
}
unsafe extern "C" fn event_create(e: *mut CUevent, _: u32) -> CUresult {
    let p = Box::into_raw(Box::new(std::cell::Cell::new(false)));
    with(|d| d.events.insert(p as usize));
    unsafe { *e = p.cast() };
    0
}
unsafe extern "C" fn event_destroy(e: CUevent) -> CUresult {
    assert!(with(|d| d.events.remove(&(e as usize))));
    drop(unsafe { Box::from_raw(e.cast::<std::cell::Cell<bool>>()) });
    0
}
unsafe extern "C" fn event_record(e: CUevent, _: CUstream) -> CUresult {
    let done = unsafe { &*e.cast::<std::cell::Cell<bool>>() };
    done.set(false);
    queue("cuEventRecord", Box::new(move || done.set(true)))
}
unsafe extern "C" fn event_query(e: CUevent) -> CUresult {
    let done = unsafe { &*e.cast::<std::cell::Cell<bool>>() }.get();
    if done { 0 } else { NOT_READY }
}
unsafe extern "C" fn event_sync(_: CUevent) -> CUresult {
    run_stream();
    0
}
unsafe extern "C" fn mem_alloc(p: *mut CUdeviceptr, len: usize) -> CUresult {
    let full = with(|d| d.out_of_memory_after.is_some_and(|n| d.memory.len() >= n));
    if full {
        return OUT_OF_MEMORY;
    }
    let mem = Box::leak(vec![0xEEu64; len.div_ceil(8) + 1].into_boxed_slice());
    mem[0] = len.div_ceil(8) as u64 + 1;
    let ptr = unsafe { mem.as_mut_ptr().add(1) } as u64;
    with(|d| d.memory.insert(ptr));
    unsafe { *p = ptr };
    0
}
unsafe extern "C" fn mem_free(p: CUdeviceptr) -> CUresult {
    // Memory the stream may still use must not be freed.
    with(|d| {
        if !d.stream.is_empty() {
            d.misuse.push("cuMemFree with work in the stream".into());
        }
        assert!(d.memory.remove(&p), "freed twice");
    });
    unsafe {
        let base = (p as *mut u64).sub(1);
        let n = *base as usize;
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(base, n)));
    }
    0
}
unsafe extern "C" fn host_alloc(p: *mut *mut c_void, len: usize, _: u32) -> CUresult {
    let mem = Box::leak(vec![len.div_ceil(8) as u64 + 1; len.div_ceil(8) + 1].into_boxed_slice());
    let ptr = unsafe { mem.as_mut_ptr().add(1) };
    with(|d| d.pinned.insert(ptr as usize));
    unsafe { *p = ptr.cast() };
    0
}
unsafe extern "C" fn host_free(p: *mut c_void) -> CUresult {
    assert!(with(|d| d.pinned.remove(&(p as usize))));
    unsafe {
        let base = p.cast::<u64>().sub(1);
        let n = *base as usize;
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(base, n)));
    }
    0
}
unsafe extern "C" fn copy_htod(
    dst: CUdeviceptr,
    src: *const c_void,
    len: usize,
    _: CUstream,
) -> CUresult {
    // Read when the stream gets there, as a card does.
    queue(
        "cuMemcpyHtoDAsync",
        Box::new(move || unsafe {
            std::ptr::copy_nonoverlapping(src.cast::<u8>(), dst as *mut u8, len)
        }),
    )
}
unsafe extern "C" fn copy_dtoh(
    dst: *mut c_void,
    src: CUdeviceptr,
    len: usize,
    _: CUstream,
) -> CUresult {
    queue(
        "cuMemcpyDtoHAsync",
        Box::new(move || unsafe {
            std::ptr::copy_nonoverlapping(src as *const u8, dst.cast::<u8>(), len)
        }),
    )
}
unsafe extern "C" fn memset(dst: CUdeviceptr, v: u8, len: usize, _: CUstream) -> CUresult {
    queue(
        "cuMemsetD8Async",
        Box::new(move || unsafe { std::ptr::write_bytes(dst as *mut u8, v, len) }),
    )
}
#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn launch(
    f: CUfunction,
    gx: u32,
    gy: u32,
    gz: u32,
    bx: u32,
    by: u32,
    bz: u32,
    _: u32,
    _: CUstream,
    args: *mut *mut c_void,
    _: *mut *mut c_void,
) -> CUresult {
    assert_eq!((gy, gz, by, bz), (1, 1, 1, 1));
    let (params, first, count) = unsafe {
        (
            *(*args).cast::<u64>(),
            *(*args.add(1)).cast::<u32>(),
            *(*args.add(2)).cast::<u32>(),
        )
    };
    assert!(gx * bx >= count && (gx - 1) * bx < count);
    let f: unsafe fn(*const AddParams, u32) = unsafe { std::mem::transmute(f) };
    queue(
        "cuLaunchKernel",
        Box::new(move || {
            // The guard the entry point has: the last block may be partial.
            for t in (0..gx * bx).filter(|&t| t < count) {
                unsafe { f(params as *const AddParams, first + t) };
            }
        }),
    )
}
unsafe extern "C" fn error_name(rc: CUresult, name: *mut *const c_char) -> CUresult {
    unsafe {
        *name = match rc {
            OUT_OF_MEMORY => c"CUDA_ERROR_OUT_OF_MEMORY".as_ptr(),
            218 => c"CUDA_ERROR_INVALID_PTX".as_ptr(),
            500 => c"CUDA_ERROR_NOT_FOUND".as_ptr(),
            _ => return 1,
        }
    };
    0
}

const API: Api = Api {
    init: ok_init,
    device_get,
    ctx_create,
    ctx_destroy,
    ctx_push,
    ctx_pop,
    module_load,
    module_function,
    func_attribute,
    stream_create,
    stream_destroy: stream_ok,
    stream_sync,
    event_create,
    event_destroy,
    event_record,
    event_query,
    event_sync,
    mem_alloc,
    mem_free,
    host_alloc,
    host_free,
    copy_htod,
    copy_dtoh,
    memset,
    launch,
    error_name,
};

const PTX: Ptx = Ptx {
    name: "test",
    text: "good",
};

fn device() -> CudaDevice {
    CudaDevice::in_context(Context::create(API, None, 0).unwrap(), PTX).unwrap()
}

/// After a device is gone: nothing leaked, nothing misused.
fn clean() {
    with(|d| {
        assert!(d.misuse.is_empty(), "{:?}", d.misuse);
        assert!(d.current.is_empty() && d.memory.is_empty());
        assert!(d.pinned.is_empty() && d.events.is_empty());
    });
}

fn words(d: &mut CudaDevice, ptr: u64, n: usize) -> Vec<u32> {
    let mut out = vec![0u8; 4 * n];
    d.download(ptr, 4 * n, 0, &mut out).unwrap();
    out.as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_ne_bytes(*b))
        .collect()
}

fn params(dst: u64, add: u64) -> [u8; 16] {
    let mut p = [0; 16];
    p[..8].copy_from_slice(&dst.to_ne_bytes());
    p[8..].copy_from_slice(&add.to_ne_bytes());
    p
}

#[test]
fn a_parameter_block_can_be_rewritten_after_a_launch() {
    let mut d = device();
    let n = 1000;
    let buf = d.alloc(4 * n).unwrap();
    d.fill(buf, 4 * n, 0, 4 * n, 0).unwrap();
    let p = d.alloc(16).unwrap();
    for add in [1, 10, 100] {
        d.upload(p, 16, 0, &params(buf, add)).unwrap();
        d.run("add", p, 7, 900).unwrap();
    }
    let got = words(&mut d, buf, n);
    for (i, &w) in got.iter().enumerate() {
        let want = if (7..907).contains(&i) { 111 } else { 0 };
        assert_eq!(w, want, "word {i}");
    }
    assert_eq!(d.counts().launches, 3);
    drop(d);
    clean();
}

/// Far more than the staging holds, with nothing waiting in between: every
/// upload must arrive as it was, however the blocks are reused.
#[test]
fn uploads_survive_the_staging_being_reused() {
    let mut d = device();
    let len = 3 << 20;
    let bufs: Vec<u64> = (0..40).map(|_| d.alloc(len).unwrap()).collect();
    let mut data = vec![0u8; len];
    for (i, &b) in bufs.iter().enumerate() {
        data.fill(i as u8 + 1);
        d.upload(b, len, 0, &data).unwrap();
        data.fill(0xFF);
    }
    let big = vec![7u8; 9 << 20];
    let b = d.alloc(big.len()).unwrap();
    d.upload(b, big.len(), 0, &big).unwrap();
    let mut out = vec![0u8; big.len()];
    d.download(b, big.len(), 0, &mut out).unwrap();
    assert!(out == big);
    for (i, &b) in bufs.iter().enumerate() {
        d.download(b, len, 0, &mut data).unwrap();
        assert!(data.iter().all(|&v| v == i as u8 + 1), "upload {i}");
    }
    drop(d);
    clean();
}

#[test]
fn freed_memory_is_reused_and_given_back_when_there_is_no_more() {
    let mut d = device();
    let a = d.alloc(100_000).unwrap();
    d.fill(a, 100_000, 0, 100_000, 3).unwrap();
    d.free(a);
    assert_eq!(d.alloc(100_000).unwrap(), a, "from the pool");
    d.free(a);
    with(|s| s.out_of_memory_after = Some(1));
    // Another size, with the card full: the pool is emptied for it, once the
    // stream is through (`mem_free` checks that).
    let b = d.alloc(300_000).unwrap();
    assert_eq!(with(|s| s.memory.len()), 1, "a went back to the driver");
    let e = format!("{:#}", d.alloc(300_000).unwrap_err());
    assert!(e.contains("CUDA_ERROR_OUT_OF_MEMORY"), "{e}");
    d.free(b);
    with(|s| s.out_of_memory_after = None);
    drop(d);
    clean();
}

#[test]
fn memory_from_the_driver_is_cleared() {
    // It could be what another video's decoder just gave back.
    let mut d = device();
    let a = d.alloc(1000).unwrap();
    let mut got = [1u8; 1000];
    d.download(a, 1000, 0, &mut got).unwrap();
    assert!(got.iter().all(|&b| b == 0));
    d.free(a);
    drop(d);
    clean();
}

#[test]
fn a_read_waits_for_nothing_after_it() {
    let mut d = device();
    let a = d.alloc(100).unwrap();
    d.fill(a, 100, 0, 100, 7).unwrap();
    let first = d.read(a, 100, 10, 50).unwrap();
    d.fill(a, 100, 0, 100, 8).unwrap();
    let second = d.read(a, 100, 0, 100).unwrap();
    // Asking whether one is there does not wait for it either.
    assert!(!d.arrived(first).unwrap());
    assert!(with(|s| !s.stream.is_empty()), "nothing waited yet");
    // Freed with a copy from it under way: the memory is the stream's still.
    d.free(a);
    let mut got = [0; 100];
    d.take(second, &mut got).unwrap();
    assert_eq!(got, [8; 100]);
    assert!(d.arrived(first).unwrap());
    d.take(first, &mut got[..50]).unwrap();
    assert_eq!(got[..50], [7; 50]);
    assert!(d.take(first, &mut got[..50]).is_err());
    assert!(d.arrived(first).is_err());
    // One never taken goes with the device.
    let b = d.alloc(100).unwrap();
    d.read(b, 100, 0, 100).unwrap();
    drop(d);
    clean();
}

#[test]
fn failures_say_what_failed() {
    let ctx = Context::create(API, None, 0).unwrap();
    let bad = Ptx {
        name: "broken",
        text: "bad",
    };
    let e = format!("{:#}", CudaDevice::in_context(ctx, bad).err().unwrap());
    assert!(
        e.contains("line 1: nonsense") && e.contains("CUDA_ERROR_INVALID_PTX"),
        "{e}"
    );
    let e = format!("{:#}", Context::create(API, None, 3).err().unwrap());
    assert!(e.contains("NVIDIA GPU 3"), "{e}");
    let mut d = device();
    let p = d.alloc(16).unwrap();
    let e = format!("{:#}", d.run("nothing", p, 0, 1).unwrap_err());
    assert!(e.contains("kernel nothing"), "{e}");
    let b = d.alloc(16).unwrap();
    assert!(d.upload(b, 16, 10, &[0; 7]).is_err());
    drop(d);
    clean();
}

/// POSIX `cksum`, which `crates/cuda-kernels/sources.sh` records.
fn cksum(data: &[u8]) -> u32 {
    let step = |crc: u32, b: u8| {
        (0..8).fold(crc ^ (u32::from(b) << 24), |c, _| {
            (c << 1) ^ if c >> 31 == 1 { 0x04C1_1DB7 } else { 0 }
        })
    };
    let mut crc = data.iter().fold(0, |c, &b| step(c, b));
    let mut n = data.len();
    while n > 0 {
        crc = step(crc, n as u8);
        n >>= 8;
    }
    !crc
}

/// The committed PTX was made from the kernels as they are, and has an entry
/// point for each of them.
#[test]
fn the_ptx_is_up_to_date() {
    let crates = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    for (codec, sources) in [
        ("h264", include_str!("ptx/h264.sources")),
        ("hevc", include_str!("ptx/hevc.sources")),
        ("av1", include_str!("ptx/av1.sources")),
        ("h264_enc", include_str!("ptx/h264_enc.sources")),
        ("hevc_enc", include_str!("ptx/hevc_enc.sources")),
        ("av1_enc", include_str!("ptx/av1_enc.sources")),
    ] {
        assert!(sources.lines().count() >= 2, "{codec}");
        for line in sources.lines() {
            let mut parts = line.split(' ');
            let mut next = || parts.next().expect("sum, size, path");
            let (sum, _size, path) = (next(), next(), next());
            let text = std::fs::read_to_string(crates.join(path)).expect(path);
            assert_eq!(
                cksum(text.replace("\r\n", "\n").as_bytes()).to_string(),
                sum,
                "{path} changed: run crates/cuda-kernels/build.sh {codec}"
            );
        }
        use crate::{encode::cuda::kernels, frame::VideoCodec};
        let ptx = match codec {
            "h264_enc" => kernels(VideoCodec::H264),
            "hevc_enc" => kernels(VideoCodec::H265),
            "av1_enc" => kernels(VideoCodec::Av1),
            _ => super::kernels(codec),
        };
        let ptx = ptx.unwrap().text;
        assert!(ptx.contains(&format!(".entry {codec}_")), "{codec}");
        assert!(!ptx.contains(".extern"), "{codec}: an unresolved symbol");
    }
}
