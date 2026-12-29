//! A stand-in for AMD's `libamdhip64`, which `hip_tests.rs` compiles to a
//! shared library and loads as if it were ROCm's. Not a module of the crate.
//!
//! It has two cards and keeps HIP's rules: every call is about the thread's
//! current card, which is card 0 until it is set; kernels come from the object
//! for the card's chip in an offload bundle, which is read again for each
//! kernel; a stream does nothing before something waits for it. A launch calls
//! back into the test, which runs the kernel's body on the CPU.
#![allow(clippy::missing_safety_doc)]

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

type Work = Box<dyn FnOnce() + Send>;
type Launch = unsafe extern "C" fn(*const c_char, usize, u32, u32);

const CARDS: c_int = 2;
/// The chip both cards are: of the bundle's, RDNA 3.
const CHIP: &str = "hipv4-amdgcn-amd-amdhsa--gfx11-generic";
const INVALID: c_int = 1;
const NOT_READY: c_int = 600;
const NOT_FOUND: c_int = 500;

struct Stream {
    card: c_int,
    work: Mutex<Vec<Work>>,
}

struct Event {
    done: &'static AtomicBool,
    stream: Cell<usize>,
}

struct Function {
    card: c_int,
    name: std::ffi::CString,
}

thread_local!(static CURRENT: Cell<c_int> = const { Cell::new(0) });
static LAUNCH: Mutex<Option<Launch>> = Mutex::new(None);
static MISUSE: Mutex<Vec<String>> = Mutex::new(Vec::new());
static MODULES: Mutex<Option<HashMap<usize, (c_int, usize)>>> = Mutex::new(None);
static MEMORY: Mutex<Option<HashMap<usize, (c_int, usize)>>> = Mutex::new(None);
static PINNED: Mutex<Option<HashSet<usize>>> = Mutex::new(None);
static LAUNCHES: AtomicUsize = AtomicUsize::new(0);

fn on(card: c_int, what: &str) {
    let now = CURRENT.get();
    if now != card {
        let text = format!("{what}: made on card {card}, used with card {now} current");
        MISUSE.lock().unwrap().push(text);
    }
}

/// For the test: what runs a kernel's body.
#[unsafe(no_mangle)]
pub extern "C" fn standin_launch(f: Launch) {
    *LAUNCH.lock().unwrap() = Some(f);
}

/// For the test: launches so far, or -1 and the complaints on stderr.
#[unsafe(no_mangle)]
pub extern "C" fn standin_launches() -> i64 {
    let misuse = MISUSE.lock().unwrap();
    for m in misuse.iter() {
        eprintln!("misuse: {m}");
    }
    if misuse.is_empty() {
        LAUNCHES.load(Ordering::SeqCst) as i64
    } else {
        -1
    }
}

/// For the test: modules, buffers and page-locked blocks not given back.
#[unsafe(no_mangle)]
pub extern "C" fn standin_kept() -> usize {
    let n = |m: &Mutex<Option<HashMap<usize, (c_int, usize)>>>| {
        m.lock().unwrap().as_ref().map_or(0, |m| m.len())
    };
    n(&MODULES) + n(&MEMORY) + PINNED.lock().unwrap().as_ref().map_or(0, |p| p.len())
}

#[unsafe(no_mangle)]
pub extern "C" fn hipInit(flags: c_uint) -> c_int {
    (flags != 0) as c_int
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hipGetDeviceCount(n: *mut c_int) -> c_int {
    unsafe { *n = CARDS };
    0
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hipDeviceGet(d: *mut c_int, i: c_int) -> c_int {
    if !(0..CARDS).contains(&i) {
        return 101;
    }
    unsafe { *d = i };
    0
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hipDeviceGetPCIBusId(s: *mut c_char, len: c_int, d: c_int) -> c_int {
    // Not in the order of their slots.
    let id = [c"0000:43:00.0", c"0000:04:00.0"][d as usize].to_bytes_with_nul();
    assert!(id.len() <= len as usize);
    unsafe { std::ptr::copy_nonoverlapping(id.as_ptr(), s.cast(), id.len()) };
    0
}
#[unsafe(no_mangle)]
pub extern "C" fn hipSetDevice(d: c_int) -> c_int {
    if !(0..CARDS).contains(&d) {
        return 101;
    }
    CURRENT.set(d);
    0
}
#[unsafe(no_mangle)]
pub extern "C" fn hipDeviceSetFlags(flags: c_uint) -> c_int {
    // Blocking sync, or it is refused once the card is in use.
    if flags == 4 { 708 } else { INVALID }
}

/// The object for `CHIP` in the bundle at `image`.
unsafe fn object(image: usize) -> Option<&'static [u8]> {
    unsafe {
        let p = image as *const u8;
        let word = |at: usize| p.add(at).cast::<u64>().read_unaligned() as usize;
        if std::slice::from_raw_parts(p, 24) != b"__CLANG_OFFLOAD_BUNDLE__" {
            return None;
        }
        let mut at = 32;
        for _ in 0..word(24) {
            let (offset, size, name) = (word(at), word(at + 8), word(at + 16));
            if std::slice::from_raw_parts(p.add(at + 24), name) == CHIP.as_bytes() {
                assert_eq!(offset % 4096, 0);
                let object = std::slice::from_raw_parts(p.add(offset), size);
                return object.starts_with(b"\x7fELF").then_some(object);
            }
            at += 24 + name;
        }
        None
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hipModuleLoadData(m: *mut *mut c_void, image: *const c_void) -> c_int {
    if unsafe { object(image as usize) }.is_none() {
        return 200;
    }
    static NEXT: AtomicUsize = AtomicUsize::new(1);
    let id = NEXT.fetch_add(1, Ordering::SeqCst);
    let mut modules = MODULES.lock().unwrap();
    modules
        .get_or_insert_default()
        .insert(id, (CURRENT.get(), image as usize));
    unsafe { *m = id as *mut c_void };
    0
}
#[unsafe(no_mangle)]
pub extern "C" fn hipModuleUnload(m: *mut c_void) -> c_int {
    let gone = MODULES
        .lock()
        .unwrap()
        .as_mut()
        .unwrap()
        .remove(&(m as usize));
    on(gone.expect("a loaded module").0, "hipModuleUnload");
    0
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hipModuleGetFunction(
    f: *mut *mut c_void,
    m: *mut c_void,
    name: *const c_char,
) -> c_int {
    let (card, image) = MODULES.lock().unwrap().as_ref().unwrap()[&(m as usize)];
    on(card, "hipModuleGetFunction");
    let name = unsafe { CStr::from_ptr(name) };
    // A kernel is its descriptor, `<name>.kd`.
    let kd = [b"\0", name.to_bytes(), b".kd\0"].concat();
    let object = unsafe { object(image) }.expect("the image, still there");
    if !object.windows(kd.len()).any(|w| w == kd) {
        return NOT_FOUND;
    }
    let name = name.to_owned();
    unsafe { *f = Box::into_raw(Box::new(Function { card, name })).cast() };
    0
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hipFuncGetAttribute(v: *mut c_int, what: c_int, _: *mut c_void) -> c_int {
    if what != 0 {
        return INVALID;
    }
    unsafe { *v = 1024 };
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hipStreamCreateWithFlags(s: *mut *mut c_void, _: c_uint) -> c_int {
    let stream = Stream {
        card: CURRENT.get(),
        work: Mutex::default(),
    };
    unsafe { *s = Box::into_raw(Box::new(stream)).cast() };
    0
}
unsafe fn stream<'a>(s: *mut c_void, what: &str) -> &'a Stream {
    let s = unsafe { &*s.cast::<Stream>() };
    on(s.card, what);
    s
}
fn drain(s: &Stream) {
    let mut work = s.work.lock().unwrap();
    for w in work.drain(..) {
        w();
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hipStreamDestroy(s: *mut c_void) -> c_int {
    unsafe {
        drain(stream(s, "hipStreamDestroy"));
        drop(Box::from_raw(s.cast::<Stream>()));
    }
    0
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hipStreamSynchronize(s: *mut c_void) -> c_int {
    drain(unsafe { stream(s, "hipStreamSynchronize") });
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hipEventCreateWithFlags(e: *mut *mut c_void, _: c_uint) -> c_int {
    let event = Event {
        done: Box::leak(Box::new(AtomicBool::new(true))),
        stream: Cell::new(0),
    };
    unsafe { *e = Box::into_raw(Box::new(event)).cast() };
    0
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hipEventDestroy(e: *mut c_void) -> c_int {
    drop(unsafe { Box::from_raw(e.cast::<Event>()) });
    0
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hipEventRecord(e: *mut c_void, s: *mut c_void) -> c_int {
    let (e, st) = unsafe { (&*e.cast::<Event>(), stream(s, "hipEventRecord")) };
    let done = e.done;
    done.store(false, Ordering::SeqCst);
    e.stream.set(s as usize);
    let mark = Box::new(move || done.store(true, Ordering::SeqCst));
    st.work.lock().unwrap().push(mark);
    0
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hipEventQuery(e: *mut c_void) -> c_int {
    match unsafe { &*e.cast::<Event>() }.done.load(Ordering::SeqCst) {
        true => 0,
        false => NOT_READY,
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hipEventSynchronize(e: *mut c_void) -> c_int {
    let e = unsafe { &*e.cast::<Event>() };
    if !e.done.load(Ordering::SeqCst) {
        // No further than the event: what comes after is not promised.
        let s = unsafe { &*(e.stream.get() as *const Stream) };
        let mut work = s.work.lock().unwrap();
        while !e.done.load(Ordering::SeqCst) {
            work.remove(0)();
        }
    }
    0
}

fn layout(len: usize) -> std::alloc::Layout {
    std::alloc::Layout::from_size_align(len.max(1), 256).unwrap()
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hipMalloc(p: *mut *mut c_void, len: usize) -> c_int {
    let mem = unsafe { std::alloc::alloc(layout(len)) };
    unsafe {
        std::ptr::write_bytes(mem, 0xA5, len);
        *p = mem.cast();
    }
    let mut memory = MEMORY.lock().unwrap();
    memory
        .get_or_insert_default()
        .insert(mem as usize, (CURRENT.get(), len));
    0
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hipFree(p: *mut c_void) -> c_int {
    let had = MEMORY
        .lock()
        .unwrap()
        .as_mut()
        .unwrap()
        .remove(&(p as usize));
    let (card, len) = had.expect("allocated memory");
    on(card, "hipFree");
    unsafe { std::alloc::dealloc(p.cast(), layout(len)) };
    0
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hipHostMalloc(p: *mut *mut c_void, len: usize, _: c_uint) -> c_int {
    let mem = vec![0u8; len + 256].into_boxed_slice();
    let mem = Box::leak(mem).as_mut_ptr();
    PINNED
        .lock()
        .unwrap()
        .get_or_insert_default()
        .insert(mem as usize);
    unsafe { *p = mem.cast() };
    0
}
#[unsafe(no_mangle)]
pub extern "C" fn hipHostFree(p: *mut c_void) -> c_int {
    // Left allocated: only the count matters.
    assert!(
        PINNED
            .lock()
            .unwrap()
            .as_mut()
            .unwrap()
            .remove(&(p as usize))
    );
    0
}

unsafe fn queue(s: *mut c_void, what: &str, w: Work) -> c_int {
    unsafe { stream(s, what) }.work.lock().unwrap().push(w);
    0
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hipMemcpyHtoDAsync(
    dst: usize,
    src: usize,
    len: usize,
    s: *mut c_void,
) -> c_int {
    let copy =
        move || unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
    unsafe { queue(s, "hipMemcpyHtoDAsync", Box::new(copy)) }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hipMemcpyDtoHAsync(
    dst: usize,
    src: usize,
    len: usize,
    s: *mut c_void,
) -> c_int {
    let copy =
        move || unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
    unsafe { queue(s, "hipMemcpyDtoHAsync", Box::new(copy)) }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hipMemsetD8Async(dst: usize, v: u8, n: usize, s: *mut c_void) -> c_int {
    let set = move || unsafe { std::ptr::write_bytes(dst as *mut u8, v, n) };
    unsafe { queue(s, "hipMemsetD8Async", Box::new(set)) }
}
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hipModuleLaunchKernel(
    f: *mut c_void,
    gx: c_uint,
    gy: c_uint,
    gz: c_uint,
    bx: c_uint,
    by: c_uint,
    bz: c_uint,
    shared: c_uint,
    s: *mut c_void,
    args: *mut *mut c_void,
    extra: *mut *mut c_void,
) -> c_int {
    let f = unsafe { &*f.cast::<Function>() };
    on(f.card, "hipModuleLaunchKernel");
    let (params, first, count) = unsafe {
        (
            *(*args).cast::<u64>() as usize,
            *(*args.add(1)).cast::<u32>(),
            *(*args.add(2)).cast::<u32>(),
        )
    };
    // The kernels number their items by blocks of 128 (`crates/cuda-kernels`),
    // so only a lone block may be smaller.
    let numbered = bx == 128 || (gx == 1 && bx < 128);
    if (gy, gz, by, bz, shared) != (1, 1, 1, 1, 0) || !extra.is_null() || !numbered {
        return INVALID;
    }
    if gx * bx < count || (gx - 1) * bx >= count {
        return INVALID;
    }
    LAUNCHES.fetch_add(1, Ordering::SeqCst);
    let run = LAUNCH.lock().unwrap().expect("standin_launch");
    let name = f.name.clone();
    let work = move || unsafe { run(name.as_ptr(), params, first, count) };
    unsafe { queue(s, "hipModuleLaunchKernel", Box::new(work)) }
}
#[unsafe(no_mangle)]
pub extern "C" fn hipGetErrorName(rc: c_int) -> *const c_char {
    match rc {
        101 => c"hipErrorInvalidDevice",
        200 => c"hipErrorInvalidImage",
        NOT_FOUND => c"hipErrorNotFound",
        _ => c"hipErrorUnknown",
    }
    .as_ptr()
}
