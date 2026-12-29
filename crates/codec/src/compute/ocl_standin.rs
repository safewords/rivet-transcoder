//! A stand-in for an OpenCL loader with AMD's cards behind it, which
//! `hip_tests.rs` compiles to a shared library. Not a module of the crate.
//!
//! It is ROCm's driver or Mesa's rusticl, by `STANDIN_OPENCL` (`rocm`,
//! `rusticl`, `both`; `nosvm` is Mesa's without shared memory), with two cards
//! of the chip in `STANDIN_CHIP`. What each says of itself is from its source:
//!
//! - ROCm's takes no SPIR-V. A binary is an ELF object for the chip or for its
//!   family. Cards are called by their chip, and give their slot by AMD's own
//!   query. Its groups are of 256 at most.
//! - rusticl takes SPIR-V, has no fine-grained memory, and calls a card what
//!   the shop did.
//!
//! Neither has Intel's shared memory. A kernel may reach the buffers it was
//! told of and no others, a queue does nothing before it is flushed, and
//! memory must not go while a queued kernel names it. A launch calls back into
//! the test, which runs the kernel's body on the CPU.
#![allow(clippy::missing_safety_doc)]

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::ptr::null_mut;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

type Launch = unsafe extern "C" fn(*const c_char, usize, u32, u32);
type Work = Box<dyn FnOnce() + Send>;

const INVALID_VALUE: c_int = -30;

#[derive(Clone, Copy, PartialEq)]
enum Driver {
    Rocm,
    Rusticl,
}
struct Platform(Driver);
struct Device {
    driver: Driver,
    slot: [u8; 2],
}
static PLATFORMS: [Platform; 2] = [Platform(Driver::Rocm), Platform(Driver::Rusticl)];
const fn device(driver: Driver, bus: u8) -> Device {
    let slot = [bus, 0];
    Device { driver, slot }
}
// Not in the order of their slots.
static ROCM: [Device; 2] = [device(Driver::Rocm, 0x43), device(Driver::Rocm, 0x04)];
static RUSTICL: [Device; 2] = [device(Driver::Rusticl, 0x43), device(Driver::Rusticl, 0x04)];

struct Context {
    device: &'static Device,
}
struct Queue {
    context: usize,
    work: Mutex<Vec<Work>>,
}
struct Program {
    context: usize,
    image: Vec<u8>,
    native: bool,
    built: AtomicBool,
}
struct Kernel {
    context: usize,
    native: bool,
    name: CString,
    args: Mutex<[Option<u64>; 3]>,
    told: Mutex<Vec<usize>>,
}
struct Event {
    done: Arc<AtomicBool>,
    queue: usize,
}
struct Buffer {
    context: usize,
    len: usize,
    fine: bool,
    /// Queued kernels that name it.
    named: Arc<AtomicUsize>,
}

static LAUNCH: Mutex<Option<Launch>> = Mutex::new(None);
static MISUSE: Mutex<Vec<String>> = Mutex::new(Vec::new());
static MEMORY: Mutex<Option<HashMap<usize, Buffer>>> = Mutex::new(None);
static LAUNCHES: AtomicUsize = AtomicUsize::new(0);
static OBJECTS: AtomicUsize = AtomicUsize::new(0);

fn misuse(text: String) {
    MISUSE.lock().unwrap().push(text);
}
fn check(ok: bool, text: &str) {
    if !ok {
        misuse(text.into());
    }
}
fn setting(name: &str) -> String {
    std::env::var(name).unwrap_or_default()
}
fn make<T>(v: T) -> *mut c_void {
    OBJECTS.fetch_add(1, Ordering::SeqCst);
    Box::into_raw(Box::new(v)).cast()
}
unsafe fn drop_it<T>(p: *mut c_void) -> c_int {
    OBJECTS.fetch_sub(1, Ordering::SeqCst);
    drop(unsafe { Box::from_raw(p.cast::<T>()) });
    0
}
unsafe fn give<T: Copy>(v: &[T], size: usize, out: *mut c_void, needs: *mut usize) -> c_int {
    let len = size_of_val(v);
    unsafe {
        if !needs.is_null() {
            *needs = len;
        }
        if !out.is_null() {
            // As the specification has it: too little room is an error.
            if size < len {
                return INVALID_VALUE;
            }
            std::ptr::copy_nonoverlapping(v.as_ptr().cast::<u8>(), out.cast::<u8>(), len);
        }
    }
    0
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
    for m in misuse.iter().take(20) {
        eprintln!("misuse: {m}");
    }
    match misuse.is_empty() {
        true => LAUNCHES.load(Ordering::SeqCst) as i64,
        false => -1,
    }
}
/// For the test: objects and buffers not given back.
#[unsafe(no_mangle)]
pub extern "C" fn standin_kept() -> usize {
    let buffers = MEMORY.lock().unwrap().as_ref().map_or(0, |m| m.len());
    buffers + OBJECTS.load(Ordering::SeqCst)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn clGetPlatformIDs(
    room: c_uint,
    out: *mut *const Platform,
    n: *mut c_uint,
) -> c_int {
    let here = match setting("STANDIN_OPENCL").as_str() {
        "rocm" => &PLATFORMS[..1],
        "rusticl" | "nosvm" => &PLATFORMS[1..],
        "both" => &PLATFORMS[..],
        other => panic!("STANDIN_OPENCL={other}"),
    };
    unsafe {
        if !n.is_null() {
            *n = here.len() as c_uint;
        }
        if !out.is_null() {
            for (i, p) in here.iter().take(room as usize).enumerate() {
                *out.add(i) = p;
            }
        }
    }
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn clGetDeviceIDs(
    platform: *const Platform,
    kind: u64,
    room: c_uint,
    out: *mut *const Device,
    n: *mut c_uint,
) -> c_int {
    if kind & 4 == 0 {
        return -1;
    }
    let here = match unsafe { &*platform }.0 {
        Driver::Rocm => &ROCM,
        Driver::Rusticl => &RUSTICL,
    };
    unsafe {
        if !n.is_null() {
            *n = here.len() as c_uint;
        }
        if !out.is_null() {
            for (i, d) in here.iter().take(room as usize).enumerate() {
                *out.add(i) = d;
            }
        }
    }
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn clGetDeviceInfo(
    d: *const Device,
    what: c_uint,
    size: usize,
    out: *mut c_void,
    needs: *mut usize,
) -> c_int {
    let d = unsafe { &*d };
    let rocm = d.driver == Driver::Rocm;
    let text = |s: String| unsafe {
        let s = CString::new(s).unwrap();
        give(s.as_bytes_with_nul(), size, out, needs)
    };
    let chip = setting("STANDIN_CHIP");
    unsafe {
        match what {
            // Vendor, and what single precision can do: Mesa's does not promise
            // to divide exactly.
            0x1001 => give(&[0x1002 as c_uint], size, out, needs),
            0x101B => give(&[if rocm { 0xBFu64 } else { 0x3F }], size, out, needs),
            0x102B if rocm => text(format!("{chip}:xnack-")),
            0x102B => text(format!("AMD Radeon RX 550 (radeonsi, {chip}, ACO)")),
            0x1030 if rocm => text("cl_khr_fp64 cl_amd_device_attribute_query ".into()),
            0x1030 => text("cl_khr_il_program cl_khr_pci_bus_info ".repeat(12)),
            0x105B if rocm => text(String::new()),
            0x105B => text("SPIR-V_1.0 SPIR-V_1.1 SPIR-V_1.2 SPIR-V_1.3 SPIR-V_1.4".into()),
            0x1053 if setting("STANDIN_OPENCL") == "nosvm" => give(&[0u64], size, out, needs),
            0x1053 => give(&[if rocm { 3u64 } else { 1 }], size, out, needs),
            0x410F if !rocm => {
                let at = [0, d.slot[0] as c_uint, d.slot[1] as c_uint, 0];
                give(&at, size, out, needs)
            }
            0x4037 if rocm => {
                let mut at = [0u8; 24];
                at[..4].copy_from_slice(&1u32.to_ne_bytes());
                at[21..23].copy_from_slice(&d.slot);
                give(&at, size, out, needs)
            }
            _ => INVALID_VALUE,
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn clGetExtensionFunctionAddressForPlatform(
    _: *const Platform,
    _: *const c_char,
) -> *mut c_void {
    null_mut()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn clCreateContext(
    _: *const isize,
    n: c_uint,
    d: *const *const Device,
    _: *const c_void,
    _: *mut c_void,
    rc: *mut c_int,
) -> *mut c_void {
    assert_eq!(n, 1);
    unsafe {
        *rc = 0;
        let device = &**d;
        make(Context { device })
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn clReleaseContext(c: *mut c_void) -> c_int {
    unsafe { drop_it::<Context>(c) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn clCreateCommandQueueWithProperties(
    c: *mut c_void,
    _: *const Device,
    _: *const u64,
    rc: *mut c_int,
) -> *mut c_void {
    unsafe { *rc = 0 };
    make(Queue {
        context: c as usize,
        work: Mutex::default(),
    })
}
unsafe fn queue<'a>(q: *mut c_void) -> &'a Queue {
    unsafe { &*q.cast::<Queue>() }
}
fn drain(q: &Queue) {
    let mut work = q.work.lock().unwrap();
    for w in work.drain(..) {
        w();
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn clReleaseCommandQueue(q: *mut c_void) -> c_int {
    unsafe {
        drain(queue(q));
        drop_it::<Queue>(q)
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn clFinish(q: *mut c_void) -> c_int {
    drain(unsafe { queue(q) });
    0
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn clFlush(_: *mut c_void) -> c_int {
    // The card may be slow about it: nothing is done yet.
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn clCreateProgramWithIL(
    c: *mut c_void,
    il: *const u8,
    len: usize,
    rc: *mut c_int,
) -> *mut c_void {
    let image = unsafe { std::slice::from_raw_parts(il, len) }.to_vec();
    let device = unsafe { &*c.cast::<Context>() }.device;
    let magic = image.starts_with(&0x0723_0203u32.to_le_bytes()) && len % 4 == 0;
    // ROCm's makes a program of it, which then does not build.
    let ok = magic && device.driver == Driver::Rusticl;
    unsafe { *rc = if ok { 0 } else { INVALID_VALUE } };
    if !ok {
        misuse("SPIR-V for a driver that takes none, or not SPIR-V".into());
        return null_mut();
    }
    make(Program {
        context: c as usize,
        image,
        native: false,
        built: AtomicBool::new(false),
    })
}

/// Whether an ELF object is for a chip, as ROCm decides it: AMD's machine
/// (224), and in the flags the chip's own number or that of its family.
fn made_for(object: &[u8], chip: &str) -> bool {
    let flags = match object.get(48..52) {
        Some(f) => u32::from_le_bytes(f.try_into().unwrap()),
        None => return false,
    };
    let machine = object.get(18..20) == Some(&[224, 0]);
    // `EF_AMDGPU_MACH`: gfx803, and the generic gfx11.
    let wanted = match chip {
        "gfx803" => 0x02A,
        "gfx1100" => 0x054,
        _ => return false,
    };
    object.starts_with(b"\x7fELF") && machine && flags & 0xFF == wanted
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn clCreateProgramWithBinary(
    c: *mut c_void,
    n: c_uint,
    d: *const *const Device,
    lens: *const usize,
    images: *const *const u8,
    _: *mut c_int,
    rc: *mut c_int,
) -> *mut c_void {
    let context = unsafe { &*c.cast::<Context>() };
    let image = unsafe { std::slice::from_raw_parts(*images, *lens) }.to_vec();
    check(
        n == 1 && std::ptr::eq(unsafe { *d }, context.device),
        "a program for a card that is not the context's",
    );
    if context.device.driver != Driver::Rocm || !made_for(&image, &setting("STANDIN_CHIP")) {
        unsafe { *rc = -42 };
        return null_mut();
    }
    unsafe { *rc = 0 };
    make(Program {
        context: c as usize,
        image,
        native: true,
        built: AtomicBool::new(false),
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn clBuildProgram(
    p: *mut c_void,
    _: c_uint,
    _: *const *const Device,
    options: *const c_char,
    _: *const c_void,
    _: *mut c_void,
) -> c_int {
    check(
        unsafe { *options } == 0,
        "an option that this card does not have",
    );
    // A driver too old for the code, among several.
    if std::env::var("STANDIN_BUILD").is_ok_and(|v| v == "fails-on-rocm")
        && unsafe { &*p.cast::<Program>() }.native
    {
        return -11;
    }
    unsafe { &*p.cast::<Program>() }
        .built
        .store(true, Ordering::SeqCst);
    0
}
#[unsafe(no_mangle)]
pub extern "C" fn clGetProgramBuildInfo(
    _: *mut c_void,
    _: *const Device,
    _: c_uint,
    _: usize,
    _: *mut c_void,
    _: *mut usize,
) -> c_int {
    0
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn clReleaseProgram(p: *mut c_void) -> c_int {
    unsafe { drop_it::<Program>(p) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn clCreateKernel(
    p: *mut c_void,
    name: *const c_char,
    rc: *mut c_int,
) -> *mut c_void {
    let p = unsafe { &*p.cast::<Program>() };
    let name = unsafe { CStr::from_ptr(name) };
    // A kernel is its descriptor in an object, `<name>.kd`; in SPIR-V the
    // name of an entry point, padded to a word.
    let known = if p.native {
        [b"\0", name.to_bytes(), b".kd\0"].concat()
    } else {
        name.to_bytes_with_nul().to_vec()
    };
    let has = p.image.windows(known.len()).any(|w| w == known);
    let built = p.built.load(Ordering::SeqCst);
    unsafe {
        *rc = match (built, has) {
            (false, _) => -45,
            (_, false) => -46,
            _ => 0,
        };
        if *rc != 0 {
            return null_mut();
        }
    }
    make(Kernel {
        context: p.context,
        native: p.native,
        name: name.to_owned(),
        args: Mutex::default(),
        told: Mutex::default(),
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn clReleaseKernel(k: *mut c_void) -> c_int {
    unsafe { drop_it::<Kernel>(k) }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn clGetKernelWorkGroupInfo(
    _: *mut c_void,
    _: *const Device,
    what: c_uint,
    size: usize,
    out: *mut c_void,
    needs: *mut usize,
) -> c_int {
    match what {
        0x11B0 => unsafe { give(&[256usize], size, out, needs) },
        _ => INVALID_VALUE,
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn clSetKernelExecInfo(
    k: *mut c_void,
    what: c_uint,
    size: usize,
    v: *const c_void,
) -> c_int {
    if what != 0x11B6 || size % 8 != 0 {
        misuse(format!("clSetKernelExecInfo({what:#x})"));
        return INVALID_VALUE;
    }
    let told = unsafe { std::slice::from_raw_parts(v.cast::<usize>(), size / 8) };
    *unsafe { &*k.cast::<Kernel>() }.told.lock().unwrap() = told.to_vec();
    0
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn clSetKernelArg(
    k: *mut c_void,
    i: c_uint,
    size: usize,
    v: *const c_void,
) -> c_int {
    if !(1..3).contains(&i) || size != 4 {
        return -51;
    }
    let v = unsafe { v.cast::<u32>().read_unaligned() };
    unsafe { &*k.cast::<Kernel>() }.args.lock().unwrap()[i as usize] = Some(v as u64);
    0
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn clSetKernelArgSVMPointer(
    k: *mut c_void,
    i: c_uint,
    p: *const c_void,
) -> c_int {
    if i != 0 {
        return -50;
    }
    unsafe { &*k.cast::<Kernel>() }.args.lock().unwrap()[0] = Some(p as u64);
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn clEnqueueNDRangeKernel(
    q: *mut c_void,
    k: *mut c_void,
    dims: c_uint,
    offset: *const usize,
    items: *const usize,
    group: *const usize,
    waits: c_uint,
    _: *const *mut c_void,
    event: *mut *mut c_void,
) -> c_int {
    let (q, k) = unsafe { (queue(q), &*k.cast::<Kernel>()) };
    check(
        q.context == k.context,
        "a kernel on another context's queue",
    );
    check(
        dims == 1 && offset.is_null() && waits == 0 && event.is_null(),
        "a launch of another shape",
    );
    let [Some(params), Some(first), Some(count)] = *k.args.lock().unwrap() else {
        return -52;
    };
    let (params, first, count) = (params as usize, first as u32, count as u32);
    let items = unsafe { *items };
    if k.native {
        // The entry points number their items by groups of 128.
        if group.is_null() {
            misuse("machine code launched in groups of the driver's choice".into());
            return -54;
        }
        let group = unsafe { *group };
        if group > 256 || items % group != 0 || (group != 128 && items != group) {
            misuse(format!("{items} items in groups of {group}"));
            return -54;
        }
    }
    check(items >= count as usize, "fewer items than there are");
    let mut memory = MEMORY.lock().unwrap();
    let memory = memory.get_or_insert_default();
    let mut names = Vec::new();
    for p in k.told.lock().unwrap().iter() {
        match memory.get(p) {
            Some(b) if b.context == q.context => {
                b.named.fetch_add(1, Ordering::SeqCst);
                names.push(b.named.clone());
            }
            // ROCm's then drops the launch.
            _ => misuse("a kernel told of memory that is gone".into()),
        }
    }
    // It follows addresses in its parameters, which only it can read: it has to
    // have been told of every buffer there is.
    let told = k.told.lock().unwrap();
    let missing = memory
        .iter()
        .filter(|(p, b)| b.context == q.context && !b.fine && !told.contains(p))
        .count();
    check(missing == 0, "a kernel not told of a buffer");
    let inside = memory
        .iter()
        .any(|(p, b)| b.context == q.context && (*p..*p + b.len).contains(&params));
    check(inside, "parameters outside every buffer");
    LAUNCHES.fetch_add(1, Ordering::SeqCst);
    let run = LAUNCH.lock().unwrap().expect("standin_launch");
    let name = k.name.clone();
    q.work.lock().unwrap().push(Box::new(move || {
        unsafe { run(name.as_ptr(), params, first, count) };
        for n in names {
            n.fetch_sub(1, Ordering::SeqCst);
        }
    }));
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn clEnqueueMarkerWithWaitList(
    q: *mut c_void,
    _: c_uint,
    _: *const *mut c_void,
    e: *mut *mut c_void,
) -> c_int {
    let done = Arc::new(AtomicBool::new(false));
    let mark = done.clone();
    let work = Box::new(move || mark.store(true, Ordering::SeqCst));
    unsafe {
        queue(q).work.lock().unwrap().push(work);
        let queue = q as usize;
        *e = make(Event { done, queue });
    }
    0
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn clWaitForEvents(n: c_uint, e: *const *mut c_void) -> c_int {
    assert_eq!(n, 1);
    let e = unsafe { &*(*e).cast::<Event>() };
    if !e.done.load(Ordering::SeqCst) {
        // No further than the event: what comes after is not promised.
        let q = unsafe { queue(e.queue as *mut c_void) };
        let mut work = q.work.lock().unwrap();
        while !e.done.load(Ordering::SeqCst) {
            work.remove(0)();
        }
    }
    0
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn clGetEventInfo(
    e: *mut c_void,
    what: c_uint,
    size: usize,
    out: *mut c_void,
    needs: *mut usize,
) -> c_int {
    assert_eq!(what, 0x11D3);
    let done = unsafe { &*e.cast::<Event>() }.done.load(Ordering::SeqCst);
    // Complete, or submitted.
    unsafe { give(&[if done { 0 as c_int } else { 2 }], size, out, needs) }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn clReleaseEvent(e: *mut c_void) -> c_int {
    unsafe { drop_it::<Event>(e) }
}

fn layout(len: usize) -> std::alloc::Layout {
    std::alloc::Layout::from_size_align(len, 128).unwrap()
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn clSVMAlloc(
    c: *mut c_void,
    flags: u64,
    len: usize,
    align: c_uint,
) -> *mut c_void {
    let fine = flags & 1 << 10 != 0;
    let rusticl = unsafe { &*c.cast::<Context>() }.device.driver == Driver::Rusticl;
    if len == 0 || align > 128 || flags & 1 == 0 || (fine && rusticl) {
        misuse(format!("clSVMAlloc({flags:#x}, {len}, {align})"));
        return null_mut();
    }
    let mem = unsafe { std::alloc::alloc(layout(len)) };
    unsafe { std::ptr::write_bytes(mem, 0xA5, len) };
    let buffer = Buffer {
        context: c as usize,
        len,
        fine,
        named: Arc::default(),
    };
    let mut memory = MEMORY.lock().unwrap();
    memory.get_or_insert_default().insert(mem as usize, buffer);
    mem.cast()
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn clSVMFree(c: *mut c_void, p: *mut c_void) {
    let gone = MEMORY
        .lock()
        .unwrap()
        .as_mut()
        .and_then(|m| m.remove(&(p as usize)));
    let Some(b) = gone else {
        return misuse("clSVMFree of what is not shared memory".into());
    };
    check(b.context == c as usize, "freed in another context");
    check(
        b.named.load(Ordering::SeqCst) == 0,
        "memory freed while a queued kernel names it",
    );
    unsafe { std::alloc::dealloc(p.cast(), layout(b.len)) };
}

unsafe fn push(q: *mut c_void, w: Work) -> c_int {
    unsafe { queue(q) }.work.lock().unwrap().push(w);
    0
}
fn shared(p: usize) -> bool {
    let memory = MEMORY.lock().unwrap();
    memory
        .as_ref()
        .is_some_and(|m| m.iter().any(|(at, b)| (*at..*at + b.len).contains(&p)))
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn clEnqueueSVMMemcpy(
    q: *mut c_void,
    blocking: c_uint,
    dst: usize,
    src: usize,
    len: usize,
    _: c_uint,
    _: *const *mut c_void,
    _: *mut *mut c_void,
) -> c_int {
    check(blocking == 0, "a copy that blocks");
    if len == 0 || (!shared(dst) && !shared(src)) {
        return INVALID_VALUE;
    }
    let copy =
        move || unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
    unsafe { push(q, Box::new(copy)) }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn clEnqueueSVMMemFill(
    q: *mut c_void,
    p: usize,
    pattern: *const u8,
    size: usize,
    len: usize,
    _: c_uint,
    _: *const *mut c_void,
    _: *mut *mut c_void,
) -> c_int {
    if size != 1 || !shared(p) {
        return INVALID_VALUE;
    }
    let v = unsafe { *pattern };
    let fill = move || unsafe { std::ptr::write_bytes(p as *mut u8, v, len) };
    unsafe { push(q, Box::new(fill)) }
}
