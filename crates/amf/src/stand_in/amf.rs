//! A stand-in for AMD's AMF runtime, which `amf_standin_tests.rs` of
//! `rivet-codec` compiles to a shared library. Not a module of the crate.
//!
//! The interfaces are tables of slots filled by number, counted in AMD's
//! headers apart from `ffi.rs`, so that the two check each other; a slot
//! rivet has no business calling says so. The cards are the chips named in
//! `STANDIN_AMF` (`polaris12,navi33`), and what each has is its generation's:
//!
//! - polaris12 codes H.264 and 8-bit HEVC, has no quality VBR, and decodes
//!   H.264 and HEVC;
//! - navi33 codes and decodes everything, AV1 too.
//!
//! It keeps the runtime's rules: properties by name, type and range, and most
//! of them only before `Init`; a full input queue refuses; output comes later
//! than input; a decoder's pictures are in the card's memory until converted,
//! and the last ones arrive as `AMF_REPEAT`; objects are counted. The coding
//! itself calls back into the test, which has software for it.
#![allow(clippy::missing_safety_doc)]

use std::collections::{HashMap, VecDeque};
use std::ffi::{CString, c_char, c_void};
use std::ptr::{null, null_mut};
use std::sync::Mutex;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering};

type Obj = *mut Object;
type Rc = i32;

const OK: Rc = 0;
const INVALID_ARG: Rc = 4;
const NO_INTERFACE: Rc = 8;
const NOT_FOUND: Rc = 11;
const NOT_INITIALIZED: Rc = 13;
const NO_DEVICE: Rc = 17;
const EOF: Rc = 23;
const REPEAT: Rc = 24;
const INPUT_FULL: Rc = 25;
const CODEC_NOT_SUPPORTED: Rc = 30;
const FORMAT_NOT_SUPPORTED: Rc = 31;

const NV12: i32 = 1;
const P010: i32 = 10;
const HOST: i32 = 1;
const VULKAN: i32 = 9;

/// What the test does the coding with. A coder takes whole samples or tightly
/// packed planar pictures, and gives the other.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Hooks {
    open: unsafe extern "C" fn(*const c_char, i32, i32, i32) -> *mut c_void,
    push: unsafe extern "C" fn(*mut c_void, *const u8, usize, i32),
    finish: unsafe extern "C" fn(*mut c_void),
    /// 1 and a sample, which lasts until the next call, or 0.
    pull: unsafe extern "C" fn(*mut c_void, *mut Made) -> i32,
    close: unsafe extern "C" fn(*mut c_void),
}
#[repr(C)]
pub struct Made {
    data: *const u8,
    len: usize,
    key: i32,
    /// Which of the pictures pushed an encoder's packet is.
    picture: u64,
}

/// `AMFVariantStruct`.
#[repr(C)]
#[derive(Clone, Copy, PartialEq)]
struct Variant {
    kind: i32,
    value: [u64; 2],
}

#[repr(C)]
struct Object {
    /// First, as in every COM object.
    _table: *const usize,
    refs: AtomicIsize,
    what: What,
    properties: Mutex<HashMap<String, Variant>>,
}
enum What {
    Context(Mutex<Context>),
    Component(Mutex<Component>),
    Buffer(Mutex<Data>),
    Surface(Mutex<Data>),
    /// Belongs to its surface: which one, and 2 for Y or 3 for UV.
    Plane(usize, i32),
}
#[derive(Default)]
struct Context {
    card: Option<usize>,
    /// The `VkDevice` it was given.
    device: usize,
    components: usize,
    ended: bool,
}
struct Data {
    bytes: Vec<u8>,
    memory: i32,
    pts: i64,
    duration: i64,
    /// Of a surface: format, size, bytes in a row, and its planes.
    format: i32,
    size: [usize; 2],
    pitch: usize,
    planes: [usize; 2],
}
struct Component {
    context: usize,
    id: String,
    card: usize,
    encodes: bool,
    coder: usize,
    format: i32,
    size: [usize; 2],
    queue: VecDeque<usize>,
    stamps: Vec<i64>,
    ready: VecDeque<usize>,
    asked: usize,
    taken: usize,
    draining: bool,
    finished: bool,
    ended: bool,
    /// The rest of a sample is wanted, by a submission of nothing.
    more: bool,
}

static HOOKS: Mutex<Option<Hooks>> = Mutex::new(None);
static MISUSE: Mutex<Vec<String>> = Mutex::new(Vec::new());
static KEPT: AtomicIsize = AtomicIsize::new(0);
/// The rate control method of the last encoder to start, and its card.
static LAST: Mutex<(i64, i64)> = Mutex::new((-1, -1));
static REFUSED: AtomicUsize = AtomicUsize::new(0);

fn misuse(text: impl Into<String>) {
    MISUSE.lock().unwrap().push(text.into());
}
fn check(ok: bool, text: &str) {
    if !ok {
        misuse(text);
    }
}
fn chips() -> Vec<String> {
    let chips = std::env::var("STANDIN_AMF").unwrap_or_default();
    chips.split(',').map(str::to_owned).collect()
}
fn hooks() -> Hooks {
    HOOKS.lock().unwrap().expect("standin_hooks")
}

#[unsafe(no_mangle)]
pub extern "C" fn standin_hooks(hooks: Hooks) {
    *HOOKS.lock().unwrap() = Some(hooks);
}
/// Objects not given back.
#[unsafe(no_mangle)]
pub extern "C" fn standin_kept() -> isize {
    KEPT.load(Ordering::SeqCst)
}
/// How often the rules were broken; what was done goes to stderr.
#[unsafe(no_mangle)]
pub extern "C" fn standin_misuse() -> usize {
    let misuse = MISUSE.lock().unwrap();
    for m in misuse.iter().take(20) {
        eprintln!("misuse: {m}");
    }
    misuse.len()
}
/// The rate control method (`what` 0) and the card (1) of the last encoder to
/// start, and how many submissions met a full queue (2).
#[unsafe(no_mangle)]
pub extern "C" fn standin_last(what: i32) -> i64 {
    match what {
        0 => LAST.lock().unwrap().0,
        1 => LAST.lock().unwrap().1,
        _ => REFUSED.load(Ordering::SeqCst) as i64,
    }
}

// The tables. Slots by number: 3 of `AMFInterface`, 10 of
// `AMFPropertyStorage`, and then each interface's own.

struct Table([usize; 80]);
unsafe extern "system" fn uncalled() -> Rc {
    misuse("a slot that rivet does not use");
    INVALID_ARG
}
macro_rules! table {
    ($name:ident, $($slot:literal = $f:expr),* $(,)?) => {
        fn $name() -> *const usize {
            static TABLE: std::sync::OnceLock<Table> = std::sync::OnceLock::new();
            let table = TABLE.get_or_init(|| {
                #[allow(unused_mut)]
                let mut t = [uncalled as *const () as usize; 80];
                $(t[$slot] = $f as *const () as usize;)*
                Table(t)
            });
            table.0.as_ptr()
        }
    };
}
table!(
    context_table,
    0 = acquire,
    1 = release,
    2 = query,
    3 = set,
    4 = get,
    5 = has,
    13 = context_terminate,
    43 = alloc_buffer,
    44 = alloc_surface,
    // `AMFContext1`: 55, 56 and 57 are DX11's and the `Ex` allocators.
    58 = init_vulkan,
    64 = vulkan_extensions,
);
table!(
    component_table,
    0 = acquire,
    1 = release,
    2 = query,
    3 = set,
    4 = get,
    5 = has,
    17 = init,
    19 = component_terminate,
    20 = drain,
    22 = submit,
    23 = output,
);
table!(
    buffer_table,
    0 = acquire,
    1 = release,
    2 = query,
    3 = set,
    4 = get,
    5 = has,
    15 = convert,
    19 = set_pts,
    20 = get_pts,
    21 = set_duration,
    22 = get_duration,
    24 = buffer_size,
    25 = buffer_native,
);
table!(
    surface_table,
    0 = acquire,
    1 = release,
    2 = query,
    3 = set,
    4 = get,
    5 = has,
    15 = convert,
    19 = set_pts,
    20 = get_pts,
    21 = set_duration,
    22 = get_duration,
    23 = surface_format,
    24 = planes_count,
    25 = plane_at,
    26 = plane_of,
);
table!(
    plane_table,
    3 = plane_type,
    4 = plane_native,
    5 = plane_pixel,
    6 = plane_zero,
    7 = plane_zero,
    8 = plane_width,
    9 = plane_height,
    10 = plane_pitch,
    11 = plane_rows,
);
table!(factory_table, 0 = create_context, 1 = create_component);

fn make(table: *const usize, what: What) -> usize {
    if !matches!(what, What::Plane(..)) {
        KEPT.fetch_add(1, Ordering::SeqCst);
    }
    Box::into_raw(Box::new(Object {
        _table: table,
        refs: AtomicIsize::new(1),
        what,
        properties: Mutex::default(),
    })) as usize
}
unsafe fn at<'a>(p: usize) -> &'a Object {
    unsafe { &*(p as Obj) }
}
macro_rules! lock {
    ($p:expr, $kind:ident) => {
        match unsafe { &at($p as usize).what } {
            What::$kind(inner) => inner.lock().unwrap(),
            _ => panic!("not a {}", stringify!($kind)),
        }
    };
}
fn data<'a>(p: usize) -> std::sync::MutexGuard<'a, Data> {
    match unsafe { &at(p).what } {
        What::Buffer(d) | What::Surface(d) => d.lock().unwrap(),
        _ => panic!("not data"),
    }
}

unsafe extern "system" fn acquire(p: Obj) -> std::ffi::c_long {
    let refs = unsafe { &(*p).refs };
    (refs.fetch_add(1, Ordering::SeqCst) + 1) as _
}
unsafe extern "system" fn release(p: Obj) -> std::ffi::c_long {
    let left = unsafe { &(*p).refs }.fetch_sub(1, Ordering::SeqCst) - 1;
    if left > 0 {
        return left as _;
    }
    if left < 0 {
        misuse("released once too often");
        return left as _;
    }
    match unsafe { &(*p).what } {
        What::Context(c) => check(c.lock().unwrap().ended, "a context released, not ended"),
        What::Component(c) => {
            let c = c.lock().unwrap();
            check(c.ended, "a component released, not ended");
            lock!(c.context, Context).components -= 1;
            let context = c.context;
            drop(c);
            unsafe { release(context as Obj) };
        }
        What::Surface(d) => {
            for plane in d.lock().unwrap().planes {
                drop(unsafe { Box::from_raw(plane as Obj) });
            }
        }
        What::Buffer(_) => {}
        What::Plane(..) => misuse("a plane released"),
    }
    KEPT.fetch_sub(1, Ordering::SeqCst);
    // Not freed: a use after this one is then seen for what it is, by its
    // count, and not by a crash. The bytes are.
    if let What::Buffer(d) | What::Surface(d) = unsafe { &(*p).what } {
        d.lock().unwrap().bytes = Vec::new();
    }
    0
}
unsafe extern "system" fn query(p: Obj, id: *const [u32; 4], out: *mut usize) -> Rc {
    let first = unsafe { (*id)[0] };
    let known = matches!(
        (first, unsafe { &(*p).what }),
        (0xb04b_7248, What::Buffer(_))
            | (0x3075_dbe3, What::Surface(_))
            | (0xd9e9_f868, What::Context(_))
    );
    if !known {
        return NO_INTERFACE;
    }
    unsafe {
        acquire(p);
        *out = p as usize;
    }
    OK
}

fn text(p: *const u32) -> String {
    (0..)
        .map(|i| unsafe { *p.add(i) })
        .take_while(|&c| c != 0)
        .map(|c| char::from_u32(c).unwrap())
        .collect()
}

/// The type (1 bool, 2 integer, 7 rate) and the range of a property.
fn rule(id: &str, name: &str) -> Option<(i32, i64, i64)> {
    const BOOL: (i32, i64, i64) = (1, 0, 1);
    const ANY: (i32, i64, i64) = (2, 0, i64::MAX);
    const RATE: (i32, i64, i64) = (7, 1, i64::MAX);
    let int = |low, high| (2, low, high);
    if !id.contains("Encoder") {
        return Some(match name {
            "TimestampMode" => int(0, 2),
            "SurfaceCpu" => BOOL,
            _ => return None,
        });
    }
    // Each codec's names have its prefix, but for H.264's.
    let (prefix, h264) = match id {
        "AMFVideoEncoderVCE_AVC" => ("", true),
        "AMFVideoEncoderHW_HEVC" => ("Hevc", false),
        _ => ("Av1", false),
    };
    // AMD's own exception to the prefix.
    let name = match name {
        "AV1OutputMode" if prefix == "Av1" => "OutputMode",
        "Av1OutputMode" => return None,
        name => name.strip_prefix(prefix)?,
    };
    let common = match name {
        "Usage" => int(0, 5),
        "FrameRate" => RATE,
        "RateControlMethod" => int(0, 6),
        "QvbrQualityLevel" => int(1, 51),
        "TargetBitrate" | "PeakBitrate" | "VBVBufferSize" => int(1000, i64::MAX),
        "InitialVBVBufferFullness" => int(0, 64),
        "EnforceHRD" => BOOL,
        "ColorBitDepth" => int(8, 10),
        "OutputMode" => int(0, 2),
        "InColorProfile" | "OutColorProfile" if prefix != "Av1" => int(0, 8),
        "InColorTransferChar" | "OutColorTransferChar" if prefix != "Av1" => int(0, 18),
        "InColorPrimaries" | "OutColorPrimaries" if prefix != "Av1" => int(0, 22),
        _ => (0, 0, 0),
    };
    if common.0 != 0 {
        return Some(common);
    }
    Some(match (prefix, name) {
        ("" | "Hevc", "FillerDataEnable") => BOOL,
        ("", "Profile") => int(66, 258),
        ("", "ProfileLevel") => int(10, 62),
        ("", "QualityPreset") => int(0, 3),
        ("", "FullRangeColor") => BOOL,
        ("", "QPI" | "QPP" | "QPB") => int(0, 51),
        ("", "BPicturesPattern") => int(0, 3),
        ("", "IDRPeriod") => int(0, 1000),
        ("", "CABACEnable") => int(0, 2),
        ("", "ForcePictureType") if h264 => int(0, 6),
        ("", "InsertSPS" | "InsertPPS") => BOOL,
        ("Hevc", "Profile") => int(1, 2),
        ("Hevc", "Tier") => int(0, 1),
        ("Hevc", "ProfileLevel") => int(30, 186),
        ("Hevc", "QualityPreset") => int(0, 15),
        ("Hevc", "NominalRange") => int(0, 1),
        ("Hevc", "GOPSPerIDR") => ANY,
        ("Hevc", "GOPSize") => int(0, 1000),
        ("Hevc", "HeaderInsertionMode") => int(0, 2),
        ("Hevc", "QP_I" | "QP_P") => int(0, 51),
        ("Hevc", "ForcePictureType") => int(0, 4),
        ("Hevc", "InsertHeader") => BOOL,
        ("Av1", "QualityPreset") => int(0, 100),
        ("Av1", "QIndex_Intra" | "QIndex_Inter") => int(1, 255),
        ("Av1", "GOPSize") => ANY,
        ("Av1", "FillerData") => BOOL,
        ("Av1", "AQMode") => int(0, 1),
        ("Av1", "NumTilesPerFrame") => int(1, 128),
        ("Av1", "InputColorProfile" | "OutputColorProfile") => int(0, 8),
        ("Av1", "InputColorTransferChar" | "OutputColorTransferChar") => int(0, 18),
        ("Av1", "InputColorPrimaries" | "OutputColorPrimaries") => int(0, 22),
        ("Av1", "ForceFrameType") => int(0, 5),
        _ => return None,
    })
}
/// Set on a picture, and not on the encoder.
const PER_PICTURE: [&str; 7] = [
    "ForcePictureType",
    "InsertSPS",
    "InsertPPS",
    "HevcForcePictureType",
    "HevcInsertHeader",
    "Av1ForceFrameType",
    "",
];

unsafe extern "system" fn set(p: Obj, name: *const u32, v: Variant) -> Rc {
    let name = text(name);
    let object = unsafe { &*p };
    if let What::Component(c) = &object.what {
        let c = c.lock().unwrap();
        check(
            !PER_PICTURE.contains(&name.as_str()),
            "a picture's property on an encoder",
        );
        let Some((kind, low, high)) = rule(&c.id, &name) else {
            return NOT_FOUND;
        };
        let number = match kind {
            1 => (v.value[0] & 0xFF) as i64,
            // The numerator; the denominator is above it.
            7 => (v.value[0] & 0xFFFF_FFFF) as i64,
            _ => v.value[0] as i64,
        };
        if v.kind != kind || !(low..=high).contains(&number) {
            misuse(format!("{name}: type {}, value {number}", v.kind));
            return INVALID_ARG;
        }
        check(kind != 7 || v.value[0] >> 32 != 0, "a rate over nothing");
        check(c.coder == 0, "a property set after Init");
        let old = chips()[c.card].starts_with("polaris");
        if old && name.ends_with("RateControlMethod") && number == 4 {
            return INVALID_ARG;
        }
    } else {
        check(
            PER_PICTURE.contains(&name.as_str()),
            "a property no picture has",
        );
    }
    object.properties.lock().unwrap().insert(name, v);
    OK
}
unsafe extern "system" fn get(p: Obj, name: *const u32, out: *mut Variant) -> Rc {
    let properties = unsafe { &*p }.properties.lock().unwrap();
    match properties.get(&text(name)) {
        Some(v) => unsafe {
            *out = *v;
            OK
        },
        None => NOT_FOUND,
    }
}
unsafe extern "system" fn has(p: Obj, name: *const u32) -> u8 {
    let properties = unsafe { &*p }.properties.lock().unwrap();
    properties.contains_key(&text(name)) as u8
}

struct Factory(usize);
#[unsafe(no_mangle)]
pub unsafe extern "C" fn AMFInit(version: u64, out: *mut usize) -> Rc {
    static FACTORY: std::sync::OnceLock<Factory> = std::sync::OnceLock::new();
    check(version >> 32 == 0x0001_0004, "a version that is not 1.4");
    let factory = FACTORY.get_or_init(|| Factory(factory_table() as usize));
    unsafe { *out = (&raw const factory.0) as usize };
    OK
}
unsafe extern "system" fn create_context(_: *mut c_void, out: *mut usize) -> Rc {
    let context = What::Context(Mutex::default());
    unsafe { *out = make(context_table(), context) };
    OK
}

/// `AMFVulkanDevice`.
#[repr(C)]
struct VulkanDevice {
    size: usize,
    next: usize,
    instance: *const [u32; 2],
    physical: *const [u32; 2],
    device: *const [u32; 2],
}
unsafe extern "system" fn init_vulkan(p: Obj, device: *const VulkanDevice) -> Rc {
    let mut c = lock!(p, Context);
    check(c.card.is_none(), "InitVulkan twice");
    let mut card = 0;
    if !device.is_null() {
        // The handles of `vulkan.rs` beside this: a mark and a card's number.
        let d = unsafe { &*device };
        let whole = unsafe {
            (*d.instance)[0] == 0x494E_5354
                && (*d.physical)[0] == 0x5048_5953
                && (*d.device)[0] == 0x4445_5653
                && (*d.device)[1] == (*d.physical)[1]
        };
        check(d.size == 40 && d.next == 0 && whole, "not a Vulkan device");
        card = unsafe { (*d.physical)[1] } as usize;
        c.device = d.device as usize;
    }
    if card >= chips().len() || chips()[card].is_empty() {
        return NO_DEVICE;
    }
    c.card = Some(card);
    OK
}
unsafe extern "system" fn vulkan_extensions(_: Obj, n: *mut usize, out: *mut *const c_char) -> Rc {
    // The last is one that the stand-in for Vulkan lacks.
    let names = [
        c"VK_KHR_external_memory_fd",
        c"VK_KHR_external_semaphore_fd",
        c"VK_AMD_device_coherent_memory",
        c"VK_KHR_video_decode_av1",
    ];
    unsafe {
        if !out.is_null() {
            check(*n == names.len(), "room for another number of extensions");
            for (i, name) in names.iter().take(*n).enumerate() {
                *out.add(i) = name.as_ptr();
            }
        }
        *n = names.len();
    }
    OK
}
unsafe extern "system" fn context_terminate(p: Obj) -> Rc {
    let mut c = lock!(p, Context);
    check(c.components == 0, "a context ended before its components");
    if c.device != 0 {
        let mark = unsafe { *(c.device as *const u32) };
        check(mark == 0x4445_5653, "a context ended after its device");
    }
    c.ended = true;
    OK
}

fn surface(memory: i32, format: i32, size: [usize; 2]) -> usize {
    let deep = 1 + (format == P010) as usize;
    let pitch = (size[0].next_multiple_of(2) * deep).next_multiple_of(256);
    let rows = size[1] + size[1].div_ceil(2);
    let made = make(
        surface_table(),
        What::Surface(Mutex::new(Data {
            // Not blank, so that a row or a margin read by mistake shows.
            bytes: vec![0xEE; pitch * rows],
            memory,
            pts: 0,
            duration: 0,
            format,
            size,
            pitch,
            planes: [0; 2],
        })),
    );
    data(made).planes = [2, 3].map(|which| make(plane_table(), What::Plane(made, which)));
    made
}
fn buffer(bytes: Vec<u8>) -> usize {
    make(
        buffer_table(),
        What::Buffer(Mutex::new(Data {
            bytes,
            memory: HOST,
            pts: 0,
            duration: 0,
            format: 0,
            size: [0; 2],
            pitch: 0,
            planes: [0; 2],
        })),
    )
}
unsafe extern "system" fn alloc_buffer(p: Obj, memory: i32, len: usize, out: *mut usize) -> Rc {
    if lock!(p, Context).card.is_none() {
        return NOT_INITIALIZED;
    }
    check(memory == HOST && len > 0, "a buffer of another kind");
    unsafe { *out = buffer(vec![0xEE; len]) };
    OK
}
unsafe extern "system" fn alloc_surface(
    p: Obj,
    memory: i32,
    format: i32,
    w: i32,
    h: i32,
    out: *mut usize,
) -> Rc {
    if lock!(p, Context).card.is_none() {
        return NOT_INITIALIZED;
    }
    check(memory == HOST, "a surface of another kind");
    if ![NV12, P010].contains(&format) || w <= 0 || h <= 0 {
        return INVALID_ARG;
    }
    unsafe { *out = surface(memory, format, [w as usize, h as usize]) };
    OK
}

unsafe extern "system" fn create_component(
    _: *mut c_void,
    context: Obj,
    id: *const u32,
    out: *mut usize,
) -> Rc {
    let id = text(id);
    let mut c = lock!(context, Context);
    let Some(card) = c.card else {
        return NOT_INITIALIZED;
    };
    let old = chips()[card].starts_with("polaris");
    let has = match id.as_str() {
        "AMFVideoEncoderVCE_AVC" | "AMFVideoEncoderHW_HEVC" => true,
        "AMFVideoDecoderUVD_H264_AVC" | "AMFVideoDecoderHW_H265_HEVC" => true,
        "AMFVideoEncoderHW_AV1" | "AMFVideoDecoderHW_AV1" | "AMFVideoDecoderHW_VP9" => !old,
        _ => {
            misuse(format!("no component is called {id}"));
            false
        }
    };
    if !has {
        return CODEC_NOT_SUPPORTED;
    }
    c.components += 1;
    drop(c);
    unsafe { acquire(context) };
    let component = Component {
        context: context as usize,
        encodes: id.contains("Encoder"),
        id,
        card,
        coder: 0,
        format: 0,
        size: [0; 2],
        queue: VecDeque::new(),
        stamps: Vec::new(),
        ready: VecDeque::new(),
        asked: 0,
        taken: 0,
        draining: false,
        finished: false,
        ended: false,
        more: false,
    };
    unsafe { *out = make(component_table(), What::Component(Mutex::new(component))) };
    OK
}

unsafe extern "system" fn init(p: Obj, format: i32, w: i32, h: i32) -> Rc {
    let mut c = lock!(p, Component);
    check(c.coder == 0, "Init twice");
    if ![NV12, P010].contains(&format) {
        return FORMAT_NOT_SUPPORTED;
    }
    let old = chips()[c.card].starts_with("polaris");
    if c.encodes {
        let deep = format == P010;
        let avc = c.id.ends_with("AVC");
        if deep && (old || avc) {
            return FORMAT_NOT_SUPPORTED;
        }
        let properties = unsafe { &(*p).properties }.lock().unwrap();
        let number = |tail: &str| {
            let mut found = properties.iter().filter(|(k, _)| k.ends_with(tail));
            found.next().map_or(-1, |(_, v)| v.value[0] as i64)
        };
        let depth = if deep { 10 } else { 8 };
        check(
            number("ColorBitDepth") == depth,
            "a depth that is not the format's",
        );
        *LAST.lock().unwrap() = (number("RateControlMethod"), c.card as i64);
    }
    let id = CString::new(c.id.as_str()).unwrap();
    c.coder = unsafe { (hooks().open)(id.as_ptr(), format, w, h) } as usize;
    c.format = format;
    c.size = [w as usize, h as usize];
    if c.coder == 0 { INVALID_ARG } else { OK }
}

unsafe extern "system" fn component_terminate(p: Obj) -> Rc {
    let mut c = lock!(p, Component);
    c.ended = true;
    for left in c.queue.drain(..).collect::<Vec<_>>() {
        unsafe { release(left as Obj) };
    }
    for left in c.ready.drain(..).collect::<Vec<_>>() {
        unsafe { release(left as Obj) };
    }
    if c.coder != 0 {
        unsafe { (hooks().close)(c.coder as *mut c_void) };
        c.coder = 0;
    }
    OK
}

unsafe extern "system" fn submit(p: Obj, input: Obj) -> Rc {
    let mut c = lock!(p, Component);
    if c.coder == 0 {
        misuse("SubmitInput without Init");
        return NOT_INITIALIZED;
    }
    check(!c.draining, "input after Drain");
    if input.is_null() {
        check(c.more, "nothing submitted, unasked");
        c.more = false;
        return OK;
    }
    check(!c.more, "a sample submitted again instead of nothing");
    if c.queue.len() >= 3 {
        REFUSED.fetch_add(1, Ordering::SeqCst);
        return INPUT_FULL;
    }
    match unsafe { &(*input).what } {
        What::Surface(d) if c.encodes => {
            let d = d.lock().unwrap();
            check(
                d.format == c.format && d.size == c.size,
                "a picture of another kind",
            );
        }
        What::Buffer(_) if !c.encodes => {}
        _ => {
            misuse("input of the wrong kind");
            return INVALID_ARG;
        }
    }
    unsafe { acquire(input) };
    c.queue.push_back(input as usize);
    c.taken += 1;
    // A VP9 sample may hold a second picture.
    if c.id.ends_with("VP9") && c.taken % 3 == 0 {
        c.more = true;
        return REPEAT;
    }
    OK
}
unsafe extern "system" fn drain(p: Obj) -> Rc {
    let mut c = lock!(p, Component);
    check(!c.draining && !c.more, "Drain out of turn");
    c.draining = true;
    OK
}

/// A surface's picture, planar and packed.
fn planar(d: &Data) -> Vec<u8> {
    let deep = d.format == P010;
    let bytes = 1 + deep as usize;
    let sample = |out: &mut Vec<u8>, at: usize| {
        if deep {
            // The ten bits are at the top, and nothing is under them.
            let v = u16::from_le_bytes([d.bytes[at], d.bytes[at + 1]]);
            check(v & 63 == 0, "bits under the ten of P010");
            out.extend_from_slice(&(v >> 6).to_le_bytes());
        } else {
            out.push(d.bytes[at]);
        }
    };
    let [w, h] = d.size;
    let mut out = Vec::new();
    for y in 0..h {
        for x in 0..w {
            sample(&mut out, y * d.pitch + x * bytes);
        }
    }
    for which in 0..2 {
        for y in 0..h.div_ceil(2) {
            for x in 0..w.div_ceil(2) {
                sample(&mut out, (h + y) * d.pitch + (2 * x + which) * bytes);
            }
        }
    }
    out
}
/// The picture the coder made, in the card's memory and in its own layout.
fn picture(c: &Component, from: &[u8]) -> usize {
    let [w, h] = c.size;
    // VP9's surface is the picture's size, and the others' are whole blocks.
    let size = match c.id.ends_with("VP9") {
        true => c.size,
        false => c.size.map(|v| v.next_multiple_of(16)),
    };
    let deep = c.format == P010;
    let bytes = 1 + deep as usize;
    let made = surface(VULKAN, c.format, size);
    let mut d = data(made);
    let pitch = d.pitch;
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    check(
        from.len() == (w * h + 2 * cw * ch) * bytes,
        "a picture of another size",
    );
    let mut put = |to: usize, i: usize| {
        if deep {
            let v = u16::from_le_bytes([from[2 * i], from[2 * i + 1]]) << 6;
            d.bytes[to..to + 2].copy_from_slice(&v.to_le_bytes());
        } else {
            d.bytes[to] = from[i];
        }
    };
    for (y, x) in (0..h).flat_map(|y| (0..w).map(move |x| (y, x))) {
        put(y * pitch + x * bytes, y * w + x);
    }
    for (y, x) in (0..ch).flat_map(|y| (0..cw).map(move |x| (y, x))) {
        for which in 0..2 {
            let to = (size[1] + y) * pitch + (2 * x + which) * bytes;
            put(to, w * h + which * cw * ch + y * cw + x);
        }
    }
    drop(d);
    made
}

/// One step of the card's work: an input, or the end of them.
unsafe fn work(c: &mut Component) {
    let coder = c.coder as *mut c_void;
    let hooks = hooks();
    if let Some(input) = c.queue.pop_front() {
        let object = unsafe { at(input) };
        let key = {
            let properties = object.properties.lock().unwrap();
            let value = |name| properties.get(name).map_or(0, |v: &Variant| v.value[0]);
            if value("ForcePictureType") == 2 {
                let sets = value("InsertSPS") & value("InsertPPS") & 1;
                check(sets == 1, "an IDR without its parameter sets");
            }
            value("ForcePictureType") == 2
                || value("HevcForcePictureType") == 2
                || value("Av1ForceFrameType") == 1
        };
        let d = data(input);
        let bytes = if c.encodes {
            planar(&d)
        } else {
            d.bytes.clone()
        };
        c.stamps.push(d.pts);
        drop(d);
        unsafe {
            (hooks.push)(coder, bytes.as_ptr(), bytes.len(), key as i32);
            release(input as Obj);
        }
    } else if c.draining && !c.finished {
        unsafe { (hooks.finish)(coder) };
        c.finished = true;
    }
    let mut made = Made {
        data: null(),
        len: 0,
        key: 0,
        picture: 0,
    };
    while unsafe { (hooks.pull)(coder, &mut made) } == 1 {
        let bytes = unsafe { std::slice::from_raw_parts(made.data, made.len) };
        let out = if c.encodes {
            let out = buffer(bytes.to_vec());
            data(out).pts = c.stamps[made.picture as usize];
            let (name, other) = match c.id.as_str() {
                "AMFVideoEncoderVCE_AVC" => ("OutputDataType", 2),
                "AMFVideoEncoderHW_HEVC" => ("HevcOutputDataType", 2),
                _ => ("Av1OutputFrameType", 1),
            };
            let kind = if made.key == 1 { 0 } else { other };
            let value = Variant {
                kind: 2,
                value: [kind, 0],
            };
            let mut properties = unsafe { at(out) }.properties.lock().unwrap();
            properties.insert(name.into(), value);
            drop(properties);
            out
        } else {
            picture(c, bytes)
        };
        c.ready.push_back(out);
    }
}
unsafe extern "system" fn output(p: Obj, out: *mut usize) -> Rc {
    let mut c = lock!(p, Component);
    unsafe { *out = 0 };
    if c.coder == 0 {
        misuse("QueryOutput without Init");
        return NOT_INITIALIZED;
    }
    c.asked += 1;
    // The card is slower than the caller: every other time there is nothing.
    if c.asked % 2 == 0 {
        unsafe { work(&mut c) };
        if c.ready.is_empty() && !c.finished {
            return REPEAT;
        }
    } else if c.ready.is_empty() || !c.finished {
        return REPEAT;
    }
    let Some(made) = c.ready.pop_front() else {
        return EOF;
    };
    unsafe { *out = made };
    // A decoder's last pictures but one are given with "ask again".
    if !c.encodes && c.draining && !c.ready.is_empty() {
        return REPEAT;
    }
    OK
}

unsafe extern "system" fn convert(p: Obj, memory: i32) -> Rc {
    check(memory == HOST, "converted to other memory");
    data(p as usize).memory = memory;
    OK
}
unsafe extern "system" fn set_pts(p: Obj, v: i64) {
    data(p as usize).pts = v;
}
unsafe extern "system" fn get_pts(p: Obj) -> i64 {
    data(p as usize).pts
}
unsafe extern "system" fn set_duration(p: Obj, v: i64) {
    data(p as usize).duration = v;
}
unsafe extern "system" fn get_duration(p: Obj) -> i64 {
    data(p as usize).duration
}
unsafe extern "system" fn buffer_size(p: Obj) -> usize {
    data(p as usize).bytes.len()
}
unsafe extern "system" fn buffer_native(p: Obj) -> *mut c_void {
    data(p as usize).bytes.as_mut_ptr().cast()
}
unsafe extern "system" fn surface_format(p: Obj) -> i32 {
    data(p as usize).format
}
unsafe extern "system" fn planes_count(_: Obj) -> usize {
    2
}
unsafe extern "system" fn plane_at(p: Obj, i: usize) -> usize {
    data(p as usize).planes.get(i).copied().unwrap_or(0)
}
unsafe extern "system" fn plane_of(p: Obj, which: i32) -> usize {
    match which {
        2 | 3 => data(p as usize).planes[which as usize - 2],
        _ => 0,
    }
}
unsafe fn plane(p: Obj) -> (usize, i32) {
    match unsafe { &(*p).what } {
        What::Plane(surface, which) => (*surface, *which),
        _ => panic!("not a plane"),
    }
}
unsafe extern "system" fn plane_type(p: Obj) -> i32 {
    unsafe { plane(p) }.1
}
unsafe extern "system" fn plane_native(p: Obj) -> *mut c_void {
    let (surface, which) = unsafe { plane(p) };
    let mut d = data(surface);
    // An address in the card's memory is of no use to the host.
    if d.memory != HOST {
        return null_mut();
    }
    let rows = if which == 3 { d.size[1] } else { 0 };
    let start = rows * d.pitch;
    unsafe { d.bytes.as_mut_ptr().add(start) }.cast()
}
unsafe extern "system" fn plane_pixel(p: Obj) -> i32 {
    let (surface, which) = unsafe { plane(p) };
    (1 + (data(surface).format == P010) as i32) * (which - 1)
}
unsafe extern "system" fn plane_zero(_: Obj) -> i32 {
    0
}
unsafe extern "system" fn plane_width(p: Obj) -> i32 {
    let (surface, which) = unsafe { plane(p) };
    data(surface).size[0].div_ceil(which as usize - 1) as i32
}
unsafe extern "system" fn plane_height(p: Obj) -> i32 {
    let (surface, which) = unsafe { plane(p) };
    data(surface).size[1].div_ceil(which as usize - 1) as i32
}
unsafe extern "system" fn plane_pitch(p: Obj) -> i32 {
    data(unsafe { plane(p) }.0).pitch as i32
}
unsafe extern "system" fn plane_rows(p: Obj) -> i32 {
    unsafe { plane_height(p) }
}
