//! An NVIDIA, AMD or Intel card as the `Device` rivet-h26x and rivet-av1 work on.
//!
//! Everything a decoder asks for goes to one stream of the driver's, which runs it in
//! order while the CPU goes on to the next picture's entropy decoding. That
//! order is what the rest relies on: a parameter block can be written again
//! right after a launch that reads it, and a freed buffer can be handed out
//! again at once, because whatever uses it next comes later in the stream.
//!
//! Uploads are copied into page-locked blocks first ([`Staging`]). A copy
//! from ordinary memory would make the driver wait for the stream, and the
//! caller could not have its memory back until then.

#![allow(
    clippy::wildcard_imports,
    reason = "the table of driver calls and its types"
)]

use std::collections::{HashMap, VecDeque};
use std::ffi::{CString, c_void};
use std::ptr::null_mut;
use std::sync::{Arc, Mutex, Weak};

use anyhow::{Context as _, Result, bail};

use super::api::*;

/// Launches from one event to the next, and how many events may be queued
/// before a launch waits for the oldest (see [`ComputeDevice::pace`]).
const LAUNCHES_PER_MARK: u32 = 64;
const MARKS_QUEUED: usize = 10;

/// Threads in a block. Items do not talk to each other, so this only
/// decides how a launch is divided among the card's processors.
const BLOCK: u32 = 128;
/// The size of a page-locked block; a larger upload gets one of its own size.
const STAGING_BLOCK: usize = 4 << 20;
/// Page-locked blocks kept in flight before an upload waits for the oldest.
const STAGING_BLOCKS: usize = 16;
/// Freed device memory kept for reuse; beyond it, it goes back to the driver.
const POOL_LIMIT: usize = 512 << 20;
/// Page-locked memory a context keeps from closed streams for the next ones.
const BLOCKS_LIMIT: usize = 512 << 20;

/// A codec's kernels, and the name they are known by.
#[derive(Clone, Copy)]
pub struct Kernels {
    pub name: &'static str,
    pub image: Image,
}

/// What a driver loads kernels from.
#[derive(Clone, Copy)]
pub enum Image {
    /// PTX, which NVIDIA's driver compiles for the card.
    Ptx(&'static str),
    /// Machine code for each family of AMD chips: a clang offload bundle,
    /// compressed with zlib. HIP picks the card's from it.
    Bundle(&'static [u8]),
    /// For `OpenCL`: SPIR-V, which the driver compiles, and for an AMD driver
    /// that takes none the bundle (empty in a build without AMD's cards). Both
    /// are compressed with zlib.
    OpenCl {
        spirv: &'static [u8],
        bundle: &'static [u8],
    },
}

/// A context on one card and the modules loaded in it, shared by the
/// decoders of this process that use the card: creating a context and
/// compiling a module take far longer than a thumbnail's decode.
pub struct Context {
    api: Api,
    raw: CUcontext,
    modules: Mutex<HashMap<&'static str, Module>>,
    /// Page-locked blocks of streams that have closed. Page-locking memory
    /// takes the driver long enough that a job which opens an encoder for
    /// every chunk would spend more on it than on the chunk.
    blocks: Mutex<Vec<Block>>,
    // Last: the table above points into it.
    _lib: Option<libloading::Library>,
}

// SAFETY: a context may be used from any thread that makes it current, which
// `Current` does; the driver synchronises calls on it.
unsafe impl Send for Context {}
// SAFETY: as above.
unsafe impl Sync for Context {}

/// A loaded module, and what it was loaded from: HIP may read the image again
/// when a kernel is first asked for.
struct Module {
    raw: usize,
    _image: Vec<u8>,
}

/// Makes a context current on this thread until dropped.
struct Current<'a>(&'a Context);

impl Drop for Current<'_> {
    fn drop(&mut self) {
        let mut popped = null_mut();
        // SAFETY: pops what `Context::current` pushed.
        unsafe { (self.0.api.ctx_pop)(&raw mut popped) };
    }
}

impl Context {
    /// The context for card `ordinal` (the driver's numbering).
    ///
    /// # Errors
    ///
    /// When the runtime cannot be loaded, or the card has no such number or
    /// gives no context.
    pub fn on(runtime: Runtime, ordinal: u32) -> Result<Arc<Self>> {
        type Open = ((Runtime, u32), Weak<Context>);
        static OPEN: Mutex<Vec<Open>> = Mutex::new(Vec::new());
        let ordinal = (runtime, ordinal);
        let mut open = OPEN.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(ctx) = open
            .iter()
            .find(|(o, _)| *o == ordinal)
            .and_then(|(_, w)| w.upgrade())
        {
            return Ok(ctx);
        }
        open.retain(|(_, w)| w.strong_count() > 0);
        let (api, lib) = match runtime {
            Runtime::Cuda => Api::load().map(|(api, lib)| (api, Some(lib)))?,
            Runtime::Hip => (super::hip::api()?, None),
            Runtime::OpenCl => (super::ocl::api()?, None),
        };
        let ctx = Self::create(api, lib, ordinal.1)?;
        open.push((ordinal, Arc::downgrade(&ctx)));
        Ok(ctx)
    }

    pub(super) fn create(
        api: Api,
        lib: Option<libloading::Library>,
        ordinal: u32,
    ) -> Result<Arc<Self>> {
        let _init = crate::cuda_lock::lock_for_cuda_init();
        let mut raw = null_mut();
        // SAFETY: plain driver calls, their results written to locals.
        unsafe {
            api.check("cuInit", (api.init)(0))?;
            let mut dev = 0;
            api.check(
                "cuDeviceGet",
                (api.device_get)(&raw mut dev, ordinal as i32),
            )
            .with_context(|| format!("GPU {ordinal}"))?;
            let flags = CTX_SCHED_BLOCKING_SYNC | CTX_LMEM_RESIZE_TO_MAX;
            api.check("cuCtxCreate", (api.ctx_create)(&raw mut raw, flags, dev))?;
            // Creating it made it current on this thread; `Current` does that
            // from here on.
            let mut popped = null_mut();
            (api.ctx_pop)(&raw mut popped);
        }
        Ok(Arc::new(Context {
            api,
            raw,
            modules: Mutex::new(HashMap::new()),
            blocks: Mutex::new(Vec::new()),
            _lib: lib,
        }))
    }

    /// The smallest kept block of at least `len` bytes, unless it is far
    /// larger: a small read should not hold a frame's block.
    fn kept_block(&self, len: usize) -> Option<Block> {
        let mut blocks = self.blocks.lock().unwrap_or_else(|p| p.into_inner());
        let fits = |b: &Block| b.len >= len && b.len / 4 <= len;
        let candidates = blocks.iter().enumerate().filter(|(_, b)| fits(b));
        let i = candidates.min_by_key(|(_, b)| b.len)?.0;
        Some(blocks.swap_remove(i))
    }

    /// Keeps a block no stream uses any more, or gives it back to the driver
    /// if enough are kept.
    ///
    /// The context must be current.
    unsafe fn keep_block(&self, b: Block) {
        let mut blocks = self.blocks.lock().unwrap_or_else(|p| p.into_inner());
        let kept: usize = blocks.iter().map(|b| b.len).sum();
        if kept + b.len <= BLOCKS_LIMIT {
            blocks.push(Block { used: 0, ..b });
        } else {
            unsafe { self.drop_block(b) };
        }
    }

    #[allow(
        clippy::needless_pass_by_value,
        reason = "it frees the memory, so nobody may keep the block"
    )]
    unsafe fn drop_block(&self, b: Block) {
        unsafe {
            (self.api.host_free)(b.ptr.cast());
            (self.api.event_destroy)(b.done);
        }
    }

    fn current(&self) -> Result<Current<'_>> {
        // SAFETY: a live context.
        let rc = unsafe { (self.api.ctx_push)(self.raw) };
        self.api.check("cuCtxPushCurrent", rc)?;
        Ok(Current(self))
    }

    /// The module of `kernels`, loaded for this card on its first use.
    fn module(&self, kernels: &Kernels) -> Result<CUmodule> {
        let mut modules = self.modules.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(m) = modules.get(kernels.name) {
            return Ok(m.raw as CUmodule);
        }
        let _current = self.current()?;
        let image = match kernels.image {
            Image::Ptx(text) => CString::new(text)
                .context("PTX with a NUL in it")?
                .into_bytes_with_nul(),
            Image::Bundle(z) => unpack(z, kernels)?,
            Image::OpenCl { spirv, bundle } => {
                let native = !super::ocl::takes_spirv(self.raw) && !bundle.is_empty();
                // Neither says how long it is.
                let words = unpack(if native { bundle } else { spirv }, kernels)?;
                let mut image = (words.len() as u64).to_ne_bytes().to_vec();
                image.extend_from_slice(&words);
                image
            }
        };
        let mut log = vec![0u8; 8192];
        let mut options = [JIT_ERROR_LOG_BUFFER, JIT_ERROR_LOG_BUFFER_SIZE];
        let mut values = [log.as_mut_ptr().cast::<c_void>(), log.len() as *mut c_void];
        let mut module = null_mut();
        let start = std::time::Instant::now();
        // SAFETY: the option arrays have the count given, the log its size.
        let rc = unsafe {
            (self.api.module_load)(
                &raw mut module,
                image.as_ptr().cast(),
                options.len() as u32,
                options.as_mut_ptr(),
                values.as_mut_ptr(),
            )
        };
        self.api.check("cuModuleLoadDataEx", rc).with_context(|| {
            let end = log.iter().position(|&b| b == 0).unwrap_or(log.len());
            format!(
                "loading the {} kernels for this card: {}",
                kernels.name,
                String::from_utf8_lossy(&log[..end]).trim()
            )
        })?;
        tracing::debug!(
            module = kernels.name,
            runtime = ?self.api.runtime,
            ms = start.elapsed().as_millis() as u64,
            "GPU kernels loaded"
        );
        let loaded = Module {
            raw: module as usize,
            _image: image,
        };
        modules.insert(kernels.name, loaded);
        Ok(module)
    }
}

fn unpack(z: &[u8], kernels: &Kernels) -> Result<Vec<u8>> {
    rpng::deflate::zlib_decompress(z)
        .map_err(|e| anyhow::anyhow!("the {} kernels: {e}", kernels.name))
}

impl Drop for Context {
    fn drop(&mut self) {
        let blocks = std::mem::take(self.blocks.get_mut().unwrap_or_else(|p| p.into_inner()));
        let modules = std::mem::take(self.modules.get_mut().unwrap_or_else(|p| p.into_inner()));
        if let Ok(_current) = self.current() {
            for b in blocks {
                // SAFETY: the context is current, and no stream is left.
                unsafe { self.drop_block(b) };
            }
            for m in modules.into_values() {
                // SAFETY: as above. (HIP has no context to take them along.)
                unsafe { (self.api.module_unload)(m.raw as CUmodule) };
            }
        }
        let _init = crate::cuda_lock::lock_for_cuda_init();
        // SAFETY: nothing else holds it.
        unsafe { (self.api.ctx_destroy)(self.raw) };
    }
}

/// A page-locked block, and the event that says when the copies out of it
/// have been made.
struct Block {
    ptr: *mut u8,
    len: usize,
    used: usize,
    done: CUevent,
}

/// The blocks uploads are staged in: one being filled, the rest waiting for
/// the stream to have read them, oldest first.
#[derive(Default)]
struct Staging {
    filling: Option<Block>,
    in_flight: VecDeque<Block>,
}

/// A launchable kernel.
#[derive(Clone, Copy)]
struct Function {
    raw: CUfunction,
    block: u32,
}

/// Counts for the log and the tests.
#[derive(Debug, Default, Clone, Copy)]
pub struct Counts {
    pub launches: u64,
    pub uploaded: u64,
    pub downloaded: u64,
}

/// One decoder's stream on a card.
pub struct ComputeDevice {
    ctx: Arc<Context>,
    module: CUmodule,
    stream: CUstream,
    functions: HashMap<&'static str, Function>,
    /// Device memory in use, by address: the size it was allocated with.
    live: HashMap<CUdeviceptr, usize>,
    /// Freed device memory, by size.
    pool: HashMap<usize, Vec<CUdeviceptr>>,
    pooled: usize,
    staging: Staging,
    /// Where downloads land before they are copied out.
    landing: Option<Block>,
    /// Copies begun and not taken, by number; and blocks for the next ones.
    reads: HashMap<u64, Block>,
    spare: Vec<Block>,
    next_read: u64,
    /// Events among the launches still queued, oldest first; the launches
    /// since the last of them; and events for the next ones.
    marks: VecDeque<CUevent>,
    unmarked: u32,
    idle: Vec<CUevent>,
    counts: Counts,
}

// SAFETY: the raw handles belong to the context, which any thread may use
// (see `Context`), and `&mut self` keeps this decoder's own to one at a time.
unsafe impl Send for ComputeDevice {}

/// The size a request is allocated with: at least 4 KiB, and rounded up to
/// an eighth of its power of two so that similar requests share the pool.
fn size_class(len: usize) -> usize {
    let step = (len.max(4096).next_power_of_two() / 8).max(4096);
    len.max(1).next_multiple_of(step)
}

impl ComputeDevice {
    /// A stream on card `ordinal` with `kernels`.
    ///
    /// # Errors
    ///
    /// When the card or its driver cannot be used, or does not load the
    /// kernels.
    pub fn new(runtime: Runtime, ordinal: u32, kernels: Kernels) -> Result<Self> {
        Self::in_context(Context::on(runtime, ordinal)?, kernels)
    }

    pub(super) fn in_context(ctx: Arc<Context>, kernels: Kernels) -> Result<Self> {
        let module = ctx.module(&kernels)?;
        let mut stream = null_mut();
        {
            let _current = ctx.current()?;
            // SAFETY: the context is current.
            let rc = unsafe { (ctx.api.stream_create)(&raw mut stream, 0) };
            ctx.api.check("cuStreamCreate", rc)?;
        }
        Ok(ComputeDevice {
            ctx,
            module,
            stream,
            functions: HashMap::new(),
            live: HashMap::new(),
            pool: HashMap::new(),
            pooled: 0,
            staging: Staging::default(),
            landing: None,
            reads: HashMap::new(),
            spare: Vec::new(),
            next_read: 0,
            marks: VecDeque::new(),
            unmarked: 0,
            idle: Vec::new(),
            counts: Counts::default(),
        })
    }

    /// What has been asked of the card so far.
    #[must_use]
    pub fn counts(&self) -> Counts {
        self.counts
    }

    /// A page-locked block of at least `len` bytes.
    ///
    /// The context must be current.
    unsafe fn new_block(&self, len: usize) -> Result<Block> {
        let api = &self.ctx.api;
        let len = len.max(STAGING_BLOCK);
        if let Some(b) = self.ctx.kept_block(len) {
            return Ok(b);
        }
        let (mut ptr, mut done) = (null_mut(), null_mut());
        unsafe {
            api.check(
                "cuEventCreate",
                (api.event_create)(&raw mut done, EVENT_FLAGS),
            )?;
            let rc = (api.host_alloc)(&raw mut ptr, len, 0);
            if let Err(e) = api.check("cuMemHostAlloc", rc) {
                (api.event_destroy)(done);
                return Err(e);
            }
        }
        Ok(Block {
            ptr: ptr.cast(),
            len,
            used: 0,
            done,
        })
    }

    /// Room for `len` bytes that the stream is not reading.
    ///
    /// The context must be current.
    unsafe fn stage(&mut self, len: usize) -> Result<*mut u8> {
        let api = self.ctx.api;
        let fits = |b: &Block| b.used + len <= b.len;
        if !self.staging.filling.as_ref().is_some_and(fits) {
            if let Some(b) = self.staging.filling.take() {
                // Everything staged in it was sent before this event.
                let rc = unsafe { (api.event_record)(b.done, self.stream) };
                self.staging.in_flight.push_back(b);
                api.check("cuEventRecord", rc)?;
            }
            // The oldest block, if the stream is through with it or there are
            // enough of them; else another.
            let mut reuse = None;
            if let Some(oldest) = self.staging.in_flight.front() {
                let must = self.staging.in_flight.len() >= STAGING_BLOCKS;
                let rc = unsafe {
                    if must {
                        (api.event_sync)(oldest.done)
                    } else {
                        (api.event_query)(oldest.done)
                    }
                };
                if must || rc != NOT_READY {
                    api.check("waiting for an upload", rc)?;
                    reuse = self.staging.in_flight.pop_front();
                }
            }
            let block = match reuse {
                Some(b) if b.len >= len => Block { used: 0, ..b },
                other => {
                    if let Some(small) = other {
                        unsafe { self.ctx.keep_block(small) };
                    }
                    unsafe { self.new_block(len)? }
                }
            };
            self.staging.filling = Some(block);
        }
        let b = self.staging.filling.as_mut().expect("just set");
        // SAFETY: `fits`, or a block made for it.
        let p = unsafe { b.ptr.add(b.used) };
        b.used = (b.used + len).next_multiple_of(64).min(b.len);
        Ok(p)
    }

    /// Checks that `offset..offset + len` lies in a live buffer.
    fn range(&self, ptr: CUdeviceptr, size: usize, offset: usize, len: usize) -> Result<u64> {
        let live = self.live.get(&ptr).is_some_and(|&n| size <= n);
        if !live || offset.checked_add(len).is_none_or(|end| end > size) {
            bail!("{len} bytes at {offset} of a buffer of {size} at {ptr:#x}");
        }
        Ok(ptr + offset as u64)
    }

    /// A buffer of at least `len` bytes, zeroed when it is a new one.
    ///
    /// # Errors
    ///
    /// When the card has not that much memory left, or the driver fails.
    pub fn alloc(&mut self, len: usize) -> Result<CUdeviceptr> {
        let size = size_class(len);
        if let Some(ptr) = self.pool.get_mut(&size).and_then(Vec::pop) {
            self.pooled -= size;
            self.live.insert(ptr, size);
            return Ok(ptr);
        }
        let ctx = self.ctx.clone();
        let _current = ctx.current()?;
        let mut ptr = 0;
        // SAFETY: the context is current.
        let mut rc = unsafe { (ctx.api.mem_alloc)(&raw mut ptr, size) };
        if rc == OUT_OF_MEMORY && self.pooled > 0 {
            self.release_pool()?;
            // SAFETY: as above.
            rc = unsafe { (ctx.api.mem_alloc)(&raw mut ptr, size) };
        }
        ctx.api
            .check("cuMemAlloc", rc)
            .with_context(|| format!("{size} bytes of GPU memory"))?;
        self.live.insert(ptr, size);
        // The driver does not clear it, and it can be what another decoder of
        // this process just gave back. Samples a damaged stream never decodes
        // are left as they were, and must not be some other video's.
        // SAFETY: `size` bytes at `ptr`, just allocated; the context is current.
        let rc = unsafe { (ctx.api.memset)(ptr, 0, size, self.stream) };
        ctx.api.check("cuMemsetD8Async", rc)?;
        Ok(ptr)
    }

    /// Gives the pooled memory back to the driver, once nothing in the
    /// stream uses it. The context must be current.
    fn release_pool(&mut self) -> Result<()> {
        let api = self.ctx.api;
        // SAFETY: the stream is this decoder's; after the wait nothing uses
        // the memory in the pool.
        unsafe {
            api.check("cuStreamSynchronize", (api.stream_sync)(self.stream))?;
            let pooled: Vec<_> = self.pool.drain().flat_map(|(_, v)| v).collect();
            api.free_all(&pooled);
        }
        self.pooled = 0;
        Ok(())
    }

    pub fn free(&mut self, ptr: CUdeviceptr) {
        let Some(size) = self.live.remove(&ptr) else {
            return;
        };
        self.pool.entry(size).or_default().push(ptr);
        self.pooled += size;
        if self.pooled > POOL_LIMIT {
            let ctx = self.ctx.clone();
            if let Ok(_current) = ctx.current() {
                // A failed wait shows at the next call that can report it.
                let _ = self.release_pool();
            }
        }
    }

    /// Copies `data` into the buffer of `size` bytes at `ptr`, from `offset`.
    ///
    /// # Errors
    ///
    /// When the bytes are not inside a live buffer, or the driver refuses the
    /// copy.
    pub fn upload(
        &mut self,
        ptr: CUdeviceptr,
        size: usize,
        offset: usize,
        data: &[u8],
    ) -> Result<()> {
        let dst = self.range(ptr, size, offset, data.len())?;
        if data.is_empty() {
            return Ok(());
        }
        let ctx = self.ctx.clone();
        let _current = ctx.current()?;
        // SAFETY: `stage` returns `data.len()` bytes the stream is not
        // reading and will not be given again before this copy is made.
        let rc = unsafe {
            let staged = self.stage(data.len())?;
            std::ptr::copy_nonoverlapping(data.as_ptr(), staged, data.len());
            (ctx.api.copy_htod)(dst, staged.cast(), data.len(), self.stream)
        };
        self.counts.uploaded += data.len() as u64;
        ctx.api.check("cuMemcpyHtoDAsync", rc)
    }

    /// Sets `len` bytes of the buffer of `size` bytes at `ptr`, from `offset`.
    ///
    /// # Errors
    ///
    /// When the bytes are not inside a live buffer, or the driver refuses.
    pub fn fill(
        &mut self,
        ptr: CUdeviceptr,
        size: usize,
        offset: usize,
        len: usize,
        value: u8,
    ) -> Result<()> {
        let dst = self.range(ptr, size, offset, len)?;
        if len == 0 {
            return Ok(());
        }
        let _current = self.ctx.current()?;
        // SAFETY: a range of a live buffer.
        let rc = unsafe { (self.ctx.api.memset)(dst, value, len, self.stream) };
        self.ctx.api.check("cuMemsetD8Async", rc)
    }

    /// Copies out of the buffer of `size` bytes at `ptr`, from `offset`, and
    /// waits for it.
    ///
    /// # Errors
    ///
    /// When the bytes are not inside a live buffer, or the driver refuses the
    /// copy.
    ///
    /// # Panics
    ///
    /// Never: the block it reads was set just before.
    pub fn download(
        &mut self,
        ptr: CUdeviceptr,
        size: usize,
        offset: usize,
        out: &mut [u8],
    ) -> Result<()> {
        let src = self.range(ptr, size, offset, out.len())?;
        if out.is_empty() {
            return Ok(());
        }
        let ctx = self.ctx.clone();
        let _current = ctx.current()?;
        if self.landing.as_ref().is_none_or(|b| b.len < out.len()) {
            if let Some(old) = self.landing.take() {
                // SAFETY: the download it was for has been waited for.
                unsafe { self.ctx.keep_block(old) };
            }
            // SAFETY: the context is current.
            self.landing = Some(unsafe { self.new_block(out.len())? });
        }
        let landing = self.landing.as_ref().expect("just set").ptr;
        let api = &ctx.api;
        // SAFETY: `landing` holds `out.len()` bytes, and is read once the
        // stream has written it.
        unsafe {
            let rc = (api.copy_dtoh)(landing.cast(), src, out.len(), self.stream);
            api.check("cuMemcpyDtoHAsync", rc)?;
            api.check("cuStreamSynchronize", (api.stream_sync)(self.stream))?;
            std::ptr::copy_nonoverlapping(landing, out.as_mut_ptr(), out.len());
        }
        self.counts.downloaded += out.len() as u64;
        Ok(())
    }

    /// Begins a copy of `len` bytes out of a buffer: its number, for
    /// [`Self::take`].
    ///
    /// # Errors
    ///
    /// When the bytes are not inside a live buffer, or the driver refuses the
    /// copy.
    pub fn read(
        &mut self,
        ptr: CUdeviceptr,
        size: usize,
        offset: usize,
        len: usize,
    ) -> Result<u64> {
        let src = self.range(ptr, size, offset, len)?;
        let ctx = self.ctx.clone();
        let _current = ctx.current()?;
        // The smallest spare block that will do.
        let fits = self.spare.iter().enumerate().filter(|(_, b)| b.len >= len);
        let block = match fits.min_by_key(|(_, b)| b.len).map(|(i, _)| i) {
            Some(i) => self.spare.swap_remove(i),
            // SAFETY: the context is current.
            None => unsafe { self.new_block(len)? },
        };
        let api = &ctx.api;
        // SAFETY: the block holds `len` bytes, and stays until the stream is
        // through with it: `take` waits for its event, a drop for the stream.
        let rc = unsafe {
            let rc = match len {
                0 => 0,
                _ => (api.copy_dtoh)(block.ptr.cast(), src, len, self.stream),
            };
            match rc {
                0 => (api.event_record)(block.done, self.stream),
                rc => rc,
            }
        };
        let id = self.next_read;
        self.next_read += 1;
        self.reads.insert(id, Block { used: len, ..block });
        api.check("cuMemcpyDtoHAsync", rc)?;
        Ok(id)
    }

    /// Whether a copy [`Self::read`] began has been made.
    ///
    /// # Errors
    ///
    /// When there is no such copy, or the driver reports a failure.
    pub fn arrived(&mut self, id: u64) -> Result<bool> {
        let block = self.reads.get(&id).context("no such copy")?;
        let _current = self.ctx.current()?;
        // SAFETY: the context is current, and the event was recorded.
        match unsafe { (self.ctx.api.event_query)(block.done) } {
            NOT_READY => Ok(false),
            rc => self.ctx.api.check("cuEventQuery", rc).map(|()| true),
        }
    }

    /// Waits for a copy [`Self::read`] began, and not for what came after it.
    ///
    /// # Errors
    ///
    /// When there is no such copy, the driver reports a failure, or `out` is
    /// not the length that was copied.
    pub fn take(&mut self, id: u64, out: &mut [u8]) -> Result<()> {
        let block = self.reads.remove(&id).context("no such copy")?;
        let ctx = self.ctx.clone();
        let _current = ctx.current()?;
        // SAFETY: the context is current.
        let rc = unsafe { (ctx.api.event_sync)(block.done) };
        let (ptr, len) = (block.ptr, block.used);
        // (If the wait failed the stream is dead, and nothing writes there.)
        self.spare.push(block);
        ctx.api.check("cuEventSynchronize", rc)?;
        anyhow::ensure!(
            len == out.len(),
            "{} bytes for a copy of {len} bytes",
            out.len()
        );
        // SAFETY: the stream has written the `len` bytes.
        unsafe { std::ptr::copy_nonoverlapping(ptr, out.as_mut_ptr(), len) };
        self.counts.downloaded += len as u64;
        Ok(())
    }

    fn function(&mut self, name: &'static str) -> Result<Function> {
        if let Some(&f) = self.functions.get(name) {
            return Ok(f);
        }
        let api = &self.ctx.api;
        let symbol = CString::new(name).context("kernel name")?;
        let mut raw = null_mut();
        let mut max = 0;
        // SAFETY: a loaded module, and results written to locals.
        unsafe {
            let rc = (api.module_function)(&raw mut raw, self.module, symbol.as_ptr());
            api.check("cuModuleGetFunction", rc)
                .with_context(|| format!("kernel {name}"))?;
            let rc = (api.func_attribute)(&raw mut max, FUNC_MAX_THREADS_PER_BLOCK, raw);
            api.check("cuFuncGetAttribute", rc)?;
        }
        if self.ctx.api.runtime == Runtime::Hip && max < BLOCK as i32 {
            // AMD's entry points have the size of a block built in.
            bail!("kernel {name} takes blocks of {max}, not of {BLOCK}");
        }
        let f = Function {
            raw,
            block: BLOCK.min(max.max(1) as u32),
        };
        self.functions.insert(name, f);
        Ok(f)
    }

    /// Runs the kernel `name` on items `first..first + count`.
    ///
    /// # Errors
    ///
    /// When the kernels have none of that name, or the driver refuses the
    /// launch.
    pub fn run(
        &mut self,
        name: &'static str,
        params: CUdeviceptr,
        first: u32,
        count: u32,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let ctx = self.ctx.clone();
        let _current = ctx.current()?;
        let f = self.function(name)?;
        let (mut params, mut first, mut count) = (params, first, count);
        let block = f.block.min(count);
        let mut args: [*mut c_void; 3] = [
            (&raw mut params).cast(),
            (&raw mut first).cast(),
            (&raw mut count).cast(),
        ];
        // SAFETY: the arguments match the entry point's signature
        // (`crates/cuda-kernels`), and the driver copies them.
        let rc = unsafe {
            (ctx.api.launch)(
                f.raw,
                count.div_ceil(block),
                1,
                1,
                block,
                1,
                1,
                0,
                self.stream,
                args.as_mut_ptr(),
                null_mut(),
            )
        };
        self.counts.launches += 1;
        ctx.api
            .check("cuLaunchKernel", rc)
            .with_context(|| format!("kernel {name}, {count} items"))?;
        self.pace()
    }

    /// Counts a launch, and waits while too many are queued. The driver's
    /// own queue holds about a thousand, and a launch into a full one spins:
    /// this keeps short of that, and sleeps.
    fn pace(&mut self) -> Result<()> {
        self.unmarked += 1;
        if self.unmarked < LAUNCHES_PER_MARK {
            return Ok(());
        }
        self.unmarked = 0;
        let api = &self.ctx.api;
        // SAFETY: the caller has the context current; the events are this
        // decoder's.
        unsafe {
            let mark = if let Some(e) = self.idle.pop() {
                e
            } else {
                let mut e = null_mut();
                api.check("cuEventCreate", (api.event_create)(&raw mut e, EVENT_FLAGS))?;
                e
            };
            self.marks.push_back(mark);
            api.check("cuEventRecord", (api.event_record)(mark, self.stream))?;
            if self.marks.len() > MARKS_QUEUED
                && let Some(oldest) = self.marks.pop_front()
            {
                self.idle.push(oldest);
                api.check("cuEventSynchronize", (api.event_sync)(oldest))?;
            }
        }
        Ok(())
    }

    /// Waits for everything asked of the stream.
    ///
    /// # Errors
    ///
    /// When the driver reports a failure of the work before.
    pub fn finish(&mut self) -> Result<()> {
        let _current = self.ctx.current()?;
        // SAFETY: this decoder's stream.
        let rc = unsafe { (self.ctx.api.stream_sync)(self.stream) };
        self.ctx.api.check("cuStreamSynchronize", rc)
    }
}

impl Drop for ComputeDevice {
    fn drop(&mut self) {
        let ctx = self.ctx.clone();
        let Ok(_current) = ctx.current() else {
            return;
        };
        // SAFETY: after the wait nothing uses what is freed. (A stream whose
        // kernel failed is over too: the wait returns the failure.)
        unsafe {
            let died = (ctx.api.stream_sync)(self.stream) != 0;
            let pooled = self.pool.drain().flat_map(|(_, v)| v);
            let all: Vec<_> = pooled.chain(self.live.drain().map(|(p, _)| p)).collect();
            ctx.api.free_all(&all);
            let staging = std::mem::take(&mut self.staging);
            let blocks = staging.in_flight.into_iter().chain(staging.filling);
            let reads = std::mem::take(&mut self.reads).into_values();
            let spare = std::mem::take(&mut self.spare);
            for b in blocks.chain(self.landing.take()).chain(reads).chain(spare) {
                if died {
                    ctx.drop_block(b);
                } else {
                    ctx.keep_block(b);
                }
            }
            for e in self.marks.drain(..).chain(self.idle.drain(..)) {
                (ctx.api.event_destroy)(e);
            }
            (ctx.api.stream_destroy)(self.stream);
        }
        tracing::debug!(counts = ?self.counts, "GPU stream closed");
    }
}

/// The two codec crates each declare the trait (neither depends on the
/// other, nor on this crate); the declarations are the same file.
macro_rules! device_for {
    ($($device:ident)::+) => {
        impl $($device)::+::Device for ComputeDevice {
            fn alloc(&mut self, len: usize) -> $($device)::+::DeviceResult<$($device)::+::Buf> {
                let ptr = ComputeDevice::alloc(self, len).map_err(|e| $($device)::+::DeviceError(format!("{e:#}")))?;
                Ok($($device)::+::Buf { ptr, len })
            }
            fn free(&mut self, buf: $($device)::+::Buf) {
                ComputeDevice::free(self, buf.ptr);
            }
            fn upload(&mut self, dst: $($device)::+::Buf, offset: usize, data: &[u8]) -> $($device)::+::DeviceResult<()> {
                ComputeDevice::upload(self, dst.ptr, dst.len, offset, data)
                    .map_err(|e| $($device)::+::DeviceError(format!("{e:#}")))
            }
            fn fill(&mut self, dst: $($device)::+::Buf, offset: usize, len: usize, value: u8) -> $($device)::+::DeviceResult<()> {
                ComputeDevice::fill(self, dst.ptr, dst.len, offset, len, value)
                    .map_err(|e| $($device)::+::DeviceError(format!("{e:#}")))
            }
            fn download(&mut self, src: $($device)::+::Buf, offset: usize, out: &mut [u8]) -> $($device)::+::DeviceResult<()> {
                ComputeDevice::download(self, src.ptr, src.len, offset, out)
                    .map_err(|e| $($device)::+::DeviceError(format!("{e:#}")))
            }
            fn read(&mut self, src: $($device)::+::Buf, offset: usize, len: usize) -> $($device)::+::DeviceResult<$($device)::+::Read> {
                let id = ComputeDevice::read(self, src.ptr, src.len, offset, len)
                    .map_err(|e| $($device)::+::DeviceError(format!("{e:#}")))?;
                Ok($($device)::+::Read { id, len })
            }
            fn arrived(&mut self, read: &$($device)::+::Read) -> $($device)::+::DeviceResult<bool> {
                ComputeDevice::arrived(self, read.id).map_err(|e| $($device)::+::DeviceError(format!("{e:#}")))
            }
            fn take(&mut self, read: $($device)::+::Read, out: &mut [u8]) -> $($device)::+::DeviceResult<()> {
                ComputeDevice::take(self, read.id, out).map_err(|e| $($device)::+::DeviceError(format!("{e:#}")))
            }
            fn run(&mut self, kernel: &$($device)::+::Kernel, params: $($device)::+::Buf, first: u32, count: u32) -> $($device)::+::DeviceResult<()> {
                #[cfg(all(test, feature = "amd"))]
                super::hip_tests::launched(kernel.name, kernel.host);
                ComputeDevice::run(self, kernel.name, params.ptr, first, count)
                    .map_err(|e| $($device)::+::DeviceError(format!("{e:#}")))
            }
            fn finish(&mut self) -> $($device)::+::DeviceResult<()> {
                ComputeDevice::finish(self).map_err(|e| $($device)::+::DeviceError(format!("{e:#}")))
            }
        }
    };
}

device_for!(h26x::gpu::device);
device_for!(av1::gpu::device);
