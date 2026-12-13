//! Heap images: a runtime copied as memory.
//!
//! A runtime made with a [`Region`] as its allocator keeps all of its memory, its own
//! `JSRuntime` and the allocator's state included, in one range of address space. Two such
//! runtimes which went through the same steps (restoring the same snapshot, say) hold the same
//! bytes, but for the pointers into their regions and a few host fields. [`HeapImage::capture`]
//! compares them and keeps the bytes of one with the places of its pointers, and
//! [`HeapImage::instantiate`] copies those bytes into another region, moves the pointers along
//! and sets the host fields of a new runtime: far cheaper than restoring a snapshot.
//!
//! Regions sit 4 GiB apart ([`REGION_ALIGN`]), so the pointers of two copies only differ in
//! their high 32 bits, and the engine hashes pointers by their low 32 bits: hash tables keep
//! their layout from copy to copy.

use alloc::{boxed::Box, sync::Arc, vec::Vec};
use core::{ffi::CStr, mem, ptr, ptr::NonNull};

use crate::{
    allocator::Allocator,
    qjs,
    runtime::{opaque::ImageState, AsyncRuntime},
    snapshot::SnapshotHost,
    AsyncContext, Ctx, Error, Object, Persistent, Result, Value,
};

/// The alignment, and the distance, of regions.
pub const REGION_ALIGN: usize = 1 << 32;

/// Where the address space of region slot 0 starts.
const REGIONS_START: usize = 0x2000_0000_0000;

/// The most regions [`Region::reserve`] places.
pub const MAX_SLOTS: usize = 0x2000;

const MAGIC: u64 = u64::from_le_bytes(*b"rqjsregn");

/// Size classes of blocks: a block of class `c` holds `1 << c` bytes, from `1 << MIN_CLASS`,
/// after its header. Sizes that are powers of two fit exactly: QuickJS asks for 4 KiB arenas,
/// which with the header counted in the class took blocks of 8 KiB.
const MIN_CLASS: usize = 4;
const CLASSES: usize = 33;
const HEADER: usize = 16;

/// The allocator's state, at the start of its region (so that it is copied with it). The
/// addresses in it are absolute: they are pointers into the region like any other.
#[repr(C)]
struct State {
    magic: u64,
    size: usize,
    /// The first byte never allocated.
    top: usize,
    /// Non-zero to zero blocks when they are freed.
    scrub: usize,
    /// The first free block of each size class (0 if none), whose first word links the next.
    free: [usize; CLASSES],
}

const START: usize = (mem::size_of::<State>() + 15) & !15;

/// A range of address space with an allocator in it, for a runtime whose memory can be copied
/// (see [`AsyncRuntime::new_with_alloc`]).
///
/// Blocks are powers of two in size, kept on free lists by size class; memory is only returned
/// with the region.
pub struct Region {
    base: *mut u8,
    size: usize,
    owned: bool,
    release: Option<Box<dyn FnOnce(usize, usize) + Send>>,
}

unsafe impl Send for Region {}

impl Region {
    /// Maps `size` bytes (at most [`REGION_ALIGN`]) of fresh memory at the address of `slot`
    /// (below [`MAX_SLOTS`]), unmapped again with the region. Fails if the address is taken.
    pub fn reserve(slot: usize, size: usize) -> Result<Region> {
        if slot >= MAX_SLOTS || !(1 << 20..=REGION_ALIGN).contains(&size) {
            return Err(Error::Allocation);
        }
        let hint = REGIONS_START + slot * REGION_ALIGN;
        let base = unsafe {
            libc::mmap(
                hint as *mut libc::c_void,
                size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_NORESERVE,
                -1,
                0,
            )
        };
        if base == libc::MAP_FAILED {
            return Err(Error::Allocation);
        }
        if base as usize != hint {
            unsafe { libc::munmap(base, size) };
            return Err(Error::Allocation);
        }
        let region = Region {
            base: base as *mut u8,
            size,
            owned: true,
            release: None,
        };
        unsafe { region.init() };
        Ok(region)
    }

    /// A region in memory the caller mapped and keeps mapped (readable and writable, aligned to
    /// [`REGION_ALIGN`]), starting empty: whatever the memory held is ignored.
    ///
    /// # Safety
    /// `base..base + size` must stay mapped, and unused by anything else, until the region is
    /// dropped.
    pub unsafe fn adopt(base: usize, size: usize) -> Result<Region> {
        if !base.is_multiple_of(REGION_ALIGN) || !(1 << 20..=REGION_ALIGN).contains(&size) {
            return Err(Error::Allocation);
        }
        let region = Region {
            base: base as *mut u8,
            size,
            owned: false,
            release: None,
        };
        region.init();
        Ok(region)
    }

    unsafe fn init(&self) {
        let base = self.base as usize;
        self.base.cast::<State>().write(State {
            magic: MAGIC,
            size: self.size,
            top: base + START,
            scrub: 0,
            free: [0; CLASSES],
        });
    }

    /// Calls `release` with the region's base and size when the region is dropped (with its
    /// runtime), instead of unmapping it: to keep regions mapped for later runtimes (see
    /// [`Region::adopt`]).
    pub fn on_release(mut self, release: impl FnOnce(usize, usize) + Send + 'static) -> Self {
        self.release = Some(Box::new(release));
        self
    }

    /// The address the region starts at.
    pub fn base(&self) -> usize {
        self.base as usize
    }

    /// Its size in bytes.
    pub fn size(&self) -> usize {
        self.size
    }

    fn state(&mut self) -> &mut State {
        unsafe { &mut *self.base.cast::<State>() }
    }

    fn class_of(size: usize) -> usize {
        size.max(1 << MIN_CLASS)
            .next_power_of_two()
            .trailing_zeros() as usize
    }

    /// The bytes a block of `class` takes, its header included.
    const fn block_size(class: usize) -> usize {
        (1 << class) + HEADER
    }
}

impl Drop for Region {
    fn drop(&mut self) {
        if let Some(release) = self.release.take() {
            release(self.base as usize, self.size);
        } else if self.owned {
            unsafe { libc::munmap(self.base.cast(), self.size) };
        }
    }
}

unsafe impl Allocator for Region {
    fn alloc(&mut self, size: usize) -> *mut u8 {
        let class = Self::class_of(size);
        if class >= CLASSES {
            return ptr::null_mut();
        }
        let end = self.base as usize + self.size;
        let state = self.state();
        let block = if state.free[class] != 0 {
            let block = state.free[class];
            state.free[class] = unsafe { *((block + HEADER) as *const usize) };
            block
        } else {
            let block = state.top;
            if end - block < Self::block_size(class) {
                return ptr::null_mut();
            }
            state.top = block + Self::block_size(class);
            block
        };
        unsafe {
            *(block as *mut usize) = class;
            (block + HEADER) as *mut u8
        }
    }

    fn calloc(&mut self, count: usize, size: usize) -> *mut u8 {
        let Some(total) = count.checked_mul(size) else {
            return ptr::null_mut();
        };
        let ptr = self.alloc(total);
        if !ptr.is_null() {
            // freed blocks, and a region used before, hold old bytes
            unsafe { ptr::write_bytes(ptr, 0, total) };
        }
        ptr
    }

    unsafe fn dealloc(&mut self, ptr: *mut u8) {
        let block = ptr as usize - HEADER;
        let class = *(block as *const usize);
        let state = self.state();
        if state.scrub != 0 {
            ptr::write_bytes(ptr, 0, 1 << class);
        }
        *(ptr as *mut usize) = state.free[class];
        state.free[class] = block;
    }

    unsafe fn realloc(&mut self, ptr: *mut u8, new_size: usize) -> *mut u8 {
        if ptr.is_null() {
            return self.alloc(new_size);
        }
        let old = Self::usable_size(ptr);
        if new_size <= old {
            return ptr;
        }
        let new = self.alloc(new_size);
        if !new.is_null() {
            ptr::copy_nonoverlapping(ptr, new, old);
            self.dealloc(ptr);
        }
        new
    }

    unsafe fn usable_size(ptr: *mut u8) -> usize {
        let class = *((ptr as usize - HEADER) as *const usize);
        1 << class
    }
}

/// A runtime in `region` (fresh from [`Region::reserve`]) to capture a [`HeapImage`] of: it
/// zeroes the memory it frees, so that leftovers don't tell it apart from a runtime which went
/// through the same steps.
pub fn runtime(region: Region) -> Result<AsyncRuntime> {
    let base = region.base();
    unsafe { (*(base as *mut State)).scrub = 1 };
    let rt = AsyncRuntime::new_with_alloc(region)?;
    // no one else has the lock of a new runtime
    let lock = rt.inner.try_lock().expect("a new runtime is not locked");
    unsafe {
        qjs::JS_SetScrubFreed(lock.runtime.rt.as_ptr(), 1);
        let sources = lock.runtime.get_opaque().sources();
        qjs::JS_SetSourceInterner(
            lock.runtime.rt.as_ptr(),
            Some(intern_source),
            sources.cast(),
        );
    }
    drop(lock);
    Ok(rt)
}

/// The source code of a function, read by a runtime for images (see [`runtime`]): one per
/// distinct source in the process while anything holds it, so that both runtimes of a capture
/// point to the same bytes and the image holds that pointer, not a copy. The runtimes which
/// read it, the images captured from them and their copies hold it; the last of them to go
/// frees it.
pub(crate) struct Source {
    bytes: Box<[u8]>,
    hash: u64,
}

impl Drop for Source {
    fn drop(&mut self) {
        // under the lock that `intern_source` finds sources with: once the count is zero no
        // one gets this source any more, and an intern racing this drop makes a new one
        let me: *const Source = self;
        let mut sources = SOURCES.lock().unwrap_or_else(|e| e.into_inner());
        let Some(map) = sources.as_mut() else { return };
        if let Some(bucket) = map.get_mut(&self.hash) {
            bucket.retain(|w| !core::ptr::eq(w.as_ptr(), me));
            if bucket.is_empty() {
                map.remove(&self.hash);
            }
        }
    }
}

/// What a runtime holds of the function sources (see [`Source`]).
#[derive(Default)]
pub(crate) struct RuntimeSources {
    /// Read by the runtime, while its interner is on.
    read: Vec<Arc<Source>>,
    /// Those of the image the runtime is a copy of.
    image: Option<Arc<[Arc<Source>]>>,
}

/// The sources alive in the process, by the hash of their bytes.
static SOURCES: std::sync::Mutex<
    Option<std::collections::HashMap<u64, Vec<std::sync::Weak<Source>>>>,
> = std::sync::Mutex::new(None);

/// Whether a source with these bytes is alive in the process.
#[cfg(test)]
fn source_alive(bytes: &[u8]) -> bool {
    let sources = SOURCES.lock().unwrap_or_else(|e| e.into_inner());
    sources.as_ref().is_some_and(|map| {
        map.values()
            .flatten()
            .filter_map(std::sync::Weak::upgrade)
            .any(|s| *s.bytes == *bytes)
    })
}

/// The number of distinct function sources alive in the process.
pub fn shared_sources() -> usize {
    let sources = SOURCES.lock().unwrap_or_else(|e| e.into_inner());
    sources
        .as_ref()
        .map_or(0, |map| map.values().map(Vec::len).sum())
}

unsafe extern "C" fn intern_source(
    opaque: *mut core::ffi::c_void,
    source: *const core::ffi::c_char,
    len: usize,
) -> *const core::ffi::c_char {
    use core::hash::{BuildHasher, Hasher};
    let bytes = unsafe { core::slice::from_raw_parts(source.cast::<u8>(), len) };
    let hash = {
        let mut h =
            std::hash::BuildHasherDefault::<std::collections::hash_map::DefaultHasher>::default()
                .build_hasher();
        h.write(bytes);
        h.finish()
    };
    let shared = {
        let mut sources = SOURCES.lock().unwrap_or_else(|e| e.into_inner());
        let bucket = sources
            .get_or_insert_with(Default::default)
            .entry(hash)
            .or_default();
        match bucket
            .iter()
            .filter_map(std::sync::Weak::upgrade)
            .find(|s| *s.bytes == *bytes)
        {
            Some(found) => found,
            None => {
                let made = Arc::new(Source {
                    bytes: bytes.into(),
                    hash,
                });
                bucket.push(Arc::downgrade(&made));
                made
            }
        }
    };
    // the bytes of a box stay where they are as long as the source lives
    let at = shared.bytes.as_ptr().cast();
    // the runtime's (see `runtime`), whose lock the reader holds
    unsafe { (*opaque.cast::<RuntimeSources>()).read.push(shared) };
    at
}

/// Ends `runtime`, which lives in a [`Region`], without freeing its memory object by object:
/// runs only what frees resources outside of the region (the finalizers of Rust class objects,
/// the free functions of ArrayBuffers the host made, runtime finalizers), after which freeing a
/// value or a context does nothing. The region goes with the runtime once its last handle is
/// dropped, and those handles must not be used for anything else.
pub async fn abandon(runtime: &AsyncRuntime) -> Result<()> {
    let lock = runtime.inner.lock().await;
    let rt = lock.runtime.rt.as_ptr();
    unsafe {
        region_of(rt)?;
        qjs::JS_AbandonRuntime(rt);
    }
    Ok(())
}

/// How many live objects of `runtime` [`abandon`] would finalize (Rust class objects, C closures
/// and ArrayBuffers of the host), not counting those of the heap image it was copied from.
pub fn host_objects(runtime: &AsyncRuntime) -> Option<i64> {
    let lock = runtime.inner.try_lock()?;
    Some(unsafe { qjs::JS_GetHostFinalCount(lock.runtime.rt.as_ptr()) })
}

/// [`abandon`] for a runtime whose lock is free (no JS is running and nothing waits for it), as
/// when its last user lets go of it: fails if the lock is taken.
pub fn abandon_now(runtime: &AsyncRuntime) -> Result<()> {
    let lock = runtime
        .inner
        .try_lock()
        .ok_or_else(|| image_err("the runtime is in use"))?;
    let rt = lock.runtime.rt.as_ptr();
    unsafe {
        region_of(rt)?;
        qjs::JS_AbandonRuntime(rt);
    }
    Ok(())
}

/// The bytes of the region at `base` its allocator has handed out so far, freed ones included:
/// what a reused region still has in use, at most.
///
/// # Safety
/// `base` must be the base of a region that is mapped.
pub unsafe fn region_used(base: usize) -> usize {
    let state = &*(base as *const State);
    if state.magic != MAGIC {
        return 0;
    }
    state.top - base
}

/// The region a runtime made with a [`Region`] lives in, as `(base, used bytes, size)`.
unsafe fn region_of(rt: *mut qjs::JSRuntime) -> Result<(usize, usize, usize)> {
    let base = rt as usize & !(REGION_ALIGN - 1);
    let state = &*(base as *const State);
    if state.magic != MAGIC {
        return Err(Error::Image("the runtime is not in a region".into()));
    }
    Ok((base, state.top - base, state.size))
}

/// The free blocks of a region smaller than this are copied anyway: a span per block would cost
/// more than the bytes.
const MIN_HOLE: usize = 256;

/// The ranges of the region's first `n` words that a copy of it needs: all but the contents of
/// its free blocks (past their header and their link to the next free block), which nothing
/// reads before it allocates them again (`calloc` zeroes what it hands out).
///
/// # Safety
/// `base` must be the base of a mapped region whose allocator state is intact.
unsafe fn live_spans(base: usize, n: usize) -> Box<[(u32, u32)]> {
    let state = &*(base as *const State);
    let mut holes = Vec::new();
    for class in 0..CLASSES {
        let len = 1usize << class;
        if len < MIN_HOLE + 8 {
            continue;
        }
        let mut block = state.free[class];
        while block != 0 {
            // keep the header and the link: the words a copy's allocator reads
            let start = (block + HEADER + 8 - base) / 8;
            let end = (block + HEADER + len - base) / 8;
            holes.push((start.min(n), end.min(n)));
            block = *((block + HEADER) as *const usize);
        }
    }
    holes.sort_unstable();
    let mut spans = Vec::new();
    let mut at = 0;
    for (start, end) in holes {
        if start > at {
            spans.push((at as u32, start as u32));
        }
        at = at.max(end);
    }
    if at < n {
        spans.push((at as u32, n as u32));
    }
    spans.into()
}

/// A JS value of an image: its pointer, if any, as an offset into the image.
#[derive(Clone, Copy)]
struct ImageValue {
    ctx: usize,
    value: qjs::JSValue,
}

/// A runtime's memory with the places of its pointers, to make copies of the runtime from
/// (see the [module](self) documentation).
pub struct HeapImage {
    /// The base of the captured region: the pointers in `bytes` point into it.
    base: usize,
    /// The words of the spans, one after the other: the image is sparse, it holds no free
    /// block's contents.
    bytes: Box<[u64]>,
    /// The words of the region the image covers, holes included.
    words: usize,
    size: usize,
    /// The words of `bytes` which hold pointers into the region, as offsets from its base.
    slots: Box<[u32]>,
    /// The ranges of words a copy needs, as `(start, end, at)`, with `at` where `bytes` holds
    /// them: all of them but the free blocks' contents, which a copy may leave as they are. In
    /// ascending order.
    spans: Box<[(u32, u32, u32)]>,
    rt: usize,
    contexts: Vec<usize>,
    roots: Vec<ImageValue>,
    prototypes: Vec<(core::any::TypeId, Option<ImageValue>)>,
    static_atoms: crate::runtime::opaque::StaticAtoms,
    snapshot_natives: Option<(ImageValue, SnapshotHost)>,
    decorators: crate::runtime::Decorators,
    /// The function sources the copies point to (see [`Source`]).
    sources: Arc<[Arc<Source>]>,
}

// SAFETY: an image holds bytes, offsets and a snapshot host (`Send + Sync`); the raw
// pointers in its values are offsets into its bytes, never dereferenced as they are.
unsafe impl Send for HeapImage {}
unsafe impl Sync for HeapImage {}

/// A runtime to capture a [`HeapImage`] of, with its contexts and the values the image keeps.
pub struct ImageSource<'a> {
    /// A runtime made with a [`Region`] as its allocator.
    pub runtime: &'a AsyncRuntime,
    /// All of its contexts, in creation order (as [`AsyncRestored`](crate::snapshot::AsyncRestored)
    /// gives them).
    pub contexts: &'a [AsyncContext],
    /// Values to have again in every copy.
    pub roots: &'a [Persistent<Value<'static>>],
}

/// A copy of the runtime of a [`HeapImage`]. Its fields drop in order: the roots and the
/// contexts before the runtime.
pub struct ImageInstance {
    /// The values of [`ImageSource::roots`].
    pub roots: Vec<Persistent<Value<'static>>>,
    /// Its contexts, in the order of [`ImageSource::contexts`].
    pub contexts: Vec<AsyncContext>,
    pub runtime: AsyncRuntime,
}

fn image_err(msg: impl Into<alloc::string::String>) -> Error {
    Error::Image(msg.into())
}

/// What capture learns of one runtime.
struct Seen<'js> {
    rt: *mut qjs::JSRuntime,
    base: usize,
    used: usize,
    size: usize,
    host_words: Vec<usize>,
    contexts: Vec<usize>,
    state: ImageState<'js>,
}

unsafe fn look(rt: *mut qjs::JSRuntime) -> Result<Seen<'static>> {
    let (base, used, size) = region_of(rt)?;
    let obstacle = qjs::JS_ImageObstacle(rt);
    if !obstacle.is_null() {
        return Err(image_err(CStr::from_ptr(obstacle).to_string_lossy()));
    }
    let state = crate::runtime::opaque::Opaque::from_runtime_ptr(rt)
        .image_state()
        .map_err(image_err)?;
    let n = qjs::JS_GetHostWords(rt, ptr::null_mut(), 0);
    let mut words = alloc::vec![ptr::null_mut(); n as usize];
    qjs::JS_GetHostWords(rt, words.as_mut_ptr(), n);
    let mut host_words: Vec<usize> = words.into_iter().map(|w| w as usize - base).collect();
    host_words.sort_unstable();
    let n = qjs::JS_GetContexts(rt, ptr::null_mut(), 0);
    let mut ctxs = alloc::vec![ptr::null_mut(); n as usize];
    qjs::JS_GetContexts(rt, ctxs.as_mut_ptr(), n);
    let contexts = ctxs.into_iter().map(|c| c as usize - base).collect();
    Ok(Seen {
        rt,
        base,
        used,
        size,
        host_words,
        contexts,
        state,
    })
}

/// The tag of a value whose payload is a pointer.
fn has_ptr(v: &qjs::JSValue) -> bool {
    (v.tag as u32) >= (qjs::JS_TAG_FIRST as u32)
}

impl HeapImage {
    /// Captures the image of `a`, checked against `b`: a runtime in a region of the same size
    /// which went through the same steps. Fails, keeping nothing, if they differ anywhere but in
    /// their pointers and host fields, or if `a` holds what a copy cannot: a snapshot base,
    /// runtime finalizers, pending jobs, spawned futures, userdata or Rust class objects other
    /// than functions.
    pub async fn capture(a: ImageSource<'_>, b: ImageSource<'_>) -> Result<HeapImage> {
        let lock_a = a.runtime.inner.lock().await;
        let lock_b = b.runtime.inner.lock().await;
        // the sources the image's functions point to: those `a` read, and those of the image `a`
        // is a copy of (`b` has the same, as it went through the same steps)
        let sources: Arc<[Arc<Source>]> = unsafe {
            let held = &*lock_a.runtime.get_opaque().sources();
            let mut all: Vec<Arc<Source>> = held.read.to_vec();
            all.extend(held.image.iter().flat_map(|i| i.iter().cloned()));
            all.sort_unstable_by_key(|s| Arc::as_ptr(s) as usize);
            all.dedup_by(|x, y| Arc::ptr_eq(x, y));
            all.into()
        };
        // what the copies read later (bytecode, snapshots) they copy, as runtimes do by default
        unsafe {
            qjs::JS_SetSourceInterner(lock_a.runtime.rt.as_ptr(), None, ptr::null_mut());
            qjs::JS_SetSourceInterner(lock_b.runtime.rt.as_ptr(), None, ptr::null_mut());
        }
        let (sa, sb) = unsafe {
            (
                look(lock_a.runtime.rt.as_ptr())?,
                look(lock_b.runtime.rt.as_ptr())?,
            )
        };
        if sa.used != sb.used || sa.size != sb.size {
            return Err(image_err("the runtimes use different amounts of memory"));
        }
        // What either holds is the image's own, and holds nothing outside of the region (or the
        // comparison fails): an abandon of a copy needs to look only for the objects created
        // since. The sources are best dropped, not abandoned, afterwards.
        unsafe {
            qjs::JS_ForgetHostObjects(lock_a.runtime.rt.as_ptr());
            qjs::JS_ForgetHostObjects(lock_b.runtime.rt.as_ptr());
        }
        if sa.rt as usize - sa.base != sb.rt as usize - sb.base
            || sa.host_words != sb.host_words
            || sa.contexts != sb.contexts
        {
            return Err(image_err("the runtimes are laid out differently"));
        }
        let ctx_ptrs = |s: &Seen, list: &[AsyncContext]| -> Result<Vec<usize>> {
            list.iter()
                .map(|c| {
                    let p = c.0.ctx().as_ptr() as usize;
                    if p < s.base || p >= s.base + s.used {
                        return Err(image_err("a context of another runtime"));
                    }
                    Ok(p - s.base)
                })
                .collect()
        };
        if ctx_ptrs(&sa, a.contexts)? != sa.contexts || ctx_ptrs(&sb, b.contexts)? != sa.contexts {
            return Err(image_err(
                "the contexts given are not all the runtime's contexts",
            ));
        }

        let delta = sb.base.wrapping_sub(sa.base) as u64;
        let n = sa.used / 8;
        let wa = unsafe { core::slice::from_raw_parts(sa.base as *const u64, n) };
        let wb = unsafe { core::slice::from_raw_parts(sb.base as *const u64, n) };
        let mut slots = Vec::new();
        let mut host = sa.host_words.iter().map(|o| o / 8).peekable();
        for i in 0..n {
            if host.peek() == Some(&i) {
                host.next();
                continue;
            }
            let (x, y) = (wa[i], wb[i]);
            if x == y {
                continue;
            }
            if y.wrapping_sub(x) == delta && (x as usize).wrapping_sub(sa.base) < sa.size {
                slots.push(i as u32);
                continue;
            }
            return Err(image_err(alloc::format!(
                "the runtimes differ at offset {:#x} ({x:#x} and {y:#x})",
                i * 8
            )));
        }

        // the JS values the Rust side holds, as offsets
        let in_image = |ctx: usize, v: qjs::JSValue| -> Result<ImageValue> {
            let ctx = ctx - sa.base;
            let mut value = v;
            if has_ptr(&v) {
                let p = unsafe { v.u.ptr } as usize;
                if p.wrapping_sub(sa.base) >= sa.used {
                    return Err(image_err("a value of another runtime"));
                }
                value.u.ptr = (p - sa.base) as *mut _;
            }
            Ok(ImageValue { ctx, value })
        };
        let of_object = |o: &Object| in_image(o.ctx().as_ptr() as usize, o.as_raw());
        let roots = a
            .roots
            .iter()
            .map(|r| {
                if r.rt != sa.rt {
                    return Err(image_err("a root of another runtime"));
                }
                in_image(r.value.ctx().as_ptr() as usize, r.value.as_raw())
            })
            .collect::<Result<Vec<_>>>()?;
        let state = sa.state;
        let prototypes = state
            .prototypes
            .iter()
            .map(|(id, p)| Ok((*id, p.as_ref().map(of_object).transpose()?)))
            .collect::<Result<Vec<_>>>()?;
        let snapshot_natives = state
            .snapshot_natives
            .as_ref()
            .map(|(o, host)| Ok::<_, Error>((of_object(o)?, host.clone())))
            .transpose()?;

        let ImageState {
            prototypes: held,
            static_atoms,
            snapshot_natives: held_natives,
            decorators,
        } = state;
        // the state holds counted copies of the values: copy the memory without them
        drop((held, held_natives, sb.state));
        // the free blocks as they are now, after those drops
        let ranges = unsafe { live_spans(sa.base, n) };
        let mut bytes = Vec::with_capacity(ranges.iter().map(|&(a, b)| (b - a) as usize).sum());
        let spans = ranges
            .iter()
            .map(|&(a, b)| {
                let at = bytes.len() as u32;
                bytes.extend_from_slice(&wa[a as usize..b as usize]);
                (a, b, at)
            })
            .collect();
        let bytes: Box<[u64]> = bytes.into();
        drop(lock_b);
        drop(lock_a);
        Ok(HeapImage {
            base: sa.base,
            bytes,
            words: n,
            size: sa.size,
            slots: slots.into(),
            spans,
            rt: sa.rt as usize - sa.base,
            contexts: sa.contexts,
            roots,
            prototypes,
            static_atoms,
            snapshot_natives,
            decorators,
            sources,
        })
    }

    /// The bytes of the region the image covers, free blocks included.
    pub fn len(&self) -> usize {
        self.words * 8
    }

    /// Whether the image covers no memory (it never does: a runtime has some).
    pub fn is_empty(&self) -> bool {
        self.words == 0
    }

    /// Of the pages of `page` bytes the image spans, how many a copy at `base` no longer holds
    /// as it was copied: what a copy-on-write mapping of the image would have had to copy.
    ///
    /// # Safety
    /// `base` must be the base of a mapped region holding a copy of this image.
    pub unsafe fn changed_pages(&self, base: usize, page: usize) -> (usize, usize) {
        let delta = (base as u64).wrapping_sub(self.base as u64);
        let words = page / 8;
        let now = core::slice::from_raw_parts(base as *const u64, self.words);
        let mut slots = self.slots.iter().peekable();
        let pages = self.words.div_ceil(words);
        // a copy leaves free blocks' contents as they were in its region: not changes
        let mut dirty = alloc::vec![false; pages];
        for &(start, end, at) in self.spans.iter() {
            for i in start as usize..end as usize {
                let mut expected = self.bytes[at as usize + i - start as usize];
                if slots.peek() == Some(&&(i as u32)) {
                    slots.next();
                    expected = expected.wrapping_add(delta);
                }
                if now[i] != expected {
                    dirty[i / words] = true;
                }
            }
        }
        let changed = dirty.iter().filter(|&&d| d).count();
        (changed, pages)
    }

    /// The number of pointers moved for each copy.
    pub fn pointers(&self) -> usize {
        self.slots.len()
    }

    /// The bytes the image holds, which a copy copies: all of its region but the contents of
    /// its free blocks.
    pub fn copied(&self) -> usize {
        self.bytes.len() * 8
    }

    /// A new runtime, in `region` (of the size of the image's region), whose memory is a copy of
    /// the image. It has none of the settings of the captured runtime that live on the host
    /// side: its memory limit, interrupt handler, loader and so on are those of a new runtime;
    /// its contexts start a new time origin but continue the image's `Math.random()` sequence.
    pub async fn instantiate(&self, region: Region) -> Result<ImageInstance> {
        if region.size() != self.size {
            return Err(image_err("the region is not of the image's size"));
        }
        let base = region.base();
        // the copy replaces the runtime but for its host fields
        let runtime = AsyncRuntime::new_image_shell(region)?;
        let lock = runtime.inner.lock().await;
        let rt = lock.runtime.rt.as_ptr();
        if rt as usize - base != self.rt {
            return Err(image_err("the new runtime is laid out differently"));
        }
        unsafe {
            let mut fields = alloc::vec![0u64; qjs::JS_GetRuntimeHostFieldsSize().div_ceil(8)];
            qjs::JS_SaveRuntimeHostFields(rt, fields.as_mut_ptr().cast());

            // Copies the image 64 KiB at a time, relocating the pointers of each chunk while it
            // is still in the cache: on machines with slow memory, a separate pass over the
            // pointers costs a sixth of the copy. Only the high 32 bits of a pointer change
            // (regions are 4 GiB apart). The slots are in ascending order.
            const CHUNK: usize = 65536 / 8;
            let src = self.bytes.as_ptr();
            let dst = base as *mut u64;
            let delta = (base as u64).wrapping_sub(self.base as u64);
            let slots = &self.slots[..];
            let mut first = 0;
            for &(start, end, packed) in self.spans.iter() {
                let (mut at, end) = (start as usize, end as usize);
                while at < end {
                    let stop = (at + CHUNK).min(end);
                    let from = src.add(packed as usize + (at - start as usize));
                    ptr::copy_nonoverlapping(from, dst.add(at), stop - at);
                    // the chunk's slots, found with a search so that the loop over them is a
                    // plain one over a slice (no bounds or end checks per pointer); free blocks
                    // hold none past their link
                    first += slots[first..].partition_point(|&i| (i as usize) < at);
                    let last = first + slots[first..].partition_point(|&i| (i as usize) < stop);
                    for &i in &slots[first..last] {
                        let w = dst.add(i as usize);
                        *w = (*w).wrapping_add(delta);
                    }
                    first = last;
                    at = stop;
                }
            }

            qjs::JS_LoadRuntimeHostFields(rt, fields.as_ptr().cast());
            // a copy is not captured again: it frees without zeroing
            (*(base as *mut State)).scrub = 0;
            qjs::JS_SetScrubFreed(rt, 0);
            for &ctx in &self.contexts {
                let ctx = (base + ctx) as *mut qjs::JSContext;
                Ctx::init_opaque(NonNull::new_unchecked(ctx));
                qjs::JS_ResetTimeOrigin(ctx);
            }

            let value = |v: &ImageValue| -> Value<'static> {
                let ctx = mem::ManuallyDrop::into_inner(Ctx::from_ptr_uncounted(
                    (base + v.ctx) as *mut qjs::JSContext,
                ));
                let mut raw = v.value;
                if has_ptr(&raw) {
                    raw.u.ptr = (base + raw.u.ptr as usize) as *mut _;
                }
                Value::from_js_value(ctx, raw)
            };
            let object = |v: &ImageValue| Object(value(v));
            let opaque = lock.runtime.get_opaque();
            opaque.set_image_state(ImageState {
                prototypes: self
                    .prototypes
                    .iter()
                    .map(|(id, p)| (*id, p.as_ref().map(object)))
                    .collect(),
                static_atoms: self.static_atoms.clone(),
                snapshot_natives: self
                    .snapshot_natives
                    .as_ref()
                    .map(|(o, host)| (object(o), host.clone())),
                decorators: self.decorators,
            });
            // the bytes its functions' sources point to, as long as the copy lives
            (*opaque.sources()).image = Some(self.sources.clone());
            let roots = self
                .roots
                .iter()
                .map(|r| Persistent {
                    rt,
                    value: value(r),
                })
                .collect();
            drop(lock);
            let contexts = self
                .contexts
                .iter()
                .map(|&ctx| {
                    AsyncContext::from_raw(
                        NonNull::new_unchecked((base + ctx) as *mut qjs::JSContext),
                        runtime.clone(),
                    )
                })
                .collect();
            Ok(ImageInstance {
                runtime,
                contexts,
                roots,
            })
        }
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::CatchResultExt;

    pub(super) const SIZE: usize = 64 << 20;

    pub(super) async fn booted(
        slot: usize,
    ) -> (AsyncRuntime, AsyncContext, Persistent<Value<'static>>) {
        let rt = runtime(Region::reserve(slot, SIZE).unwrap()).unwrap();
        let ctx = AsyncContext::full(&rt).await.unwrap();
        let root = ctx
            .async_with(async |ctx| {
                let value: Value = ctx
                    .eval(
                        r#"
                    globalThis.counter = 0;
                    globalThis.bump = () => ++counter;
                    const m = new Map([[{}, 1], ["a", 2]]);
                    globalThis.sizes = () => [m.size, Object.keys(globalThis).length];
                    ({ greeting: "hello", list: Array.from({ length: 1000 }, (_, i) => ({ i })) })
                    "#,
                    )
                    .catch(&ctx)
                    .unwrap();
                Persistent::save(&ctx, value)
            })
            .await;
        rt.run_gc().await;
        (rt, ctx, root)
    }

    /// A copy leaves the contents of free blocks as its region had them: memory allocated from
    /// them again must work as if it were fresh.
    #[tokio::test(flavor = "current_thread")]
    async fn a_copy_skips_free_blocks() {
        let boot = async |slot| {
            let rt = runtime(Region::reserve(slot, SIZE).unwrap()).unwrap();
            let ctx = AsyncContext::full(&rt).await.unwrap();
            let root = ctx
                .async_with(async |ctx| {
                    let value: Value = ctx
                        .eval(
                            r#"
                        // garbage in blocks of many sizes, freed before the capture
                        for (let n = 1; n < 1 << 16; n *= 2) {
                            const a = new Array(n).fill(n);
                            const s = "x".repeat(n);
                            globalThis.junk = [a, s, new Uint8Array(n)];
                        }
                        globalThis.junk = null;
                        ({ kept: Array.from({ length: 300 }, (_, i) => ({ i, s: "k" + i })) })
                        "#,
                        )
                        .catch(&ctx)
                        .unwrap();
                    Persistent::save(&ctx, value)
                })
                .await;
            rt.run_gc().await;
            (rt, ctx, root)
        };
        let (rt_a, ctx_a, root_a) = boot(140).await;
        let (rt_b, ctx_b, root_b) = boot(141).await;
        let image = HeapImage::capture(
            ImageSource {
                runtime: &rt_a,
                contexts: core::slice::from_ref(&ctx_a),
                roots: core::slice::from_ref(&root_a),
            },
            ImageSource {
                runtime: &rt_b,
                contexts: core::slice::from_ref(&ctx_b),
                roots: core::slice::from_ref(&root_b),
            },
        )
        .await
        .unwrap();
        assert!(
            image.copied() < image.len() * 3 / 4,
            "{} of {} bytes copied",
            image.copied(),
            image.len()
        );

        let region = Region::reserve(142, SIZE).unwrap();
        // a region used before: stale bytes everywhere past its allocator's state
        unsafe {
            ptr::write_bytes(
                (region.base() + START) as *mut u8,
                0xa5,
                image.len() - START,
            )
        };
        let copy = image.instantiate(region).await.unwrap();
        let ctx = copy.contexts.into_iter().next().unwrap();
        let root = copy.roots.into_iter().next().unwrap();
        let out: String = ctx
            .async_with(async |ctx| {
                let root: crate::Object = root.restore(&ctx).unwrap().into_object().unwrap();
                ctx.globals().set("root", root).unwrap();
                ctx.eval::<String, _>(
                    r#"let sum = 0;
                    for (let n = 1; n < 1 << 16; n *= 2) {
                        const a = new Array(n).fill(1), z = new Uint8Array(n), o = {};
                        for (let i = 0; i < 40; i++) o["p" + i] = i;
                        sum += a.length + z.reduce((x, y) => x + y, 0) + Object.keys(o).length;
                    }
                    JSON.stringify([sum, root.kept.length, root.kept[299].s])"#,
                )
                .catch(&ctx)
                .unwrap()
            })
            .await;
        assert_eq!(out, r#"[66175,300,"k299"]"#);
        copy.runtime.run_gc().await;
    }

    /// The shapes a context keeps for the closures it makes are pointers into the region like
    /// any other: a copy makes closures of every kind from them, at its own address.
    #[tokio::test(flavor = "current_thread")]
    async fn a_copy_makes_closures_from_the_cached_shapes() {
        let boot = async |slot| {
            let rt = runtime(Region::reserve(slot, SIZE).unwrap()).unwrap();
            let ctx = AsyncContext::full(&rt).await.unwrap();
            ctx.async_with(async |ctx| {
                // a closure of each kind, so that the cache is filled before the capture
                ctx.eval::<(), _>(
                    r#"globalThis.made = [function f(a, b) {}, (x) => x, async function g() {},
                        new Promise(() => {})];"#,
                )
                .catch(&ctx)
                .unwrap();
            })
            .await;
            rt.run_gc().await;
            (rt, ctx)
        };
        let (rt_a, ctx_a) = boot(150).await;
        let (rt_b, ctx_b) = boot(151).await;
        let image = HeapImage::capture(
            ImageSource {
                runtime: &rt_a,
                contexts: core::slice::from_ref(&ctx_a),
                roots: &[],
            },
            ImageSource {
                runtime: &rt_b,
                contexts: core::slice::from_ref(&ctx_b),
                roots: &[],
            },
        )
        .await
        .unwrap();
        drop((ctx_a, ctx_b, rt_a, rt_b));
        for slot in [152, 153] {
            let copy = image
                .instantiate(Region::reserve(slot, SIZE).unwrap())
                .await
                .unwrap();
            let ctx = copy.contexts.into_iter().next().unwrap();
            let out: String = ctx
                .async_with(async |ctx| {
                    ctx.eval::<String, _>(
                        r#"const fs = [function h(a, b, c) { return a + b + c; }, (x, y) => x * y,
                            async function k(z) { return z; }];
                        let resolve; new Promise((r) => { resolve = r; });
                        const p = fs[0].prototype;
                        JSON.stringify([fs.map((f) => [f.name, f.length, "prototype" in f]),
                            fs[0](1, 2, 3), fs[1](4, 5), typeof p, p.constructor === fs[0],
                            new fs[0]() instanceof fs[0], resolve.length, resolve.name,
                            Object.getOwnPropertyNames(fs[1]).join()])"#,
                    )
                    .catch(&ctx)
                    .unwrap()
                })
                .await;
            assert_eq!(
                out,
                r#"[[["h",3,true],["",2,false],["k",1,false]],6,20,"object",true,true,1,"","length,name"]"#
            );
            copy.runtime.run_gc().await;
        }
    }

    /// The source code, line tables and bytecode of functions read from bytecode are the
    /// process's (see [`runtime`]): an image holds pointers to them, not copies, and the
    /// copies' functions still run and print their source.
    #[tokio::test(flavor = "current_thread")]
    async fn copies_share_the_source_code_read_from_bytecode() {
        // 300 KB of source, as much bytecode and a line table for it
        let big = "a = a + 0;\n".repeat(30000);
        let image_of = async |filler: &str, slots: [usize; 2]| {
            let source = alloc::format!(
                "export function f(a) {{ {filler} return function g(b) {{ return a + b; }}; }}\n"
            );
            let bytes: &'static [u8] = {
                let rt = crate::Runtime::new().unwrap();
                let ctx = crate::Context::full(&rt).unwrap();
                let bytes = ctx.with(|ctx| {
                    crate::Module::declare(ctx, "shared.js", source.clone())
                        .unwrap()
                        .write(crate::module::WriteOptions::default())
                        .unwrap()
                });
                // read in place (JS_READ_OBJ_ROM_DATA): the bytecode outlives the copies
                Box::leak(bytes.into_boxed_slice())
            };
            let boot = async |slot| {
                let rt = runtime(Region::reserve(slot, SIZE).unwrap()).unwrap();
                let ctx = AsyncContext::full(&rt).await.unwrap();
                ctx.async_with(async |ctx| {
                    let (module, promise) = unsafe { crate::Module::load(ctx.clone(), bytes) }
                        .unwrap()
                        .eval()
                        .unwrap();
                    promise.finish::<()>().unwrap();
                    let f: crate::Function = module.get("f").unwrap();
                    ctx.globals().set("f", f).unwrap();
                })
                .await;
                rt.run_gc().await;
                (rt, ctx)
            };
            let (rt_a, ctx_a) = boot(slots[0]).await;
            let (rt_b, ctx_b) = boot(slots[1]).await;
            let image = HeapImage::capture(
                ImageSource {
                    runtime: &rt_a,
                    contexts: core::slice::from_ref(&ctx_a),
                    roots: &[],
                },
                ImageSource {
                    runtime: &rt_b,
                    contexts: core::slice::from_ref(&ctx_b),
                    roots: &[],
                },
            )
            .await
            .unwrap();
            drop((ctx_a, ctx_b, rt_a, rt_b));
            (image, source)
        };
        let (small, _) = image_of("", [160, 161]).await;
        let (image, source) = image_of(&big, [162, 163]).await;
        assert!(
            image.copied() < small.copied() + (16 << 10),
            "{} bytes copied with the large source, {} without",
            image.copied(),
            small.copied()
        );
        for slot in [164, 165] {
            let copy = image
                .instantiate(Region::reserve(slot, SIZE).unwrap())
                .await
                .unwrap();
            let ctx = copy.contexts.into_iter().next().unwrap();
            let (printed, inner, sum) = ctx
                .async_with(async |ctx| {
                    let all: crate::Array = ctx
                        .eval("[f.toString(), f(1).toString(), f(1)(2)]")
                        .catch(&ctx)
                        .unwrap();
                    (
                        all.get::<alloc::string::String>(0).unwrap(),
                        all.get::<alloc::string::String>(1).unwrap(),
                        all.get::<i32>(2).unwrap(),
                    )
                })
                .await;
            assert_eq!(printed, source.trim_end().trim_start_matches("export "));
            assert_eq!(inner, "function g(b) { return a + b; }");
            assert_eq!(sum, 3);
            copy.runtime.run_gc().await;
        }
    }

    /// Bytecode of a module exporting `f`, whose source holds `marker`, read in place by the
    /// runtimes (`JS_READ_OBJ_ROM_DATA`): leaked, so that it outlives them.
    fn module_bytes(marker: &str) -> (&'static [u8], alloc::string::String) {
        let source = alloc::format!("export function f(a) {{ /* {marker} */ return a * 2; }}\n");
        let rt = crate::Runtime::new().unwrap();
        let ctx = crate::Context::full(&rt).unwrap();
        let bytes = ctx.with(|ctx| {
            crate::Module::declare(ctx, "marked.js", source.clone())
                .unwrap()
                .write(crate::module::WriteOptions::default())
                .unwrap()
        });
        let f = source.trim_end().trim_start_matches("export ").into();
        (Box::leak(bytes.into_boxed_slice()), f)
    }

    async fn loaded(
        slot: usize,
        bytes: &'static [u8],
        extra: &str,
    ) -> (AsyncRuntime, AsyncContext) {
        let rt = runtime(Region::reserve(slot, SIZE).unwrap()).unwrap();
        let ctx = AsyncContext::full(&rt).await.unwrap();
        ctx.async_with(async |ctx| {
            let (module, promise) = unsafe { crate::Module::load(ctx.clone(), bytes) }
                .unwrap()
                .eval()
                .unwrap();
            promise.finish::<()>().unwrap();
            let f: crate::Function = module.get("f").unwrap();
            ctx.globals().set("f", f).unwrap();
            ctx.eval::<(), _>(extra).unwrap();
        })
        .await;
        rt.run_gc().await;
        (rt, ctx)
    }

    /// A capture which fails leaves the sources to its runtimes, which free them.
    #[tokio::test(flavor = "current_thread")]
    async fn sources_go_with_the_runtimes_of_a_failed_capture() {
        let (bytes, f) = module_bytes("failed capture");
        let (rt_a, ctx_a) = loaded(170, bytes, "").await;
        let (rt_b, ctx_b) = loaded(171, bytes, "globalThis.different = [1, 2, 3];").await;
        assert!(source_alive(f.as_bytes()));
        let image = HeapImage::capture(
            ImageSource {
                runtime: &rt_a,
                contexts: core::slice::from_ref(&ctx_a),
                roots: &[],
            },
            ImageSource {
                runtime: &rt_b,
                contexts: core::slice::from_ref(&ctx_b),
                roots: &[],
            },
        )
        .await;
        assert!(image.is_err());
        drop(image);
        drop((ctx_a, rt_a));
        assert!(
            source_alive(f.as_bytes()),
            "the other runtime still holds it"
        );
        drop((ctx_b, rt_b));
        assert!(!source_alive(f.as_bytes()));
    }

    /// The copies of an image hold its sources: they outlive it, and the last of them frees
    /// them.
    #[tokio::test(flavor = "current_thread")]
    async fn copies_hold_the_sources_of_their_image() {
        let (bytes, f) = module_bytes("copies outlive the image");
        let (rt_a, ctx_a) = loaded(172, bytes, "").await;
        let (rt_b, ctx_b) = loaded(173, bytes, "").await;
        let image = HeapImage::capture(
            ImageSource {
                runtime: &rt_a,
                contexts: core::slice::from_ref(&ctx_a),
                roots: &[],
            },
            ImageSource {
                runtime: &rt_b,
                contexts: core::slice::from_ref(&ctx_b),
                roots: &[],
            },
        )
        .await
        .unwrap();
        drop((ctx_a, ctx_b, rt_a, rt_b));
        let mut copies = Vec::new();
        for slot in [174, 175] {
            copies.push(
                image
                    .instantiate(Region::reserve(slot, SIZE).unwrap())
                    .await
                    .unwrap(),
            );
        }
        drop(image);
        assert!(source_alive(f.as_bytes()));
        for copy in copies.drain(..) {
            let ctx = copy.contexts.into_iter().next().unwrap();
            let printed: alloc::string::String = ctx
                .async_with(async |ctx| ctx.eval("f.toString()").catch(&ctx).unwrap())
                .await;
            assert_eq!(printed, f);
            drop(ctx);
            drop(copy.runtime);
        }
        assert!(!source_alive(f.as_bytes()));
    }

    /// Threads interning the same sources while others drop theirs always get bytes that are
    /// alive and hold the source.
    #[test]
    fn interning_races_the_drops() {
        let texts: Vec<alloc::string::String> = (0..8)
            .map(|i| alloc::format!("function race{i}() {{ return {i}; }}"))
            .collect();
        std::thread::scope(|scope| {
            for t in 0..8 {
                let texts = &texts;
                scope.spawn(move || {
                    let mut held = RuntimeSources::default();
                    for round in 0..2000 {
                        let text = &texts[(t + round) % texts.len()];
                        let at = unsafe {
                            intern_source(
                                (&mut held as *mut RuntimeSources).cast(),
                                text.as_ptr().cast(),
                                text.len(),
                            )
                        };
                        let got =
                            unsafe { core::slice::from_raw_parts(at.cast::<u8>(), text.len()) };
                        assert_eq!(got, text.as_bytes());
                        if round % 3 == 0 {
                            held.read.clear();
                        }
                    }
                });
            }
        });
        for text in &texts {
            assert!(!source_alive(text.as_bytes()));
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn copies_of_a_runtime() {
        let (rt_a, ctx_a, root_a) = booted(100).await;
        let (rt_b, ctx_b, root_b) = booted(101).await;
        let image = HeapImage::capture(
            ImageSource {
                runtime: &rt_a,
                contexts: core::slice::from_ref(&ctx_a),
                roots: core::slice::from_ref(&root_a),
            },
            ImageSource {
                runtime: &rt_b,
                contexts: core::slice::from_ref(&ctx_b),
                roots: core::slice::from_ref(&root_b),
            },
        )
        .await
        .unwrap();
        assert!(image.pointers() > 0);

        for slot in [102, 103, 102] {
            let copy = image
                .instantiate(Region::reserve(slot, SIZE).unwrap())
                .await
                .unwrap();
            let ctx = copy.contexts.into_iter().next().unwrap();
            let root = copy.roots.into_iter().next().unwrap();
            let out: String = ctx
                .async_with(async |ctx| {
                    let root: crate::Object = root.restore(&ctx).unwrap().into_object().unwrap();
                    ctx.globals().set("root", root).unwrap();
                    ctx.eval::<String, _>(
                        r#"bump(); bump();
                    JSON.stringify([counter, root.greeting, root.list.length, root.list[999].i,
                        sizes()[0], typeof performance.now()])"#,
                    )
                    .catch(&ctx)
                    .unwrap()
                })
                .await;
            assert_eq!(out, r#"[2,"hello",1000,999,2,"number"]"#);
            copy.runtime.run_gc().await;
            drop(ctx);
        }
        // the source still works
        let n: i32 = ctx_a
            .async_with(async |ctx| ctx.eval("bump()").unwrap())
            .await;
        assert_eq!(n, 1);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn refuses_runtimes_which_differ() {
        let (rt_a, ctx_a, _) = booted(110).await;
        let (rt_b, ctx_b, _) = booted(111).await;
        ctx_b
            .async_with(async |ctx| ctx.eval::<(), _>("globalThis.extra = [1, 2, 3]").unwrap())
            .await;
        let res = HeapImage::capture(
            ImageSource {
                runtime: &rt_a,
                contexts: core::slice::from_ref(&ctx_a),
                roots: &[],
            },
            ImageSource {
                runtime: &rt_b,
                contexts: core::slice::from_ref(&ctx_b),
                roots: &[],
            },
        )
        .await;
        assert!(matches!(res, Err(Error::Image(_))));
    }
}

#[cfg(test)]
mod abandon_test {
    use super::test::{booted, SIZE};
    use super::*;
    use crate::{
        class::{Trace, Tracer},
        Class, JsLifetime,
    };
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    struct Guard(Arc<AtomicUsize>);

    unsafe impl<'js> JsLifetime<'js> for Guard {
        type Changed<'to> = Guard;
    }

    impl<'js> Trace<'js> for Guard {
        fn trace<'a>(&self, _tracer: Tracer<'a, 'js>) {}
    }

    impl<'js> crate::class::JsClass<'js> for Guard {
        const NAME: &'static str = "Guard";
        type Mutable = crate::class::Readable;
        fn constructor(_: &Ctx<'js>) -> Result<Option<crate::function::Constructor<'js>>> {
            Ok(None)
        }
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn abandon_of_a_copy_finds_what_it_made() {
        let (rt_a, ctx_a, root_a) = booted(130).await;
        let (rt_b, ctx_b, root_b) = booted(131).await;
        let image = HeapImage::capture(
            ImageSource {
                runtime: &rt_a,
                contexts: core::slice::from_ref(&ctx_a),
                roots: core::slice::from_ref(&root_a),
            },
            ImageSource {
                runtime: &rt_b,
                contexts: core::slice::from_ref(&ctx_b),
                roots: core::slice::from_ref(&root_b),
            },
        )
        .await
        .unwrap();
        let copy = image
            .instantiate(Region::reserve(132, SIZE).unwrap())
            .await
            .unwrap();
        assert_eq!(host_objects(&copy.runtime), Some(0));
        let dropped = Arc::new(AtomicUsize::new(0));
        let d = dropped.clone();
        let ctx = copy.contexts[0].clone();
        ctx.async_with(async |ctx| {
            let g = Class::instance(ctx.clone(), Guard(d.clone())).unwrap();
            ctx.globals().set("g", g).unwrap();
            ctx.eval::<(), _>("globalThis.junk = Array.from({ length: 5000 }, (_, i) => ({ i }))")
                .unwrap();
            let g = Class::instance(ctx.clone(), Guard(d.clone())).unwrap();
            ctx.globals().set("h", g).unwrap();
            // a dropped one is no longer looked for
            drop(Class::instance(ctx.clone(), Guard(d.clone())).unwrap());
        })
        .await;
        copy.runtime.run_gc().await;
        assert_eq!(dropped.load(Ordering::SeqCst), 1);
        assert_eq!(host_objects(&copy.runtime), Some(2));
        abandon(&copy.runtime).await.unwrap();
        assert_eq!(dropped.load(Ordering::SeqCst), 3);
        drop(ctx);
        drop(copy);
        assert_eq!(dropped.load(Ordering::SeqCst), 3);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn abandon_runs_host_finalizers_only() {
        let dropped = Arc::new(AtomicUsize::new(0));
        let released = Arc::new(AtomicUsize::new(0));
        let r = released.clone();
        let region = Region::reserve(120, 64 << 20)
            .unwrap()
            .on_release(move |base, size| {
                r.fetch_add(1, Ordering::SeqCst);
                unsafe { libc::munmap(base as *mut _, size) };
            });
        let rt = AsyncRuntime::new_with_alloc(region).unwrap();
        let ctx = AsyncContext::full(&rt).await.unwrap();
        let d = dropped.clone();
        let kept = ctx
            .async_with(async |ctx| {
                for _ in 0..3 {
                    let g = Class::instance(ctx.clone(), Guard(d.clone())).unwrap();
                    ctx.globals()
                        .set(alloc::format!("g{}", d.load(Ordering::SeqCst)), g)
                        .unwrap();
                }
                ctx.globals()
                    .set("g", Class::instance(ctx.clone(), Guard(d.clone())).unwrap())
                    .unwrap();
                ctx.eval::<(), _>(
                    "globalThis.junk = Array.from({ length: 10000 }, (_, i) => ({ i }))",
                )
                .unwrap();
                Persistent::save(&ctx, ctx.globals().get::<_, Value>("junk").unwrap())
            })
            .await;
        abandon(&rt).await.unwrap();
        // every Rust object was finalized once, by the abandon
        assert_eq!(dropped.load(Ordering::SeqCst), 4);
        drop(kept);
        drop(ctx);
        assert_eq!(released.load(Ordering::SeqCst), 0);
        drop(rt);
        assert_eq!(dropped.load(Ordering::SeqCst), 4);
        assert_eq!(released.load(Ordering::SeqCst), 1);
    }
}
