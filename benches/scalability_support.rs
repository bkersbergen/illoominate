use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
struct Counting;
static ACTIVE: AtomicBool = AtomicBool::new(false);
static CALLS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
fn added(bytes: usize) {
    let live = LIVE.fetch_add(bytes, Relaxed) + bytes;
    if ACTIVE.load(Relaxed) {
        CALLS.fetch_add(1, Relaxed);
        BYTES.fetch_add(bytes, Relaxed);
        PEAK.fetch_max(live, Relaxed);
    }
}
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = System.alloc(l);
        if !p.is_null() {
            added(l.size())
        };
        p
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        let p = System.alloc_zeroed(l);
        if !p.is_null() {
            added(l.size())
        };
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size(), Relaxed);
        System.dealloc(p, l)
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        let q = System.realloc(p, l, n);
        if !q.is_null() {
            LIVE.fetch_sub(l.size(), Relaxed);
            added(n)
        }
        q
    }
}
#[cfg(yoochoose_alloc)]
#[global_allocator]
static ALLOCATOR: Counting = Counting;

pub fn phase<T>(name: &str, f: impl FnOnce() -> T) -> T {
    use std::time::Instant;
    CALLS.store(0, Relaxed);
    BYTES.store(0, Relaxed);
    let initial = LIVE.load(Relaxed);
    PEAK.store(initial, Relaxed);
    ACTIVE.store(cfg!(yoochoose_alloc), Relaxed);
    let start = Instant::now();
    let value = f();
    let elapsed = start.elapsed().as_secs_f64();
    ACTIVE.store(false, Relaxed);
    println!(
        "phase,{name},{elapsed:.9},{},{},{}",
        CALLS.load(Relaxed),
        BYTES.load(Relaxed),
        PEAK.load(Relaxed).saturating_sub(initial)
    );
    value
}
