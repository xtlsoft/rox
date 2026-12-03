//! Lock-wait accounting for the parallel runtime (`ROX_LOCK_STATS`).
//!
//! Off by default: one relaxed load per acquisition. With `ROX_LOCK_STATS=1` every process
//! prints a table to stderr when it ends; any other value is a file the table is appended to
//! (a guest that forks writes one table per process). An acquisition counts as contended
//! when a first `try_lock` fails; the wait is the time until the lock is held. The table has
//! one line per lock and one per call site that waited (see docs/design/PARALLEL-THREADS.md
//! §26).

use std::collections::HashMap;
use std::panic::Location;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::Instant;

/// The locks of `parallel.rs` that are accounted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Lock {
    Process,
    Translator,
    SpaceRead,
    SpaceWrite,
    LookupRead,
    LookupWrite,
    Peers,
}

const LOCKS: [(Lock, &str); 7] = [
    (Lock::Process, "process"),
    (Lock::Translator, "translator"),
    (Lock::SpaceRead, "space.read"),
    (Lock::SpaceWrite, "space.write"),
    (Lock::LookupRead, "lookup.read"),
    (Lock::LookupWrite, "lookup.write"),
    (Lock::Peers, "peers"),
];

#[derive(Default)]
struct Counter {
    acquired: AtomicU64,
    contended: AtomicU64,
    wait_ns: AtomicU64,
}

static ENABLED: AtomicBool = AtomicBool::new(false);
static COUNTERS: [Counter; 7] = [const {
    Counter {
        acquired: AtomicU64::new(0),
        contended: AtomicU64::new(0),
        wait_ns: AtomicU64::new(0),
    }
}; 7];
type Sites = HashMap<(Lock, &'static str, u32), (u64, u64)>;
static SITES: Mutex<Option<Sites>> = Mutex::new(None);
type Holds = HashMap<(&'static str, u32), (u64, u64, u64)>;
static HOLDS: Mutex<Option<Holds>> = Mutex::new(None);
static TARGET: OnceLock<Option<String>> = OnceLock::new();

/// Read `ROX_LOCK_STATS` once; called when the parallel runtime starts.
pub(crate) fn init() {
    let target = TARGET.get_or_init(|| {
        std::env::var("ROX_LOCK_STATS")
            .ok()
            .filter(|value| !value.is_empty() && value != "0")
    });
    ENABLED.store(target.is_some(), Ordering::Relaxed);
}

#[inline]
pub(crate) fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// An uncontended acquisition.
#[inline]
pub(crate) fn hit(lock: Lock) {
    COUNTERS[lock as usize]
        .acquired
        .fetch_add(1, Ordering::Relaxed);
}

/// A contended acquisition that waited since `started`.
pub(crate) fn waited(lock: Lock, started: Instant, site: &'static Location<'static>) {
    let ns = started.elapsed().as_nanos() as u64;
    let counter = &COUNTERS[lock as usize];
    counter.acquired.fetch_add(1, Ordering::Relaxed);
    counter.contended.fetch_add(1, Ordering::Relaxed);
    counter.wait_ns.fetch_add(ns, Ordering::Relaxed);
    // Never sleep on the table: a fork child may have inherited it locked (a debugging
    // knob can afford to lose a site once in a while, not to hang).
    let mut tries = 0;
    let mut sites = loop {
        if let Ok(sites) = SITES.try_lock() {
            break sites;
        }
        tries += 1;
        if tries > 10_000 {
            return;
        }
        std::hint::spin_loop();
    };
    let entry = sites
        .get_or_insert_with(HashMap::new)
        .entry((lock, site.file(), site.line()))
        .or_insert((0, 0));
    entry.0 += 1;
    entry.1 += ns;
}

/// The translator lock was held since `started` by the code at `site`: the holders' side
/// of the table (who the waiters wait for).
pub(crate) fn held(started: Instant, site: &'static Location<'static>) {
    let ns = started.elapsed().as_nanos() as u64;
    let mut tries = 0;
    let mut sites = loop {
        if let Ok(sites) = HOLDS.try_lock() {
            break sites;
        }
        tries += 1;
        if tries > 10_000 {
            return;
        }
        std::hint::spin_loop();
    };
    let entry = sites
        .get_or_insert_with(HashMap::new)
        .entry((site.file(), site.line()))
        .or_insert((0, 0, 0));
    entry.0 += 1;
    entry.1 += ns;
    entry.2 = entry.2.max(ns);
}

/// The process lock was held since `started` by syscall `number` (dispatch and the checks
/// after it, not the checkpoint).
pub(crate) fn held_syscall(started: Instant, number: u64) {
    let ns = started.elapsed().as_nanos() as u64;
    let mut tries = 0;
    let mut sites = loop {
        if let Ok(sites) = HOLDS.try_lock() {
            break sites;
        }
        tries += 1;
        if tries > 10_000 {
            return;
        }
        std::hint::spin_loop();
    };
    let entry = sites
        .get_or_insert_with(HashMap::new)
        .entry(("syscall", number as u32))
        .or_insert((0, 0, 0));
    entry.0 += 1;
    entry.1 += ns;
    entry.2 = entry.2.max(ns);
}

/// `mutex.lock()`, accounted.
#[track_caller]
pub(crate) fn mutex<T>(lock: Lock, mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    if !enabled() {
        return mutex.lock().unwrap_or_else(|e| e.into_inner());
    }
    if let Ok(guard) = mutex.try_lock() {
        hit(lock);
        return guard;
    }
    let started = Instant::now();
    let guard = mutex.lock().unwrap_or_else(|e| e.into_inner());
    waited(lock, started, Location::caller());
    guard
}

/// `rwlock.read()`, accounted.
#[track_caller]
pub(crate) fn read<T>(lock: Lock, rwlock: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    if !enabled() {
        return rwlock.read().unwrap_or_else(|e| e.into_inner());
    }
    if let Ok(guard) = rwlock.try_read() {
        hit(lock);
        return guard;
    }
    let started = Instant::now();
    let guard = rwlock.read().unwrap_or_else(|e| e.into_inner());
    waited(lock, started, Location::caller());
    guard
}

/// `rwlock.write()`, accounted.
#[track_caller]
pub(crate) fn write<T>(lock: Lock, rwlock: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    if !enabled() {
        return rwlock.write().unwrap_or_else(|e| e.into_inner());
    }
    if let Ok(guard) = rwlock.try_write() {
        hit(lock);
        return guard;
    }
    let started = Instant::now();
    let guard = rwlock.write().unwrap_or_else(|e| e.into_inner());
    waited(lock, started, Location::caller());
    guard
}

/// A fork child starts its own table.
pub(crate) fn reset() {
    if !enabled() {
        return;
    }
    for counter in &COUNTERS {
        counter.acquired.store(0, Ordering::Relaxed);
        counter.contended.store(0, Ordering::Relaxed);
        counter.wait_ns.store(0, Ordering::Relaxed);
    }
    // The parent's thread may have held the table's lock at the fork.
    if let Ok(mut sites) = SITES.try_lock() {
        *sites = None;
    }
    if let Ok(mut holds) = HOLDS.try_lock() {
        *holds = None;
    }
}

/// The table of this process, as text.
pub(crate) fn render() -> String {
    use std::fmt::Write;
    let mut out = String::new();
    let pid = std::process::id();
    for (lock, name) in LOCKS {
        let counter = &COUNTERS[lock as usize];
        let acquired = counter.acquired.load(Ordering::Relaxed);
        if acquired == 0 {
            continue;
        }
        let _ = writeln!(
            out,
            "lockstat pid={pid} lock={name} acquired={acquired} contended={} wait_us={}",
            counter.contended.load(Ordering::Relaxed),
            counter.wait_ns.load(Ordering::Relaxed) / 1000,
        );
    }
    if !out.is_empty() {
        let _ = writeln!(
            out,
            "lockstat pid={pid} busy_interpreted={} snap_discards={} fast_clock={}",
            crate::parallel::BUSY_INTERPRETED.load(Ordering::Relaxed),
            crate::parallel::SNAP_DISCARDS.load(Ordering::Relaxed),
            crate::parallel::FAST_CLOCK.load(Ordering::Relaxed),
        );
        let _ = writeln!(
            out,
            "lockstat pid={pid} par_compiled={} par_stale={} par_duplicates={} par_awaited={} par_await_us={} par_await_timeouts={}",
            crate::parallel::PAR_COMPILED.load(Ordering::Relaxed),
            crate::parallel::PAR_STALE.load(Ordering::Relaxed),
            crate::parallel::PAR_DUPLICATES.load(Ordering::Relaxed),
            crate::parallel::PAR_AWAITED.load(Ordering::Relaxed),
            crate::parallel::PAR_AWAIT_NS.load(Ordering::Relaxed) / 1000,
            crate::parallel::PAR_AWAIT_TIMEOUTS.load(Ordering::Relaxed),
        );
    }
    let sites = match SITES.try_lock() {
        Ok(sites) => sites.clone().unwrap_or_default(),
        Err(_) => HashMap::new(),
    };
    let mut sites: Vec<_> = sites.into_iter().collect();
    sites.sort_by_key(|(_, (_, ns))| std::cmp::Reverse(*ns));
    for ((lock, file, line), (count, ns)) in sites {
        let name = LOCKS.iter().find(|(l, _)| *l == lock).map_or("?", |l| l.1);
        let file = file.rsplit('/').next().unwrap_or(file);
        let _ = writeln!(
            out,
            "lockstat pid={pid} site={file}:{line} lock={name} contended={count} wait_us={}",
            ns / 1000
        );
    }
    let holds = match HOLDS.try_lock() {
        Ok(holds) => holds.clone().unwrap_or_default(),
        Err(_) => HashMap::new(),
    };
    let mut holds: Vec<_> = holds.into_iter().collect();
    holds.sort_by_key(|(_, (_, ns, _))| std::cmp::Reverse(*ns));
    for ((file, line), (count, ns, longest)) in holds {
        let file = file.rsplit('/').next().unwrap_or(file);
        let lock = if file == "syscall" {
            "process"
        } else {
            "translator"
        };
        let _ = writeln!(
            out,
            "lockstat pid={pid} hold={file}:{line} lock={lock} count={count} held_us={} max_us={}",
            ns / 1000,
            longest / 1000
        );
    }
    out
}

/// Print or append the table; called once when the process ends.
pub(crate) fn report() {
    if !enabled() {
        return;
    }
    let text = render();
    if text.is_empty() {
        return;
    }
    match TARGET.get().and_then(|target| target.as_deref()) {
        Some("1") | None => eprint!("{text}"),
        Some(path) => {
            use std::io::Write;
            if let Ok(mut file) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
            {
                let _ = file.write_all(text.as_bytes());
            }
        }
    }
}
