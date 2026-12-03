//! The stop-the-world core for parallel guest threads (milestone M4a of
//! docs/design/PARALLEL-THREADS.md, §3.4 as revised by §14 blocker 3).
//!
//! Every guest thread of a parallel process is a [Member] of one [World]. A thread that needs
//! every other thread out of generated code and out of the shared structures (a code-cache
//! flush, `execve`, a fork with threads, a core dump) calls [World::stop]; the returned
//! [StopGuard] holds the world stopped until it is dropped.
//!
//! The protocol:
//!
//! * The generation counts stops; it is odd while one is in progress. Initiators arbitrate with a CAS
//!   from even to odd **before** taking any lock; a loser parks like any other thread (it is
//!   one) and retries after the winner resumes the world.
//! * The winner kicks every running member ([rox_t1::kick]: the interrupt byte and the
//!   indirect-table swap), so generated code returns to its dispatcher at the next poll, and
//!   waits until every other member is [MemberState::Parked] or [MemberState::Blocked].
//! * A member parks at a **safe point**: a dispatcher iteration boundary
//!   ([World::safe_point]), an attempt to take a shared lock ([World::lock]), or the way out of
//!   a blocking host call ([World::leave_blocked]). A safe point is only ever reached while the
//!   member holds no shared lock, which is what lets the initiator take every lock once the
//!   world is stopped, and why an initiator never waits while holding one.
//! * A member inside a lock-free blocking host call ([World::enter_blocked]) counts as parked:
//!   it runs no guest code and holds nothing. When it comes back it re-checks the generation before it
//!   touches anything shared. The state store and the generation load on both sides are
//!   sequentially consistent, so a member that leaves `Blocked` just as a stop begins either
//!   is seen running (and waited for) or sees the stop (and parks).
//!
//! * A stop that must also have every other thread **out of the host kernel**
//!   ([World::stop_evicting]: an `execve`, which replaces the address space a blocked call
//!   may still name) kicks the members that are inside a host call ([World::enter_call], made
//!   through the safe-syscall stub, so `SIG_KICK` ends it with `EINTR`) and waits until each
//!   has come back and parked. An ordinary stop leaves them asleep.

use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, TryLockError};

use rox_linux_user::shuffle;
use std::time::{Duration, Instant};

use rox_state::CpuState;

/// What a member is doing, as far as a stop is concerned.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum MemberState {
    /// Running guest code or the dispatcher: a stop must wait for it to park.
    Running = 0,
    /// Inside a lock-free blocking host call: counts as parked.
    Blocked = 1,
    /// Waiting at a safe point for the world to resume.
    Parked = 2,
}

impl MemberState {
    fn from_u8(value: u8) -> MemberState {
        match value {
            0 => MemberState::Running,
            1 => MemberState::Blocked,
            _ => MemberState::Parked,
        }
    }

    /// Whether an initiator may proceed past this member.
    fn quiescent(self) -> bool {
        self != MemberState::Running
    }
}

/// One guest thread's registration in a [World].
#[derive(Debug)]
pub struct Member {
    state: AtomicU8,
    /// The member's `CpuState`, for the kick. Only dereferenced (by [rox_t1::kick], which
    /// writes two fields atomically) under the registry lock, and the member leaves the world
    /// before its state is freed.
    cpu: AtomicPtr<CpuState>,
    /// The member's host thread id, for `SIG_KICK`; 0 when it was never set.
    tid: AtomicU32,
    /// Whether the member is inside (or about to enter) a host call made through the
    /// safe-syscall stub: [World::enter_call] to [World::leave_blocked].
    in_call: AtomicBool,
}

impl Member {
    /// The member's current state.
    pub fn state(&self) -> MemberState {
        MemberState::from_u8(self.state.load(Ordering::SeqCst))
    }
}

/// The per-process stop-the-world arbiter (see the [module docs](self)).
#[derive(Debug, Default)]
pub struct World {
    /// Stops so far, times two; odd while a stop is in progress.
    generation: AtomicU64,
    members: Mutex<Vec<Arc<Member>>>,
    /// Parked members wait on this for the generation to move on; initiators wait on it for members to
    /// park. One condition variable serves both: every transition notifies everyone.
    lock: Mutex<()>,
    changed: Condvar,
    /// The member that holds the stop in progress, or null (none, or an initiator outside
    /// the world). It never parks for its own stop: a member that slept on a shared lock
    /// may hold it for a moment after the stop began ([World::lock]), so the initiator's
    /// own attempt on that lock can fail once.
    initiator: AtomicPtr<Member>,
}

/// How long an initiator waits before kicking a still-running member again. A kick is only
/// lost if it raced with the member's own acknowledgement, so this is a backstop.
const REKICK: Duration = Duration::from_millis(5);

/// Failed attempts on a shared lock before [World::lock] sleeps on it.
const LOCK_SPINS: u32 = 64;

/// Default of [lock_spin], in microseconds.
const LOCK_SPIN_US: u64 = 30;

thread_local! {
    /// How long this thread spins in [World::lock] before it sleeps: [lock_spin] to begin
    /// with, halved by every spin that ended in a sleep (down to [SPIN_FLOOR]) and doubled
    /// by every spin that got the lock.
    static SPIN_BUDGET: std::cell::Cell<Option<Duration>> = const { std::cell::Cell::new(None) };
}

/// The shortest spin a thread falls back to.
const SPIN_FLOOR: Duration = Duration::from_micros(2);

/// The longest [World::lock] spins on a held lock before it sleeps on it, `ROX_LOCK_SPIN_US`.
///
/// The translator lock is held for a few microseconds at a time (a block's preparation or
/// its publication), and a futex sleep costs the waiter tens of microseconds before it runs
/// again, more on a busy host: a waiter that spins through a typical hold gets the lock an
/// order of magnitude sooner. The bound keeps a long hold (a region compile, a flush) from
/// burning a core.
fn lock_spin() -> Duration {
    static SPIN: std::sync::OnceLock<Duration> = std::sync::OnceLock::new();
    *SPIN.get_or_init(|| {
        Duration::from_micros(
            std::env::var("ROX_LOCK_SPIN_US")
                .ok()
                .and_then(|value| value.parse().ok())
                .unwrap_or(LOCK_SPIN_US),
        )
    })
}

impl World {
    /// A world with no members and no stop in progress.
    pub fn new() -> World {
        World::default()
    }

    /// Whether a stop is in progress.
    pub fn stopping(&self) -> bool {
        self.generation.load(Ordering::SeqCst) & 1 != 0
    }

    /// Register a guest thread whose `CpuState` is `cpu` (or null when it has none yet).
    ///
    /// The member starts [MemberState::Blocked], so a stop that begins while the new thread is
    /// still being set up does not wait for it; the thread calls [World::leave_blocked] before
    /// it runs guest code, which parks it if a stop is in progress.
    pub fn join(&self, cpu: *mut CpuState) -> Arc<Member> {
        let member = Arc::new(Member {
            state: AtomicU8::new(MemberState::Blocked as u8),
            cpu: AtomicPtr::new(cpu),
            tid: AtomicU32::new(0),
            in_call: AtomicBool::new(false),
        });
        self.members
            .lock()
            .expect("world registry")
            .push(member.clone());
        member
    }

    /// Unregister `member`. Its `CpuState` may be freed afterwards: no kick can reach it.
    pub fn leave(&self, member: &Arc<Member>) {
        let mut members = self.members.lock().expect("world registry");
        members.retain(|other| !Arc::ptr_eq(other, member));
        drop(members);
        // An initiator may be waiting for exactly this member.
        self.notify();
    }

    /// Hold the world's own locks across a host `fork`, so the child's copies are not left
    /// locked by a thread that does not exist there (a blocked member may be in
    /// [World::enter_blocked] or [World::leave_blocked] at any time, even during a stop).
    /// The forking thread holds the stop; both sides drop the guards after the fork, and the
    /// child then calls [World::reset_after_fork].
    pub fn fork_guards(&self) -> (MutexGuard<'_, Vec<Arc<Member>>>, MutexGuard<'_, ()>) {
        let members = self.members.lock().expect("world registry");
        let lock = self.lock.lock().expect("world lock");
        (members, lock)
    }

    /// In a fork child (or after an exec ended every other guest thread): `me` is the only
    /// member left.
    pub fn reset_to(&self, me: &Arc<Member>) {
        let mut members = self.members.lock().expect("world registry");
        members.clear();
        members.push(me.clone());
        drop(members);
        self.notify();
    }

    /// Point `member`'s kick at `cpu` (the state moved, or the thread got one).
    pub fn set_cpu(&self, member: &Member, cpu: *mut CpuState) {
        let _members = self.members.lock().expect("world registry");
        member.cpu.store(cpu, Ordering::SeqCst);
    }

    /// Record `member`'s host thread id, which [World::stop_evicting] signals.
    pub fn set_tid(&self, member: &Member, tid: u32) {
        member.tid.store(tid, Ordering::SeqCst);
    }

    /// [World::enter_blocked] for a host call made through the safe-syscall stub with the
    /// member's interrupt byte as its flag: [World::stop_evicting] can end such a call.
    pub fn enter_call(&self, member: &Member) {
        member.in_call.store(true, Ordering::SeqCst);
        shuffle::point();
        self.enter_blocked(member);
    }

    /// [World::stop], and additionally no other member is inside a host call when it
    /// returns: each member that was in one ([World::enter_call]) is kicked (its interrupt
    /// byte, then `SIG_KICK`), comes back with `EINTR` and parks in
    /// [World::leave_blocked]. Members blocked any other way stay as they are.
    pub fn stop_evicting<'a>(&'a self, me: Option<&'a Member>) -> StopGuard<'a> {
        let stop = self.stop(me);
        shuffle::point();
        let mut guard = self.lock.lock().expect("world lock");
        loop {
            let mut pending = false;
            {
                let members = self.members.lock().expect("world registry");
                for member in members.iter() {
                    if me.is_some_and(|me| std::ptr::eq(me, &**member))
                        || !member.in_call.load(Ordering::SeqCst)
                    {
                        continue;
                    }
                    pending = true;
                    let cpu = member.cpu.load(Ordering::SeqCst);
                    let tid = member.tid.load(Ordering::SeqCst);
                    if !cpu.is_null() && tid != 0 {
                        // SAFETY: as in `kick_others`.
                        unsafe { rox_t1::kick(cpu) };
                        rox_linux_user::hostproc::kick_thread(tid);
                    }
                }
            }
            if !pending {
                break;
            }
            // A kick is lost only when it lands between the member's `in_call` store and
            // its entry into the stub with a stale flag; the timeout sends another.
            guard = self
                .changed
                .wait_timeout(guard, REKICK)
                .expect("world lock")
                .0;
        }
        drop(guard);
        stop
    }

    /// A dispatcher safe point: park while a stop is in progress. One load when there is none.
    ///
    /// The caller must hold no shared lock.
    pub fn safe_point(&self, member: &Member) {
        if self.generation.load(Ordering::SeqCst) & 1 != 0 {
            self.park(member);
        }
    }

    /// Take `lock` at a safe point: while it is held elsewhere, park for any stop that begins,
    /// so a member never waits on a lock that the initiator's stopped world holds hostage.
    ///
    /// The caller must hold no other shared lock.
    pub fn lock<'a, T>(&self, member: &Member, lock: &'a Mutex<T>) -> MutexGuard<'a, T> {
        shuffle::point();
        let mut spins = 0u32;
        let mut started = None;
        loop {
            match lock.try_lock() {
                Ok(guard) => {
                    if started.is_some() {
                        SPIN_BUDGET.with(|slot| {
                            if let Some(budget) = slot.get() {
                                slot.set(Some((budget * 2).min(lock_spin())));
                            }
                        });
                    }
                    return guard;
                }
                Err(TryLockError::Poisoned(poisoned)) => return poisoned.into_inner(),
                Err(TryLockError::WouldBlock) => {}
            }
            if self.initiates(member) {
                // This thread stopped the world: whoever holds the lock is a sleeper that
                // is about to give it back and park.
                return lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            }
            self.safe_point(member);
            spins += 1;
            if spins < LOCK_SPINS {
                std::hint::spin_loop();
                continue;
            }
            // Past the first few attempts the clock bounds the spin (read every 16th try).
            if !spins.is_multiple_of(16) {
                std::hint::spin_loop();
                continue;
            }
            let now = Instant::now();
            let budget = SPIN_BUDGET.with(|budget| budget.get().unwrap_or_else(lock_spin));
            if now.duration_since(*started.get_or_insert(now)) < budget {
                std::hint::spin_loop();
                continue;
            }
            // The spin did not pay: the holder is slow or not on a CPU (a busy host). This
            // thread spins half as long next time; a spin that gets the lock earns it back.
            SPIN_BUDGET.with(|slot| slot.set(Some((budget / 2).max(SPIN_FLOOR).min(lock_spin()))));
            // The holder is slow (a compile, a scan): sleep on the lock instead of burning a
            // core on `sched_yield`. A sleeper counts as blocked, so a stop does not wait for
            // it; if one began meanwhile its initiator may be waiting for this very lock,
            // so the lock goes straight back and this thread parks before it tries again.
            self.enter_blocked(member);
            let guard = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            member
                .state
                .store(MemberState::Running as u8, Ordering::SeqCst);
            // Sequentially consistent with the initiator's generation store and state loads,
            // as in [World::leave_blocked].
            if self.generation.load(Ordering::SeqCst) & 1 == 0 {
                return guard;
            }
            drop(guard);
            self.park(member);
            spins = 0;
        }
    }

    /// The member is about to block in the host without holding anything shared: a stop no
    /// longer waits for it.
    pub fn enter_blocked(&self, member: &Member) {
        member
            .state
            .store(MemberState::Blocked as u8, Ordering::SeqCst);
        shuffle::point();
        // Only an initiator waits for this transition. The state store and this generation
        // load are sequentially consistent with its generation store and state loads: either
        // it sees the member blocked, or this sees its stop and notifies.
        if self.stopping() {
            self.notify();
        }
    }

    /// The member is back from a blocking host call (or about to run for the first time):
    /// park first if a stop is in progress.
    pub fn leave_blocked(&self, member: &Member) {
        let was_in_call = member.in_call.swap(false, Ordering::SeqCst);
        member
            .state
            .store(MemberState::Running as u8, Ordering::SeqCst);
        if was_in_call && self.stopping() {
            // An evicting initiator may be waiting for exactly this.
            self.notify();
        }
        shuffle::point();
        // Sequentially consistent with the initiator's generation store and state loads: either it
        // sees this member running, or this load sees its stop.
        if self.generation.load(Ordering::SeqCst) & 1 != 0 {
            self.park(member);
        }
    }

    /// Stop the world: return once every other member is parked or blocked.
    ///
    /// `me` is the caller's own membership (`None` for a thread outside the world). An
    /// initiator that loses the arbitration to another one parks there and retries after that
    /// stop ends. The caller must hold no shared lock; it may take any of them once this
    /// returns.
    pub fn stop<'a>(&'a self, me: Option<&'a Member>) -> StopGuard<'a> {
        loop {
            let generation = self.generation.load(Ordering::SeqCst);
            if generation & 1 != 0 {
                // Someone else is stopping the world: be stopped, then try again.
                match me {
                    Some(member) => self.park(member),
                    None => self.wait_for_gen(generation),
                }
                continue;
            }
            if self
                .generation
                .compare_exchange(
                    generation,
                    generation + 1,
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                )
                .is_ok()
            {
                break;
            }
        }
        shuffle::point();
        self.initiator.store(
            me.map_or(std::ptr::null_mut(), |me| std::ptr::from_ref(me).cast_mut()),
            Ordering::SeqCst,
        );
        self.kick_others(me);
        shuffle::point();
        let mut guard = self.lock.lock().expect("world lock");
        while !self.others_quiescent(me) {
            let (next, timeout) = self
                .changed
                .wait_timeout(guard, REKICK)
                .expect("world lock");
            guard = next;
            if timeout.timed_out() {
                drop(guard);
                self.kick_others(me);
                guard = self.lock.lock().expect("world lock");
            }
        }
        drop(guard);
        StopGuard { world: self }
    }

    /// Whether `member` is the initiator of the stop in progress.
    fn initiates(&self, member: &Member) -> bool {
        std::ptr::eq(self.initiator.load(Ordering::SeqCst), member)
    }

    /// Kick every running member other than `me`.
    fn kick_others(&self, me: Option<&Member>) {
        let members = self.members.lock().expect("world registry");
        for member in members.iter() {
            if me.is_some_and(|me| std::ptr::eq(me, &**member)) {
                continue;
            }
            if member.state() == MemberState::Running {
                let cpu = member.cpu.load(Ordering::SeqCst);
                if !cpu.is_null() {
                    // SAFETY: the registry lock is held, and a member leaves the world (which
                    // takes the same lock) before its `CpuState` is freed; `kick` only stores
                    // two fields atomically.
                    unsafe { rox_t1::kick(cpu) };
                }
            }
        }
    }

    fn others_quiescent(&self, me: Option<&Member>) -> bool {
        let members = self.members.lock().expect("world registry");
        members.iter().all(|member| {
            me.is_some_and(|me| std::ptr::eq(me, &**member)) || member.state().quiescent()
        })
    }

    /// Park `member` until the stop in progress ends.
    ///
    /// A member stays parked across back-to-back stops: when the generation it waited on ends
    /// and the next stop has already begun, it never ran in between, so it keeps counting as
    /// parked for the new one instead of flipping to running and back.
    fn park(&self, member: &Member) {
        if self.initiates(member) {
            return;
        }
        let mut guard = self.lock.lock().expect("world lock");
        let mut generation = self.generation.load(Ordering::SeqCst);
        if generation & 1 == 0 {
            return;
        }
        member
            .state
            .store(MemberState::Parked as u8, Ordering::SeqCst);
        self.changed.notify_all();
        loop {
            guard = self.changed.wait(guard).expect("world lock");
            let now = self.generation.load(Ordering::SeqCst);
            if now == generation {
                continue;
            }
            if now & 1 != 0 {
                generation = now;
                continue;
            }
            break;
        }
        member
            .state
            .store(MemberState::Running as u8, Ordering::SeqCst);
        drop(guard);
        shuffle::point();
    }

    /// Wait, outside the world, for the stop at `generation` to end.
    fn wait_for_gen(&self, generation: u64) {
        let mut guard = self.lock.lock().expect("world lock");
        while self.generation.load(Ordering::SeqCst) == generation {
            guard = self.changed.wait(guard).expect("world lock");
        }
    }

    fn notify(&self) {
        let _guard = self.lock.lock().expect("world lock");
        self.changed.notify_all();
    }
}

/// A stopped world; dropping it resumes every parked member.
#[must_use = "the world resumes when the guard is dropped"]
#[derive(Debug)]
pub struct StopGuard<'a> {
    world: &'a World,
}

impl Drop for StopGuard<'_> {
    fn drop(&mut self) {
        let _guard = self.world.lock.lock().expect("world lock");
        self.world
            .initiator
            .store(std::ptr::null_mut(), Ordering::SeqCst);
        self.world.generation.fetch_add(1, Ordering::SeqCst);
        self.world.changed.notify_all();
        drop(_guard);
        shuffle::point();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize};

    /// Sets the flag when dropped, so a failed assertion in the scope's own thread still stops
    /// the workers and the scope can finish (instead of joining them forever).
    struct StopOnDrop<'a>(&'a AtomicBool);

    impl Drop for StopOnDrop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    /// A guest thread stand-in: "generated code" spins until its interrupt byte is set (only a
    /// kick can set it), then the "dispatcher" acknowledges it and reaches a safe point.
    fn worker(world: &World, stop: &AtomicBool, active: &AtomicUsize, work: &AtomicUsize) {
        let mut cpu = Box::new(CpuState::new());
        let member = world.join(&mut *cpu);
        world.leave_blocked(&member);
        // SAFETY: the byte is only accessed atomically while other threads may kick.
        let interrupt = unsafe { AtomicU8::from_ptr(std::ptr::addr_of_mut!(cpu.interrupt)) };
        while !stop.load(Ordering::SeqCst) {
            active.fetch_add(1, Ordering::SeqCst);
            // In "generated code": only an interrupt request gets it out, apart from a bound
            // on the spin so the test also ends without stops.
            let mut spins = 0u32;
            while interrupt.load(Ordering::Relaxed) == 0 && spins < 100_000 {
                spins += 1;
                std::hint::spin_loop();
            }
            work.fetch_add(1, Ordering::SeqCst);
            active.fetch_sub(1, Ordering::SeqCst);
            interrupt.store(0, Ordering::Relaxed);
            world.safe_point(&member);
        }
        world.leave(&member);
    }

    /// While a stop holds, no worker is in "generated code" and no work happens; afterwards
    /// every worker resumes.
    #[test]
    fn a_stop_parks_every_running_member() {
        let world = World::new();
        let stop = AtomicBool::new(false);
        let active = AtomicUsize::new(0);
        let work = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| worker(&world, &stop, &active, &work));
            }
            let _stop = StopOnDrop(&stop);
            while work.load(Ordering::SeqCst) < 40 {
                std::thread::yield_now();
            }
            for _ in 0..20 {
                let guard = world.stop(None);
                assert_eq!(
                    active.load(Ordering::SeqCst),
                    0,
                    "a worker is still running"
                );
                let before = work.load(Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(2));
                assert_eq!(
                    work.load(Ordering::SeqCst),
                    before,
                    "work happened while stopped"
                );
                drop(guard);
                let resumed = work.load(Ordering::SeqCst);
                while work.load(Ordering::SeqCst) < resumed + 4 {
                    std::thread::yield_now();
                }
            }
            stop.store(true, Ordering::SeqCst);
        });
    }

    /// Several members stop the world concurrently: the CAS lets one through at a time, the
    /// losers park as members and retry, and no two stopped sections overlap.
    #[test]
    fn concurrent_initiators_take_turns() {
        let world = World::new();
        let inside = AtomicBool::new(false);
        let stops = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    let mut cpu = Box::new(CpuState::new());
                    let member = world.join(&mut *cpu);
                    world.leave_blocked(&member);
                    for round in 0..50 {
                        if round % 2 == 0 {
                            let guard = world.stop(Some(&member));
                            assert!(!inside.swap(true, Ordering::SeqCst), "overlapping stops");
                            std::hint::spin_loop();
                            inside.store(false, Ordering::SeqCst);
                            stops.fetch_add(1, Ordering::SeqCst);
                            drop(guard);
                        }
                        world.safe_point(&member);
                    }
                    world.leave(&member);
                });
            }
        });
        assert_eq!(stops.load(Ordering::SeqCst), 100);
    }

    /// A member blocked in the host counts as parked, and one that comes back during a stop
    /// parks before it can touch anything.
    #[test]
    fn blocked_members_count_as_parked_and_park_on_return() {
        let world = World::new();
        let returned = AtomicBool::new(false);
        let mut cpu = Box::new(CpuState::new());
        let member = world.join(&mut *cpu);
        world.enter_blocked(&member);
        let guard = world.stop(None);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                world.leave_blocked(&member);
                returned.store(true, Ordering::SeqCst);
            });
            std::thread::sleep(Duration::from_millis(20));
            assert!(
                !returned.load(Ordering::SeqCst),
                "the member ran during the stop"
            );
            assert_eq!(member.state(), MemberState::Parked);
            drop(guard);
        });
        assert!(returned.load(Ordering::SeqCst));
        world.leave(&member);
    }

    /// An evicting stop brings a member out of a host call made through the safe-syscall
    /// stub and has it parked before it returns; an ordinary stop leaves it asleep.
    #[test]
    fn an_evicting_stop_ends_a_blocked_host_call() {
        use rox_linux_user::hostproc;
        const SYS_GETTID: i64 = 186;
        const SYS_NANOSLEEP: i64 = 35;
        hostproc::install_kick();
        let world = World::new();
        let mut cpu = Box::new(CpuState::new());
        let cpu_ptr: *mut CpuState = &mut *cpu;
        let member = world.join(cpu_ptr);
        let flag = cpu_ptr as usize + std::mem::offset_of!(CpuState, interrupt);
        let returns = AtomicUsize::new(0);
        let entered = AtomicBool::new(false);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                // SAFETY: gettid has no arguments.
                let tid = unsafe { rox_linux_user::raw_syscall(SYS_GETTID, [0; 6]) } as u32;
                world.set_tid(&member, tid);
                world.leave_blocked(&member);
                let long = [3600u64, 0];
                world.enter_call(&member);
                entered.store(true, Ordering::SeqCst);
                // SAFETY: the flag is the member's live interrupt byte, the timespec a local.
                let ret = unsafe {
                    hostproc::safe_syscall(
                        flag as *const u8,
                        SYS_NANOSLEEP,
                        [long.as_ptr() as u64, 0, 0, 0, 0, 0],
                    )
                };
                assert_eq!(ret, -4, "the sleep was not interrupted");
                returns.fetch_add(1, Ordering::SeqCst);
                world.leave_blocked(&member);
                returns.fetch_add(1, Ordering::SeqCst);
            });
            while !entered.load(Ordering::SeqCst) {
                std::thread::yield_now();
            }
            std::thread::sleep(Duration::from_millis(20));
            let plain = world.stop(None);
            std::thread::sleep(Duration::from_millis(20));
            assert_eq!(
                returns.load(Ordering::SeqCst),
                0,
                "a plain stop woke the call"
            );
            drop(plain);
            let guard = world.stop_evicting(None);
            assert_eq!(returns.load(Ordering::SeqCst), 1, "the call did not end");
            std::thread::sleep(Duration::from_millis(20));
            assert_eq!(member.state(), MemberState::Parked);
            assert_eq!(
                returns.load(Ordering::SeqCst),
                1,
                "the member ran while stopped"
            );
            drop(guard);
        });
        assert_eq!(returns.load(Ordering::SeqCst), 2);
        world.leave(&member);
    }

    /// Members that hold a shared lock for long make the others sleep on it. A sleeper that
    /// gets the lock after a stop began gives it straight back and parks, and the initiator,
    /// which is a member itself, takes the lock without parking for its own stop.
    #[test]
    fn an_initiating_member_takes_a_lock_sleepers_wait_for() {
        let world = World::new();
        let shared = Mutex::new((0u64, false));
        let stop = AtomicBool::new(false);
        std::thread::scope(|scope| {
            for _ in 0..3 {
                scope.spawn(|| {
                    let mut cpu = Box::new(CpuState::new());
                    let member = world.join(&mut *cpu);
                    world.leave_blocked(&member);
                    while !stop.load(Ordering::SeqCst) {
                        let mut value = world.lock(&member, &shared);
                        assert!(!value.1, "a member ran inside the initiator's section");
                        value.0 += 1;
                        // Long enough for the other members to give up spinning.
                        std::thread::sleep(Duration::from_micros(200));
                        drop(value);
                        world.safe_point(&member);
                    }
                    world.leave(&member);
                });
            }
            let _stop = StopOnDrop(&stop);
            let mut cpu = Box::new(CpuState::new());
            let me = world.join(&mut *cpu);
            world.leave_blocked(&me);
            for _ in 0..200 {
                let guard = world.stop(Some(&me));
                let mut value = world.lock(&me, &shared);
                value.1 = true;
                let before = value.0;
                std::thread::sleep(Duration::from_micros(50));
                assert_eq!(value.0, before);
                value.1 = false;
                drop(value);
                drop(guard);
                world.safe_point(&me);
            }
            world.leave(&me);
        });
        assert!(shared.into_inner().unwrap().0 > 0);
    }

    /// A member that waits for a shared lock parks for a stop instead of spinning on it, and
    /// releases what it held before its next safe point, so the initiator can take the lock.
    #[test]
    fn lock_attempts_are_safe_points() {
        let world = World::new();
        let shared = Mutex::new(0u64);
        let stop = AtomicBool::new(false);
        std::thread::scope(|scope| {
            for _ in 0..3 {
                scope.spawn(|| {
                    let mut cpu = Box::new(CpuState::new());
                    let member = world.join(&mut *cpu);
                    world.leave_blocked(&member);
                    while !stop.load(Ordering::SeqCst) {
                        let mut value = world.lock(&member, &shared);
                        *value += 1;
                        drop(value);
                        world.safe_point(&member);
                    }
                    world.leave(&member);
                });
            }
            let _stop = StopOnDrop(&stop);
            for _ in 0..20 {
                let guard = world.stop(None);
                let value = shared.try_lock().expect("no parked member holds the lock");
                let seen = *value;
                drop(value);
                std::thread::sleep(Duration::from_millis(1));
                assert_eq!(
                    *shared.lock().unwrap(),
                    seen,
                    "a member ran during the stop"
                );
                drop(guard);
            }
            stop.store(true, Ordering::SeqCst);
        });
    }

    /// A member that leaves the world is no longer waited for.
    #[test]
    fn leaving_members_are_not_waited_for() {
        let world = World::new();
        let mut cpu = Box::new(CpuState::new());
        let member = world.join(&mut *cpu);
        world.leave_blocked(&member);
        // Running and never reaching a safe point: only leaving releases the stop.
        std::thread::scope(|scope| {
            scope.spawn(|| {
                std::thread::sleep(Duration::from_millis(10));
                world.leave(&member);
            });
            let guard = world.stop(None);
            drop(guard);
        });
        assert_eq!(cpu.interrupt, 1, "the stop kicked the running member");
    }
}
