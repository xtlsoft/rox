//! Recogniser tests over real musl code, and differential tests of every host routine run
//! natively against a reference model: random lengths, alignments, overlaps and buffers that
//! end right before a `PROT_NONE` page (which the routines must not touch).

extern crate std;

use std::collections::BTreeMap;
use std::vec::Vec;

use rox_asm::{Assembler, Reg};

use crate::{Conv, Routine, Thunk, recognise};

mod fixture;

// ---------------------------------------------------------------------------------------
// Recognition.

/// A guest image made of word arrays placed at addresses.
struct Image(BTreeMap<u64, u32>);

impl Image {
    fn new() -> Image {
        Image(BTreeMap::new())
    }

    fn place(&mut self, at: u64, words: &[u32]) {
        for (i, &word) in words.iter().enumerate() {
            self.0.insert(at + 4 * i as u64, word);
        }
    }

    fn find(&self, pc: u64) -> Option<Thunk> {
        recognise(pc, &mut |addr| self.0.get(&addr).copied())
    }
}

/// `memmove` branches to `memcpy`: rebase the branch for a memcpy placed at `memcpy_at`.
fn memmove_calling(memmove_at: u64, memcpy_at: u64) -> Vec<u32> {
    let mut words = fixture::MUSL_MEMMOVE.to_vec();
    let off = 0x60;
    let disp = (memcpy_at as i64 - (memmove_at + off) as i64) / 4;
    words[off as usize / 4] = 0x1400_0000 | (disp as u32 & 0x03ff_ffff);
    words
}

#[test]
fn musl_routines_are_recognised_where_they_were_linked() {
    let mut image = Image::new();
    image.place(fixture::MUSL_MEMCPY_AT, &fixture::MUSL_MEMCPY);
    image.place(fixture::MUSL_MEMMOVE_AT, &fixture::MUSL_MEMMOVE);
    image.place(fixture::MUSL_STRLEN_AT, &fixture::MUSL_STRLEN);
    image.place(fixture::MUSL_MEMCMP_AT, &fixture::MUSL_MEMCMP);
    let expect = [
        (
            fixture::MUSL_MEMCPY_AT,
            Routine::Memcpy,
            4 * fixture::MUSL_MEMCPY.len(),
        ),
        (
            fixture::MUSL_MEMMOVE_AT,
            Routine::Memmove,
            4 * fixture::MUSL_MEMMOVE.len(),
        ),
        (
            fixture::MUSL_STRLEN_AT,
            Routine::Strlen,
            4 * fixture::MUSL_STRLEN.len(),
        ),
        (
            fixture::MUSL_MEMCMP_AT,
            Routine::Memcmp,
            4 * fixture::MUSL_MEMCMP.len(),
        ),
    ];
    for (pc, routine, len) in expect {
        let thunk = image
            .find(pc)
            .unwrap_or_else(|| panic!("{routine:?} at {pc:#x}"));
        assert_eq!(thunk.routine, routine);
        assert_eq!(thunk.conv, Conv::Musl);
        assert_eq!(thunk.span as usize, len);
    }
    // Not at any other word of the routines.
    for pc in (fixture::MUSL_STRLEN_AT + 4..fixture::MUSL_STRLEN_AT + 0x58).step_by(4) {
        assert!(image.find(pc).is_none(), "{pc:#x}");
    }
}

#[test]
fn a_relinked_routine_is_recognised_only_with_its_callee() {
    // A static link puts memmove at another distance from memcpy.
    let (memcpy_at, memmove_at) = (0x40_1000, 0x48_0000);
    let mut image = Image::new();
    image.place(memcpy_at, &fixture::MUSL_MEMCPY);
    image.place(memmove_at, &memmove_calling(memmove_at, memcpy_at));
    assert_eq!(
        image.find(memmove_at).map(|t| t.routine),
        Some(Routine::Memmove)
    );
    // The same memmove branching to something that is not musl's memcpy.
    let mut other = Image::new();
    let mut fake = fixture::MUSL_MEMCPY;
    fake[40] ^= 1;
    other.place(memcpy_at, &fake);
    other.place(memmove_at, &memmove_calling(memmove_at, memcpy_at));
    assert!(other.find(memmove_at).is_none());
    assert!(other.find(memcpy_at).is_none());
}

#[test]
fn any_changed_word_defeats_recognition() {
    for i in 0..fixture::MUSL_STRLEN.len() {
        for bit in [0, 5, 31] {
            let mut words = fixture::MUSL_STRLEN;
            words[i] ^= 1 << bit;
            let mut image = Image::new();
            image.place(0x1000, &words);
            assert!(image.find(0x1000).is_none(), "word {i} bit {bit}");
        }
    }
    // A truncated routine (the next page unmapped) is not recognised either.
    let mut image = Image::new();
    image.place(0x1000, &fixture::MUSL_STRLEN[..10]);
    assert!(image.find(0x1000).is_none());
}

// ---------------------------------------------------------------------------------------
// Native execution.

const PROT_NONE: u64 = 0;
const PROT_RW: u64 = 3;
const PROT_RX: u64 = 5;
const PAGE: usize = 4096;

unsafe fn syscall6(nr: u64, a: u64, b: u64, c: u64, d: u64, e: u64, f: u64) -> u64 {
    let ret: u64;
    // SAFETY: the caller passes a valid system call.
    unsafe {
        core::arch::asm!(
            "syscall",
            inlateout("rax") nr => ret,
            in("rdi") a, in("rsi") b, in("rdx") c, in("r10") d, in("r8") e, in("r9") f,
            lateout("rcx") _, lateout("r11") _,
            options(nostack),
        );
    }
    ret
}

fn mmap(len: usize, prot: u64) -> *mut u8 {
    // mmap(NULL, len, prot, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0)
    // SAFETY: a fresh anonymous mapping touches no existing memory.
    let addr = unsafe { syscall6(9, 0, len as u64, prot, 0x22, u64::MAX, 0) };
    assert!(addr < (-4096i64) as u64, "mmap failed");
    addr as *mut u8
}

fn mprotect(addr: *mut u8, len: usize, prot: u64) {
    // SAFETY: only the test's own mappings are reprotected.
    let ret = unsafe { syscall6(10, addr as u64, len as u64, prot, 0, 0, 0) };
    assert_eq!(ret, 0, "mprotect failed");
}

/// The returned value when a routine took its `slow` exit.
const SLOW: u64 = 0x5105_5105_5105_5105;

/// One routine assembled behind a SysV wrapper: `f(x0, x1, x2) -> x0`.
struct Native {
    entry: extern "sysv64" fn(u64, u64, u64) -> u64,
}

impl Native {
    fn new(routine: Routine, conv: Conv) -> Native {
        let thunk = Thunk {
            routine,
            conv,
            span: 0,
            name: "test",
        };
        let mut asm = Assembler::new();
        let slow = asm.label();
        asm.mov_rr(Reg::R10, Reg::RDI).unwrap();
        asm.mov_rr(Reg::R11, Reg::RSI).unwrap();
        crate::emit(&mut asm, &thunk, slow).unwrap();
        asm.ret().unwrap();
        asm.bind(slow).unwrap();
        asm.mov_ri(Reg::RAX, SLOW as i64).unwrap();
        asm.ret().unwrap();
        let code = asm.finish().unwrap();
        let bytes = code.bytes();
        let len = bytes.len().div_ceil(PAGE) * PAGE;
        let mem = mmap(len, PROT_RW);
        // SAFETY: `mem` is a fresh writable mapping of at least `bytes.len()` bytes.
        unsafe { core::ptr::copy_nonoverlapping(bytes.as_ptr(), mem, bytes.len()) };
        mprotect(mem, len, PROT_RX);
        // SAFETY: the mapping now holds a complete SysV function.
        let entry = unsafe {
            core::mem::transmute::<*mut u8, extern "sysv64" fn(u64, u64, u64) -> u64>(mem)
        };
        Native { entry }
    }

    fn call(&self, a: u64, b: u64, c: u64) -> u64 {
        (self.entry)(a, b, c)
    }
}

/// A readable and writable arena of `pages` pages followed by a `PROT_NONE` page.
struct Arena {
    base: *mut u8,
    len: usize,
}

impl Arena {
    fn new(pages: usize) -> Arena {
        let base = mmap((pages + 1) * PAGE, PROT_RW);
        // SAFETY: the last page of the mapping just made.
        mprotect(unsafe { base.add(pages * PAGE) }, PAGE, PROT_NONE);
        Arena {
            base,
            len: pages * PAGE,
        }
    }

    fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: the arena's readable part.
        unsafe { core::slice::from_raw_parts_mut(self.base, self.len) }
    }

    fn addr(&self, off: usize) -> u64 {
        self.base as u64 + off as u64
    }
}

/// xorshift64*.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    /// A length biased towards the small sizes libc sees most.
    fn len(&mut self, max: usize) -> usize {
        match self.below(4) {
            0 => self.below(17),
            1 => self.below(65),
            2 => self.below(300),
            _ => self.below(max + 1),
        }
    }
}

fn fill(rng: &mut Rng, bytes: &mut [u8], alphabet: u8) {
    for byte in bytes {
        *byte = 1 + (rng.next() % u64::from(alphabet)) as u8;
    }
}

#[test]
fn copies_match_the_reference() {
    for conv in [Conv::Musl, Conv::Glibc] {
        let memcpy = Native::new(Routine::Memcpy, conv);
        let memmove = Native::new(Routine::Memmove, conv);
        let mut arena = Arena::new(4);
        let mut rng = Rng(0x1234_5678 ^ conv as u64);
        for round in 0..20_000 {
            let n = rng.len(3 * PAGE);
            let src = rng.below(arena.len - n + 1);
            let dst = rng.below(arena.len - n + 1);
            // Mostly disjoint, sometimes near the source.
            let dst = if round % 3 == 0 {
                (src as isize + rng.below(80) as isize - 40).clamp(0, (arena.len - n) as isize)
                    as usize
            } else {
                dst
            };
            fill(&mut rng, arena.bytes(), 255);
            let mut expect = arena.bytes().to_vec();
            expect.copy_within(src..src + n, dst);
            let before = arena.bytes().to_vec();
            let overlap = n != 0 && dst < src + n && src < dst + n;
            let ret = memcpy.call(arena.addr(dst), arena.addr(src), n as u64);
            if overlap {
                assert_eq!(
                    ret, SLOW,
                    "{conv:?} memcpy overlap n={n} src={src} dst={dst}"
                );
                assert_eq!(arena.bytes(), &before[..], "memcpy wrote before declining");
            } else {
                assert_eq!(ret, arena.addr(dst), "memcpy result");
                assert!(
                    arena.bytes() == &expect[..],
                    "{conv:?} memcpy n={n} src={src} dst={dst}"
                );
            }
            arena.bytes().copy_from_slice(&before);
            let ret = memmove.call(arena.addr(dst), arena.addr(src), n as u64);
            assert_eq!(ret, arena.addr(dst), "memmove result");
            assert!(
                arena.bytes() == &expect[..],
                "{conv:?} memmove n={n} src={src} dst={dst}"
            );
        }
        // Too large: declined untouched.
        assert_eq!(memcpy.call(arena.addr(0), arena.addr(8), 1 << 31), SLOW);
        // Wrapping ranges: declined.
        assert_eq!(memmove.call(u64::MAX - 8, arena.addr(0), 64), SLOW);
    }
}

#[test]
fn sets_match_the_reference() {
    let memset = Native::new(Routine::Memset, Conv::Musl);
    let mut arena = Arena::new(4);
    let mut rng = Rng(77);
    for _ in 0..20_000 {
        let n = rng.len(3 * PAGE);
        let dst = rng.below(arena.len - n + 1);
        let c = rng.next();
        fill(&mut rng, arena.bytes(), 255);
        let mut expect = arena.bytes().to_vec();
        expect[dst..dst + n].fill(c as u8);
        let ret = memset.call(arena.addr(dst), c, n as u64);
        assert_eq!(ret, arena.addr(dst));
        assert!(arena.bytes() == &expect[..], "memset n={n} dst={dst}");
    }
}

fn first_nul(bytes: &[u8], from: usize) -> usize {
    from + bytes[from..].iter().position(|&b| b == 0).unwrap()
}

#[test]
fn string_scans_match_the_reference_up_to_a_guard_page() {
    let strlen = Native::new(Routine::Strlen, Conv::Musl);
    let strchr = Native::new(Routine::Strchr, Conv::Musl);
    let strchrnul = Native::new(Routine::Strchrnul, Conv::Glibc);
    let memchr = Native::new(Routine::Memchr, Conv::Musl);
    let mut arena = Arena::new(2);
    let mut rng = Rng(99);
    for round in 0..30_000 {
        // A string that ends exactly at the guard page half the time.
        let len = rng.len(PAGE + 100);
        let start = if round % 2 == 0 {
            arena.len - len - 1
        } else {
            rng.below(arena.len - len)
        };
        fill(
            &mut rng,
            arena.bytes(),
            if round % 5 == 0 { 3 } else { 255 },
        );
        arena.bytes()[start + len] = 0;
        let bytes = arena.bytes().to_vec();
        let s = arena.addr(start);
        assert_eq!(
            strlen.call(s, 0, 0),
            (first_nul(&bytes, start) - start) as u64,
            "strlen"
        );
        let c = if rng.below(4) == 0 {
            0
        } else {
            bytes[rng.below(arena.len)] as u64 | (rng.next() << 8)
        };
        let end = first_nul(&bytes, start);
        let hit = bytes[start..=end]
            .iter()
            .position(|&b| b == c as u8)
            .map(|i| start + i);
        assert_eq!(
            strchr.call(s, c, 0),
            hit.map_or(0, |i| arena.addr(i)),
            "strchr c={c:#x}"
        );
        assert_eq!(
            strchrnul.call(s, c, 0),
            arena.addr(hit.unwrap_or(end)),
            "strchrnul c={c:#x}"
        );
        // memchr over exactly the readable bytes, or a shorter count.
        let n = if round % 3 == 0 {
            arena.len - start
        } else {
            rng.below(arena.len - start + 1)
        };
        let hit = bytes[start..start + n]
            .iter()
            .position(|&b| b == c as u8)
            .map(|i| start + i);
        assert_eq!(
            memchr.call(s, c, n as u64),
            hit.map_or(0, |i| arena.addr(i)),
            "memchr n={n}"
        );
    }
    // memchr with a count far beyond the buffer stops at the match.
    arena.bytes().fill(1);
    arena.bytes()[100] = 7;
    assert_eq!(memchr.call(arena.addr(3), 7, u64::MAX), arena.addr(100));
}

/// musl's strcmp: the byte difference as a zero-extended `int`.
fn reference_strcmp(a: &[u8], b: &[u8]) -> u64 {
    let mut i = 0;
    loop {
        let (x, y) = (a[i], b[i]);
        if x != y || x == 0 {
            return u64::from((i32::from(x) - i32::from(y)) as u32);
        }
        i += 1;
    }
}

fn reference_memcmp(a: &[u8], b: &[u8], n: usize, conv: Conv) -> u64 {
    let Some(i) = (0..n).find(|&i| a[i] != b[i]) else {
        return 0;
    };
    let diff = i32::from(a[i]) - i32::from(b[i]);
    let bytes = conv == Conv::Musl || n == 1 || (n == 3 && i == 2);
    let result = if bytes { diff } else { diff.signum() };
    u64::from(result as u32)
}

#[test]
fn comparisons_match_the_reference_up_to_a_guard_page() {
    for conv in [Conv::Musl, Conv::Glibc] {
        let strcmp = Native::new(Routine::Strcmp, Conv::Musl);
        let memcmp = Native::new(Routine::Memcmp, conv);
        let mut a_arena = Arena::new(2);
        let mut b_arena = Arena::new(2);
        let mut rng = Rng(5 ^ conv as u64);
        for round in 0..30_000 {
            let len = rng.len(PAGE + 50);
            let a_start = if round % 2 == 0 {
                a_arena.len - len - 1
            } else {
                rng.below(a_arena.len - len)
            };
            let b_start = if round % 3 == 0 {
                b_arena.len - len - 1
            } else {
                rng.below(b_arena.len - len)
            };
            fill(&mut rng, a_arena.bytes(), 255);
            let common: Vec<u8> = a_arena.bytes()[a_start..a_start + len].to_vec();
            b_arena.bytes()[b_start..b_start + len].copy_from_slice(&common);
            a_arena.bytes()[a_start + len] = 0;
            b_arena.bytes()[b_start + len] = 0;
            // Sometimes a difference, sometimes an earlier terminator on one side.
            match rng.below(4) {
                0 if len > 0 => {
                    let i = rng.below(len);
                    b_arena.bytes()[b_start + i] = rng.next() as u8;
                }
                1 if len > 0 => {
                    let i = rng.below(len);
                    a_arena.bytes()[a_start + i] = 0;
                }
                _ => {}
            }
            let a = a_arena.bytes().to_vec();
            let b = b_arena.bytes().to_vec();
            assert_eq!(
                strcmp.call(a_arena.addr(a_start), b_arena.addr(b_start), 0),
                reference_strcmp(&a[a_start..], &b[b_start..]),
                "{conv:?} strcmp len={len}"
            );
            let n = rng
                .below(len + 2)
                .min(a.len() - a_start)
                .min(b.len() - b_start);
            assert_eq!(
                memcmp.call(a_arena.addr(a_start), b_arena.addr(b_start), n as u64),
                reference_memcmp(&a[a_start..], &b[b_start..], n, conv),
                "{conv:?} memcmp n={n}"
            );
        }
        // Small glibc memcmp special cases.
        let (a, b) = (a_arena.addr(0), b_arena.addr(0));
        for (x, y, n) in [
            ([5u8, 0, 0], [9u8, 0, 0], 1),
            ([1, 2, 5], [1, 2, 9], 3),
            ([1, 3, 5], [1, 2, 9], 3),
            ([1, 2, 5], [1, 3, 9], 2),
        ] {
            a_arena.bytes()[..3].copy_from_slice(&x);
            b_arena.bytes()[..3].copy_from_slice(&y);
            assert_eq!(
                memcmp.call(a, b, n),
                reference_memcmp(&x, &y, n as usize, conv),
                "{conv:?} {x:?} {y:?} {n}"
            );
        }
    }
}
