//! The default identity-mapped layout ([`HostSpace::new`]): the whole 47-bit user range minus
//! rox's low window, hints honoured like Linux, top-down placement, cheap huge reservations,
//! fixed maps above the eager reservation and `MADV_DONTNEED` zeroing.
//!
//! One test in its own process: `HostSpace::new` reserves most of the address space, so it
//! must not race other spaces in the same test binary.

use core::ffi::c_void;

use rox_mem::{
    AddressSpace, CACHE_END, GUEST_RESERVE_END, HostSpace, MemErrorKind, Memory, PAGE_SIZE, Perms,
    SHADOW_BASE,
};

unsafe extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64)
    -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
}

const PROT_READ: i32 = 1;
const MAP_PRIVATE: i32 = 0x02;
const MAP_ANONYMOUS: i32 = 0x20;
const MAP_FIXED_NOREPLACE: i32 = 0x10_0000;

/// Map one host page at `addr` the way a host allocation would; true when it landed there.
fn host_page(addr: u64) -> bool {
    // SAFETY: NOREPLACE never clobbers an existing mapping.
    let page = unsafe {
        mmap(
            addr as *mut c_void,
            PAGE_SIZE as usize,
            PROT_READ,
            MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE,
            -1,
            0,
        )
    };
    page as u64 == addr
}

fn host_unmap(addr: u64) {
    // SAFETY: the page was mapped by host_page.
    unsafe {
        munmap(addr as *mut c_void, PAGE_SIZE as usize);
    }
}

#[test]
fn default_layout_covers_the_user_range() {
    let mut space = HostSpace::new();
    assert!(
        space.reserved_bytes() > 100 << 40,
        "the eager reservation spans most of [4 GiB, GUEST_RESERVE_END)"
    );

    // Top-down placement below the mmap base, each new mapping below the previous one.
    let first = space.map_anon(1 << 20, Perms::RW).unwrap();
    let second = space.map_anon(1 << 20, Perms::RW).unwrap();
    assert!(first < GUEST_RESERVE_END && first > GUEST_RESERVE_END - (1 << 40));
    assert!(second < first, "top-down: {second:#x} below {first:#x}");

    // Code-like mappings go bottom-up into the low code zone the shadow map covers.
    let lib = space
        .map_code_kind(2 << 20, Perms::RX, rox_mem::VmaKind::Anonymous)
        .unwrap();
    let lib2 = space
        .map_code_kind(PAGE_SIZE, Perms::NONE, rox_mem::VmaKind::Anonymous)
        .unwrap();
    assert!(lib + (2 << 20) <= SHADOW_BASE && lib2 < SHADOW_BASE);
    assert!(lib2 > lib, "bottom-up: {lib2:#x} above {lib:#x}");
    space.unmap(lib, 2 << 20).unwrap();
    space.unmap(lib2, PAGE_SIZE).unwrap();

    // Go's arm64 arena hints, low and high, are used exactly.
    for hint in [0x0040_0000_0000u64, 0x00c0_0000_0000, 0x7d40_0000_0000] {
        let got = space
            .map_anon_hint(Some(hint), 64 << 20, Perms::NONE)
            .unwrap();
        assert_eq!(got, hint, "hint {hint:#x}");
        space.unmap(got, 64 << 20).unwrap();
    }

    // A hint above the eager reservation is claimed from the host when it is free.
    let high_hint = 0x7e10_0000_0000;
    assert_eq!(
        space
            .map_anon_hint(Some(high_hint), 1 << 20, Perms::RW)
            .unwrap(),
        high_hint
    );
    space.write(high_hint + 8, &[1, 2, 3]).unwrap();
    space.unmap(high_hint, 1 << 20).unwrap();

    // MAP_FIXED at 0x7e00_0000_0000, unmapped and mapped again (the placeholder left behind by
    // the unmap belongs to the space, so a second NOREPLACE-style map still works).
    let fixed = 0x7e00_0000_0000;
    space.map_fixed(fixed, 1 << 20, Perms::RW).unwrap();
    space.write(fixed, &[7]).unwrap();
    space.unmap(fixed, 1 << 20).unwrap();
    space.map_fixed(fixed, PAGE_SIZE, Perms::READ).unwrap();
    let mut byte = [9u8];
    space.read(fixed, &mut byte).unwrap();
    assert_eq!(byte, [0], "a fresh mapping is zero-filled");
    space.unmap(fixed, PAGE_SIZE).unwrap();

    // rox's low window is never handed to the guest.
    assert_eq!(
        space
            .map_fixed(SHADOW_BASE, PAGE_SIZE, Perms::RW)
            .unwrap_err()
            .kind,
        MemErrorKind::MapConflict
    );
    assert_eq!(
        space
            .map_fixed(CACHE_END - PAGE_SIZE, 2 * PAGE_SIZE, Perms::RW)
            .unwrap_err()
            .kind,
        MemErrorKind::MapConflict
    );
    let hinted = space
        .map_anon_hint(Some(SHADOW_BASE), PAGE_SIZE, Perms::RW)
        .unwrap();
    assert!(
        !(SHADOW_BASE..CACHE_END).contains(&hinted),
        "a hint into the rox window falls back"
    );

    // A host mapping above the reservation is never replaced, and a refused claim gives back
    // the part it had already taken.
    let squat = 0x7e30_0000_0000;
    assert!(host_page(squat), "the host page lands at its address");
    let start = squat - 2 * PAGE_SIZE;
    assert_eq!(
        space
            .map_fixed(start, 4 * PAGE_SIZE, Perms::RW)
            .unwrap_err()
            .kind,
        MemErrorKind::MapConflict
    );
    assert!(
        host_page(start),
        "the claim of the free part was released again"
    );
    host_unmap(start);
    host_unmap(squat);

    // HotSpot: a 12 GiB PROT_NONE reservation is one VMA and costs nothing; commit pieces.
    let size = 12u64 << 30;
    let heap = space.map_anon(size, Perms::NONE).unwrap();
    space.map_fixed_replace(heap, 8 << 20, Perms::RW).unwrap();
    space
        .mprotect(heap + size - (2 << 20), 2 << 20, Perms::RW)
        .unwrap();
    space.write(heap + (8 << 20) - 1, &[5]).unwrap();
    space.write(heap + size - 1, &[6]).unwrap();
    assert_eq!(
        space.write(heap + (8 << 20), &[1]).unwrap_err().kind,
        MemErrorKind::Permission
    );

    // MADV_DONTNEED zeroes private pages and keeps the mapping.
    space.write(heap, &[0xab; 64]).unwrap();
    AddressSpace::discard(&mut space, heap, PAGE_SIZE).unwrap();
    let mut back = [0xffu8; 64];
    space.read(heap, &mut back).unwrap();
    assert_eq!(back, [0u8; 64]);
    space.write(heap, &[1]).unwrap();
    space.unmap(heap, size).unwrap();
}
