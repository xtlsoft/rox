//! The initial guest stack must not depend on where the host's ASLR put its own stack.
//!
//! The default window `[USER_STACK_TOP - GUEST_STACK_SIZE, USER_STACK_TOP)` lies inside the
//! range the kernel randomises the host stack (and the vDSO) into, so about one launch in a
//! thousand found a host mapping there and failed to load with `MapConflict`. This test
//! occupies the window deterministically (its own process, so no other test races for it) and
//! checks that the space places the stack somewhere free instead.

use core::ffi::c_void;

use rox_mem::{AddressSpace, GUEST_STACK_SIZE, HostSpace, Memory, Perms, USER_STACK_TOP, VmaKind};

unsafe extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64)
    -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
}

const PROT_READ: i32 = 1;
const MAP_PRIVATE: i32 = 0x02;
const MAP_ANONYMOUS: i32 = 0x20;
const MAP_FIXED_NOREPLACE: i32 = 0x10_0000;

#[test]
fn a_host_mapping_in_the_default_stack_window_moves_the_stack() {
    // A single host page in the middle of the default window, like a host stack or vDSO page.
    let squat = USER_STACK_TOP - GUEST_STACK_SIZE / 2;
    // SAFETY: a fresh anonymous page at a free address (NOREPLACE never clobbers a mapping).
    let page = unsafe {
        mmap(
            squat as *mut c_void,
            4096,
            PROT_READ,
            MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE,
            -1,
            0,
        )
    };
    assert_eq!(
        page as u64, squat,
        "the test page must land in the default window"
    );

    let mut space = HostSpace::new();
    let top = space.stack_top();
    assert_ne!(
        top, USER_STACK_TOP,
        "the occupied default window must not be used"
    );
    assert!(
        top - GUEST_STACK_SIZE >= space.zone_start() && top <= space.zone_end(),
        "the stack window is inside the guest zone"
    );
    space
        .map_fixed_kind(
            top - GUEST_STACK_SIZE,
            GUEST_STACK_SIZE,
            Perms::RW,
            VmaKind::Stack,
        )
        .expect("the relocated stack window is free");
    space
        .write(top - 8, &[0x34, 0x12])
        .expect("the stack is writable");
    let mut buf = [0u8; 2];
    space.read(top - 8, &mut buf).expect("readable");
    assert_eq!(buf, [0x34, 0x12]);

    drop(space);
    // SAFETY: the page mapped above.
    unsafe {
        munmap(page, 4096);
    }

    // With the window free again the default placement is used.
    let space = HostSpace::new();
    assert_eq!(space.stack_top(), USER_STACK_TOP);
}
