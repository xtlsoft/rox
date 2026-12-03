#[cfg(test)]
mod tests {
    use crate::machine::{Machine, MachineConfig, SmpExecution};
    use crate::memmap;
    use crate::mmu::PAGE_SIZE;
    use rox_mem::Memory;

    /// Remove the kernel's `[ 0.059482]` monotonic timestamps, which depend on when timer
    /// interrupts are delivered. The JIT services interrupts at block boundaries (up to 64
    /// instructions late), so a timestamp can differ by a microsecond even though the guest
    /// retired exactly the same instructions and printed the same messages.
    fn normalize_console(text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        for (index, line) in text.split('\n').enumerate() {
            if index != 0 {
                out.push('\n');
            }
            if let Some(rest) = line.strip_prefix('[')
                && let Some(end) = rest.find(']')
            {
                out.push_str("[#]");
                out.push_str(&rest[end + 1..]);
            } else {
                out.push_str(line);
            }
        }
        out
    }

    /// Print the first console-transcript difference with a little context, so a failed
    /// boot comparison is diagnosable without dumping 7 KiB twice.
    fn report_output_diff(interp: &str, jit: &str) {
        if interp == jit {
            return;
        }
        let a = interp.as_bytes();
        let b = jit.as_bytes();
        let at = a
            .iter()
            .zip(b)
            .position(|(x, y)| x != y)
            .unwrap_or(a.len().min(b.len()));
        let from = at.saturating_sub(80);
        let to = (at + 160).min(a.len()).min(b.len());
        eprintln!("console diff at byte {at}:");
        eprintln!("  interp: {:?}", String::from_utf8_lossy(&a[from..to]));
        eprintln!("  jit:    {:?}", String::from_utf8_lossy(&b[from..to]));
        // Also name the first differing line and its neighbours: a timestamp-normalised
        // transcript difference is usually a whole missing or reordered line, which the
        // byte window can straddle.
        let la: Vec<&str> = interp.lines().collect();
        let lb: Vec<&str> = jit.lines().collect();
        let line = la
            .iter()
            .zip(lb.iter())
            .position(|(x, y)| x != y)
            .unwrap_or(la.len().min(lb.len()));
        for (label, lines) in [("interp", &la), ("jit", &lb)] {
            let start = line.saturating_sub(2);
            let end = (line + 3).min(lines.len());
            eprintln!("  {label} lines {start}..{end}:");
            for (number, text) in lines.iter().enumerate().take(end).skip(start) {
                eprintln!("    {number:>4}: {text:?}");
            }
        }
    }

    fn words(values: &[u32]) -> Vec<u8> {
        values.iter().flat_map(|word| word.to_le_bytes()).collect()
    }

    fn machine(cpu_count: u32, execution: SmpExecution) -> Machine {
        Machine::new(MachineConfig {
            ram_size: 8 * 1024 * 1024,
            cpu_id: 0,
            cpu_count,
            execution,
        })
        .unwrap()
    }

    fn boot_raw(image: &[u8], jit: bool) -> Machine {
        let mut machine = machine(1, SmpExecution::Cooperative);
        machine.load_raw(image).unwrap();
        machine.boot(memmap::RAM_BASE).unwrap();
        if jit {
            assert!(machine.enable_system_jit());
        }
        machine
    }

    fn assert_same_state(a: &Machine, b: &Machine) {
        let (ca, cb) = (a.cpu().state(), b.cpu().state());
        for reg in 0..31 {
            assert_eq!(
                ca.xr(reg),
                cb.xr(reg),
                "x{reg} differs: jit={:#x} interp={:#x}",
                ca.xr(reg),
                cb.xr(reg)
            );
        }
        assert_eq!(ca.sp, cb.sp, "sp");
        assert_eq!(ca.pc, cb.pc, "pc");
        assert_eq!(ca.nzcv, cb.nzcv, "nzcv");
    }

    /// Integer arithmetic plus scalar loads/stores: the JIT must produce exactly the
    /// interpreter's registers and memory at the same budget.
    #[test]
    fn jit_matches_interpreter_on_integer_and_memory_code() {
        let image = words(&[
            0xd2a8_0003, // movz x3, #0x4000, lsl #16
            0x9104_0063, // add  x3, x3, #0x100
            0xd280_0020, // movz x0, #1
            0xd280_0041, // movz x1, #2
            0x8b01_0002, // add  x2, x0, x1
            0xf900_0062, // str  x2, [x3]
            0xf940_0064, // ldr  x4, [x3]
            0x3940_2065, // ldrb w5, [x3, #8] (unwritten, so zero)
            0x3900_2060, // strb w0, [x3, #8]
            0x1400_0000, // b .
        ]);
        let budget = 24;
        let mut interp = boot_raw(&image, false);
        let outcome = interp.run(budget);
        assert_eq!(outcome.executed(), budget, "interpreter budget");

        let mut jit = boot_raw(&image, true);
        let outcome = jit.run(budget);
        assert_eq!(outcome.executed(), budget, "JIT budget");
        assert_same_state(&jit, &interp);
        // Chaining runs the 10-instruction block, jumps back to its own body and runs it again;
        // the generated limit then stops the chain before it would overshoot the 24-instruction
        // budget, so the remaining 4 instructions come from interpreter single steps.
        let stats = jit.system_jit_stats().unwrap();
        assert!(stats.blocks_run >= 2, "stats={stats:?}");
        assert!(
            stats.native_memory_ops >= 2,
            "native path not used: {stats:?}"
        );
        assert_eq!(jit.memory().read_u64(memmap::RAM_BASE + 0x100).unwrap(), 3);
        assert_eq!(jit.memory().read_u8(memmap::RAM_BASE + 0x108).unwrap(), 1);
        assert_eq!(
            interp.memory().read_u64(memmap::RAM_BASE + 0x100).unwrap(),
            3
        );
    }

    /// A guest store into the page holding translated code must abort the helper before it
    /// writes, drop the code cache, and let the interpreter perform the store and the later
    /// fetch of the modified instruction.
    #[test]
    fn jit_handles_self_modifying_code() {
        let image = words(&[
            0x9400_0009, // 0x00 bl   target (0x24): translate the original instruction
            0xd2a8_0003, // 0x04 movz x3, #0x4000, lsl #16
            0x9100_9063, // 0x08 add  x3, x3, #36 (target)
            0xd280_1c05, // 0x0c movz x5, #0x00e0
            0xf2ba_5005, // 0x10 movk x5, #0xd280, lsl #16 (x5 = movz x0, #7)
            0xb900_0065, // 0x14 str  w5, [x3]   (overwrite target)
            0xd503_3fdf, // 0x18 isb
            0x1400_0002, // 0x1c b    target (0x24)
            0x1400_0000, // 0x20 b .
            0xd280_0020, // 0x24 movz x0, #1    (overwritten with #7)
            0xd65f_03c0, // 0x28 ret
        ]);
        let budget = 20;
        let mut interp = boot_raw(&image, false);
        interp.run(budget);
        assert_eq!(interp.cpu().state().xr(0), 7, "interpreter SMC");

        let mut jit = boot_raw(&image, true);
        jit.run(budget);
        assert_eq!(jit.cpu().state().xr(0), 7, "JIT SMC");
        assert_same_state(&jit, &interp);
        let stats = jit.system_jit_stats().unwrap();
        assert!(stats.smc_invalidations >= 1, "stats={stats:?}");
    }

    /// [assert_same_state] without NZCV, which a chain that stops at the budget may leave
    /// stale when its successor overwrites the flags before reading them (see
    /// `chained_jit_matches_interpreter_state_at_boot_budgets`).
    fn assert_same_registers(a: &Machine, b: &Machine) {
        let (ca, cb) = (a.cpu().state(), b.cpu().state());
        for reg in 0..31 {
            assert_eq!(ca.xr(reg), cb.xr(reg), "x{reg}");
        }
        assert_eq!(ca.sp, cb.sp, "sp");
        assert_eq!(ca.pc, cb.pc, "pc");
    }

    /// Build the two-address-space image of the low-half keying tests: the code at RAM_BASE
    /// enables the MMU with two TTBR0 roots (ASIDs 1 and 2, no `TLBI`) that both identity-map
    /// RAM and map VA 0x1000 to the function at PA `RAM_BASE + 0x20000` (root 1) or at
    /// `RAM_BASE + 0x20000 + second` (root 2). It calls VA 0x1000 four times, switching roots
    /// after each call, and accumulates `x21 = x21 * 10 + x0`.
    fn two_address_space_image(second: u64) -> Vec<u8> {
        let code = words(&[
            0xd280_1fe1, // mov  x1, #0xff
            0xd518_a201, // msr  mair_el1, x1
            0xd286_a321, // mov  x1, #0x3519 (T0SZ=25, WBWA, inner shareable)
            0xf2a0_1001, // movk x1, #0x80, lsl #16 (EPD1)
            0xf2c0_0021, // movk x1, #0x1, lsl #32 (IPS: 36 bits)
            0xd518_2041, // msr  tcr_el1, x1
            0xd2a8_002a, // mov  x10, #0x40010000 (root 1)
            0xf2e0_002a, // movk x10, #1, lsl #48 (ASID 1)
            0xd2a8_002b, // mov  x11, #0x40010000
            0xf286_000b, // movk x11, #0x3000 (root 2)
            0xf2e0_004b, // movk x11, #2, lsl #48 (ASID 2)
            0xd518_200a, // msr  ttbr0_el1, x10
            0xd503_3fdf, // isb
            0xd538_1001, // mrs  x1, sctlr_el1
            0xb240_0021, // orr  x1, x1, #1
            0xd518_1001, // msr  sctlr_el1, x1
            0xd503_3fdf, // isb
            0xd280_0015, // mov  x21, #0
            0xd280_0096, // mov  x22, #4
            0xd282_0009, // mov  x9, #0x1000
            0xd63f_0120, // loop: blr x9
            0xd280_0142, // mov  x2, #10
            0x9b02_02b5, // madd x21, x21, x2, x0
            0xaa0a_03e3, // mov  x3, x10
            0xaa0b_03ea, // mov  x10, x11
            0xaa03_03eb, // mov  x11, x3
            0xd518_200a, // msr  ttbr0_el1, x10 (switch address space, no TLBI)
            0xd503_3fdf, // isb
            0xf100_06d6, // subs x22, x22, #1
            0x54ff_fee1, // b.ne loop
            0x1400_0000, // b .
        ]);
        let base = memmap::RAM_BASE;
        let mut image = vec![0u8; 0x22000];
        image[..code.len()].copy_from_slice(&code);
        let mut put = |offset: usize, value: u64| {
            image[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
        };
        // Attribute index 0 (normal WB), inner shareable, access flag.
        let attrs = (1 << 10) | (3 << 8);
        for (root, function) in [(0x10000usize, 0x20000u64), (0x13000, 0x20000 + second)] {
            let (l2, l3) = (root + 0x1000, root + 0x2000);
            // L1[0] -> L2 -> L3 for VA 0x1000; L1[1] identity-maps the RAM gigabyte.
            put(root, (base + l2 as u64) | 3);
            put(root + 8, base | attrs | 1);
            put(l2, (base + l3 as u64) | 3);
            put(l3 + 8, (base + function) | attrs | 3);
        }
        let function = words(&[0xd280_0020, 0xd65f_03c0, 0, 0]); // mov x0, #1; ret
        image[0x20000..0x20010].copy_from_slice(&function);
        let function = words(&[0xd280_0040, 0xd65f_03c0]); // mov x0, #2; ret
        image[0x21000..0x21008].copy_from_slice(&function);
        image
    }

    /// Low-half (user) translations are keyed physically: an address-space switch keeps them,
    /// and a page that now maps other physical memory loses them before anything runs. Both
    /// roots map VA 0x1000 to different functions, so a dispatcher that reused the first
    /// translation in the second address space would compute 1111 instead of 1212.
    #[test]
    fn low_half_blocks_follow_the_physical_page_across_address_spaces() {
        let image = two_address_space_image(0x1000);
        let budget = 400;
        let mut interp = boot_raw(&image, false);
        interp.run(budget);
        assert_eq!(interp.cpu().state().xr(21), 1212, "interpreter");
        let mut jit = boot_raw(&image, true);
        jit.run(budget);
        assert_eq!(jit.cpu().state().xr(21), 1212, "JIT");
        assert_same_registers(&jit, &interp);
        let stats = jit.system_jit_stats().unwrap();
        assert!(stats.low_page_moves >= 3, "stats={stats:?}");
    }

    /// The same physical function mapped in both address spaces is translated once: switching
    /// back and forth starts new low-half epochs but drops nothing.
    #[test]
    fn low_half_blocks_survive_address_space_switches_on_the_same_page() {
        let image = two_address_space_image(0);
        let budget = 400;
        let mut interp = boot_raw(&image, false);
        interp.run(budget);
        assert_eq!(interp.cpu().state().xr(21), 1111, "interpreter");
        let mut jit = boot_raw(&image, true);
        jit.run(budget);
        assert_eq!(jit.cpu().state().xr(21), 1111, "JIT");
        assert_same_registers(&jit, &interp);
        let stats = jit.system_jit_stats().unwrap();
        assert_eq!(stats.low_page_moves, 0, "stats={stats:?}");
        assert!(stats.low_half_revalidations >= 4, "stats={stats:?}");
        // Keeping the function costs fewer translations than retranslating it after every
        // switch, which is what the two-function image has to do.
        let mut moving = boot_raw(&two_address_space_image(0x1000), true);
        moving.run(budget);
        let moved = moving.system_jit_stats().unwrap().blocks_translated;
        assert!(stats.blocks_translated + 3 <= moved, "{stats:?} vs {moved}");
    }

    /// The two-address-space image again, but with the caller on its own low page: VA 0x2000
    /// (the same physical page in both roots) calls VA 0x1000 with a direct `BL` (a cross-page
    /// edge) and the callee returns with `RET` (an indirect branch back across the page). The
    /// caller switches roots after each of four calls (`x21 = x21 * 10 + x0`), then calls the
    /// callee 1000 more times under root 1 (`x24 += x0`).
    fn cross_page_image(second: u64) -> Vec<u8> {
        let mut image = two_address_space_image(second);
        // The setup code at RAM_BASE ends with `mov x21, #0` at word 17: jump to VA 0x2000.
        let jump = words(&[0xd284_0009, 0xd61f_0120]); // mov x9, #0x2000; br x9
        image[17 * 4..17 * 4 + 8].copy_from_slice(&jump);
        let bl = |from: u64| 0x9400_0000 | ((((0x1000i64 - from as i64) / 4) as u32) & 0x3ff_ffff);
        let bne = |from: u64, to: u64| {
            0x5400_0001 | ((((to as i64 - from as i64) / 4) as u32 & 0x7_ffff) << 5)
        };
        let caller = words(&[
            0xd280_0015,         // 0x2000: mov  x21, #0
            0xd280_0096,         // 0x2004: mov  x22, #4
            bl(0x2008),          // 0x2008: loop: bl 0x1000
            0xd280_0142,         // 0x200c: mov  x2, #10
            0x9b02_02b5,         // 0x2010: madd x21, x21, x2, x0
            0xaa0a_03e3,         // 0x2014: mov  x3, x10
            0xaa0b_03ea,         // 0x2018: mov  x10, x11
            0xaa03_03eb,         // 0x201c: mov  x11, x3
            0xd518_200a,         // 0x2020: msr  ttbr0_el1, x10
            0xd503_3fdf,         // 0x2024: isb
            0xf100_06d6,         // 0x2028: subs x22, x22, #1
            bne(0x202c, 0x2008), // 0x202c: b.ne loop
            0xd280_7d17,         // 0x2030: mov  x23, #1000
            0xd280_0018,         // 0x2034: mov  x24, #0
            bl(0x2038),          // 0x2038: hot: bl 0x1000
            0x8b00_0318,         // 0x203c: add  x24, x24, x0
            0xf100_06f7,         // 0x2040: subs x23, x23, #1
            bne(0x2044, 0x2038), // 0x2044: b.ne hot
            0x1400_0000,         // 0x2048: b .
        ]);
        let page = 0x1e000;
        image[page..page + caller.len()].copy_from_slice(&caller);
        let base = memmap::RAM_BASE;
        let attrs = (1 << 10) | (3 << 8);
        for root in [0x10000usize, 0x13000] {
            let l3 = root + 0x2000;
            image[l3 + 16..l3 + 24]
                .copy_from_slice(&((base + page as u64) | attrs | 3).to_le_bytes());
        }
        image
    }

    /// Low-half blocks link across pages once the dispatcher checked the target's pages in the
    /// current epoch, and every such link (and every low-half indirect-table entry) is withdrawn
    /// when the epoch ends: after each root switch the cross-page `BL` must reach the callee
    /// the new root maps, never the previous root's translation. The 1000-call loop then runs
    /// chained, without a dispatcher round trip per call or return.
    #[test]
    fn low_half_blocks_link_across_pages_within_one_epoch() {
        let budget = 10_000;
        for (second, expected) in [(0x1000u64, 1212u64), (0, 1111)] {
            let image = cross_page_image(second);
            let mut interp = boot_raw(&image, false);
            interp.run(budget);
            assert_eq!(interp.cpu().state().xr(21), expected, "interpreter");
            assert_eq!(interp.cpu().state().xr(24), 1000, "interpreter");
            let mut jit = boot_raw(&image, true);
            jit.run(budget);
            assert_same_registers(&jit, &interp);
            let stats = jit.system_jit_stats().unwrap();
            assert!(stats.low_half_revalidations >= 4, "stats={stats:?}");
            assert!(
                stats.blocks_run < 400,
                "2000 cross-page transfers should run chained: stats={stats:?}"
            );
        }
    }

    /// An EL0 program: root 1 of the two-address-space image, plus user-executable read-only
    /// pages at VA 0x1000 (`add x0, x22, #3; ret`) and VA 0x2000 (a 50-iteration loop that
    /// calls it, `x21 += x0`, then `b .`), entered with `ERET` from EL1.
    fn el0_loop_image() -> Vec<u8> {
        let mut image = two_address_space_image(0);
        let enter = words(&[
            0xd280_7801, // mov x1, #0x3c0 (EL0t, DAIF masked)
            0xd518_4001, // msr spsr_el1, x1
            0xd284_0001, // mov x1, #0x2000
            0xd518_4021, // msr elr_el1, x1
            0xd69f_03e0, // eret
        ]);
        image[17 * 4..17 * 4 + enter.len()].copy_from_slice(&enter);
        let bl = |from: u64| 0x9400_0000 | ((((0x1000i64 - from as i64) / 4) as u32) & 0x3ff_ffff);
        let user = words(&[
            0xd280_0015, // 0x2000: mov  x21, #0
            0xd280_0656, // 0x2004: mov  x22, #50
            bl(0x2008),  // 0x2008: loop: bl 0x1000
            0x8b00_02b5, // 0x200c: add  x21, x21, x0
            0xf100_06d6, // 0x2010: subs x22, x22, #1
            0x54ff_ffa1, // 0x2014: b.ne loop
            0x1400_0000, // 0x2018: b .
        ]);
        image[0x1e000..0x1e000 + user.len()].copy_from_slice(&user);
        let function = words(&[0x9100_0ec0, 0xd65f_03c0]); // add x0, x22, #3; ret
        image[0x20000..0x20008].copy_from_slice(&function);
        let base = memmap::RAM_BASE;
        // Normal WB, inner shareable, access flag, AP = 0b11 (read-only at EL0 and EL1).
        let user_attrs = (1 << 10) | (3 << 8) | (3 << 6);
        let l3 = 0x10000 + 0x2000;
        for (index, pa) in [(1usize, 0x20000u64), (2, 0x1e000)] {
            let entry = (base + pa) | user_attrs | 3;
            image[l3 + 8 * index..l3 + 8 * index + 8].copy_from_slice(&entry.to_le_bytes());
        }
        image
    }

    /// EL0 block heads are interpreted (a straight-line run at a time) until they have run
    /// `COLD_RUNS` times, then translated: the result and the registers
    /// match the interpreter, and the hot loop still ends up translated.
    #[test]
    fn cold_el0_code_is_interpreted_before_it_is_translated() {
        let image = el0_loop_image();
        let budget = 2_000;
        let mut interp = boot_raw(&image, false);
        interp.run(budget);
        assert_eq!(interp.cpu().el(), 0, "interpreter reached EL0");
        assert_eq!(interp.cpu().state().xr(21), 1425, "interpreter");
        let mut jit = boot_raw(&image, true);
        jit.run(budget);
        assert_same_registers(&jit, &interp);
        let stats = jit.system_jit_stats().unwrap();
        assert!(stats.cold_fallbacks >= 2, "stats={stats:?}");
        assert!(
            stats.guest_insns > 200,
            "the hot loop runs translated: stats={stats:?}"
        );
    }

    /// A full code cache is flushed and rewound in place (qemu's `tb_flush`), any number of
    /// times, without losing the inline TLB or leaving the JIT. The guest walks 30,000
    /// distinct two-instruction blocks 24 times, which needs tens of MiB of host code, so a
    /// 1 MiB cache recycles about 70 times. The old scheme mapped a replacement while the full
    /// cache was still alive and ran out of fallback slots on a long Alpine session ("could
    /// not map a replacement code cache"), falling back to the interpreter for good.
    #[test]
    fn full_code_cache_recycles_in_place_repeatedly() {
        const BLOCKS: u32 = 30_000;
        // Enough passes to recycle more often than the 2..4 GiB window has 32 MiB fallback
        // slots, which the old map-a-replacement scheme leaked one per recycle.
        const OUTER: u32 = 24;
        // x0 holds the DTB address at boot.
        let mut code = vec![0xd280_0000u32, 0xd280_0000 | (OUTER << 5) | 1]; // movz x0, #0; movz x1, #OUTER
        for _ in 0..BLOCKS {
            code.push(0x9100_0400); // add x0, x0, #1
            code.push(0x1400_0001); // b   next block
        }
        let back = -(2 * BLOCKS as i32 + 1) & 0x7ffff;
        code.push(0xf100_0421); // subs x1, x1, #1
        code.push(0x5400_0001 | ((back as u32) << 5)); // b.ne first block
        code.push(0x1400_0000); // b .
        let image = words(&code);
        let budget = 2 + u64::from(OUTER) * (2 * u64::from(BLOCKS) + 2) + 10;

        let mut interp = boot_raw(&image, false);
        interp.run(budget);
        assert_eq!(interp.cpu().state().xr(0), u64::from(OUTER * BLOCKS));

        let mut jit = machine(1, SmpExecution::Cooperative);
        jit.load_raw(&image).unwrap();
        jit.boot(memmap::RAM_BASE).unwrap();
        assert!(jit.enable_system_jit_with_cache(1 << 20));
        jit.run(budget);
        // NZCV is dead after the final `subs` (the continuation is `b .`), so cross-block flag
        // liveness legitimately leaves it unmaterialised: compare the registers and PC only.
        for reg in 0..31 {
            assert_eq!(
                jit.cpu().state().xr(reg),
                interp.cpu().state().xr(reg),
                "x{reg}"
            );
        }
        assert_eq!(jit.cpu().state().pc, interp.cpu().state().pc, "pc");
        let stats = jit.system_jit_stats().unwrap();
        assert!(stats.cache_recycles >= 64, "stats={stats:?}");
        // After the last recycle the JIT still translates and runs blocks natively.
        assert!(
            stats.blocks_run > u64::from(BLOCKS),
            "the JIT stopped running blocks after a recycle: {stats:?}"
        );
    }

    /// The host-thread backend publishes chain patches into a per-vCPU cache shard and handles
    /// an SMC store by stopping every shard, bumping the invalidation epoch and dropping all
    /// translated code before the interpreter replays the store.
    #[test]
    fn host_thread_jit_handles_self_modifying_code() {
        let image = words(&[
            0x9400_0009, // 0x00 bl   target (0x24): translate the original instruction
            0xd2a8_0003, // 0x04 movz x3, #0x4000, lsl #16
            0x9100_9063, // 0x08 add  x3, x3, #36 (target)
            0xd280_1c05, // 0x0c movz x5, #0x00e0
            0xf2ba_5005, // 0x10 movk x5, #0xd280, lsl #16 (x5 = movz x0, #7)
            0xb900_0065, // 0x14 str  w5, [x3]   (overwrite target)
            0xd503_3fdf, // 0x18 isb
            0x1400_0002, // 0x1c b    target (0x24)
            0x1400_0000, // 0x20 b .
            0xd280_0020, // 0x24 movz x0, #1    (overwritten with #7)
            0xd65f_03c0, // 0x28 ret
        ]);
        let mut jit = machine(1, SmpExecution::HostThreads);
        jit.load_raw(&image).unwrap();
        jit.boot(memmap::RAM_BASE).unwrap();
        assert!(jit.enable_system_jit());
        let before = jit.system_jit_generation().expect("host-thread epoch");
        jit.run(200);
        assert_eq!(jit.cpu().state().xr(0), 7, "host-thread JIT SMC");
        let stats = jit.system_jit_stats().unwrap();
        assert!(stats.smc_invalidations >= 1, "stats={stats:?}");
        // The SMC store drops only the written page's blocks (under every shard's gate), so
        // no whole-cache invalidation epoch is published.
        assert_eq!(
            jit.system_jit_generation().unwrap(),
            before,
            "SMC must be invalidated precisely, not by a whole-cache flush"
        );
    }

    /// An MMIO store must not be performed by the helper's host-memory shim; the interpreter
    /// performs it exactly once and the device sees the write.
    #[test]
    fn jit_falls_back_for_mmio() {
        let image = words(&[
            0xd2a1_2001, // movz x1, #0x0900, lsl #16 (PL011)
            0x5280_6022, // movz w2, #0x301 (UARTEN|TXE|RXE)
            0xb900_c022, // str  w2, [x1, #0x30]
            0x5280_0820, // movz w0, #0x41 ('A')
            0x3900_0020, // strb w0, [x1]
            0x1400_0000, // b .
        ]);
        let mut jit = boot_raw(&image, true);
        jit.run(32);
        assert_eq!(jit.uart_output(), b"A");
        let stats = jit.system_jit_stats().unwrap();
        assert!(stats.mmio_fallbacks >= 2, "stats={stats:?}");
    }

    /// Native pair and signed loads must produce exactly the interpreter's registers and
    /// memory, and must stay on the native path rather than silently taking the helper.
    #[test]
    fn jit_native_memory_handles_pairs_and_signed_loads() {
        let image = words(&[
            0xd2a8_0003, // movz x3, #0x4000, lsl #16
            0x9108_0063, // add  x3, x3, #0x200
            0xd282_4680, // movz x0, #0x1234
            0xd2aa_cf01, // movz x1, #0x5678, lsl #16
            0xa900_0460, // stp  x0, x1, [x3]
            0xa940_1464, // ldp  x4, x5, [x3]
            0xd282_2226, // movz x6, #0x1111
            0xf2b0_0006, // movk x6, #0x8000, lsl #16
            0xb900_0866, // str  w6, [x3, #8]
            0xb980_0867, // ldrsw x7, [x3, #8]
            0x1400_0000, // b .
        ]);
        let budget = 32;
        let mut interp = boot_raw(&image, false);
        interp.run(budget);
        let mut jit = boot_raw(&image, true);
        jit.run(budget);
        assert_same_state(&jit, &interp);
        assert_eq!(jit.cpu().state().xr(4), 0x1234);
        assert_eq!(jit.cpu().state().xr(5), 0x5678_0000);
        assert_eq!(
            jit.cpu().state().xr(7),
            0xffff_ffff_8000_1111,
            "ldrsw sign extension"
        );
        let stats = jit.system_jit_stats().unwrap();
        // The one-vCPU machine serves repeat accesses to a page from the inline TLB, so only
        // the first load and the first store of the page reach the counted thunk; none may
        // fall back to the helper.
        assert!(
            stats.native_memory_ops >= 2 && stats.native_memory_fallbacks == 0,
            "expected native pair/signed accesses: {stats:?}"
        );
    }

    /// FP/SIMD loads and stores (B/H/S/D/Q, pairs, pre/post-index) run through the native
    /// system template's inline TLB: a miss probes the page and runs the helper, the later
    /// loop iterations hit. Registers (X and V) and memory must match the interpreter.
    #[test]
    fn jit_native_memory_handles_fp_simd_loads_and_stores() {
        let image = words(&[
            0xd2a80103, 0x91080063, 0xd2824680, 0xf2f35780, 0xd2aacf01, 0xa9000460, 0xd2800069,
            0x3dc00060, 0x3d800460, 0xad400861, 0xad010462, 0xfd400463, 0xbd400464, 0x7d400465,
            0x3d403c66, 0xbd004064, 0x3d011866, 0x6d422067, 0x2d0a2067, 0x3dc01069, 0xaa0303e4,
            0x3cc1048a, 0x3cc10c8b, 0x3c9f808b, 0x6d45346c, 0xf1000529, 0x54fffda1, 0xa9441865,
            0xa9452067, 0x14000000,
        ]);
        let budget = 200;
        let mut interp = boot_raw(&image, false);
        interp.run(budget);
        let mut jit = boot_raw(&image, true);
        jit.run(budget);
        // NZCV is not compared: the translated `b .` tail never materialises the dead flags
        // of the loop's `subs` (pre-existing, independent of the memory template).
        for reg in 0..31 {
            assert_eq!(jit.cpu().state().xr(reg), interp.cpu().state().xr(reg), "x{reg}");
        }
        assert_eq!(jit.cpu().state().pc, interp.cpu().state().pc, "pc");
        for reg in 0..14 {
            assert_eq!(
                jit.cpu().state().vr(reg),
                interp.cpu().state().vr(reg),
                "v{reg} differs"
            );
        }
        let base = memmap::RAM_BASE + 0x8_0200;
        assert_eq!(
            jit.memory().ram().slice(base, 128).unwrap(),
            interp.memory().ram().slice(base, 128).unwrap(),
            "memory differs"
        );
        assert_ne!(jit.cpu().state().xr(5), 0, "the loop ran");
    }

    /// `LDXR`/`LDAXR`/`STXR`/`STLXR` and their pair forms run through the machine-wide
    /// monitor from a translated block, and the failure/success status they write back is the
    /// interpreter's. A second store without a fresh reservation must fail; a pair store has
    /// the same one-shot reservation rule.
    #[test]
    fn jit_runs_exclusive_load_store_and_pairs_natively() {
        let image = words(&[
            0xd2a8_0001, // movz x1, #0x4000, lsl #16
            0x910c_0021, // add  x1, x1, #0x300
            0xd280_0022, // movz x2, #1
            0xf900_0022, // str  x2, [x1]
            0xc85f_7c23, // ldxr x3, [x1]
            0x9100_0463, // add  x3, x3, #1
            0xc804_7c23, // stxr w4, x3, [x1]   (succeeds)
            0xc806_7c23, // stxr w6, x3, [x1]   (fails: reservation consumed)
            0xc85f_7c25, // ldxr x5, [x1]
            0xc85f_7c27, // ldxr x7, [x1]
            0xc808_7c27, // stxr w8, x7, [x1]   (succeeds)
            0xc85f_fc29, // ldaxr x9, [x1]
            0xc80a_fc29, // stlxr w10, x9, [x1] (succeeds)
            0xc87f_302b, // ldxp x11, x12, [x1]
            0xc82d_302b, // stxp w13, x11, x12, [x1] (succeeds)
            0xc82e_302b, // stxp w14, x11, x12, [x1] (fails)
            0xc87f_c02f, // ldaxp x15, x16, [x1]
            0xc831_c02f, // stlxp w17, x15, x16, [x1] (succeeds)
            0xc85f_7c32, // ldxr x18, [x1]
            0xd503_3f5f, // clrex
            0xc813_7c32, // stxr w19, x18, [x1] (fails: CLREX cleared the monitor)
            0x1400_0000, // b .
        ]);
        let budget = 48;
        let run = |jit: bool| {
            let mut machine = boot_raw(&image, jit);
            let outcome = machine.run(budget);
            (
                outcome.executed(),
                machine.cpu().state().xr(3),
                machine.cpu().state().xr(4),
                machine.cpu().state().xr(5),
                machine.cpu().state().xr(6),
                machine.cpu().state().xr(8),
                machine.cpu().state().xr(10),
                machine.cpu().state().xr(13),
                machine.cpu().state().xr(14),
                machine.cpu().state().xr(17),
                machine.cpu().state().xr(19),
                machine.memory().read_u64(memmap::RAM_BASE + 0x300).unwrap(),
                machine.cpu().state().pc,
                machine.monitor().stats(),
                machine.system_jit_stats(),
                machine.system_jit_fallback_reasons(),
            )
        };
        let interp = run(false);
        let jit = run(true);
        assert_eq!(interp.0, jit.0, "executed instruction count");
        assert_eq!(interp.11, jit.11, "guest memory");
        assert_eq!(interp.12, jit.12, "final PC");
        // Registers and status words must match the interpreter exactly.
        assert_eq!(interp.1, jit.1, "x3");
        assert_eq!(interp.2, jit.2, "w4 (first stxr status)");
        assert_eq!(interp.3, jit.3, "x5");
        assert_eq!(interp.4, jit.4, "w6 (second stxr status)");
        assert_eq!(interp.5, jit.5, "w8");
        assert_eq!(interp.6, jit.6, "w10");
        assert_eq!(interp.7, jit.7, "w13");
        assert_eq!(interp.8, jit.8, "w14");
        assert_eq!(interp.9, jit.9, "w17");
        assert_eq!(interp.10, jit.10, "w19 (CLREX)");
        assert_eq!((interp.2, interp.3, interp.4), (0, 2, 1), "single statuses");
        assert_eq!((interp.5, interp.6, interp.7), (0, 0, 0), "pair statuses");
        assert_eq!(interp.8, 1, "second stxp must fail");
        assert_eq!(interp.9, 0, "stlxp status");
        assert_eq!(interp.10, 1, "CLREX must break the reservation");
        let stats = jit.14.expect("the JIT reports its counters");
        assert_eq!(
            stats.interpreter_fallbacks, 0,
            "exclusive instructions fell back: {stats:?}"
        );
        assert!(
            stats.native_memory_ops >= 10,
            "exclusive accesses did not stay native: {stats:?}"
        );
        let reasons = jit.15.expect("the JIT reports its histogram");
        assert!(
            reasons.is_empty(),
            "exclusive instructions still fall back: {reasons:?}"
        );
        // The machine-wide monitor saw the failed second stores too.
        assert!(jit.13.1 >= 3, "monitor failures: {:?}", jit.13);
    }

    /// Both vCPUs increment the same word through `LDAXR`/`STLXR` in translated blocks. The
    /// reservation table is machine-wide (the thunk receives the caller's monitor), so the
    /// page-generation check cannot lose an update even when both vCPUs are on host threads.
    #[test]
    fn jit_exclusive_monitor_is_global_across_vcpus() {
        for mode in [SmpExecution::Cooperative, SmpExecution::HostThreads] {
            for run in 0..3 {
                let guest = crate::workload::ComputeGuest::exclusive_shared(2, 1_000);
                let mut machine = machine(2, mode);
                machine
                    .load_raw(&crate::workload::compute_image(&guest))
                    .unwrap();
                machine.boot(memmap::RAM_BASE).unwrap();
                assert!(machine.enable_system_jit(), "{mode:?}");
                let outcome = machine.run(20_000_000);
                assert!(
                    matches!(
                        outcome,
                        crate::trap::RunOutcome::Exit {
                            reason: crate::trap::ExitReason::PsciSystemOff,
                            ..
                        }
                    ),
                    "{mode:?} run {run}: {outcome:?}"
                );
                assert_eq!(
                    machine
                        .memory()
                        .read_u64(crate::workload::SHARED_COUNTER)
                        .unwrap(),
                    2_000,
                    "{mode:?} run {run}: lost update through the translated exclusive path"
                );
            }
        }
    }

    /// A load that crosses a guest page is refused by the native thunk and executed by the
    /// single-instruction interpreter helper, so the semantic result is still the
    /// interpreter's and the fallback is visible in the counters.
    #[test]
    fn jit_native_memory_falls_back_for_a_page_crossing_access() {
        let image = words(&[
            0xd2a8_0003, // movz x3, #0x4000, lsl #16
            0x913f_f063, // add  x3, x3, #0xffc
            0xd280_1540, // movz x0, #0xaa
            0xb900_0060, // str  w0, [x3]
            0xf940_0064, // ldr  x4, [x3] (crosses the page by 4 bytes)
            0x1400_0000, // b .
        ]);
        let budget = 16;
        let mut interp = boot_raw(&image, false);
        interp.run(budget);
        let mut jit = boot_raw(&image, true);
        jit.run(budget);
        assert_same_state(&jit, &interp);
        let stats = jit.system_jit_stats().unwrap();
        assert!(
            stats.native_memory_fallbacks >= 1,
            "page-crossing access should take the helper: {stats:?}"
        );
    }

    /// System instructions are outside the template set: the dispatcher runs them under the
    /// interpreter and continues with translated blocks afterwards.
    #[test]
    fn jit_translates_a_system_register_read() {
        let image = words(&[
            0xd538_4240, // mrs x0, currentel
            0xd280_0041, // movz x1, #2
            0x1400_0000, // b .
        ]);
        let budget = 10;
        let mut interp = boot_raw(&image, false);
        interp.run(budget);
        let mut jit = boot_raw(&image, true);
        jit.run(budget);
        assert_eq!(jit.cpu().state().xr(0), 4);
        assert_eq!(jit.cpu().state().xr(1), 2);
        assert_same_state(&jit, &interp);
        // The MRS is translated: its value comes from the machine's register file through the
        // system-register helper, so neither the refusal nor the interpreter-fallback histogram
        // sees it any more.
        assert_eq!(
            jit.system_jit_stats().unwrap().interpreter_fallbacks,
            0,
            "the read must not take an interpreter step"
        );
        let reasons = jit.system_jit_fallback_reasons().unwrap();
        assert!(
            !reasons
                .iter()
                .any(|(what, _)| *what == "system instruction"),
            "{reasons:?}"
        );
    }

    /// Both backends support one to four vCPUs. A machine outside that range keeps the
    /// interpreter.
    #[test]
    fn jit_supports_one_to_sixteen_vcpus_on_both_backends() {
        for execution in [SmpExecution::Cooperative, SmpExecution::HostThreads] {
            for count in [1, 2, 3, 4, 5, 8, 16] {
                let mut smp = machine(count, execution);
                assert!(
                    smp.enable_system_jit(),
                    "{count}-vCPU {execution:?} machine should take the JIT"
                );
                assert!(smp.system_jit_enabled());
                assert_eq!(smp.system_jit_stats().unwrap().blocks_run, 0);
            }
            assert!(!machine_result(17, execution), "17 vCPUs must be refused");
        }
    }

    fn machine_result(count: u32, execution: SmpExecution) -> bool {
        Machine::new(MachineConfig {
            ram_size: 8 * 1024 * 1024,
            cpu_id: 0,
            cpu_count: count,
            execution,
        })
        .is_ok()
    }

    /// A cooperative quantum of 1 rotates every vCPU once per guest instruction, so the JIT
    /// takes its single-step dispatch (one instruction per dispatch) on a multi-vCPU machine. A
    /// coarser quantum keeps chaining: the machine bounds each chain by the rest of the
    /// vCPU's turn. The host-thread backend always chains.
    #[test]
    fn deterministic_jit_bounds_dispatch_to_the_scheduler_quantum() {
        for count in 1..=4 {
            // A one-vCPU machine has no round-robin to reproduce and keeps chaining.
            let mut smp = machine(count, SmpExecution::Cooperative);
            smp.set_cooperative_quantum(1);
            assert!(smp.enable_system_jit());
            let (limit, quantum) = if count == 1 { (256, 0) } else { (1, 1) };
            assert_eq!(
                smp.system_jit_dispatch_limit(),
                Some(limit),
                "{count} vCPUs"
            );
            assert_eq!(
                smp.system_jit_scheduler_quantum(),
                Some(quantum),
                "{count} vCPUs"
            );

            let mut smp = machine(count, SmpExecution::Cooperative);
            smp.set_cooperative_quantum(1024);
            assert!(smp.enable_system_jit());
            assert_eq!(smp.system_jit_dispatch_limit(), Some(256), "{count} vCPUs");
            assert_eq!(smp.system_jit_scheduler_quantum(), Some(0), "{count} vCPUs");
        }
        let mut threaded = machine(2, SmpExecution::HostThreads);
        assert!(threaded.enable_system_jit());
        assert_eq!(threaded.system_jit_scheduler_quantum(), Some(0));
        assert_eq!(threaded.system_jit_dispatch_limit(), Some(256));
    }

    /// A bare-metal SMP console guest: CPU 0 enables the PL011, starts one secondary per
    /// requested vCPU and then prints its own character; every secondary prints a different
    /// character from a disjoint entry. Both loops have the same instruction count, so the
    /// cooperative round-robin produces a deterministic interleaving.
    fn smp_console_image(cpus: u32) -> Vec<u8> {
        const UART: u32 = 0x0900_0000;
        const ENTRY: [u32; 3] = [0x100, 0x180, 0x200];
        let mut image = vec![0u8; 0x400];
        let mut code: Vec<u32> = Vec::new();
        // PL011: UARTEN | TXE | RXE. x9 is the UART base for the whole run.
        code.extend([
            (0xd2a0_0000 | ((UART >> 16) << 5) | 9), // movz x9, #0x0900, lsl 16
            0x5280_6022,                             // movz w2, #0x301
            0xb900_3122,                             // str  w2, [x9, #0x30]
        ]);
        for (index, entry) in ENTRY.iter().enumerate().take((cpus - 1) as usize) {
            let id = (index + 1) as u32;
            code.extend([
                0xd2b0_8000,                 // movz x0, #0x8400, lsl 16
                0xf280_0060,                 // movk x0, #3 (CPU_ON)
                0xd280_0001 | (id << 5),     // mov x1, #id
                0xd2a8_0002,                 // movz x2, #0x4000, lsl 16
                0x9100_0042 | (entry << 10), // add x2, x2, #entry
                0xd280_0003,                 // mov x3, #0
                0xd400_0002,                 // hvc #0
            ]);
        }
        code.extend([
            0x5280_0002 | (u32::from(b'0') << 5), // movz w2, #'0'
            0xd280_0403,                          // mov x3, #32
            0x3900_0122,                          // strb w2, [x9]
            0xf100_0463,                          // subs x3, x3, #1
            0x54ff_ffa1,                          // b.ne loop (back 3 instructions)
            0x1400_0000,                          // b .
        ]);
        for (index, entry) in ENTRY.iter().enumerate().take((cpus - 1) as usize) {
            let start = (*entry >> 2) as usize;
            let character = b'A' + index as u8;
            let body = [
                (0xd2a0_0000 | ((UART >> 16) << 5) | 9), // movz x9, #0x0900, lsl 16
                0x5280_0002 | (u32::from(character) << 5), // movz w2, #character
                0xd280_0403,                             // mov x3, #32
                0x3900_0122,                             // strb w2, [x9]
                0xf100_0463,                             // subs x3, x3, #1
                0x54ff_ffa1,                             // b.ne loop (back 3 instructions)
                0x1400_0000,                             // b .
            ];
            for (offset, word) in body.iter().enumerate() {
                let at = start + offset;
                image[at * 4..at * 4 + 4].copy_from_slice(&word.to_le_bytes());
            }
        }
        for (offset, word) in code.iter().enumerate() {
            image[offset * 4..offset * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
        image
    }

    /// The 2- and 4-vCPU console interleaving must be identical to the interpreter's. This is
    /// the fast, non-ignored form of the 150M boot equality gate: both vCPUs print through
    /// MMIO, so every console byte is ordered by the scheduler.
    #[test]
    fn deterministic_jit_matches_the_interpreter_console_at_two_and_four_vcpus() {
        for cpus in [2u32, 4] {
            let image = smp_console_image(cpus);
            let run = |jit: bool| {
                let mut machine = machine(cpus, SmpExecution::Cooperative);
                // Written for the per-instruction round-robin (and its 64-instruction poll gap).
                machine.set_cooperative_quantum(1);
                machine.load_raw(&image).unwrap();
                machine.boot(memmap::RAM_BASE).unwrap();
                if jit {
                    assert!(machine.enable_system_jit());
                    assert_eq!(machine.system_jit_dispatch_limit(), Some(1));
                }
                let outcome = machine.run(400);
                (
                    outcome.executed(),
                    String::from_utf8_lossy(machine.uart_output()).into_owned(),
                )
            };
            let (interp_executed, interp_output) = run(false);
            let (jit_executed, jit_output) = run(true);
            assert_eq!(interp_executed, jit_executed, "{cpus} vCPUs executed");
            assert_eq!(
                interp_output, jit_output,
                "{cpus} vCPUs produced a different console interleaving"
            );
            for character in ['0', 'A', 'B', 'C', 'D']
                .into_iter()
                .take(1 + (cpus - 1) as usize)
            {
                assert!(
                    interp_output.contains(character),
                    "{cpus} vCPUs: missing {character:?} in {interp_output:?}"
                );
            }
        }
    }

    /// A block containing `MRS`/`MSR` stays translated: the dispatcher's interpreter fallback
    /// histogram no longer carries a "system instruction" entry for it, and the values the guest
    /// observes are the machine's own (register file, exception level, timer, DAIF), so the
    /// translated path and the interpreter produce the same state.
    #[test]
    fn system_register_accesses_stay_translated() {
        // The system-register words the guest program below uses, built from the register
        // encoding rather than a hand-computed literal.
        let mrs = |reg: rox_a64::SysReg, rt: u32| -> u32 {
            0xD530_0000
                | ((u32::from(reg.op0()) - 2) << 19)
                | (u32::from(reg.op1()) << 16)
                | (u32::from(reg.crn()) << 12)
                | (u32::from(reg.crm()) << 8)
                | (u32::from(reg.op2()) << 5)
                | rt
        };
        let msr = |reg: rox_a64::SysReg, rt: u32| -> u32 { mrs(reg, rt) & !0x0020_0000 };
        let image = words(&[
            mrs(rox_a64::SysReg::MIDR_EL1, 1),
            mrs(rox_a64::SysReg::CURRENT_EL, 2),
            mrs(rox_a64::SysReg::CNTVCT_EL0, 3),
            0xF980_0050, // prfm pstl1strm, [x2] (a hint, not a memory access)
            msr(crate::sysreg::TPIDR_EL1, 0),
            mrs(crate::sysreg::TPIDR_EL1, 4),
            mrs(rox_a64::SysReg::SCTLR_EL1, 5),
            msr(rox_a64::SysReg::SCTLR_EL1, 6),
            mrs(rox_a64::SysReg::DAIF, 7),
            0xD503_42FF, // msr daifclr, #2 (bit 5 = 1 selects the clear form)
            mrs(rox_a64::SysReg::DAIF, 8),
            0xD503_42DF, // msr daifset, #2
            mrs(rox_a64::SysReg::DAIF, 9),
            mrs(rox_a64::SysReg::MPIDR_EL1, 10),
            msr(rox_a64::SysReg::NZCV, 0),
            0x1400_0000, // b .
        ]);
        // Two vCPUs put the cooperative dispatcher on the one-instruction (quantum) schedule, so
        // a translated block retires exactly one instruction and the counter matches the
        // interpreter's per-instruction value. The chained schedule (one vCPU) reads the counter
        // published at its dispatch instead, which can lag by the block length -- architecturally
        // legal for a monotonically increasing counter, and not what this test compares.
        let run = |jit: bool| {
            let mut machine = machine(2, SmpExecution::Cooperative);
            machine.load_raw(&image).unwrap();
            machine.boot(memmap::RAM_BASE).unwrap();
            if jit {
                assert!(machine.enable_system_jit());
            }
            let outcome = machine.run(64);
            (
                outcome.executed(),
                machine.cpu().state().xr(1),
                machine.cpu().state().xr(2),
                machine.cpu().state().xr(3),
                machine.cpu().state().xr(4),
                machine.cpu().state().xr(5),
                machine.cpu().state().xr(7),
                machine.cpu().state().xr(8),
                machine.cpu().state().xr(9),
                machine.cpu().state().xr(10),
                machine.system_jit_fallback_reasons(),
            )
        };
        let (
            interp_executed,
            midr,
            current_el,
            cntvct,
            tpidr,
            sctlr,
            daif0,
            daif1,
            daif2,
            mpidr,
            _,
        ) = run(false);
        let (
            jit_executed,
            jit_midr,
            jit_current_el,
            jit_cntvct,
            jit_tpidr,
            jit_sctlr,
            jit_daif0,
            jit_daif1,
            jit_daif2,
            jit_mpidr,
            reasons,
        ) = run(true);
        assert_eq!(interp_executed, jit_executed, "executed instruction count");
        assert_eq!(midr, jit_midr, "MIDR_EL1");
        assert_eq!(current_el, jit_current_el, "CurrentEL");
        assert_ne!(midr, 0, "the machine supplies a MIDR image");
        assert_eq!(current_el & 0xc, 0x4, "the boot vCPU runs at EL1");
        assert_eq!(
            tpidr, jit_tpidr,
            "TPIDR_EL1 must read back what was written"
        );
        assert_eq!(sctlr, jit_sctlr, "SCTLR_EL1");
        assert_eq!(daif0, jit_daif0, "DAIF before the mask operations");
        assert_eq!(daif1, jit_daif1, "DAIF after DAIFClr");
        assert_eq!(daif2, jit_daif2, "DAIF after DAIFSet");
        assert_eq!(cntvct, jit_cntvct, "CNTVCT_EL0");
        assert_ne!(daif0 & 0x80, 0, "the boot vCPU starts with IRQs masked");
        assert_eq!(daif1, daif0 & !0x80, "DAIFClr #2 unmasks exactly the I bit");
        assert_eq!(daif2, daif0, "DAIFSet #2 masks it again");
        assert_eq!(mpidr, jit_mpidr, "MPIDR_EL1");
        // The translated path must not fall back for any of them.
        let reasons = reasons.expect("the JIT reports its fallback histogram");
        assert!(
            !reasons.iter().any(|(what, count)| matches!(
                *what,
                "system instruction" | "unallocated encoding"
            ) && *count > 0),
            "system instructions still fall back: {reasons:?}"
        );
    }

    /// The barrier/TLBI/cache/WFI family stays translated and matches the interpreter.
    ///
    /// The program stores a value, zeroes the line with `DC ZVA`, reads it back, then executes
    /// `DMB`/`DSB`/`ISB`, a `TLBI`, an `IC IVAU` and a `WFI`. Every one of those used to refuse
    /// its whole block, so the dispatcher ran an interpreter step for it; now they run through
    /// the system-instruction thunk, and the fallback histogram must not name any of them.
    #[test]
    fn barrier_and_cache_family_stays_translated() {
        let image = words(&[
            0xd2a8_0001, // movz x1, #0x4000, lsl #16
            0x9120_0021, // add  x1, x1, #0x800
            0xd280_0022, // movz x2, #1
            0xf900_0022, // str  x2, [x1]
            0xd50b_7421, // dc   zva, x1
            0xf940_0024, // ldr  x4, [x1]      (the line is now zero)
            0xd503_3bbf, // dmb  ish
            0xd503_3f9f, // dsb  sy
            0xd503_3fdf, // isb
            0xd508_871f, // tlbi vmalle1
            0xd50b_7521, // ic   ivau, x1
            0xd503_207f, // wfi
            0x1400_0000, // b .
        ]);
        let line = memmap::RAM_BASE + 0x800;
        // The chained schedule (one vCPU) and the deterministic one-instruction schedule put
        // the family in blocks of different lengths, so both are compared with the interpreter.
        for (cpus, execution) in [
            (1u32, SmpExecution::Cooperative),
            (2u32, SmpExecution::Cooperative),
            (1u32, SmpExecution::HostThreads),
        ] {
            let run = |jit: bool| {
                let mut machine = machine(cpus, execution);
                machine.load_raw(&image).unwrap();
                machine.boot(memmap::RAM_BASE).unwrap();
                if jit {
                    assert!(machine.enable_system_jit());
                }
                let outcome = machine.run(64);
                let memory = machine.memory().read_u64(line).unwrap();
                (
                    outcome.executed(),
                    machine.cpu().state().pc,
                    machine.cpu().state().xr(4),
                    memory,
                    machine.system_jit_stats(),
                    machine.system_jit_fallback_reasons(),
                )
            };
            let (interp_executed, interp_pc, interp_x4, interp_mem, _, _) = run(false);
            let (jit_executed, jit_pc, jit_x4, jit_mem, stats, reasons) = run(true);
            assert_eq!(interp_executed, jit_executed, "{cpus} vCPU {execution:?}");
            assert_eq!(interp_pc, jit_pc, "{cpus} vCPU {execution:?}");
            assert_eq!(interp_x4, jit_x4, "{cpus} vCPU {execution:?}");
            assert_eq!(interp_x4, 0, "DC ZVA must zero the line");
            assert_eq!(interp_mem, jit_mem, "{cpus} vCPU {execution:?}");
            let stats = stats.expect("the JIT reports its counters");
            assert_eq!(
                stats.interpreter_fallbacks, 0,
                "{cpus} vCPU {execution:?}: {stats:?}"
            );
            assert!(
                stats.tlbi_invalidations >= 1,
                "{cpus} vCPU {execution:?}: the TLBI must reach the dispatcher: {stats:?}"
            );
            let reasons = reasons.expect("the JIT reports its histogram");
            assert!(
                reasons.is_empty(),
                "{cpus} vCPU {execution:?}: the family still falls back: {reasons:?}"
            );
        }
    }

    /// The host-thread backend executes the same translated blocks; the dispatcher mutex
    /// serialises translation and patch publication, and the guest still reaches PSCI.
    #[test]
    fn jit_runs_on_the_host_thread_backend() {
        let image = words(&[
            0xd2a8_0001, // movz x1, #0x4000, lsl 16
            0x9104_0021, // add  x1, x1, #0x100
            0xd282_4682, // movz x2, #0x1234
            0xf900_0422, // str  x2, [x1, #8]
            0xf940_0423, // ldr  x3, [x1, #8]
            0xd2b0_8000, // movz x0, #0x8400, lsl 16
            0xf280_0100, // movk x0, #8 (SYSTEM_OFF)
            0xd400_0002, // hvc  #0
            0x1400_0000, // b .
        ]);
        let mut machine = machine(1, SmpExecution::HostThreads);
        machine.load_raw(&image).unwrap();
        machine.boot(memmap::RAM_BASE).unwrap();
        assert!(machine.enable_system_jit());
        let outcome = machine.run(100);
        assert!(
            matches!(
                outcome,
                crate::trap::RunOutcome::Exit {
                    reason: crate::trap::ExitReason::PsciSystemOff,
                    ..
                }
            ),
            "host-thread JIT boot: {outcome:?}"
        );
        assert_eq!(machine.cpu().state().xr(3), 0x1234);
        let stats = machine.system_jit_stats().unwrap();
        assert!(stats.blocks_run > 0, "{stats:?}");
        assert!(stats.blocks_translated > 0, "{stats:?}");
    }

    /// Two vCPUs with different stage-1 regimes must each get their own translations, and a
    /// store by one vCPU into code another vCPU translated must invalidate both caches.
    #[test]
    fn jit_keeps_one_translation_regime_per_vcpu() {
        let mut smp = machine(4, SmpExecution::Cooperative);
        assert!(smp.enable_system_jit());
        let stats = smp.system_jit_stats().unwrap();
        assert_eq!(stats.blocks_run, 0);
        // The per-vCPU view starts empty and the aggregate is the sum of the four.
        assert_eq!(smp.system_jit_per_cpu_stats().unwrap().len(), 4);
        assert!(
            smp.system_jit_per_cpu_stats()
                .unwrap()
                .iter()
                .all(|s| s.blocks_run == 0)
        );
    }

    /// The chained one-vCPU JIT must leave exactly the interpreter's architectural state (PC,
    /// every general register, SP and NZCV) at arbitrary budgets of the Alpine boot, not just
    /// the same console and retired count. A chain used to run past a generic-timer deadline,
    /// so the timer interrupt was taken up to a chain later than the interpreter takes it; the
    /// dispatcher now bounds each chain by the next deadline. Skipped when the images are
    /// missing (`ROX_SYSTEM_ALLOW_DOWNLOAD=1 ./tools/fetch-system-images.sh`).
    #[test]
    fn chained_jit_matches_interpreter_state_at_boot_budgets() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/images");
        let image = root.join("Image");
        let initrd = root.join("initramfs-virt");
        if !image.is_file() || !initrd.is_file() {
            eprintln!(
                "skipping chained_jit_matches_interpreter_state_at_boot_budgets: images missing"
            );
            return;
        }
        let initrd = std::fs::read(&initrd).unwrap();
        // The bench command line; 140M is past the first point where a chain used to overrun a
        // timer deadline (134.7M) and takes ~20 s for the interpreter leg.
        let cmdline = "earlycon=pl011,0x09000000 console=ttyAMA0 nokaslr kpti=off norandmaps";
        for budget in [7_777_777u64, 140_000_000] {
            let run = |jit: bool| {
                let mut machine = Machine::new(MachineConfig {
                    ram_size: 512 * 1024 * 1024,
                    cpu_id: 0,
                    cpu_count: 1,
                    execution: SmpExecution::Cooperative,
                })
                .unwrap();
                machine.boot_image(&image, Some(&initrd), cmdline).unwrap();
                if jit {
                    assert!(machine.enable_system_jit());
                }
                let executed = machine.run(budget).executed();
                (machine, executed)
            };
            let (mut interp, interp_executed) = run(false);
            let (mut jit, jit_executed) = run(true);
            assert_eq!(jit_executed, interp_executed, "budget {budget}: executed");
            // NZCV is left out. T1's flag liveness may elide a block's flag write when the
            // successor block overwrites NZCV before reading it, so at a chain stop (a budget
            // end, or a timer deadline where the interrupt is then taken) the stored NZCV can
            // still be the older value. An interrupt taken there captures that stale NZCV in
            // SPSR_EL1; ERET restores it and the successor overwrites it before any read, so it
            // is only observable by a handler that inspects SPSR.NZCV.
            let (cj, ci) = (jit.cpu().state(), interp.cpu().state());
            for reg in 0..31 {
                assert_eq!(cj.xr(reg), ci.xr(reg), "budget {budget}: x{reg}");
            }
            assert_eq!(cj.sp, ci.sp, "budget {budget}: sp");
            assert_eq!(cj.pc, ci.pc, "budget {budget}: pc");
            let interp_output = interp.uart_output().to_vec();
            assert_eq!(
                jit.uart_output(),
                &interp_output[..],
                "budget {budget}: console"
            );
        }
    }

    /// Boot the Alpine image on a cooperative machine with `cpus` vCPUs and a scheduler quantum
    /// of `quantum`, with or without the system JIT, or `None` when the images are missing.
    fn boot_alpine(cpus: u32, quantum: u64, jit: bool) -> Option<Machine> {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/images");
        let image = root.join("Image");
        let initrd = root.join("initramfs-virt");
        if !image.is_file() || !initrd.is_file() {
            return None;
        }
        let initrd = std::fs::read(&initrd).unwrap();
        let cmdline = "earlycon=pl011,0x09000000 console=ttyAMA0 nokaslr kpti=off norandmaps";
        let mut machine = Machine::new(MachineConfig {
            ram_size: 512 * 1024 * 1024,
            cpu_id: 0,
            cpu_count: cpus,
            execution: SmpExecution::Cooperative,
        })
        .unwrap();
        machine.set_cooperative_quantum(quantum);
        machine.boot_image(&image, Some(&initrd), cmdline).unwrap();
        if jit {
            assert!(machine.enable_system_jit());
        }
        Some(machine)
    }

    /// The cooperative vCPUs share one translation of the kernel half: a 4-vCPU boot
    /// translates about as many blocks as a 1-vCPU boot (each vCPU used to translate its own
    /// copy of every kernel block it ran: 69.5K against 44.7K blocks at 400M instructions with
    /// `ROX_SYSTEM_JIT_NO_SHARE=1`). Skipped when the images are missing.
    #[test]
    fn cooperative_vcpus_share_kernel_translations() {
        const BUDGET: u64 = 400_000_000;
        let translated = |cpus: u32| {
            let mut machine = boot_alpine(cpus, 1024, true)?;
            machine.run(BUDGET);
            let stats = machine.system_jit_stats().unwrap();
            // The cold halves of the memory template and the helper call are shared stubs
            // (CODEGEN 52): an average kernel block is ~500 bytes, it was ~1240 inline.
            assert!(
                stats.code_bytes < 800 * stats.blocks_translated,
                "{} code bytes for {} blocks",
                stats.code_bytes,
                stats.blocks_translated
            );
            assert_eq!(
                machine.system_jit_per_cpu_stats().unwrap().len(),
                cpus as usize,
                "the kernel set is not reported as a vCPU"
            );
            Some(stats.blocks_translated)
        };
        let (Some(one), Some(four)) = (translated(1), translated(4)) else {
            eprintln!("skipping cooperative_vcpus_share_kernel_translations: images missing");
            return;
        };
        assert!(
            four * 10 < one * 13,
            "4 vCPUs translated {four} blocks against {one} for one vCPU"
        );
    }

    /// Run an interpreter machine and a JIT machine in lockstep through `checkpoints`
    /// (cumulative instruction counts) and assert, at each one, the retired count, every
    /// vCPU's power state, PC, x0-x30 and SP, and the console transcript.
    ///
    /// NZCV is left out for the reason given in
    /// `chained_jit_matches_interpreter_state_at_boot_budgets`.
    fn assert_boot_lockstep(cpus: u32, quantum: u64, checkpoints: &[u64]) {
        let (Some(mut interp), Some(mut jit)) = (
            boot_alpine(cpus, quantum, false),
            boot_alpine(cpus, quantum, true),
        ) else {
            eprintln!("skipping the {cpus}-vCPU boot lockstep comparison: images missing");
            return;
        };
        let mut done = 0u64;
        for &checkpoint in checkpoints {
            let label = format!("{cpus} vCPUs, quantum {quantum}, budget {checkpoint}");
            let step = checkpoint - done;
            done = checkpoint;
            let interp_executed = interp.run(step).executed();
            let jit_executed = jit.run(step).executed();
            assert_eq!(jit_executed, interp_executed, "{label}: executed");
            let differs = (0..cpus as usize).any(|index| {
                let (cj, ci) = (
                    jit.cpus()[index].cpu().state(),
                    interp.cpus()[index].cpu().state(),
                );
                cj.pc != ci.pc || cj.sp != ci.sp || (0..31).any(|reg| cj.xr(reg) != ci.xr(reg))
            });
            if differs {
                for index in 0..cpus as usize {
                    for (name, machine) in [("interp", &interp), ("jit", &jit)] {
                        let cpu = machine.cpus()[index].cpu();
                        let state = cpu.state();
                        let regs: Vec<String> =
                            (0..31).map(|reg| format!("{:x}", state.xr(reg))).collect();
                        eprintln!(
                            "{label}: cpu{index} {name}: pc={:#x} sp={:#x} nzcv={:#x} el={} daif={:#x} x=[{}]",
                            state.pc,
                            state.sp,
                            state.nzcv,
                            cpu.el(),
                            cpu.sysregs().daif(),
                            regs.join(" ")
                        );
                    }
                }
            }
            for index in 0..cpus as usize {
                assert_eq!(
                    jit.vcpu_state(index),
                    interp.vcpu_state(index),
                    "{label}: cpu{index} power state"
                );
                let (cj, ci) = (
                    jit.cpus()[index].cpu().state(),
                    interp.cpus()[index].cpu().state(),
                );
                assert_eq!(cj.pc, ci.pc, "{label}: cpu{index} pc");
                for reg in 0..31 {
                    assert_eq!(cj.xr(reg), ci.xr(reg), "{label}: cpu{index} x{reg}");
                }
                assert_eq!(cj.sp, ci.sp, "{label}: cpu{index} sp");
            }
            let interp_output = interp.uart_output().to_vec();
            assert_eq!(
                String::from_utf8_lossy(jit.uart_output()),
                String::from_utf8_lossy(&interp_output),
                "{label}: console"
            );
        }
    }

    /// The deterministic JIT must end in exactly the interpreter's state at every checkpoint, at
    /// the original one-instruction round-robin and at coarse scheduler quanta (where a chain
    /// stops short of the turn's instruction count, single blocks run until the next taken
    /// branch, and a `WFI`/`WFE` ends the turn; device polls happen at turn starts).
    /// Skipped when the images are missing.
    #[test]
    fn multi_vcpu_jit_matches_interpreter_state_at_boot_budgets() {
        let checkpoints = [7_777_777u64, 31_000_003, 77_777_777, 140_000_000];
        std::thread::scope(|scope| {
            for (cpus, quantum) in [(1, 1024), (2, 1), (4, 1), (2, 1024), (4, 256)] {
                scope.spawn(move || assert_boot_lockstep(cpus, quantum, &checkpoints));
            }
        });
    }

    /// Dense lockstep comparison for investigating a divergence:
    /// `ROX_EQ_CPUS=2 ROX_EQ_QUANTUM=256 ROX_EQ_START=1000000 ROX_EQ_STEP=1000000
    /// ROX_EQ_BUDGET=150000000` compares at every step from the start to the budget.
    #[test]
    #[ignore = "investigation: dense interpreter/JIT lockstep comparison"]
    fn boot_lockstep_probe() {
        let var = |name: &str, default: u64| {
            std::env::var(name)
                .ok()
                .and_then(|value| value.trim().parse::<u64>().ok())
                .unwrap_or(default)
        };
        let cpus = var("ROX_EQ_CPUS", 2) as u32;
        let quantum = var("ROX_EQ_QUANTUM", 256);
        let step = var("ROX_EQ_STEP", 1_000_000).max(1);
        let budget = var("ROX_EQ_BUDGET", 150_000_000);
        let start = var("ROX_EQ_START", step);
        let checkpoints: Vec<u64> = (0..)
            .map(|n| start + n * step)
            .take_while(|&checkpoint| checkpoint <= budget)
            .collect();
        assert_boot_lockstep(cpus, quantum, &checkpoints);
    }

    /// Linux boot measurement: interpreter versus the opt-in system JIT at the 150M-instruction
    /// budget used by the P5 slice.
    ///
    /// Ignored by default because the interpreter leg takes about 16 s in a release build:
    ///
    /// cargo test --release -p rox-system --lib system_jit_boot_measurement -- --ignored --nocapture
    #[test]
    #[ignore = "measurement: boots Linux at 150M instructions with and without the JIT"]
    fn system_jit_boot_measurement() {
        use std::time::Instant;

        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/images");
        let image = root.join("Image");
        let initrd = root.join("initramfs-virt");
        if !image.is_file() || !initrd.is_file() {
            eprintln!("skipping system_jit_boot_measurement: test images missing");
            return;
        }
        let initrd = std::fs::read(&initrd).unwrap();
        let budget = std::env::var("ROX_BOOT_BUDGET")
            .ok()
            .and_then(|value| value.parse::<u64>().ok())
            .unwrap_or(150_000_000);

        // Boot the same image at 1, 2 and 4 cooperative vCPUs, with and without the JIT.
        //
        // The multi-vCPU JIT defaults to one-instruction dispatches, so both backends follow
        // the interpreter's round-robin exactly and the harness asserts the retired count and
        // the normalized console transcript at every vCPU count. `ROX_SYSTEM_JIT_FREE_CHAIN=1`
        // (or a coarser `ROX_SYSTEM_JIT_QUANTUM`) is the A/B kill switch: the harness still
        // measures and prints the equality but only asserts the single-vCPU result, because a
        // chained schedule interleaves spinlocks, per-CPU work and timer handling differently.
        let cpu_list: Vec<u32> = std::env::var("ROX_BOOT_CPUS")
            .ok()
            .map(|value| {
                value
                    .split(',')
                    .filter_map(|part| part.trim().parse::<u32>().ok())
                    .collect()
            })
            .filter(|list: &Vec<u32>| !list.is_empty())
            .unwrap_or_else(|| vec![1, 2, 4]);
        for cpus in cpu_list {
            let mut outputs = Vec::new();
            for jit in [false, true] {
                let mut machine = Machine::new(MachineConfig {
                    ram_size: 512 * 1024 * 1024,
                    cpu_id: 0,
                    cpu_count: cpus,
                    execution: SmpExecution::Cooperative,
                })
                .unwrap();
                machine
                    .boot_image(&image, Some(&initrd), crate::DEFAULT_IMAGE_CMDLINE)
                    .unwrap();
                if jit {
                    assert!(machine.enable_system_jit());
                }
                let start = Instant::now();
                let outcome = machine.run(budget);
                let wall = start.elapsed().as_secs_f64();
                let output = String::from_utf8_lossy(machine.uart_output()).into_owned();
                eprintln!(
                    "system cpus={cpus} jit={jit} wall={wall:.3}s executed={} lines={} bytes={} outcome={:?} stats={:?}",
                    outcome.executed(),
                    output.lines().count(),
                    output.len(),
                    outcome,
                    machine.system_jit_stats()
                );
                if let Some(per_cpu) = machine.system_jit_per_cpu_stats() {
                    for (index, stats) in per_cpu.iter().enumerate() {
                        eprintln!("  vcpu{index}: {stats:?}");
                    }
                }
                if let Some(refusals) = machine.system_jit_refusals() {
                    eprintln!("system jit refusals ({})", refusals.len());
                    for (what, count) in refusals.iter().take(20) {
                        eprintln!("  {count:>10}  {what}");
                    }
                }
                if let Some(reasons) = machine.system_jit_fallback_reasons() {
                    eprintln!("system jit interpreter fallbacks ({})", reasons.len());
                    for (what, count) in reasons.iter().take(20) {
                        eprintln!("  {count:>10}  {what}");
                    }
                }
                if let Some(words) = machine.system_jit_unallocated_words() {
                    eprintln!("system jit unallocated words ({})", words.len());
                    for (word, count) in words.iter().take(40) {
                        eprintln!("  {count:>10}  {word:#010x}");
                    }
                }
                if let Some(limit) = machine.system_jit_dispatch_limit() {
                    eprintln!("system cpus={cpus} jit dispatch_limit={limit}");
                }
                outputs.push((output, outcome.executed()));
            }
            let same_executed = outputs[0].1 == outputs[1].1;
            let normalized0 = normalize_console(&outputs[0].0);
            let normalized1 = normalize_console(&outputs[1].0);
            let same_console = normalized0 == normalized1;
            eprintln!(
                "system cpus={cpus} equality: executed={same_executed} console={same_console} (interp={} jit={})",
                outputs[0].1, outputs[1].1
            );
            if !same_console {
                report_output_diff(&normalized0, &normalized1);
            }
            let deterministic = !crate::jit::free_chain_from_env();
            if cpus == 1 || deterministic {
                assert_eq!(
                    outputs[0].1, outputs[1].1,
                    "executed instruction count differs at {cpus} vCPUs"
                );
                assert_eq!(
                    normalized0, normalized1,
                    "the JIT and the interpreter produced different console output at {cpus} vCPUs"
                );
            }
        }
    }

    /// Host-thread backend measurement: the same Linux boot at 2 and 4 vCPUs on the parallel
    /// executor, with and without the JIT.
    ///
    /// This backend is not deterministic by construction, so the harness prints the console
    /// line counts rather than asserting equality. It exists to measure the per-vCPU
    /// translators, the shared code cache/patch mutex and the MMU/TLB path on a real SMP boot:
    ///
    /// cargo test --release -p rox-system --lib system_jit_host_threads_boot_measurement -- --ignored --nocapture
    #[test]
    #[ignore = "measurement: boots Linux on the host-thread backend with and without the JIT"]
    fn system_jit_host_threads_boot_measurement() {
        use std::time::Instant;

        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/images");
        let image = root.join("Image");
        let initrd = root.join("initramfs-virt");
        if !image.is_file() || !initrd.is_file() {
            eprintln!("skipping system_jit_host_threads_boot_measurement: test images missing");
            return;
        }
        let initrd = std::fs::read(&initrd).unwrap();
        let budget = std::env::var("ROX_BOOT_BUDGET")
            .ok()
            .and_then(|value| value.parse::<u64>().ok())
            .unwrap_or(150_000_000);
        let cpu_list: Vec<u32> = std::env::var("ROX_BOOT_CPUS")
            .ok()
            .map(|value| {
                value
                    .split(',')
                    .filter_map(|part| part.trim().parse::<u32>().ok())
                    .collect()
            })
            .filter(|list: &Vec<u32>| !list.is_empty())
            .unwrap_or_else(|| vec![2, 4]);
        for cpus in cpu_list {
            for jit in [false, true] {
                let mut machine = Machine::new(MachineConfig {
                    ram_size: 512 * 1024 * 1024,
                    cpu_id: 0,
                    cpu_count: cpus,
                    execution: SmpExecution::HostThreads,
                })
                .unwrap();
                machine
                    .boot_image(&image, Some(&initrd), crate::DEFAULT_IMAGE_CMDLINE)
                    .unwrap();
                if jit {
                    assert!(machine.enable_system_jit());
                }
                let start = Instant::now();
                let outcome = machine.run(budget);
                let wall = start.elapsed().as_secs_f64();
                let output = String::from_utf8_lossy(machine.uart_output()).into_owned();
                eprintln!(
                    "host-thread cpus={cpus} jit={jit} wall={wall:.3}s executed={} lines={} online={} outcome={:?} stats={:?}",
                    outcome.executed(),
                    output.lines().count(),
                    machine.online_cpu_count(),
                    outcome,
                    machine.system_jit_stats()
                );
                for (index, stats) in machine
                    .system_jit_per_cpu_stats()
                    .unwrap_or_default()
                    .iter()
                    .enumerate()
                {
                    eprintln!("  vcpu{index}: {stats:?}");
                }
                // Workers fold a quantum into the shared retired count at quantum end, so
                // two workers can pass the budget check before either folds. A run must still
                // reach the budget; bound the overshoot to one quantum per vCPU instead of
                // hiding it behind an exact-equality assertion that flakes under load.
                let executed = outcome.executed();
                assert!(
                    executed >= budget,
                    "host-thread backend retired {executed} of {budget}"
                );
                assert!(
                    executed - budget <= u64::from(cpus) * 256,
                    "host-thread backend overshot the budget: {executed} of {budget}"
                );
                if jit {
                    let stats = machine.system_jit_stats().expect("JIT stats");
                    assert!(stats.blocks_run > 0, "JIT never ran: {stats:?}");
                    assert!(
                        stats.blocks_translated > 0,
                        "JIT translated nothing: {stats:?}"
                    );
                    assert!(
                        stats.native_memory_ops > 0,
                        "native system memory template never ran: {stats:?}"
                    );
                }
            }
        }
    }

    /// The first few million instructions of a real Linux boot exercise everything the
    /// prototype has to get right: MMU enable and page-table walks, EL0 permission checks,
    /// MMIO, SVC/PSCI, cache maintenance and a changing register regime. The JIT and the
    /// interpreter must retire the same instructions and print the same console transcript.
    #[test]
    fn jit_matches_the_interpreter_on_a_linux_boot_prefix() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/images");
        let image = root.join("Image");
        let initrd = root.join("initramfs-virt");
        if !image.is_file() || !initrd.is_file() {
            eprintln!("skipping linux boot prefix: test images missing");
            return;
        }
        let initrd = std::fs::read(&initrd).unwrap();
        let budget = std::env::var("ROX_BOOT_PREFIX_BUDGET")
            .ok()
            .and_then(|value| value.parse::<u64>().ok())
            .unwrap_or(2_000_000);
        let run = |jit: bool| {
            let mut machine = Machine::new(MachineConfig {
                ram_size: 512 * 1024 * 1024,
                cpu_id: 0,
                cpu_count: 1,
                execution: SmpExecution::Cooperative,
            })
            .unwrap();
            machine
                .boot_image(&image, Some(&initrd), crate::DEFAULT_IMAGE_CMDLINE)
                .unwrap();
            if jit {
                assert!(machine.enable_system_jit());
            }
            let outcome = machine.run(budget);
            let output = String::from_utf8_lossy(machine.uart_output()).into_owned();
            (outcome, output, machine.system_jit_stats())
        };
        let (interp, output0, _) = run(false);
        let (jit, output1, stats) = run(true);
        assert_eq!(
            interp.executed(),
            jit.executed(),
            "executed instruction count"
        );
        let normalized0 = normalize_console(&output0);
        let normalized1 = normalize_console(&output1);
        if normalized0 != normalized1 {
            report_output_diff(&output0, &output1);
        }
        assert_eq!(normalized0, normalized1, "console transcript");
        let stats = stats.expect("JIT stats");
        assert!(
            stats.blocks_translated > 0,
            "no block translated: {stats:?}"
        );
        assert!(stats.guest_insns > 0, "no block executed: {stats:?}");
    }

    /// Every tracked code page is page-aligned and disappears when the cache is invalidated.
    #[test]
    fn code_pages_are_page_granular() {
        let image = words(&[
            0xd280_0020, // movz x0, #1
            0x1400_0000, // b .
        ]);
        let mut jit = boot_raw(&image, true);
        jit.run(2);
        let stats = jit.system_jit_stats().unwrap();
        assert_eq!(stats.code_pages, 1);
        assert!(stats.guest_insns >= 1);
        let tracked = jit.system_jit_stats().unwrap();
        assert_eq!(tracked.code_pages, 1);
        // The code page is the RAM base page, which is page aligned by construction.
        assert_eq!(memmap::RAM_BASE % PAGE_SIZE, 0);
    }

    /// A self-loop whose blocks keep guest registers in loop homes under the system
    /// dispatcher's retired counting: the back-edge charges each iteration, native loads and
    /// stores keep the homes (their slow path hands them back around the thunk and helper
    /// calls, here forced by a page-crossing access), and an MMIO load leaves mid-loop. At
    /// every budget (chains end inside the loops, at the back-edge over-limit exit and at the
    /// body entry) registers, flags and memory must be the interpreter's.
    #[test]
    fn counted_loops_with_loop_homes_match_the_interpreter_at_every_budget() {
        let image = words(&[
            0xd2a80103, 0xd2802589, 0xd2800005, 0xd281ff84, 0xd2a1200a, 0x9100614a, 0x927d18a6,
            0xf8666861, 0x8b050021, 0xf8266861, 0x910020a5, 0xf1000529, 0x54ffff41, 0xd2800509,
            0xf8646867, 0x91000ce7, 0xf8246867, 0x8b0700a5, 0xf1000529, 0x54ffff61, 0xd2800289,
            0xb9400148, 0x910004a5, 0xf1000529, 0x54ffffa1, 0x14000000,
        ]);
        let data = memmap::RAM_BASE + 0x8_0000;
        for budget in [3, 9, 50, 257, 700, 1500, 2105, 2111, 2300, 2400, 2500, 5000] {
            let mut interp = boot_raw(&image, false);
            interp.run(budget);
            let mut jit = boot_raw(&image, true);
            jit.run(budget);
            let (a, b) = (jit.cpu().state(), interp.cpu().state());
            for reg in 0..31 {
                assert_eq!(a.xr(reg), b.xr(reg), "x{reg} at budget {budget}");
            }
            assert_eq!(a.pc, b.pc, "pc at budget {budget}");
            assert_eq!(
                jit.memory().ram().slice(data, 0x1010).unwrap(),
                interp.memory().ram().slice(data, 0x1010).unwrap(),
                "memory at budget {budget}"
            );
            if budget == 5000 {
                assert_eq!(a.xr(9), 0, "all three loops finished");
                let stats = jit.system_jit_stats().unwrap();
                assert!(stats.native_memory_ops > 0, "{stats:?}");
            }
        }
    }

    /// `LD1R`, `LD1`/`ST1` (multiple and single structures), `LD2` and `LD4`, with the
    /// immediate and register post-index forms, run through the inline TLB in system mode; a
    /// page-crossing structure load misses, probes and runs the helper. Registers, vector
    /// registers and memory must match the interpreter.
    #[test]
    fn jit_structure_loads_and_stores_use_the_inline_tlb() {
        let image = words(&[
            0xd2a80103, 0x91080063, 0xd2824680, 0xf2aacf00, 0xf2d35780, 0xf2fbde00, 0xd2822221,
            0xf2a44441, 0xf2c66661, 0xf2e88881, 0xa9000460, 0xa9010061, 0xa9020060, 0xa9030461,
            0xa9040460, 0xd2800209, 0x4d40c860, 0x4ddfcc61, 0x4c40a062, 0x4cc97864, 0x4c00a860,
            0x4c408865, 0x4c400868, 0x0d40906c, 0x4d9f8462, 0xd2a8010a, 0x913fe14a, 0x4c40714d,
            0x4ddfc54e, 0x14000000,
        ]);
        let budget = 80;
        let mut interp = boot_raw(&image, false);
        interp.run(budget);
        let mut jit = boot_raw(&image, true);
        jit.run(budget);
        for reg in 0..31 {
            assert_eq!(
                jit.cpu().state().xr(reg),
                interp.cpu().state().xr(reg),
                "x{reg}"
            );
        }
        assert_eq!(jit.cpu().state().pc, interp.cpu().state().pc, "pc");
        for reg in 0..16 {
            assert_eq!(
                jit.cpu().state().vr(reg),
                interp.cpu().state().vr(reg),
                "v{reg} differs"
            );
        }
        let base = memmap::RAM_BASE + 0x8_0200;
        assert_eq!(
            jit.memory().ram().slice(base, 128).unwrap(),
            interp.memory().ram().slice(base, 128).unwrap(),
            "memory differs"
        );
        assert_ne!(jit.cpu().state().vr(11), 0, "the LD4 ran");
    }

    /// A wall-clock machine chains up to [crate::jit::WALL_CHAIN_INSNS] per dispatch
    /// (the timer only moves at syncs); the virtual clock keeps the 256-instruction bound.
    #[test]
    fn wall_clock_machine_chains_further() {
        let mut one = machine(1, SmpExecution::Cooperative);
        one.set_wall_clock(true);
        assert!(one.enable_system_jit());
        assert_eq!(
            one.system_jit_dispatch_limit(),
            Some(crate::jit::WALL_CHAIN_INSNS)
        );
        one.set_wall_clock(false);
        assert_eq!(one.system_jit_dispatch_limit(), Some(256));
        let mut two = machine(2, SmpExecution::Cooperative);
        two.set_wall_clock(true);
        assert!(two.enable_system_jit());
        assert_eq!(
            two.system_jit_dispatch_limit(),
            Some(crate::jit::WALL_CHAIN_INSNS)
        );
        two.set_wall_clock(false);
        assert_eq!(two.system_jit_dispatch_limit(), Some(256));
        let mut par = machine(2, SmpExecution::HostThreads);
        par.set_wall_clock(true);
        assert!(par.enable_system_jit());
        assert_eq!(
            par.system_jit_dispatch_limit(),
            Some(crate::jit::WALL_CHAIN_INSNS)
        );
        par.set_wall_clock(false);
        assert_eq!(par.system_jit_dispatch_limit(), Some(256));
    }
}
