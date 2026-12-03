//! A glibc/kernel-style SME smoke test.
//!
//! The guest does what feature-discovery code does on Linux: it walks the initial stack's
//! auxiliary vector for AT_HWCAP2, checks the SME bits, reads ID_AA64SMFR0_EL1/PFR1_EL1,
//! reads and writes SMCR_EL1, checks the advertised SME2 group (HWCAP2_SME2 set, SMEver 1,
//! EZT0 set), enters streaming mode at two different SVLs with ADDVL, executes a ZA round
//! trip through MOVA, and exits 0 only when every check passed.  Unlike
//! `sme_differential`, this is not a byte-for-byte qemu comparison: qemu 8.2.2 advertises a
//! slightly different ID_AA64SMFR0 (it also sets I8I32/F16F32), so the point is to pin the rox
//! Linux-user ABI a libc would consume.

use std::path::{Path, PathBuf};

use rox_difftest::runner::{self, Toolchain};
use rox_interp::Trap;
use rox_mem::Memory;

/// Guest source: freestanding, uses only `write` (64) and `exit` (93).
const GUEST: &str = r#"
.arch armv9.2-a+sme2+sme-f64f64+sme-i16i64
.global _start
_start:
  mov x19, #0

  // Walk argc/argv/envp/auxv to find AT_HWCAP2.
  ldr x0, [sp]
  add x1, sp, #8
  add x1, x1, x0, lsl #3
  add x1, x1, #8
1:
  ldr x2, [x1], #8
  cbnz x2, 1b
  mov x10, #0
2:
  ldr x2, [x1], #8
  ldr x3, [x1], #8
  cbz x2, 3f
  cmp x2, #26
  b.ne 2b
  mov x10, x3
3:
  // The whole advertised SME/SME2 group: SME, I16I64, F64F64, I8I32, F16F32, B16F32, F32F32,
  // FA64 (low word) plus SME2, SME_I16I32, SME_BI32I32, SME_B16B16 and SME_F16F16.
  ldr x11, =0x7a07f800000
  and x12, x10, x11
  cmp x12, x11
  b.eq 4f
  orr x19, x19, #1
4:
  // SME2P1 must stay clear: only a subset of FEAT_SME2p1 is implemented.
  ldr x11, =0x4000000000
  and x12, x10, x11
  cbz x12, 5f
  orr x19, x19, #2
5:
  mrs x12, id_aa64smfr0_el1
  ldr x11, =0x91f15fff00000000
  cmp x12, x11
  b.eq 6f
  orr x19, x19, #4
6:
  mrs x12, id_aa64pfr1_el1
  ubfx x12, x12, #24, #4
  cmp x12, #2
  b.eq 7f
  orr x19, x19, #8
7:
  mrs x12, smcr_el1
  and x13, x12, #0xf
  cmp x13, #3
  b.eq 8f
  orr x19, x19, #16
8:
  tst x12, #0x80000000
  b.ne 9f
  orr x19, x19, #32
9:
  // The advertised SME2 state: ID_AA64SMFR0_EL1.SMEver (59:56) must be 1 (SME2) and
  // SMCR_EL1.EZT0 must be set, so a guest can use ZT0 and the lookup-table instructions.
  mrs x12, id_aa64smfr0_el1
  ubfx x12, x12, #56, #4
  cmp x12, #1
  b.eq 13f
  orr x19, x19, #256
13:
  mrs x12, smcr_el1
  tst x12, #0x40000000
  b.ne 14f
  orr x19, x19, #512
14:
  // Smaller SVL through SMCR_EL1.LEN, then streaming ADDVL reports SVL/8 = 32.
  sub sp, sp, #128
  ldr x12, =0x80000001
  msr smcr_el1, x12
  smstart
  cntb x12
  cmp x12, #32
  b.eq 10f
  orr x19, x19, #64
10:
  smstop
  // SVL = 512 and a ZA round trip through MOVA.
  ldr x12, =0x80000003
  msr smcr_el1, x12
  smstart
  cntb x12
  cmp x12, #64
  b.eq 11f
  orr x19, x19, #128
11:
  ptrue p0.b
  zero {za}
  index z0.b, #0, #1
  mov w12, #0
  mova za0h.b[w12, 0], p0/m, z0.b
  mova z1.b, p0/m, za0h.b[w12, 0]
  st1b {z1.b}, p0, [sp]
  ldrb w13, [sp, #1]
  cmp w13, #1
  b.eq 12f
  mov x19, #0xff
12:
  smstop

  mov x0, #1
  adr x1, msg
  mov x2, #3
  mov x8, #64
  svc #0
  mov x0, x19
  mov x8, #93
  svc #0
msg:
  .ascii "OK\n"
"#;

fn test_dir(name: &str) -> PathBuf {
    let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/difftest-tests");
    base.join(format!("{name}-{}", std::process::id()))
}

fn run_rox(elf: &Path) -> Result<runner::ExecOutput, String> {
    let bytes = std::fs::read(elf).map_err(|error| format!("read {}: {error}", elf.display()))?;
    let argv = [elf.to_string_lossy().into_owned()];
    let persona = rox_linux_user::sme_persona();
    let mut image = rox_linux_user::load_elf_with(&bytes, &argv, &[], &persona)
        .map_err(|error| format!("load {}: {error}", elf.display()))?;
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    for _ in 0..1_000_000u64 {
        match rox_interp::step_with(&mut image.state, &mut image.mem, &persona) {
            Ok(()) => {}
            Err(Trap::Syscall { pc, nr }) => {
                image.state.pc = pc.wrapping_add(4);
                match nr {
                    64 => {
                        let fd = image.state.x[0];
                        let address = image.state.x[1];
                        let len = image.state.x[2] as usize;
                        let mut buffer = vec![0u8; len];
                        image
                            .mem
                            .read(address, &mut buffer)
                            .map_err(|error| format!("read syscall buffer: {error:?}"))?;
                        match fd {
                            1 => stdout.extend_from_slice(&buffer),
                            2 => stderr.extend_from_slice(&buffer),
                            _ => {}
                        }
                        image.state.x[0] = len as u64;
                    }
                    93 => {
                        return Ok(runner::ExecOutput {
                            stdout,
                            stderr,
                            exit: image.state.x[0] as i32,
                            note: None,
                        });
                    }
                    other => return Err(format!("unexpected syscall {other}")),
                }
            }
            Err(trap) => {
                return Ok(runner::ExecOutput {
                    stdout,
                    stderr,
                    exit: -1,
                    note: Some(format!("rox trapped: {trap:?}")),
                });
            }
        }
    }
    Err("guest did not exit within 1,000,000 instructions".into())
}

#[test]
fn sme_linux_glibc_style_smoke() {
    let tools = Toolchain::detect();
    if !tools.gcc {
        eprintln!("skipping: aarch64-linux-gnu-gcc is missing");
        return;
    }
    let dir = test_dir("sme-smoke");
    std::fs::create_dir_all(&dir).unwrap();
    let source = dir.join("sme_smoke.s");
    let elf = dir.join("sme_smoke.elf");
    std::fs::write(&source, GUEST).unwrap();
    runner::assemble_with_args(
        &source,
        &elf,
        &["-march=armv9.2-a+sme2+sme-f64f64+sme-i16i64"],
    )
    .unwrap_or_else(|error| panic!("{error}\nsource: {}", source.display()));

    let output =
        run_rox(&elf).unwrap_or_else(|error| panic!("{error}\nsource: {}", source.display()));
    assert_eq!(
        output.exit,
        0,
        "SME smoke guest failed (mask {}): note {:?}\nsource: {}",
        output.exit,
        output.note,
        source.display()
    );
    assert_eq!(output.stdout, b"OK\n", "guest printed a failure marker");
}
