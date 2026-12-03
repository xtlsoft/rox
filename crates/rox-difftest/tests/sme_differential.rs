//! Differential test for the SME extension (SVL = 512 bits).
//!
//! One freestanding guest runs the same program under qemu 8.2.2 and T0 and compares stdout
//! byte for byte. It exercises `SMSTART/SMSTOP`, `ZERO`, horizontal and vertical `MOVA`,
//! `LD1B`/`ST1B`, the integer, mixed-signedness and floating-point outer products,
//! `BFMOPA/BFMOPS`, `ADDHA/ADDVA` (including the 64-bit tiles 5 and 7), `LDR/STR ZA` and the
//! quadword `MOVA`/`LD1Q`/`ST1Q` forms at SVL = 512 bits.
//!
//! qemu needs an SME-capable CPU model and a 64-byte streaming vector length:
//!
//! ```text
//! qemu-aarch64 -cpu max,sme=on,sme-default-vector-length=64 guest.elf
//! ```
//!
//! The test skips (with a note) when the cross toolchain is missing or the installed qemu
//! cannot execute the guest, so a qemu without SME does not fail the build; the architecture is
//! pinned by the rox-interp unit tests in that case.
//!
//! The guest does not include any 8-bit-source 32-bit-ZA outer product (`SMOPA/UMOPA/SMOPS/
//! UMOPS` or `SUMOPA/USMOPA/SUMOPS/USMOPS .S`): qemu 8.2.2 indexes the 32-bit ZA tile with
//! the 64-bit stride (`T + 8N` instead of `T + 4N`, and it also mis-stride the destination
//! columns), so its result cannot be compared against the architecture. Later qemu releases
//! fixed that helper; rox's `sme_integer_outer_product_uses_the_architectural_32bit_tile_layout`
//! and `sme_sumopa_and_usmopa_mix_the_source_signedness` pin the architectural behaviour
//! instead. The 16-bit-source 64-bit-ZA forms (including `SUMOPA/USMOPA .D`) and the bf16
//! widening `BFMOPA/BFMOPS` are correct in qemu 8.2.2 and are in the guest.

use std::path::{Path, PathBuf};

use rox_a64::Persona;
use rox_difftest::runner::{self, Toolchain};
use rox_interp::Trap;
use rox_mem::Memory;

/// Guest source. It writes 33152 bytes: the 384-byte foundation dump followed by eight full
/// 4096-byte ZA dumps, one per new instruction family.
const GUEST: &str = r#"
.arch armv9.2-a+sme2+sme-f64f64+sme-i16i64
.global _start
_start:
  adrp x20, out
  add x20, x20, :lo12:out
  adrp x10, src
  add x10, x10, :lo12:src
  adrp x11, src2
  add x11, x11, :lo12:src2
  mov x9, #4

  // Values that SMSTART must discard.
  index z0.b, #0, #2
  mov w0, #0x7e
  dup z5.b, w0

  smstart
  ptrue p0.b
  zero {za}

  index z0.b, #0, #3
  index z1.s, #0, #1
  index z7.b, #0, #1

  mov w12, #0
  mova za0h.b[w12, 0], p0/m, z0.b
  mov w12, #16
  mova za0h.b[w12, 0], p0/m, z5.b
  mov w12, #0
  mova za0v.s[w12, 0], p0/m, z1.s
  ld1b {za0h.b[w12, 8]}, p0/z, [x10]

  mov w12, #1
  mova za0h.b[w12, 0], p0/m, z7.b
  mov w12, #0

  // A repeated SMSTART ZA must not clear ZA.
  smstart za

  mova z2.b, p0/m, za0h.b[w12, 0]
  st1b {z2.b}, p0, [x20]

  mov w12, #16
  mova z3.b, p0/m, za0h.b[w12, 0]
  add x21, x20, #64
  st1b {z3.b}, p0, [x21]

  mov w12, #8
  mova z4.b, p0/m, za0h.b[w12, 0]
  add x22, x20, #128
  st1b {z4.b}, p0, [x22]

  mov w12, #0
  mova z5.s, p0/m, za0v.s[w12, 0]
  add x23, x20, #192
  st1b {z5.b}, p0, [x23]

  add x24, x20, #256
  st1b {za0h.b[w12, 0]}, p0, [x24]

  // ZERO {ZA1.H} clears the odd rows; row 1 then reads back as zero.
  zero {za1.h}
  mov w12, #1
  mova z6.b, p0/m, za0h.b[w12, 0]
  mov w12, #0
  add x25, x20, #320
  st1b {z6.b}, p0, [x25]

  // Integer outer products into the 64-bit ZA tile (FEAT_SME_I16I64).
  zero {za}
  index z0.h, #1, #1
  index z1.h, #2, #1
  smopa za0.d, p0/m, p0/m, z0.h, z1.h
  umopa za1.d, p0/m, p0/m, z0.h, z1.h
  smops za2.d, p0/m, p0/m, z0.h, z1.h
  umops za3.d, p0/m, p0/m, z0.h, z1.h
  mov x21, #384
  add x21, x20, x21
  bl dump_za

  // FP32 outer products (F32F32).
  zero {za}
  mov w2, #0x3fc00000
  dup z2.s, w2
  mov w3, #0x40000000
  dup z3.s, w3
  fmopa za0.s, p0/m, p0/m, z2.s, z3.s
  fmops za1.s, p0/m, p0/m, z2.s, z3.s
  mov w4, #0x3f000000
  dup z4.s, w4
  fmopa za2.s, p0/m, p0/m, z4.s, z3.s
  mov x21, #4480
  add x21, x20, x21
  bl dump_za

  // FP64 outer products (FEAT_SME_F64F64).
  zero {za}
  mov x2, #0x3ff8000000000000
  dup z2.d, x2
  mov x3, #0x4000000000000000
  dup z3.d, x3
  fmopa za0.d, p0/m, p0/m, z2.d, z3.d
  fmops za1.d, p0/m, p0/m, z2.d, z3.d
  fmopa za2.d, p0/m, p0/m, z2.d, z2.d
  mov x21, #8576
  add x21, x20, x21
  bl dump_za

  // ADDHA/ADDVA in both widths.
  zero {za}
  index z0.s, #1, #1
  index z1.d, #3, #2
  addha za0.s, p0/m, p0/m, z0.s
  addva za1.s, p0/m, p0/m, z0.s
  addha za2.d, p0/m, p0/m, z1.d
  addva za3.d, p0/m, p0/m, z1.d
  addha za5.d, p0/m, p0/m, z1.d
  addva za7.d, p0/m, p0/m, z1.d
  mov x21, #12672
  add x21, x20, x21
  bl dump_za

  // LDR/STR ZA: row 0 from src2, row 5 from src2 + 3 * SVL, then store row 5 and read it
  // back into row 17.
  zero {za}
  mov w12, #0
  ldr za[w12, 0], [x11]
  mov w13, #2
  ldr za[w13, 3], [x11, #3, mul vl]
  str za[w13, 3], [x11, #3, mul vl]
  mov w14, #14
  ldr za[w14, 3], [x11, #3, mul vl]
  mov x21, #16768
  add x21, x20, x21
  bl dump_za

  // Quadword MOVA and LD1Q/ST1Q.
  zero {za}
  index z2.d, #0, #1
  mov w13, #0
  mova za5h.q[w13, 0], p0/m, z2.q
  mov w13, #1
  mova za5v.q[w13, 0], p0/m, z2.q
  mov w13, #3
  mova za15h.q[w13, 0], p0/m, z2.q
  mov w13, #0
  ld1q {za9h.q[w12, 0]}, p0/z, [x11]
  st1q {za9h.q[w12, 0]}, p0, [x11, x9, lsl #4]
  ld1q {za10h.q[w12, 0]}, p0/z, [x11, x9, lsl #4]
  mova z3.q, p0/m, za5h.q[w13, 0]
  mova za6h.q[w13, 0], p0/m, z3.q
  mov x21, #20864
  add x21, x20, x21
  bl dump_za

  // Mixed-signedness 64-bit integer outer products (FEAT_SME_I16I64). qemu 8.2.2 gets the
  // 64-bit destination right (the 8-bit-source 32-bit-tile forms are the broken ones), so the
  // SUMOPA/USMOPA pair can be compared byte for byte, including a partial predicate.
  zero {za}
  mov w2, #0xffff
  dup z2.h, w2
  mov w3, #2
  dup z3.h, w3
  mov x4, #0
  mov x5, #5
  whilelo p1.b, x4, x5
  sumopa za1.d, p1/m, p1/m, z2.h, z3.h
  usmopa za2.d, p1/m, p1/m, z2.h, z3.h
  sumops za3.d, p1/m, p1/m, z2.h, z3.h
  usmops za4.d, p1/m, p1/m, z2.h, z3.h
  umopa za5.d, p1/m, p1/m, z2.h, z3.h
  mov x21, #24960
  add x21, x20, x21
  bl dump_za

  // bf16 widening outer products (FEAT_SME BFMOPA/BFMOPS), with partial predicates and a
  // round-to-odd accumulation. bfn holds the row pairs (1.0, 2.0), bfm the column pairs
  // (3.0, 4.0), bfone is all 1.0 and bfr alternates (1.0, 2^-25).
  zero {za}
  adrp x6, bfn
  add x6, x6, :lo12:bfn
  adrp x7, bfm
  add x7, x7, :lo12:bfm
  adrp x8, bfone
  add x8, x8, :lo12:bfone
  adrp x9, bfr
  add x9, x9, :lo12:bfr
  ld1h {z4.h}, p0/z, [x6]
  ld1h {z5.h}, p0/z, [x7]
  ld1h {z6.h}, p0/z, [x8]
  ld1h {z7.h}, p0/z, [x9]
  mov x4, #0
  mov x5, #5
  whilelo p2.b, x4, x5
  bfmopa za0.s, p2/m, p2/m, z4.h, z5.h
  bfmops za1.s, p2/m, p2/m, z4.h, z5.h
  bfmopa za2.s, p0/m, p0/m, z6.h, z7.h
  bfmopa za2.s, p0/m, p0/m, z6.h, z7.h
  bfmopa za3.s, p0/m, p0/m, z4.h, z5.h
  mov x21, #29056
  add x21, x20, x21
  bl dump_za

  mov x0, #1
  mov x1, x20
  mov x2, #33152
  mov x8, #64
  svc #0
  mov x0, #0
  mov x8, #93
  svc #0

// Dump all 64 ZA rows to [x21] and advance x21 past them.
dump_za:
  mov w12, #0
1:
  st1b {za0h.b[w12, 0]}, p0, [x21]
  add x21, x21, #64
  add w12, w12, #1
  cmp w12, #64
  b.ne 1b
  ret

.data
.balign 64
out: .space 33152
.balign 64
src: .fill 64, 1, 0xa5
.balign 64
src2: .fill 512, 1, 0x5a
.balign 64
bfn: .hword 0x3f80, 0x4000, 0x3f80, 0x4000, 0x3f80, 0x4000, 0x3f80, 0x4000
     .hword 0x3f80, 0x4000, 0x3f80, 0x4000, 0x3f80, 0x4000, 0x3f80, 0x4000
     .hword 0x3f80, 0x4000, 0x3f80, 0x4000, 0x3f80, 0x4000, 0x3f80, 0x4000
     .hword 0x3f80, 0x4000, 0x3f80, 0x4000, 0x3f80, 0x4000, 0x3f80, 0x4000
.balign 64
bfm: .hword 0x4040, 0x4080, 0x4040, 0x4080, 0x4040, 0x4080, 0x4040, 0x4080
     .hword 0x4040, 0x4080, 0x4040, 0x4080, 0x4040, 0x4080, 0x4040, 0x4080
     .hword 0x4040, 0x4080, 0x4040, 0x4080, 0x4040, 0x4080, 0x4040, 0x4080
     .hword 0x4040, 0x4080, 0x4040, 0x4080, 0x4040, 0x4080, 0x4040, 0x4080
.balign 64
bfone: .hword 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80
       .hword 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80
       .hword 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80
       .hword 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80
.balign 64
bfr: .hword 0x3f80, 0x3300, 0x3f80, 0x3300, 0x3f80, 0x3300, 0x3f80, 0x3300
     .hword 0x3f80, 0x3300, 0x3f80, 0x3300, 0x3f80, 0x3300, 0x3f80, 0x3300
     .hword 0x3f80, 0x3300, 0x3f80, 0x3300, 0x3f80, 0x3300, 0x3f80, 0x3300
     .hword 0x3f80, 0x3300, 0x3f80, 0x3300, 0x3f80, 0x3300, 0x3f80, 0x3300
"#;

/// Total number of bytes the guest writes.
const OUTPUT_LEN: usize = 33152;

fn test_dir(name: &str) -> PathBuf {
    let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/difftest-tests");
    base.join(format!("{name}-{}", std::process::id()))
}

/// Run an ELF in-process, servicing the guest's `write` and `exit` syscalls.
fn run_rox(elf: &Path) -> Result<runner::ExecOutput, String> {
    let bytes = std::fs::read(elf).map_err(|error| format!("read {}: {error}", elf.display()))?;
    let argv = [elf.to_string_lossy().into_owned()];
    let mut image = rox_linux_user::load_elf(&bytes, &argv, &[])
        .map_err(|error| format!("load {}: {error}", elf.display()))?;
    let persona = Persona::MAX;
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    for _ in 0..10_000_000u64 {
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
    Err("guest did not exit within 10,000,000 instructions".into())
}

#[test]
fn sme_extension_guest_matches_qemu_at_svl512() {
    let tools = Toolchain::detect();
    if !tools.ready() {
        eprintln!(
            "skipping: need aarch64-linux-gnu-gcc and qemu-aarch64 (gcc={}, qemu={})",
            tools.gcc, tools.qemu
        );
        return;
    }
    let dir = test_dir("sme");
    std::fs::create_dir_all(&dir).unwrap();
    let source = dir.join("sme_foundation.s");
    let elf = dir.join("sme_foundation.elf");
    std::fs::write(&source, GUEST).unwrap();
    runner::assemble_with_args(
        &source,
        &elf,
        &["-march=armv9.2-a+sme2+sme-f64f64+sme-i16i64"],
    )
    .unwrap_or_else(|error| panic!("{error}\nsource: {}", source.display()));

    // qemu 8.2.2 spells the streaming vector length as a byte count. A model without SME will
    // reject the property or SIGILL on SMSTART; skip rather than fail in that environment.
    let output = std::process::Command::new("qemu-aarch64")
        .args([
            "-cpu",
            "max,sme=on,sme-default-vector-length=64",
            elf.to_str().unwrap(),
        ])
        .output()
        .map_err(|error| format!("spawn qemu-aarch64: {error}"));
    let output = match output {
        Ok(output) if output.status.success() => output,
        Ok(output) => {
            eprintln!(
                "skipping: qemu-aarch64 cannot run the SME guest (exit {:?}, stderr {})",
                output.status.code(),
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }
        Err(error) => {
            eprintln!("skipping: {error}");
            return;
        }
    };
    assert_eq!(output.stdout.len(), OUTPUT_LEN, "qemu dump length");

    let rox = run_rox(&elf).unwrap_or_else(|error| panic!("rox failed: {error}"));
    assert_eq!(
        rox.exit,
        0,
        "rox exit (note: {:?}, stderr: {})",
        rox.note,
        String::from_utf8_lossy(&rox.stderr)
    );
    assert_eq!(rox.stdout.len(), output.stdout.len());
    if rox.stdout != output.stdout {
        let at = rox
            .stdout
            .iter()
            .zip(output.stdout.iter())
            .position(|(a, b)| a != b)
            .unwrap_or(0);
        panic!(
            "first differing dump byte {at}: qemu {:#04x}, rox {:#04x}\nqemu: {:02x?}\nrox:  {:02x?}\nsource: {}",
            output.stdout[at],
            rox.stdout[at],
            &output.stdout[..output.stdout.len().min(64)],
            &rox.stdout[..rox.stdout.len().min(64)],
            source.display()
        );
    }
}
