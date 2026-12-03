//! `rox-asm` — a table-driven x86-64 encoder for the rox JITs (T1 and T2).
//!
//! The encoder is deliberately small, allocation-light and **panic-free**: every emitter returns
//! `Result<(), Error>`, and malformed input (a bad register number, an immediate that does not
//! fit, a high-byte register that would need a REX prefix, `rsp` as a SIB index, an unbound
//! label) is reported as an `Err`, never as a panic. This matters because the translator runs on
//! untrusted guest input.
//!
//! # Scope
//!
//! Legacy (one-, two- and three-byte opcode) forms and the 128-bit VEX forms needed by the T1
//! template JIT:
//!
//! * data movement: `mov` (reg/reg, reg/imm, reg/mem, mem/reg, mem/imm), `lea`, `movzx`,
//!   `movsx`, `movsxd`;
//! * integer ALU: `add`, `or`, `and`, `sub`, `xor`, `cmp`, `test` in every operand form;
//! * unary: `inc`, `dec`, `neg`, `not`;
//! * multiply/divide: `imul` (one-, two- and three-operand), `mul`, `div`, `idiv`;
//! * shifts/rotates: `rol`, `ror`, `rcl`, `rcr`, `shl`, `shr`, `sar` by 1, by imm8 or by `cl`;
//! * `setcc`, `cmovcc`, `jcc`, `jmp`, `call` (direct and indirect);
//! * stack and misc: `push`, `pop`, `ret`, `nop`, `syscall`, `cpuid`, `rdtsc`, `endbr64`,
//!   `ud2`, `int3`;
//! * VEX: `vmovdqu`, `vmovdqa`, `vpaddb/w/d/q`, `vpxor`, `vpcmpeqb/w/d/q`, `vpshufb`,
//!   `vzeroupper`.
//!
//! Not implemented yet: EVEX, REX2/APX, x87, MMX, 16/32-bit addressing, segment prefixes.
//!
//! # Encoding rules that are easy to get wrong
//!
//! The encoder owns these so that callers do not have to:
//!
//! * REX.W/R/X/B are derived from the operand widths and register numbers.
//! * `rbp`/`r13` as a base always get an explicit `disp8 = 0` (mod=01); `[rbp]` is not
//!   encodable with mod=00.
//! * `rsp`/`r12` as a base force a SIB byte; `rsp` as an *index* is rejected, because the
//!   encoding means "no index" (`r12` as an index is legal and gets REX.X).
//! * a disp8 is used whenever the displacement fits in `i8`, otherwise disp32.
//! * byte registers 4..=7 (`spl`/`bpl`/`sil`/`dil`) force a REX prefix; a high-byte
//!   register (`ah`/`ch`/`dh`/`bh`) combined with anything that needs a REX prefix is an
//!   error, because the same encoding byte would name a different register.
//! * immediates are emitted at the shortest width that preserves the value, and `mov r64, imm`
//!   uses the zero-extending 32-bit form when the value fits in `u32`.
//!
//! # Labels and relocations
//!
//! A [`Label`] is an id; [`Assembler::bind`] binds it to the current code offset. Direct
//! branches (`jmp`, `jcc`, `call`) and RIP-relative `lea` references become 32-bit
//! self-relative fixups that [`Assembler::finish`] resolves; a label that is referenced but
//! never bound is an error, reported before any code runs. References to code addresses that are
//! only known once the code cache is mapped (an absolute helper address, for example) are
//! reported as [`Relocation`]s: the site, the label, an addend and a width. [`Code`] also
//! carries the offset of every bound label, and [`Code::resolve_absolute`] patches absolute
//! relocations once the caller knows where the block was placed.
//!
//! # Example
//!
//! ```
//! use rox_asm::{Assembler, Cond, Reg};
//!
//! // add rax, 1 ; cmp rax, 10 ; jl loop ; ret
//! let mut a = Assembler::new();
//! let loop_head = a.label();
//! a.bind(loop_head)?;
//! a.add_ri(Reg::RAX, 1)?;
//! a.cmp_ri(Reg::RAX, 10)?;
//! a.jcc(Cond::L, loop_head)?;
//! a.ret()?;
//!
//! let code = a.finish()?;
//! assert_eq!(code.bytes(), &[
//!     0x48, 0x83, 0xC0, 0x01,                   // add rax, 1
//!     0x48, 0x83, 0xF8, 0x0A,                   // cmp rax, 10
//!     0x0F, 0x8C, 0xF2, 0xFF, 0xFF, 0xFF,       // jl -14
//!     0xC3,                                     // ret
//! ]);
//! # Ok::<(), rox_asm::Error>(())
//! ```
//!
//! # `no_std`
//!
//! The crate is `no_std` + `alloc` (it needs a `Vec` for the code buffer) and contains no
//! `unsafe` code.

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

extern crate alloc;

mod alu;
mod asm;
mod code;
mod cond;
mod encode;
mod error;
mod label;
mod mem;
mod reg;
mod vex;

pub use alu::{AluOp, ShiftCount, ShiftOp};
pub use asm::{Assembler, Chunk};
pub use code::{Code, RelocKind, Relocation};
pub use cond::Cond;
pub use error::Error;
pub use label::Label;
pub use mem::Mem;
pub use reg::{Reg, Size, Xmm};
pub use vex::{VexOp, VexRm};
