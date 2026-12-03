//! RISU-lite: seeded random AArch64 instruction sequences plus a self-contained dump program.
//!
//! The generator deliberately emits assembly mnemonics instead of hand-built encoding words.
//! The cross assembler is already required to build a runnable program, and letting it encode
//! keeps the pool readable while a test decodes every emitted word through rox-a64 to prove the
//! encodings are valid and reachable by the front end.
//!
//! A generated program:
//! 1. sets SP to the middle of a 4 KiB initialized scratch page,
//! 2. loads x0..x30 from a seeded 64-bit pattern and randomizes NZCV,
//! 3. executes 50..500 curated instructions (all branches are forward),
//! 4. writes x0..x30, SP and NZCV as 33 lines of 16 lowercase hex digits to fd 1,
//! 5. exits with status 0.
//!
//! Because both engines execute the same program, a byte difference in that dump is an
//! architectural difference. There is no dependence on libc or the host ABI.

/// Default base seed for the differential runner.
pub const DEFAULT_SEED: u64 = 0x0072_6f78_5f64_6966;
/// Default number of generated programs.
pub const DEFAULT_ITERS: usize = 20;
/// Bytes written by the dump epilogue: 33 values times 16 digits plus newline.
pub const DUMP_BYTES: usize = 33 * 17;

/// xorshift64* with a fixed non-zero state. Deterministic and dependency-free.
#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    /// Create a generator. Zero is remapped so the sequence never degenerates.
    pub fn new(seed: u64) -> Self {
        Rng {
            state: if seed == 0 {
                0x9e37_79b9_7f4a_7c15
            } else {
                seed
            },
        }
    }

    /// Next 64-bit value.
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// Uniform value in [0, bound). Zero bound returns zero.
    pub fn below(&mut self, bound: u64) -> u64 {
        if bound == 0 {
            return 0;
        }
        self.next_u64() % bound
    }

    /// Uniform value in [low, high] inclusive. Returns low when high < low.
    pub fn range(&mut self, low: i64, high: i64) -> i64 {
        if high <= low {
            return low;
        }
        low + self.below((high - low + 1) as u64) as i64
    }

    /// Pick one element of a non-empty slice.
    pub fn pick<'a, T>(&mut self, values: &'a [T]) -> &'a T {
        &values[self.below(values.len() as u64) as usize]
    }
}

/// A conditional-select condition mnemonic.
const CONDITIONS: [&str; 16] = [
    "eq", "ne", "cs", "cc", "mi", "pl", "vs", "vc", "hi", "ls", "ge", "lt", "gt", "le", "al", "nv",
];

/// Logical-immediate values that aarch64 encodes naturally.
const LOGICAL_IMM64: [u64; 16] = [
    0x1,
    0x3,
    0xff,
    0xffff,
    0xffff_ffff,
    0x5555_5555_5555_5555,
    0xaaaa_aaaa_aaaa_aaaa,
    0x0f0f_0f0f_0f0f_0f0f,
    0xf0f0_f0f0_f0f0_f0f0,
    0x00ff_00ff_00ff_00ff,
    0xff00_ff00_ff00_ff00,
    0xffff_0000_ffff_0000,
    0x0000_ffff_0000_ffff,
    0xf0f0_f0f0_f0f0_f0f0,
    0x8000_0000_0000_0000,
    0x7fff_ffff_ffff_ffff,
];

/// One branch form. All targets are item indices; the renderer emits labels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BranchKind {
    /// B
    B,
    /// BL
    Bl,
    /// B.condition
    Cond(u8),
    /// CBZ
    Cbz,
    /// CBNZ
    Cbnz,
    /// TBZ
    Tbz(u8),
    /// TBNZ
    Tbnz(u8),
    /// BR (with a preceding ADR)
    Br,
    /// BLR (with a preceding ADR)
    Blr,
}

impl BranchKind {
    /// Number of instruction words this branch item contributes.
    pub const fn width(self) -> usize {
        match self {
            BranchKind::Br | BranchKind::Blr => 2,
            _ => 1,
        }
    }
}

/// One shrinkable sequence item: either plain instructions or one branch.
#[derive(Clone, Debug)]
pub struct Item {
    /// Plain instruction lines (one instruction each), empty for a branch item.
    pub lines: Vec<String>,
    /// Branch form when this item is a branch.
    pub branch: Option<BranchKind>,
    /// Resolved forward target item index. Equal to the item count means the end label.
    pub target: Option<usize>,
}

impl Item {
    /// Number of guest instruction words contributed by this item.
    pub fn width(&self) -> usize {
        if let Some(branch) = self.branch {
            branch.width()
        } else {
            self.lines.len()
        }
    }
}

/// A generated differential-test program.
#[derive(Clone, Debug)]
pub struct Program {
    /// Seed used to build this program.
    pub seed: u64,
    /// Initial x0..x30.
    pub init: [u64; 31],
    /// Initial NZCV, already shifted into architectural bit positions.
    pub nzcv: u32,
    /// Initial contents of the 4 KiB scratch page.
    pub data: [u64; 512],
    /// Instruction sequence items.
    pub items: Vec<Item>,
}

impl Program {
    /// Generate a deterministic program from a seed.
    pub fn generate(seed: u64) -> Program {
        let mut rng = Rng::new(seed);
        let mut init = [0u64; 31];
        for value in &mut init {
            *value = rng.next_u64();
        }
        let nzcv = ((rng.below(16) as u32) << 28) & 0xf000_0000;
        let mut data = [0u64; 512];
        for value in &mut data {
            *value = rng.next_u64();
        }
        let target_len = 50 + rng.below(451) as usize;
        let mut items: Vec<Item> = Vec::new();
        let mut total = 0usize;
        let mut sp_delta = 0i64;
        while total < target_len {
            let index = items.len();
            let item = generate_item(&mut rng, index, &mut sp_delta);
            total += item.width();
            items.push(item);
        }
        let end = items.len();
        for item in &mut items {
            if let Some(target) = item.target {
                item.target = Some(target.min(end));
            }
        }
        Program {
            seed,
            init,
            nzcv,
            data,
            items,
        }
    }

    /// Total number of guest instruction words in the sequence.
    pub fn instruction_count(&self) -> usize {
        self.items.iter().map(Item::width).sum()
    }

    /// Render the complete self-contained assembly source.
    pub fn source(&self) -> String {
        let mut out = String::new();
        out.push_str("// generated by rox-difftest; do not edit\n");
        out.push_str(".arch armv8-a\n.text\n.global _start\n.global seq_start\n.global seq_end\n");
        out.push_str("_start:\n");
        out.push_str("    ldr x17, =scratch\n");
        out.push_str("    add x17, x17, #2048\n");
        out.push_str("    mov sp, x17\n");
        out.push_str(&format!(
            "    ldr x17, ={:#018x}\n    msr nzcv, x17\n",
            self.nzcv as u64
        ));
        for (reg, value) in self.init.iter().enumerate() {
            out.push_str(&format!("    ldr x{reg}, ={value:#018x}\n"));
        }
        out.push_str("seq_start:\n");
        for (index, item) in self.items.iter().enumerate() {
            out.push_str(&format!(".Lseq_{index}:\n"));
            for line in self.render_item(index, item) {
                out.push_str("    ");
                out.push_str(&line);
                out.push('\n');
            }
        }
        let end = self.items.len();
        out.push_str(&format!(".Lseq_{end}:\n"));
        out.push_str("seq_end:\n");
        out.push_str(DUMP_CODE);
        out.push_str("\n.data\n.align 12\nscratch:\n");
        for value in &self.data {
            out.push_str(&format!("    .quad {value:#018x}\n"));
        }
        out.push_str("outbuf:\n    .space 600\n");
        out
    }

    fn render_item(&self, index: usize, item: &Item) -> Vec<String> {
        let Some(branch) = item.branch else {
            return item.lines.clone();
        };
        let target = item
            .target
            .unwrap_or(self.items.len())
            .min(self.items.len());
        match branch {
            BranchKind::B => vec![format!("b .Lseq_{target}")],
            BranchKind::Bl => vec![format!("bl .Lseq_{target}")],
            BranchKind::Cond(cond) => {
                vec![format!(
                    "b.{} .Lseq_{target}",
                    CONDITIONS[(cond & 15) as usize]
                )]
            }
            BranchKind::Cbz => vec![format!("cbz x{}, .Lseq_{target}", (index * 7 + 3) % 31)],
            BranchKind::Cbnz => vec![format!("cbnz x{}, .Lseq_{target}", (index * 11 + 5) % 31)],
            BranchKind::Tbz(bit) => vec![format!(
                "tbz x{}, #{}, .Lseq_{target}",
                (index * 13 + 1) % 31,
                bit & 63
            )],
            BranchKind::Tbnz(bit) => vec![format!(
                "tbnz x{}, #{}, .Lseq_{target}",
                (index * 17 + 2) % 31,
                bit & 63
            )],
            BranchKind::Br => vec![format!("adr x17, .Lseq_{target}"), "br x17".into()],
            BranchKind::Blr => vec![format!("adr x17, .Lseq_{target}"), "blr x17".into()],
        }
    }

    /// Return a copy with the given sequence items.
    pub fn with_items(&self, items: Vec<Item>) -> Program {
        Program {
            seed: self.seed,
            init: self.init,
            nzcv: self.nzcv,
            data: self.data,
            items,
        }
    }
}

fn reg(rng: &mut Rng) -> u64 {
    rng.below(31)
}

fn x(reg: u64) -> String {
    format!("x{}", reg % 31)
}

fn w(reg: u64) -> String {
    format!("w{}", reg % 31)
}

fn cond(rng: &mut Rng) -> u8 {
    // AL/NV are rejected by several conditional aliases; keep to the fourteen real conditions.
    rng.below(14) as u8
}

/// Generate one plain (non-branch) A64 instruction line for the fuzz harness.
///
/// Branch items are retried a bounded number of times because the fuzzer shrinks individual
/// instruction lines and a branch would need label fix-ups across the whole sequence.
pub(crate) fn random_a64_lines(rng: &mut Rng, index: usize, sp_delta: &mut i64) -> Vec<String> {
    for attempt in 0..8 {
        let item = generate_item(rng, index + attempt, sp_delta);
        if item.branch.is_none() && !item.lines.is_empty() {
            return item.lines;
        }
    }
    vec!["nop".into()]
}

fn generate_item(rng: &mut Rng, index: usize, sp_delta: &mut i64) -> Item {
    let category = rng.below(100);
    match category {
        0..=34 => plain(generate_alu(rng)),
        35..=44 => plain(generate_shift(rng)),
        45..=54 => plain(generate_cond(rng)),
        55..=66 => generate_branch(rng, index),
        67..=84 => plain(generate_memory(rng, sp_delta)),
        85..=91 => plain(generate_system(rng)),
        _ => plain(generate_muldiv(rng)),
    }
}

fn plain(lines: Vec<String>) -> Item {
    Item {
        lines,
        branch: None,
        target: None,
    }
}

fn generate_alu(rng: &mut Rng) -> Vec<String> {
    let wide = rng.below(2) == 0;
    let d = reg(rng);
    let n = reg(rng);
    let m = reg(rng);
    let (xd, xn, xm) = if wide {
        (x(d), x(n), x(m))
    } else {
        (w(d), w(n), w(m))
    };
    match rng.below(7) {
        0 => {
            let op = rng.pick(&["add", "adds", "sub", "subs"]);
            let shift = rng.pick(&["lsl", "lsr", "asr"]);
            let amount = rng.below(if wide { 64 } else { 32 });
            vec![format!("{op} {xd}, {xn}, {xm}, {shift} #{amount}")]
        }
        1 => {
            let op = rng.pick(&["add", "adds", "sub", "subs"]);
            let imm = rng.below(4096);
            let shift = if rng.below(4) == 0 { ", lsl #12" } else { "" };
            vec![format!("{op} {xd}, {xn}, #{imm}{shift}")]
        }
        2 => {
            let op = rng.pick(&["add", "adds", "sub", "subs"]);
            let extend = if wide {
                rng.pick(&[
                    "uxtb", "uxth", "uxtw", "uxtx", "sxtb", "sxth", "sxtw", "sxtx",
                ])
            } else {
                rng.pick(&["uxtb", "uxth", "sxtb", "sxth"])
            };
            let amount = rng.below(5);
            vec![format!("{op} {xd}, {xn}, {xm}, {extend} #{amount}")]
        }
        3 => {
            let op = rng.pick(&["and", "orr", "eor", "bic", "orn", "eon", "ands", "bics"]);
            if rng.below(2) == 0 {
                vec![format!("{op} {xd}, {xn}, {xm}")]
            } else {
                let shift = rng.pick(&["lsl", "lsr", "asr", "ror"]);
                let amount = rng.below(if wide { 64 } else { 32 });
                vec![format!("{op} {xd}, {xn}, {xm}, {shift} #{amount}")]
            }
        }
        4 => {
            let op = rng.pick(&["and", "orr", "eor", "ands"]);
            if wide {
                let imm = rng.pick(&LOGICAL_IMM64);
                vec![format!("{op} {xd}, {xn}, {imm:#018x}")]
            } else {
                const LOGICAL_IMM32: [u64; 15] = [
                    0x1,
                    0x3,
                    0xff,
                    0xffff,
                    0x5555_5555,
                    0xaaaa_aaaa,
                    0x0f0f_0f0f,
                    0xf0f0_f0f0,
                    0x00ff_00ff,
                    0xff00_ff00,
                    0xffff_0000,
                    0x0000_ffff,
                    0xf0f0_f0f0,
                    0x8000_0000,
                    0x7fff_ffff,
                ];
                let imm = *rng.pick(&LOGICAL_IMM32);
                vec![format!("{op} {xd}, {xn}, {imm:#010x}")]
            }
        }
        5 => {
            let op = rng.pick(&["adc", "adcs", "sbc", "sbcs"]);
            vec![format!("{op} {xd}, {xn}, {xm}")]
        }
        _ => {
            let op = *rng.pick(&["cmp", "cmn", "tst"]);
            if op == "tst" {
                vec![format!("tst {xn}, {xm}")]
            } else {
                vec![format!("{op} {xn}, {xm}")]
            }
        }
    }
}

fn generate_shift(rng: &mut Rng) -> Vec<String> {
    let wide = rng.below(2) == 0;
    let d = reg(rng);
    let n = reg(rng);
    let m = reg(rng);
    match rng.below(5) {
        0 => {
            let op = rng.pick(&["lslv", "lsrv", "asrv", "rorv"]);
            if wide {
                vec![format!("{op} {}, {}, {}", x(d), x(n), x(m))]
            } else {
                let op = &op[..3];
                vec![format!("{op} {}, {}, {}", w(d), w(n), w(m))]
            }
        }
        1 => {
            let op = *rng.pick(&["clz", "cls", "rbit", "rev16", "rev32", "rev"]);
            if wide {
                vec![format!("{op} {}, {}", x(d), x(n))]
            } else {
                let op = if op == "rev32" { "rev" } else { op };
                vec![format!("{op} {}, {}", w(d), w(n))]
            }
        }
        2 => {
            // Include the exact BFI/BFXIL forms that used to be mis-placed, plus random ones.
            match rng.below(6) {
                0 => {
                    return vec![format!("bfxil {}, {}, #15, #16", w(d), w(n))];
                }
                1 => {
                    return vec![format!("bfxil {}, {}, #8, #8", x(d), x(n))];
                }
                2 => {
                    return vec![format!("bfi {}, {}, #20, #12", x(d), x(n))];
                }
                _ => {}
            }
            let op = *rng.pick(&["ubfx", "sbfx", "bfi", "bfxil", "ubfiz", "sbfiz"]);
            let bits = if wide { 64 } else { 32 };
            let lsb = rng.below(bits);
            let width = 1 + rng.below(bits - lsb);
            if wide {
                vec![format!("{op} {}, {}, #{lsb}, #{width}", x(d), x(n))]
            } else {
                vec![format!("{op} {}, {}, #{lsb}, #{width}", w(d), w(n))]
            }
        }
        3 => {
            // Both widths are enabled now that T0 masks Rn/Rm to the operation width before
            // concatenating (the W form used to leak Rm's high half for lsb > 0).
            let lsb = rng.below(if wide { 64 } else { 32 });
            if wide {
                vec![format!("extr {}, {}, {}, #{lsb}", x(d), x(n), x(m))]
            } else {
                vec![format!("extr {}, {}, {}, #{lsb}", w(d), w(n), w(m))]
            }
        }
        _ => {
            let op = rng.pick(&["movz", "movn", "movk"]);
            let imm = rng.below(65536);
            let shift = *rng.pick(&[0, 16, 32, 48]);
            let shift = if !wide && shift >= 32 { 0 } else { shift };
            if shift == 0 {
                vec![format!("{op} {}, #{imm}", if wide { x(d) } else { w(d) })]
            } else {
                vec![format!(
                    "{op} {}, #{imm}, lsl #{shift}",
                    if wide { x(d) } else { w(d) }
                )]
            }
        }
    }
}

fn generate_cond(rng: &mut Rng) -> Vec<String> {
    let wide = rng.below(2) == 0;
    let d = reg(rng);
    let n = reg(rng);
    let m = reg(rng);
    let cc = CONDITIONS[cond(rng) as usize];
    match rng.below(3) {
        0 => {
            let op = *rng.pick(&["csel", "csinc", "csinv", "csneg"]);
            if wide {
                vec![format!("{op} {}, {}, {}, {cc}", x(d), x(n), x(m))]
            } else {
                vec![format!("{op} {}, {}, {}, {cc}", w(d), w(n), w(m))]
            }
        }
        1 => {
            let op = *rng.pick(&["ccmp", "ccmn"]);
            let nzcv = rng.below(16);
            if rng.below(2) == 0 {
                vec![format!(
                    "{op} {}, {}, #{nzcv}, {cc}",
                    if wide { x(n) } else { w(n) },
                    if wide { x(m) } else { w(m) }
                )]
            } else {
                let imm = rng.below(32);
                vec![format!(
                    "{op} {}, #{imm}, #{nzcv}, {cc}",
                    if wide { x(n) } else { w(n) }
                )]
            }
        }
        _ => {
            let op = *rng.pick(&["cset", "csetm", "cinc", "cinv", "cneg"]);
            match op {
                "cset" | "csetm" => {
                    vec![format!("{op} {}, {cc}", if wide { x(d) } else { w(d) })]
                }
                _ => {
                    if wide {
                        vec![format!("{op} {}, {}, {cc}", x(d), x(n))]
                    } else {
                        vec![format!("{op} {}, {}, {cc}", w(d), w(n))]
                    }
                }
            }
        }
    }
}

fn generate_branch(rng: &mut Rng, index: usize) -> Item {
    let kind = match rng.below(9) {
        0 => BranchKind::B,
        1 => BranchKind::Bl,
        2 | 3 => BranchKind::Cond(cond(rng)),
        4 => BranchKind::Cbz,
        5 => BranchKind::Cbnz,
        6 => BranchKind::Tbz(rng.below(64) as u8),
        7 => BranchKind::Tbnz(rng.below(64) as u8),
        _ => {
            if rng.below(2) == 0 {
                BranchKind::Br
            } else {
                BranchKind::Blr
            }
        }
    };
    let skip = rng.below(3) as usize;
    Item {
        lines: Vec::new(),
        branch: Some(kind),
        target: Some(index + 1 + skip),
    }
}

fn generate_memory(rng: &mut Rng, sp_delta: &mut i64) -> Vec<String> {
    let rt = reg(rng);
    let rt2 = reg(rng);
    match rng.below(9) {
        0 => {
            let off = rng.below(257) * 8;
            vec![format!("str {}, [sp, #{off}]", x(rt))]
        }
        1 => {
            let off = rng.below(257) * 8;
            vec![format!("ldr {}, [sp, #{off}]", x(rt))]
        }
        2 => {
            let off = rng.below(257) * 4;
            vec![format!("str {}, [sp, #{off}]", w(rt))]
        }
        3 => {
            let off = rng.below(257) * 4;
            vec![format!("ldr {}, [sp, #{off}]", w(rt))]
        }
        4 => {
            let size = rng.pick(&["b", "h"]);
            let off = rng.below(129) * if *size == "b" { 1 } else { 2 };
            let signed = rng.below(2) == 0;
            let load = rng.below(2) == 0;
            match (signed, load) {
                (false, true) => vec![format!("ldr{size} {}, [sp, #{off}]", w(rt))],
                (false, false) => vec![format!("str{size} {}, [sp, #{off}]", w(rt))],
                (true, true) => vec![format!("ldrs{size} {}, [sp, #{off}]", x(rt))],
                (true, false) => vec![format!("str{size} {}, [sp, #{off}]", w(rt))],
            }
        }
        5 => {
            let off = rng.range(-240, 240) & !7;
            let load = rng.below(2) == 0;
            let op = if load { "ldur" } else { "stur" };
            vec![format!("{op} {}, [sp, #{off}]", x(rt))]
        }
        6 => {
            let off = rng.range(-248, 248) & !7;
            let load = rng.below(2) == 0;
            let op = if load { "ldp" } else { "stp" };
            vec![format!("{op} {}, {}, [sp, #{off}]", x(rt), x(rt2))]
        }
        7 => {
            let off = rng.range(-124, 124) & !3;
            let load = rng.below(2) == 0;
            let op = if load { "ldp" } else { "stp" };
            vec![format!("{op} {}, {}, [sp, #{off}]", w(rt), w(rt2))]
        }
        _ => {
            let imm = rng.range(-48, 48) & !7;
            if *sp_delta + imm < -512 || *sp_delta + imm > 512 {
                let off = rng.below(129) * 8;
                return vec![format!("ldr {}, [sp, #{off}]", x(rt))];
            }
            *sp_delta += imm;
            let load = rng.below(2) == 0;
            if rng.below(2) == 0 {
                let op = if load { "ldr" } else { "str" };
                vec![format!("{op} {}, [sp, #{imm}]!", x(rt))]
            } else {
                let op = if load { "ldr" } else { "str" };
                vec![format!("{op} {}, [sp], #{imm}", x(rt))]
            }
        }
    }
}

fn generate_system(rng: &mut Rng) -> Vec<String> {
    let r = reg(rng);
    match rng.below(9) {
        0 => vec!["nop".into()],
        1 => vec!["yield".into()],
        2 => vec!["isb".into()],
        3 => vec!["dsb sy".into()],
        4 => vec!["dmb sy".into()],
        5 => vec!["clrex".into()],
        6 => vec![format!("mrs {}, nzcv", x(r))],
        7 => vec![format!("msr nzcv, {}", x(r))],
        _ => vec!["nop".into()],
    }
}

fn generate_muldiv(rng: &mut Rng) -> Vec<String> {
    let wide = rng.below(2) == 0;
    let d = reg(rng);
    let n = reg(rng);
    let m = reg(rng);
    let a = reg(rng);
    match rng.below(7) {
        0 => {
            if wide {
                vec![format!("madd {}, {}, {}, {}", x(d), x(n), x(m), x(a))]
            } else {
                vec![format!("madd {}, {}, {}, {}", w(d), w(n), w(m), w(a))]
            }
        }
        1 => {
            if wide {
                vec![format!("msub {}, {}, {}, {}", x(d), x(n), x(m), x(a))]
            } else {
                vec![format!("msub {}, {}, {}, {}", w(d), w(n), w(m), w(a))]
            }
        }
        2 => {
            if wide {
                vec![format!("mul {}, {}, {}", x(d), x(n), x(m))]
            } else {
                vec![format!("mul {}, {}, {}", w(d), w(n), w(m))]
            }
        }
        3 => {
            if wide {
                let op = *rng.pick(&["smulh", "umulh"]);
                vec![format!("{op} {}, {}, {}", x(d), x(n), x(m))]
            } else {
                vec![format!("mul {}, {}, {}", w(d), w(n), w(m))]
            }
        }
        4 | 5 => {
            let op = *rng.pick(&["sdiv", "udiv"]);
            if wide {
                vec![format!("{op} {}, {}, {}", x(d), x(n), x(m))]
            } else {
                vec![format!("{op} {}, {}, {}", w(d), w(n), w(m))]
            }
        }
        _ => {
            let op = rng.pick(&["lslv", "lsrv", "asrv", "rorv"]);
            if wide {
                vec![format!("{op} {}, {}, {}", x(d), x(n), x(m))]
            } else {
                let op = &op[..3];
                vec![format!("{op} {}, {}, {}", w(d), w(n), w(m))]
            }
        }
    }
}

/// Fixed epilogue: save x0..x30/SP/NZCV, format 33 lines of hex, write(1, buf, 561), exit(0).
const DUMP_CODE: &str = "    stp x0, x1, [sp, #0]
    stp x2, x3, [sp, #16]
    stp x4, x5, [sp, #32]
    stp x6, x7, [sp, #48]
    stp x8, x9, [sp, #64]
    stp x10, x11, [sp, #80]
    stp x12, x13, [sp, #96]
    stp x14, x15, [sp, #112]
    stp x16, x17, [sp, #128]
    stp x18, x19, [sp, #144]
    stp x20, x21, [sp, #160]
    stp x22, x23, [sp, #176]
    stp x24, x25, [sp, #192]
    stp x26, x27, [sp, #208]
    stp x28, x29, [sp, #224]
    str x30, [sp, #240]
    mov x16, sp
    str x16, [sp, #248]
    mrs x16, nzcv
    str x16, [sp, #256]
    mov x19, sp
    ldr x20, =outbuf
    mov x21, #33
.Lfmt_outer:
    ldr x22, [x19], #8
    mov x23, #16
.Lfmt_nibble:
    lsr x24, x22, #60
    lsl x22, x22, #4
    cmp x24, #9
    b.hi 3f
    add x24, x24, #48
    b 4f
3:
    add x24, x24, #87
4:
    strb w24, [x20], #1
    subs x23, x23, #1
    b.ne .Lfmt_nibble
    mov w24, #10
    strb w24, [x20], #1
    subs x21, x21, #1
    b.ne .Lfmt_outer
    ldr x1, =outbuf
    mov x0, #1
    mov x2, #561
    mov x8, #64
    svc #0
    mov x0, #0
    mov x8, #93
    svc #0
";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rng_is_deterministic_and_not_degenerate() {
        let mut a = Rng::new(42);
        let mut b = Rng::new(42);
        let mut c = Rng::new(43);
        let mut different = false;
        for _ in 0..32 {
            let x = a.next_u64();
            assert_eq!(x, b.next_u64());
            if x != c.next_u64() {
                different = true;
            }
        }
        assert!(different);
        assert_eq!(Rng::new(0).next_u64(), Rng::new(0).next_u64());
    }

    #[test]
    fn generation_is_reproducible() {
        let a = Program::generate(0x1234_5678);
        let b = Program::generate(0x1234_5678);
        assert_eq!(a.source(), b.source());
        assert_eq!(a.instruction_count(), b.instruction_count());
        assert_eq!(a.init, b.init);
        assert_ne!(a.source(), Program::generate(0x1234_5679).source());
    }

    #[test]
    fn sequences_are_in_range_and_terminate() {
        for seed in 0..32 {
            let program = Program::generate(seed);
            assert!(
                (50..=600).contains(&program.instruction_count()),
                "seed {seed}: {} instructions",
                program.instruction_count()
            );
            assert!(!program.items.is_empty());
            // Every branch is forward or points at the end label.
            for (index, item) in program.items.iter().enumerate() {
                if let Some(target) = item.target {
                    assert!(
                        target > index && target <= program.items.len(),
                        "seed {seed}: branch {index} -> {target} is not forward"
                    );
                }
            }
        }
    }

    #[test]
    fn pool_covers_every_required_class() {
        let mut saw_alu = false;
        let mut saw_shift = false;
        let mut saw_cond = false;
        let mut saw_branch = false;
        let mut saw_memory = false;
        let mut saw_system = false;
        let mut saw_muldiv = false;
        for seed in 0..16 {
            let text = Program::generate(seed).source();
            saw_alu |= text.contains("adds ") || text.contains("eor ");
            saw_shift |= text.contains("ubfx ") || text.contains("movz ");
            saw_cond |= text.contains("csel ") || text.contains("ccmp ");
            saw_branch |= text.contains("b.") || text.contains("cbz ");
            saw_memory |= text.contains("ldr ") || text.contains("stp ");
            saw_system |= text.contains("nop") || text.contains("msr nzcv");
            saw_muldiv |= text.contains("udiv ") || text.contains("madd ");
        }
        assert!(saw_alu && saw_shift && saw_cond && saw_branch);
        assert!(saw_memory && saw_system && saw_muldiv);
    }

    #[test]
    fn source_has_fixed_dump_contract() {
        let program = Program::generate(7);
        let text = program.source();
        assert!(text.contains(".global seq_start"));
        assert!(text.contains(".global seq_end"));
        assert!(text.contains("mov x2, #561"));
        assert!(text.contains("mov x8, #64"));
        assert!(text.contains("mov x8, #93"));
        assert!(text.contains(".Lfmt_outer:"));
        // 33 values are spilled before formatting.
        assert!(text.contains("stp x0, x1, [sp, #0]"));
        assert!(text.contains("str x30, [sp, #240]"));
        assert!(text.contains("str x16, [sp, #248]"));
        assert!(text.contains("str x16, [sp, #256]"));
    }

    #[test]
    fn render_branch_forms_use_labels() {
        let items = vec![
            Item {
                lines: Vec::new(),
                branch: Some(BranchKind::B),
                target: Some(1),
            },
            Item {
                lines: Vec::new(),
                branch: Some(BranchKind::Br),
                target: Some(2),
            },
            Item {
                lines: vec!["nop".into()],
                branch: None,
                target: None,
            },
        ];
        let program = Program {
            seed: 0,
            init: [0; 31],
            nzcv: 0,
            data: [0; 512],
            items,
        };
        let text = program.source();
        assert!(text.contains("b .Lseq_1"));
        assert!(text.contains("adr x17, .Lseq_2"));
        assert!(text.contains("br x17"));
    }
}
