//! Parser for qemu-aarch64 -one-insn-per-tb -d cpu,nochain traces.
//!
//! QEMU prints the guest state before entering each one-instruction translation block. Each
//! snapshot is therefore the architectural state at the start of one guest instruction. rox's
//! T0 tracer emits the same Snapshot shape, so the two streams can be compared instruction by
//! instruction. This is the cheapest useful oracle for the interpreter: it catches wrong
//! operand handling, flag polarity and branch targets without needing real Arm hardware.

/// One guest architectural state sample.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Snapshot {
    pub pc: u64,
    pub x: [u64; 31],
    pub sp: u64,
    pub nzcv: u32,
}

impl Snapshot {
    /// Format one snapshot exactly like QEMU's per-register lines, for golden tests.
    pub fn render(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "PC={:016x} X00={:016x} X01={:016x}\n",
            self.pc, self.x[0], self.x[1]
        ));
        for chunk in 2..31 {
            out.push_str(&format!("X{:02}={:016x} ", chunk, self.x[chunk]));
            if chunk % 4 == 1 {
                out.push('\n');
            }
        }
        out.push_str(&format!("  SP={:016x}\n", self.sp));
        out.push_str(&format!("PSTATE={:08x} -Z-- EL0t\n", self.nzcv));
        out
    }
}

/// A parsed QEMU trace.
#[derive(Clone, Debug, Default)]
pub struct QemuTrace {
    pub snapshots: Vec<Snapshot>,
}

impl QemuTrace {
    pub fn len(&self) -> usize {
        self.snapshots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.snapshots.is_empty()
    }
}

/// Parse a QEMU -d cpu trace.
///
/// Unknown keys are ignored; a line without PC or without any registers is tolerated because
/// QEMU may interleave other log items. A snapshot is only emitted when a PC and an SP were seen.
pub fn parse(text: &str) -> Result<QemuTrace, String> {
    let mut trace = QemuTrace::default();
    let mut pc: Option<u64> = None;
    let mut sp: Option<u64> = None;
    let mut nzcv: u32 = 0;
    let mut x = [0u64; 31];

    let flush = |trace: &mut QemuTrace,
                 pc: &mut Option<u64>,
                 sp: &mut Option<u64>,
                 nzcv: &mut u32,
                 x: &mut [u64; 31]| {
        if let (Some(pc), Some(sp)) = (*pc, *sp) {
            trace.snapshots.push(Snapshot {
                pc,
                x: *x,
                sp,
                nzcv: *nzcv,
            });
        }
        *pc = None;
        *sp = None;
        *nzcv = 0;
        *x = [0u64; 31];
    };

    for line in text.lines() {
        let line = line.trim_start();
        if line.starts_with("PC=") {
            flush(&mut trace, &mut pc, &mut sp, &mut nzcv, &mut x);
        }
        for token in line.split_whitespace() {
            let Some((key, value)) = token.split_once('=') else {
                continue;
            };
            let hex = |v: &str| u64::from_str_radix(v, 16).ok();
            match key {
                "PC" => pc = hex(value),
                "SP" => sp = hex(value),
                "PSTATE" => {
                    if let Some(v) = hex(value) {
                        nzcv = (v as u32) & 0xf000_0000;
                    }
                }
                _ if key.starts_with('X') => {
                    if let Ok(idx) = key[1..].parse::<usize>()
                        && idx < 31
                        && let Some(v) = hex(value)
                    {
                        x[idx] = v;
                    }
                }
                _ => {}
            }
        }
        if line.starts_with("PSTATE=") {
            flush(&mut trace, &mut pc, &mut sp, &mut nzcv, &mut x);
        }
    }
    Ok(trace)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = " PC=0000000000400078 X00=0000000000000001 X01=0000000000400100\n\
X02=0000000000000000 X03=0000000000000000 X04=0000000000000000\n\
X05=0000000000000000 X06=0000000000000000 X07=0000000000000000\n\
X08=0000000000000064 X09=0000000000000000 X10=0000000000000000\n\
X11=0000000000000000 X12=0000000000000000 X13=0000000000000000\n\
X14=0000000000000000 X15=0000000000000000 X16=0000000000000000\n\
X17=0000000000000000 X18=0000000000000000 X19=0000000000000000\n\
X20=0000000000000000 X21=0000000000000000 X22=0000000000000000\n\
X23=0000000000000000 X24=0000000000000000 X25=0000000000000000\n\
X26=0000000000000000 X27=0000000000000000 X28=0000000000000000\n\
X29=0000000000000000 X30=0000000000400078  SP=0000400000800040\n\
PSTATE=40000000 -Z-- EL0t  SVCR=00000000 --  BTYPE=0\n\
 PC=0000000000400080 X00=0000000000000001 X01=0000000000400100\n\
X02=0000000000000000 X03=0000000000000000 X04=0000000000000000\n\
X05=0000000000000000 X06=0000000000000000 X07=0000000000000000\n\
X08=0000000000000064 X09=0000000000000000 X10=0000000000000000\n\
X11=0000000000000000 X12=0000000000000000 X13=0000000000000000\n\
X14=0000000000000000 X15=0000000000000000 X16=0000000000000000\n\
X17=0000000000000000 X18=0000000000000000 X19=0000000000000000\n\
X20=0000000000000000 X21=0000000000000000 X22=0000000000000000\n\
X23=0000000000000000 X24=0000000000000000 X25=0000000000000000\n\
X26=0000000000000000 X27=0000000000000000 X28=0000000000000000\n\
X29=0000000000000000 X30=0000000000400078  SP=0000400000800040\n\
PSTATE=40000000 -Z-- EL0t  SVCR=00000000 --  BTYPE=0\n";

    #[test]
    fn parses_two_snapshots() {
        let t = parse(SAMPLE).unwrap();
        assert_eq!(t.len(), 2);
        assert_eq!(t.snapshots[0].pc, 0x400078);
        assert_eq!(t.snapshots[0].x[0], 1);
        assert_eq!(t.snapshots[0].x[8], 100);
        assert_eq!(t.snapshots[0].sp, 0x4000_0080_0040);
        assert_eq!(t.snapshots[0].nzcv, 0x4000_0000);
        assert_eq!(t.snapshots[1].pc, 0x400080);
    }

    #[test]
    fn ignores_incomplete_stanzas() {
        let text = " PC=0000000000400078 X00=1\n";
        let t = parse(text).unwrap();
        assert!(t.is_empty());
    }

    #[test]
    fn empty_trace_is_ok() {
        assert!(parse("").unwrap().is_empty());
    }
}
