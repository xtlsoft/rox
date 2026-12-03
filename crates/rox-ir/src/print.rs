//! Textual IR printer for debugging and golden tests.
//!
//! The format is stable enough for goldens but not a parser contract. It is total: malformed ids,
//! missing terminators and invalid maps print as placeholders instead of panicking. Writing to a
//! `String` cannot fail; writing to a caller-supplied `fmt::Write` propagates its errors.

use alloc::format;
use alloc::string::String;
use core::fmt::{self, Write as _};

use crate::constant::Constant;
use crate::id::{BlockId, InstId, RecoveryMapId, StateMapId, ValueId};
use crate::ir::{
    CallTarget, FpConvertOp, Function, InstKind, LiveSet, MemAttrs, StateEntry, StateLocation,
    Terminator,
};
use crate::ty::Type;

/// A printer for one function.
#[derive(Clone, Debug)]
pub struct Printer<'a> {
    function: &'a Function,
}

impl<'a> Printer<'a> {
    /// Creates a printer.
    pub const fn new(function: &'a Function) -> Self {
        Printer { function }
    }

    /// Writes the function to `out`.
    pub fn write_to(&self, out: &mut impl fmt::Write) -> fmt::Result {
        self.write_header(out)?;
        for block in self.function.blocks() {
            self.write_block_header(out, block.id())?;
            for inst in block.insts() {
                self.write_inst(out, *inst)?;
            }
            self.write_terminator(out, block.id())?;
        }
        writeln!(out, "}}")?;
        for index in 0..self.function.state_map_count() {
            self.write_state_map(out, StateMapId::from_raw(index as u32))?;
        }
        for index in 0..self.function.recovery_map_count() {
            self.write_recovery_map(out, RecoveryMapId::from_raw(index as u32))?;
        }
        Ok(())
    }

    /// Renders the function to a `String`.
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        let _ = self.write_to(&mut out);
        out
    }

    fn write_header(&self, out: &mut impl fmt::Write) -> fmt::Result {
        write!(
            out,
            "func @{} live=[{}]",
            self.function.name(),
            live_text(self.function.live_out())
        )?;
        out.write_str(" returns=[")?;
        for (index, ty) in self.function.return_types().iter().enumerate() {
            if index != 0 {
                out.write_str(", ")?;
            }
            write!(out, "{ty}")?;
        }
        writeln!(
            out,
            "] z={} p={} {{",
            self.function.z_type(),
            self.function.p_type()
        )
    }

    fn write_block_header(&self, out: &mut impl fmt::Write, block: BlockId) -> fmt::Result {
        write!(out, "{block}")?;
        let params = self.function.block_params(block).unwrap_or(&[]);
        if !params.is_empty() {
            out.write_str("(")?;
            for (index, param) in params.iter().enumerate() {
                if index != 0 {
                    out.write_str(", ")?;
                }
                write!(out, "%{param}")?;
                if let Some(ty) = self.function.value_type(*param) {
                    write!(out, ": {ty}")?;
                }
            }
            out.write_str(")")?;
        }
        writeln!(out, ":")
    }

    fn write_inst(&self, out: &mut impl fmt::Write, id: InstId) -> fmt::Result {
        let Some(inst) = self.function.inst(id) else {
            return writeln!(out, "  <missing {id}>");
        };
        out.write_str("  ")?;
        let result = inst.result();
        if let Some(result) = result {
            write!(out, "%{result} = ")?;
        }
        let kind = inst.kind();
        self.write_kind(
            out,
            kind,
            result.and_then(|value| self.function.value_type(value)),
        )?;
        if let Some(result) = result
            && let Some(ty) = self.function.value_type(result)
        {
            write!(out, " : {ty}")?;
        }
        writeln!(out)
    }

    fn write_kind(
        &self,
        out: &mut impl fmt::Write,
        kind: InstKind,
        result_ty: Option<Type>,
    ) -> fmt::Result {
        match kind {
            InstKind::Constant(value) => {
                out.write_str("const ")?;
                self.write_constant(out, value)
            }
            InstKind::Binary { op, lhs, rhs } => {
                write!(out, "{} %{lhs}, %{rhs}", op.name())
            }
            InstKind::Unary { op, operand } => write!(out, "{} %{operand}", op.name()),
            InstKind::Shift { op, value, amount } => {
                write!(out, "{} %{value}, %{amount}", op.name())
            }
            InstKind::Rotate { op, value, amount } => {
                write!(out, "{} %{value}, %{amount}", op.name())
            }
            InstKind::ReverseBytes { value, group } => {
                write!(out, "rev-bytes %{value} group={group}")
            }
            InstKind::Compare { pred, lhs, rhs } => {
                write!(out, "icmp.{} %{lhs}, %{rhs}", pred.name())
            }
            InstKind::Select {
                cond,
                then_value,
                else_value,
            } => write!(out, "select %{cond}, %{then_value}, %{else_value}"),
            InstKind::Cast { op, value } => write!(out, "{} %{value}", op.name()),
            InstKind::Bitcast { value } => write!(out, "bitcast %{value}"),
            InstKind::Load { addr, mem } => {
                write!(out, "load %{addr} ")?;
                write_mem(out, &mem)
            }
            InstKind::Store { addr, value, mem } => {
                write!(out, "store %{addr}, %{value} ")?;
                write_mem(out, &mem)
            }
            InstKind::AtomicRmw {
                op,
                addr,
                operand,
                operand2,
                mem,
            } => {
                write!(out, "atomic.{}.{} %{addr}, %{operand}", op.name(), mem.size)?;
                if let Some(operand2) = operand2 {
                    write!(out, ", %{operand2}")?;
                }
                write!(out, " ")?;
                write_mem(out, &mem)
            }
            InstKind::ExclusiveLoad { addr, mem } => {
                write!(out, "ldxr.{} %{addr} ", mem.size)?;
                write_mem(out, &mem)
            }
            InstKind::ExclusiveStore { addr, value, mem } => {
                write!(out, "stxr.{} %{addr}, %{value} ", mem.size)?;
                write_mem(out, &mem)
            }
            InstKind::GetState { key } => write!(out, "get-state {}", key.name()),
            InstKind::SetState { key, value } => {
                write!(out, "set-state {}, %{value}", key.name())
            }
            InstKind::NzcvFromBin {
                kind,
                op,
                lhs,
                rhs,
                carry_in,
            } => {
                write!(out, "nzcv-from-{} %{lhs}, %{rhs}", op.name())?;
                if let Some(carry) = carry_in {
                    write!(out, " carry %{carry}")?;
                }
                write!(out, " <{kind}>")
            }
            InstKind::NzcvFromLogic { value } => {
                write!(out, "nzcv-from-logic %{value} <logic>")
            }
            InstKind::NzcvTest { nzcv, field } => {
                write!(out, "nzcv-test {} %{nzcv}", field.name())
            }
            InstKind::Cond { nzcv, cond } => write!(out, "cond {} %{nzcv}", cond.name()),
            InstKind::FpUnary { op, value } => write!(out, "{} %{value}", op.name()),
            InstKind::FpBinary { op, lhs, rhs } => write!(out, "{} %{lhs}, %{rhs}", op.name()),
            InstKind::FpFma { op, a, b, c } => write!(out, "{} %{a}, %{b}, %{c}", op.name()),
            InstKind::FpCmp {
                pred,
                signal,
                lhs,
                rhs,
            } => write!(
                out,
                "fcmp{} {} %{lhs}, %{rhs}",
                if signal { "e" } else { "" },
                pred.name()
            ),
            InstKind::FpConvert { op, value } => write!(out, "{} %{value}", op.name()),
            InstKind::FpVectorUnary { op, lanes, value } => write!(
                out,
                "{} {} %{value}",
                op.name(),
                packed_suffix(self.function.value_type(value), lanes)
            ),
            InstKind::FpVectorBinary {
                op,
                lanes,
                lhs,
                rhs,
            } => write!(
                out,
                "{} {} %{lhs}, %{rhs}",
                op.name(),
                packed_suffix(self.function.value_type(lhs), lanes)
            ),
            InstKind::FpVectorFma { op, lanes, a, b, c } => write!(
                out,
                "{} {} %{a}, %{b}, %{c}",
                op.name(),
                packed_suffix(self.function.value_type(a), lanes)
            ),
            InstKind::FpVectorCmp {
                pred,
                absolute,
                lanes,
                lhs,
                rhs,
            } => write!(
                out,
                "{}cmp.{} {} %{lhs}, %{rhs}",
                if absolute { "fabs" } else { "f" },
                pred.name(),
                packed_suffix(self.function.value_type(lhs), lanes)
            ),
            InstKind::FpVectorConvert { op, lanes, value } => write!(
                out,
                "{} {} %{value}",
                op.name(),
                packed_suffix(
                    match op {
                        // The arrangement names the floating-point side: the destination of a
                        // widening conversion and the source of a narrowing one.
                        FpConvertOp::Widen => result_ty,
                        _ => self.function.value_type(value),
                    },
                    lanes
                )
            ),
            InstKind::FpVectorFixedConvert {
                op,
                fbits,
                lanes,
                value,
            } => write!(
                out,
                "{} #{fbits} {} %{value}",
                op.name(),
                packed_suffix(
                    match op {
                        FpConvertOp::SCvtf | FpConvertOp::UCvtf => result_ty,
                        _ => self.function.value_type(value),
                    },
                    lanes
                )
            ),
            InstKind::NzcvFromBits { n, z, c, v } => {
                write!(out, "nzcv-from-bits %{n}, %{z}, %{c}, %{v}")
            }
            InstKind::VectorBin {
                op, lane, lhs, rhs, ..
            } => {
                if op.is_lane_wise() {
                    write!(out, "{} .{} %{lhs}, %{rhs}", op.name(), lane.name())
                } else {
                    write!(out, "{} %{lhs}, %{rhs}", op.name())
                }
            }
            InstKind::VectorPairwise {
                op, lane, lhs, rhs, ..
            } => write!(out, "{} .{} %{lhs}, %{rhs}", op.name(), lane.name()),
            InstKind::VectorReduce {
                op, lane, value, ..
            } => write!(out, "{} .{} %{value}", op.name(), lane.name()),
            InstKind::VectorDup { lane, value, .. } => {
                write!(out, "vdup .{} %{value}", lane.name())
            }
            InstKind::VectorCmpZero {
                pred, lane, value, ..
            } => {
                write!(out, "vcmp .{}.{} %{value}, #0", pred.name(), lane.name())
            }
            InstKind::VectorCmp {
                pred,
                lane,
                lhs,
                rhs,
                ..
            } => write!(out, "vcmp .{}.{} %{lhs}, %{rhs}", pred.name(), lane.name()),
            InstKind::VectorMulLong {
                lane,
                high,
                signed,
                lhs,
                rhs,
            } => write!(
                out,
                "vmull{}.{} .{} %{lhs}, %{rhs}",
                if high { "2" } else { "" },
                if signed { "s" } else { "u" },
                lane.name()
            ),
            InstKind::VectorTable {
                q,
                count,
                table,
                index,
                merge,
            } => {
                write!(
                    out,
                    "{} .{}b ",
                    if merge.is_some() { "vtbx" } else { "vtbl" },
                    if q { 16 } else { 8 }
                )?;
                for entry in table.iter().take(usize::from(count)) {
                    match entry {
                        Some(value) => write!(out, "%{value}, ")?,
                        None => write!(out, "<missing>, ")?,
                    }
                }
                write!(out, "idx %{index}")?;
                if let Some(merge) = merge {
                    write!(out, ", merge %{merge}")?;
                }
                Ok(())
            }
            InstKind::VectorLaneExtract { lane, index, value } => {
                write!(out, "vlane-extract .{}[{index}] %{value}", lane.name())
            }
            InstKind::VectorLaneInsert {
                lane,
                index,
                vector,
                value,
                ..
            } => write!(
                out,
                "vlane-insert .{}[{index}] %{vector}, %{value}",
                lane.name()
            ),
            InstKind::VectorExt { imm, lhs, rhs, .. } => {
                write!(out, "vext %{lhs}, %{rhs}, #{imm}")
            }
            InstKind::VectorPermute {
                op, lane, lhs, rhs, ..
            } => write!(out, "{} .{} %{lhs}, %{rhs}", op.name(), lane.name()),
            InstKind::VectorShiftImm {
                op,
                lane,
                value,
                insert,
                amount,
                ..
            } => {
                write!(out, "{} .{} %{value}, ", op.name(), lane.name())?;
                if let Some(insert) = insert {
                    write!(out, "%{insert}, ")?;
                }
                write!(out, "#{amount}")
            }
            InstKind::VectorShiftLong {
                lane,
                high,
                signed,
                amount,
                value,
            } => write!(
                out,
                "vshll{}{} .{} %{value}, #{amount}",
                if high { "2" } else { "" },
                if signed { "s" } else { "u" },
                lane.name()
            ),
            InstKind::VectorShiftReg {
                lane,
                signed,
                value,
                amount,
                ..
            } => write!(
                out,
                "{} .{} %{value}, %{amount}",
                if signed { "vsshl" } else { "vushl" },
                lane.name()
            ),
            InstKind::VectorMulAdd {
                lane,
                subtract,
                addend,
                lhs,
                rhs,
                ..
            } => write!(
                out,
                "{} .{} %{addend}, %{lhs}, %{rhs}",
                if subtract { "vmls" } else { "vmla" },
                lane.name()
            ),
        }
    }

    fn write_constant(&self, out: &mut impl fmt::Write, value: Constant) -> fmt::Result {
        match value {
            Constant::Int(value) => write!(out, "0x{value:x}"),
            Constant::Pred(mask) => write!(out, "pred(0x{mask:x})"),
            Constant::Float(bits) => write!(out, "f(0x{bits:x})"),
            Constant::Vector(bytes) => {
                out.write_str("vec[")?;
                for byte in bytes.iter() {
                    write!(out, "{byte:02x}")?;
                }
                out.write_str("]")
            }
        }
    }

    fn write_terminator(&self, out: &mut impl fmt::Write, block: BlockId) -> fmt::Result {
        let Some(term) = self.function.terminator(block) else {
            return writeln!(out, "  <missing terminator>");
        };
        out.write_str("  ")?;
        match term {
            Terminator::Unreachable { state } => write!(out, "unreachable state={state}")?,
            Terminator::Br {
                target,
                args,
                state,
            } => write!(out, "br {target}({}) state={state}", value_list(args))?,
            Terminator::CondBr {
                cond,
                then_block,
                then_args,
                else_block,
                else_args,
                state,
            } => write!(
                out,
                "cond-br %{cond}, {then_block}({}), {else_block}({}) state={state}",
                value_list(then_args),
                value_list(else_args)
            )?,
            Terminator::Ret { values, state } => {
                write!(out, "ret {} state={state}", value_list(values))?
            }
            Terminator::Call {
                target,
                args,
                next,
                next_args,
                state,
            } => {
                out.write_str("call ")?;
                match target {
                    CallTarget::Direct { pc } => write!(out, "direct 0x{pc:x}")?,
                    CallTarget::Indirect(value) => write!(out, "indirect %{value}")?,
                    CallTarget::Helper { id } => write!(out, "helper {id}")?,
                }
                write!(
                    out,
                    "({}) -> {next}({}) state={state}",
                    value_list(args),
                    value_list(next_args)
                )?;
            }
        }
        writeln!(out)
    }

    fn write_state_map(&self, out: &mut impl fmt::Write, id: StateMapId) -> fmt::Result {
        let Some(map) = self.function.state_map(id) else {
            return writeln!(out, "state {id}: <missing>");
        };
        write!(out, "state {id}: ")?;
        write_entries(out, map.entries())
    }

    fn write_recovery_map(&self, out: &mut impl fmt::Write, id: RecoveryMapId) -> fmt::Result {
        let Some(map) = self.function.recovery_map(id) else {
            return writeln!(out, "recovery {id}: <missing>");
        };
        write!(out, "recovery {id}: pc=0x{:x} ", map.guest_pc)?;
        write_entries(out, map.entries())
    }
}

fn value_list(values: &[ValueId]) -> String {
    let mut out = String::new();
    for (index, value) in values.iter().enumerate() {
        if index != 0 {
            out.push_str(", ");
        }
        // Writing to a String cannot fail.
        let _ = write!(out, "%{value}");
    }
    out
}

fn live_text(live: &LiveSet) -> String {
    let mut out = String::new();
    for (index, key) in live.iter().enumerate() {
        if index != 0 {
            out.push_str(", ");
        }
        out.push_str(&key.name());
    }
    out
}

fn write_mem(out: &mut impl fmt::Write, mem: &MemAttrs) -> fmt::Result {
    write!(
        out,
        "[{} size={} {} {}",
        mem.alias.name(),
        mem.size,
        if mem.signed { "signed" } else { "unsigned" },
        mem.order.name()
    )?;
    if let Some(align) = mem.align {
        write!(out, " align={align}")?;
    }
    write!(out, " recovery={}]", mem.recovery)
}

fn write_entries(out: &mut impl fmt::Write, entries: &[StateEntry]) -> fmt::Result {
    if entries.is_empty() {
        out.write_str("<empty>")?;
    }
    for (index, entry) in entries.iter().enumerate() {
        if index != 0 {
            out.write_str(", ")?;
        }
        write!(out, "{}=", entry.key.name())?;
        match entry.location {
            StateLocation::Home => out.write_str("home")?,
            StateLocation::Value(value) => write!(out, "%{value}")?,
        }
    }
    writeln!(out)
}

/// The A64-style arrangement suffix of a packed floating-point operation.
///
/// The type names the lane format (`f32` or `f64`) and the operation names how many lanes it
/// touches, which together spell `.2s`, `.4s` or `.2d`. A missing type prints the `s` form
/// because every packed form exists at one of the single-precision arrangements.
fn packed_suffix(ty: Option<Type>, lanes: u8) -> String {
    match ty.and_then(Type::fp_lane_bits) {
        Some(64) => format!(".{lanes}d"),
        _ => format!(".{lanes}s"),
    }
}

impl fmt::Display for Function {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        Printer::new(self).write_to(f)
    }
}

impl Function {
    /// Renders the function in the textual IR format.
    pub fn to_text(&self) -> String {
        Printer::new(self).to_text()
    }

    /// Writes the function in the textual IR format to `out`.
    pub fn write_text(&self, out: &mut impl fmt::Write) -> fmt::Result {
        Printer::new(self).write_to(out)
    }
}
