//! IR types, condition codes and flag kinds.
//!
//! Types are closed under the constructors in this module: a `Type` value is always structurally
//! well formed. The interesting shapes are:
//!
//! * integers of every width from 1 to 128 bits (`i1`..`i128`);
//! * scalar IEEE-754 binary16, binary32 and binary64 (`f16`, `f32`, `f64`) for the FP
//!   arithmetic, compare and conversion instructions (binary16 is limited to the operations
//!   that are exact through a binary32 evaluation, see [crate::ir::InstKind::FpBinary]);
//! * scalar BFloat16 (`bf16`) and the `v128<8xbf16>` lane type, which exist only as the
//!   endpoints of [crate::ir::FpConvertOp::NarrowBf16] and
//!   [crate::ir::FpConvertOp::WidenBf16]; there is no BFloat16 arithmetic instruction;
//! * guest SIMD/FP registers as untyped 128-bit state (`StateKey::V` uses the scalar `i128`);
//! * SVE vectors: `v128`, `v256`, `v512` with a lane type;
//! * SVE predicates: `pred<esize>`;
//! * the condition-flag tuple carried as a value: `nzcv<kind>`.
//!
//! `nzcv<kind>` is the IR's flag materialisation carrier. The `kind` records which carry polarity
//! the producer used (see docs/design/02 §3), so a later x86 selector can choose `adc`/`sbb` and the
//! flag-rematerialisation pass can reason about the producer without looking through it.

use core::fmt;

/// A lane type for a vector.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub enum LaneType {
    /// 8-bit integer lane.
    I8,
    /// 16-bit integer lane.
    I16,
    /// 32-bit integer lane.
    I32,
    /// 64-bit integer lane.
    I64,
    /// 128-bit integer lane (SVE/NEON widening).
    I128,
    /// IEEE-754 binary16 lane.
    F16,
    /// BFloat16 lane (the top half of a binary32).
    BF16,
    /// IEEE-754 binary32 lane.
    F32,
    /// IEEE-754 binary64 lane.
    F64,
}

impl LaneType {
    /// Width of one lane in bits.
    pub const fn bits(self) -> u16 {
        match self {
            LaneType::I8 => 8,
            LaneType::I16 => 16,
            LaneType::I32 => 32,
            LaneType::I64 => 64,
            LaneType::I128 => 128,
            LaneType::F16 | LaneType::BF16 => 16,
            LaneType::F32 => 32,
            LaneType::F64 => 64,
        }
    }

    /// Whether this is a floating-point lane type.
    pub const fn is_float(self) -> bool {
        matches!(
            self,
            LaneType::F16 | LaneType::BF16 | LaneType::F32 | LaneType::F64
        )
    }

    const fn short(self) -> &'static str {
        match self {
            LaneType::I8 => "i8",
            LaneType::I16 => "i16",
            LaneType::I32 => "i32",
            LaneType::I64 => "i64",
            LaneType::I128 => "i128",
            LaneType::F16 => "f16",
            LaneType::BF16 => "bf16",
            LaneType::F32 => "f32",
            LaneType::F64 => "f64",
        }
    }
}

impl fmt::Display for LaneType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.short())
    }
}

/// Carry polarity / origin of an `nzcv` value.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub enum FlagKind {
    /// Produced by ADDS/ADCS or CMN: carry is x86 CF (add polarity).
    Add,
    /// Produced by SUBS/SBCS/CMP or NEGS: carry is `!CF` (sub polarity).
    Sub,
    /// Produced by ANDS/TST/BICS: C and V are zero.
    Logic,
    /// Flags read from guest state, producer unknown.
    Unknown,
}

impl FlagKind {
    /// A short lower-case name used by the textual printer.
    pub const fn name(self) -> &'static str {
        match self {
            FlagKind::Add => "add",
            FlagKind::Sub => "sub",
            FlagKind::Logic => "logic",
            FlagKind::Unknown => "unknown",
        }
    }
}

impl fmt::Display for FlagKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// An AArch64 condition code.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub enum CondCode {
    /// Equal.
    Eq,
    /// Not equal.
    Ne,
    /// Carry set / unsigned higher or same.
    Cs,
    /// Carry clear / unsigned lower.
    Cc,
    /// Minus / negative.
    Mi,
    /// Plus / non-negative.
    Pl,
    /// Overflow.
    Vs,
    /// No overflow.
    Vc,
    /// Unsigned higher.
    Hi,
    /// Unsigned lower or same.
    Ls,
    /// Signed greater than or equal.
    Ge,
    /// Signed less than.
    Lt,
    /// Signed greater than.
    Gt,
    /// Signed less than or equal.
    Le,
    /// Always.
    Al,
    /// The NV encoding; in AArch64 this behaves as always.
    Nv,
}

impl CondCode {
    /// Decodes the four-bit architectural condition field.
    pub const fn from_bits(bits: u8) -> Self {
        match bits & 0xf {
            0 => CondCode::Eq,
            1 => CondCode::Ne,
            2 => CondCode::Cs,
            3 => CondCode::Cc,
            4 => CondCode::Mi,
            5 => CondCode::Pl,
            6 => CondCode::Vs,
            7 => CondCode::Vc,
            8 => CondCode::Hi,
            9 => CondCode::Ls,
            10 => CondCode::Ge,
            11 => CondCode::Lt,
            12 => CondCode::Gt,
            13 => CondCode::Le,
            14 => CondCode::Al,
            _ => CondCode::Nv,
        }
    }

    /// The four-bit architectural encoding.
    pub const fn bits(self) -> u8 {
        self as u8
    }

    /// The complementary condition.
    pub const fn invert(self) -> Self {
        match self {
            CondCode::Eq => CondCode::Ne,
            CondCode::Ne => CondCode::Eq,
            CondCode::Cs => CondCode::Cc,
            CondCode::Cc => CondCode::Cs,
            CondCode::Mi => CondCode::Pl,
            CondCode::Pl => CondCode::Mi,
            CondCode::Vs => CondCode::Vc,
            CondCode::Vc => CondCode::Vs,
            CondCode::Hi => CondCode::Ls,
            CondCode::Ls => CondCode::Hi,
            CondCode::Ge => CondCode::Lt,
            CondCode::Lt => CondCode::Ge,
            CondCode::Gt => CondCode::Le,
            CondCode::Le => CondCode::Gt,
            CondCode::Al => CondCode::Nv,
            CondCode::Nv => CondCode::Al,
        }
    }

    /// Lower-case mnemonic suffix.
    pub const fn name(self) -> &'static str {
        match self {
            CondCode::Eq => "eq",
            CondCode::Ne => "ne",
            CondCode::Cs => "cs",
            CondCode::Cc => "cc",
            CondCode::Mi => "mi",
            CondCode::Pl => "pl",
            CondCode::Vs => "vs",
            CondCode::Vc => "vc",
            CondCode::Hi => "hi",
            CondCode::Ls => "ls",
            CondCode::Ge => "ge",
            CondCode::Lt => "lt",
            CondCode::Gt => "gt",
            CondCode::Le => "le",
            CondCode::Al => "al",
            CondCode::Nv => "nv",
        }
    }
}

impl fmt::Display for CondCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// An IR type.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Type {
    kind: TypeKind,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum TypeKind {
    Int {
        bits: u16,
    },
    Float {
        bits: u16,
    },
    /// BFloat16, whose 16-bit encoding is not an IEEE interchange format of its own.
    Bf16,
    Vector {
        bits: u16,
        lane: LaneType,
    },
    Pred {
        esize: u16,
    },
    Nzcv {
        kind: FlagKind,
    },
}

impl Type {
    /// `i1`.
    pub const I1: Type = Type {
        kind: TypeKind::Int { bits: 1 },
    };
    /// `i8`.
    pub const I8: Type = Type {
        kind: TypeKind::Int { bits: 8 },
    };
    /// `i16`.
    pub const I16: Type = Type {
        kind: TypeKind::Int { bits: 16 },
    };
    /// `i32`.
    pub const I32: Type = Type {
        kind: TypeKind::Int { bits: 32 },
    };
    /// `i64`.
    pub const I64: Type = Type {
        kind: TypeKind::Int { bits: 64 },
    };
    /// `i128`.
    pub const I128: Type = Type {
        kind: TypeKind::Int { bits: 128 },
    };
    /// `f16`: one IEEE-754 binary16 scalar.
    ///
    /// The scalar operations defined for this type are the ones whose result is exact under
    /// the AArch64 default environment: `FADD`/`FSUB`/`FMUL`/`FDIV`,
    /// `FABS`/`FNEG`/`FSQRT`, the `FRINT*` family (an integral binary16 result is always
    /// representable when the input is finite), `FMIN`/`FMAX`/`FMINNM`/`FMAXNM`
    /// (defined on the half encodings), the ordered compares and the
    /// `WidenHalf`/`NarrowHalf` conversions. Fused arithmetic has no `f16` form, because a
    /// binary32 evaluation cannot reproduce a single binary16 rounding; the integer<->half
    /// conversions are composed by the lifter from the exact half widening, the binary32
    /// integer conversion and the correctly rounded narrowing.
    pub const F16: Type = Type {
        kind: TypeKind::Float { bits: 16 },
    };
    /// `f32`: one IEEE-754 binary32 scalar.
    pub const F32: Type = Type {
        kind: TypeKind::Float { bits: 32 },
    };
    /// `bf16`: one BFloat16 scalar (8 exponent bits, 7 fraction bits).
    ///
    /// BFloat16 exists in the IR only where the architecture names it: the `BFCVT`
    /// single-to-BFloat16 conversion ([crate::ir::FpConvertOp::NarrowBf16]) and its exact
    /// widening ([crate::ir::FpConvertOp::WidenBf16]). There is deliberately no arithmetic on
    /// `bf16` values (the architecture has none in Advanced SIMD), and a binary16 operation
    /// never accepts a `bf16` operand.
    pub const BF16: Type = Type {
        kind: TypeKind::Bf16,
    };
    /// `f64`: one IEEE-754 binary64 scalar.
    pub const F64: Type = Type {
        kind: TypeKind::Float { bits: 64 },
    };

    /// A 128-bit vector with `i8` lanes; the default SVE vector type.
    pub const V128_I8: Type = Type {
        kind: TypeKind::Vector {
            bits: 128,
            lane: LaneType::I8,
        },
    };
    /// A 128-bit vector with `i16` lanes.
    pub const V128_I16: Type = Type {
        kind: TypeKind::Vector {
            bits: 128,
            lane: LaneType::I16,
        },
    };
    /// A 128-bit vector with `i32` lanes.
    pub const V128_I32: Type = Type {
        kind: TypeKind::Vector {
            bits: 128,
            lane: LaneType::I32,
        },
    };
    /// A 128-bit vector with `i64` lanes.
    pub const V128_I64: Type = Type {
        kind: TypeKind::Vector {
            bits: 128,
            lane: LaneType::I64,
        },
    };
    /// A 128-bit vector with `bf16` lanes.
    pub const V128_BF16: Type = Type {
        kind: TypeKind::Vector {
            bits: 128,
            lane: LaneType::BF16,
        },
    };
    /// A 128-bit vector with `f16` lanes (the A64 `.4h`/`.8h` arrangements).
    pub const V128_F16: Type = Type {
        kind: TypeKind::Vector {
            bits: 128,
            lane: LaneType::F16,
        },
    };
    /// A 128-bit vector with `f32` lanes.
    pub const V128_F32: Type = Type {
        kind: TypeKind::Vector {
            bits: 128,
            lane: LaneType::F32,
        },
    };
    /// A 128-bit vector with `f64` lanes.
    pub const V128_F64: Type = Type {
        kind: TypeKind::Vector {
            bits: 128,
            lane: LaneType::F64,
        },
    };

    /// A predicate with 8-bit elements.
    pub const PRED8: Type = Type {
        kind: TypeKind::Pred { esize: 8 },
    };
    /// A predicate with 16-bit elements.
    pub const PRED16: Type = Type {
        kind: TypeKind::Pred { esize: 16 },
    };
    /// A predicate with 32-bit elements.
    pub const PRED32: Type = Type {
        kind: TypeKind::Pred { esize: 32 },
    };
    /// A predicate with 64-bit elements.
    pub const PRED64: Type = Type {
        kind: TypeKind::Pred { esize: 64 },
    };

    /// A fixed-width integer type of `bits` bits, or `None` outside 1..=128.
    pub const fn int(bits: u16) -> Option<Self> {
        if bits >= 1 && bits <= 128 {
            Some(Type {
                kind: TypeKind::Int { bits },
            })
        } else {
            None
        }
    }

    /// A scalar IEEE-754 floating-point type: `bits` is 16, 32 or 64, and nothing else.
    ///
    /// There is deliberately no `f128`: every operation in the IR names its format through
    /// this type rather than through an extra field, and binary16 names a format whose
    /// operation set is restricted by [crate::ir::InstKind::FpBinary].
    pub const fn float(bits: u16) -> Option<Self> {
        if bits == 16 || bits == 32 || bits == 64 {
            Some(Type {
                kind: TypeKind::Float { bits },
            })
        } else {
            None
        }
    }

    /// A vector type. `bits` must be 128, 256 or 512 and `lane.bits()` must divide it.
    pub const fn vector(bits: u16, lane: LaneType) -> Option<Self> {
        if (bits == 128 || bits == 256 || bits == 512)
            && lane.bits() <= bits
            && bits.is_multiple_of(lane.bits())
        {
            Some(Type {
                kind: TypeKind::Vector { bits, lane },
            })
        } else {
            None
        }
    }

    /// An SVE predicate type with element size `esize` (8, 16, 32 or 64).
    pub const fn pred(esize: u16) -> Option<Self> {
        if esize == 8 || esize == 16 || esize == 32 || esize == 64 {
            Some(Type {
                kind: TypeKind::Pred { esize },
            })
        } else {
            None
        }
    }

    /// An `nzcv` value with the given carry polarity.
    pub const fn nzcv(kind: FlagKind) -> Self {
        Type {
            kind: TypeKind::Nzcv { kind },
        }
    }

    /// The type of an `nzcv` value whose producer kind is not known.
    pub const fn nzcv_unknown() -> Self {
        Type::nzcv(FlagKind::Unknown)
    }

    /// Whether this is an integer type.
    pub const fn is_int(self) -> bool {
        matches!(self.kind, TypeKind::Int { .. })
    }

    /// Whether this is a scalar floating-point type.
    pub const fn is_float(self) -> bool {
        matches!(self.kind, TypeKind::Float { .. } | TypeKind::Bf16)
    }

    /// Whether this is the BFloat16 scalar type.
    pub const fn is_bf16(self) -> bool {
        matches!(self.kind, TypeKind::Bf16)
    }

    /// Whether this is the binary16 scalar type (not BFloat16).
    pub const fn is_f16(self) -> bool {
        matches!(self.kind, TypeKind::Float { bits: 16 })
    }

    /// Whether this is a vector type.
    pub const fn is_vector(self) -> bool {
        matches!(self.kind, TypeKind::Vector { .. })
    }

    /// Whether this is a 128-bit vector of floating-point lanes.
    ///
    /// These are the types the packed floating-point operations consume and produce:
    /// `v128<8xf16>` for the A64 `4H`/`8H` forms, `v128<4xf32>` for the `2S`/`4S` forms and
    /// `v128<2xf64>` for the `2D` forms. The
    /// type always names the whole 128-bit container; how many lanes an operation actually
    /// touches is a property of the operation (`lanes`), exactly as the integer vector
    /// operations name their `Q` bit.
    pub const fn is_fp_vector(self) -> bool {
        matches!(self.kind, TypeKind::Vector { lane, .. } if lane.is_float())
    }

    /// Whether `lanes` active lanes is a shape this floating-point vector type supports.
    ///
    /// A64 Advanced SIMD encodes `4H`, `8H`, `2S`, `4S` and `2D` floating-point operations, so
    /// the valid counts are four or eight for `f16` lanes, two or four for `f32` lanes and two
    /// for `f64` lanes. The matching integer vector type of the same lane width
    /// ([Type::V128_I16], [Type::V128_I32] or [Type::V128_I64]) is what a packed compare
    /// produces.
    pub const fn accepts_fp_lanes(self, lanes: u8) -> bool {
        match self.kind {
            TypeKind::Vector { lane, .. } => match lane {
                LaneType::F16 | LaneType::BF16 => lanes == 4 || lanes == 8,
                LaneType::F32 => lanes == 2 || lanes == 4,
                LaneType::F64 => lanes == 2,
                _ => false,
            },
            _ => false,
        }
    }

    /// The integer vector type with the same container width and the same lane width as this
    /// floating-point vector type, which is the result type of a packed floating-point compare.
    pub const fn fp_cmp_result(self) -> Option<Self> {
        match self.kind {
            TypeKind::Vector {
                bits: 128,
                lane: LaneType::F16 | LaneType::BF16,
            } => Some(Type::V128_I16),
            TypeKind::Vector {
                bits: 128,
                lane: LaneType::F32,
            } => Some(Type::V128_I32),
            TypeKind::Vector {
                bits: 128,
                lane: LaneType::F64,
            } => Some(Type::V128_I64),
            _ => None,
        }
    }

    /// The number of lanes one lane of this type's floating-point format occupies: 16, 32 or
    /// 64.
    pub const fn fp_lane_bits(self) -> Option<u16> {
        match self.kind {
            TypeKind::Vector {
                lane: LaneType::F16 | LaneType::BF16,
                ..
            } => Some(16),
            TypeKind::Vector {
                lane: LaneType::F32,
                ..
            } => Some(32),
            TypeKind::Vector {
                lane: LaneType::F64,
                ..
            } => Some(64),
            _ => None,
        }
    }

    /// Whether this is a predicate type.
    pub const fn is_pred(self) -> bool {
        matches!(self.kind, TypeKind::Pred { .. })
    }

    /// Whether this is an `nzcv` type.
    pub const fn is_nzcv(self) -> bool {
        matches!(self.kind, TypeKind::Nzcv { .. })
    }

    /// Integer width in bits.
    pub const fn int_bits(self) -> Option<u16> {
        match self.kind {
            TypeKind::Int { bits } => Some(bits),
            _ => None,
        }
    }

    /// Floating-point width in bits (32 or 64).
    pub const fn float_bits(self) -> Option<u16> {
        match self.kind {
            TypeKind::Float { bits } => Some(bits),
            // BFloat16 has a 16-bit encoding but is not an IEEE interchange format; callers
            // that mean binary16 specifically must use [Type::is_f16].
            TypeKind::Bf16 => Some(16),
            _ => None,
        }
    }

    /// Vector width in bits.
    pub const fn vector_bits(self) -> Option<u16> {
        match self.kind {
            TypeKind::Vector { bits, .. } => Some(bits),
            _ => None,
        }
    }

    /// Vector lane type.
    pub const fn lane(self) -> Option<LaneType> {
        match self.kind {
            TypeKind::Vector { lane, .. } => Some(lane),
            _ => None,
        }
    }

    /// Predicate element size.
    pub const fn pred_esize(self) -> Option<u16> {
        match self.kind {
            TypeKind::Pred { esize } => Some(esize),
            _ => None,
        }
    }

    /// The flag kind of an `nzcv` type.
    pub const fn flag_kind(self) -> Option<FlagKind> {
        match self.kind {
            TypeKind::Nzcv { kind } => Some(kind),
            _ => None,
        }
    }

    /// The bit width of integer, floating-point and vector types.
    ///
    /// Predicates and `nzcv` do not have a scalar width.
    pub const fn bit_width(self) -> Option<u16> {
        match self.kind {
            TypeKind::Int { bits } | TypeKind::Float { bits } => Some(bits),
            TypeKind::Bf16 => Some(16),
            TypeKind::Vector { bits, .. } => Some(bits),
            _ => None,
        }
    }

    /// Number of lanes in a vector type.
    pub const fn lane_count(self) -> Option<u16> {
        match self.kind {
            TypeKind::Vector { bits, lane } => Some(bits / lane.bits()),
            _ => None,
        }
    }

    /// Whether two types are interchangeable where guest state is stored.
    ///
    /// The only widening is `nzcv`: the flag tuple is untyped at the boundary, so `nzcv<sub>`
    /// may be stored into a field whose canonical type is `nzcv<unknown>`. The verifier uses this
    /// for `SetState` and state-map entries; ordinary instruction operands require exact equality.
    pub const fn compatible(self, other: Type) -> bool {
        match (self.kind, other.kind) {
            (TypeKind::Nzcv { .. }, TypeKind::Nzcv { .. }) => true,
            (TypeKind::Int { bits: a }, TypeKind::Int { bits: b }) => a == b,
            (TypeKind::Float { bits: a }, TypeKind::Float { bits: b }) => a == b,
            (TypeKind::Bf16, TypeKind::Bf16) => true,
            (TypeKind::Vector { bits: a, lane: la }, TypeKind::Vector { bits: b, lane: lb }) => {
                a == b
                    && matches!(
                        (la, lb),
                        (LaneType::I8, LaneType::I8)
                            | (LaneType::I16, LaneType::I16)
                            | (LaneType::I32, LaneType::I32)
                            | (LaneType::I64, LaneType::I64)
                            | (LaneType::I128, LaneType::I128)
                            | (LaneType::F16, LaneType::F16)
                            | (LaneType::BF16, LaneType::BF16)
                            | (LaneType::F32, LaneType::F32)
                            | (LaneType::F64, LaneType::F64)
                    )
            }
            (TypeKind::Pred { esize: a }, TypeKind::Pred { esize: b }) => a == b,
            _ => false,
        }
    }
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.kind {
            TypeKind::Int { bits } => write!(f, "i{bits}"),
            TypeKind::Float { bits } => write!(f, "f{bits}"),
            TypeKind::Bf16 => f.write_str("bf16"),
            TypeKind::Vector { bits, lane } => {
                let count = bits / lane.bits();
                write!(f, "v{bits}<{count}x{lane}>")
            }
            TypeKind::Pred { esize } => write!(f, "pred<{esize}>"),
            TypeKind::Nzcv { kind } => write!(f, "nzcv<{kind}>"),
        }
    }
}

impl fmt::Debug for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}
