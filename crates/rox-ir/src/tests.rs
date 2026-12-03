//! Unit tests for the IR data model, builder, verifier and printer.
//!
//! These tests live in `src/` (rather than `tests/`) because the team's file ownership is limited
//! to `crates/rox-ir/src/**`.

use alloc::string::ToString;
use alloc::vec;
use alloc::vec::Vec;

use super::*;

fn home_state(function: &mut Function) -> StateMapId {
    let live = *function.live_out();
    function.add_state_map(StateMap::all_home(&live))
}

fn simple_function() -> Function {
    let live = LiveSet::empty()
        .with(StateKey::Reg(0))
        .with(StateKey::Sp)
        .with(StateKey::Nzcv);
    let mut builder = Builder::new("simple", live, &[Type::I32]);
    builder.add_param(Type::I32).unwrap();
    let next = builder.create_block(&[Type::I32]);
    let constant = builder.constant_int(Type::I32, 3).unwrap();
    let param = builder.function().block_params(builder.entry()).unwrap()[0];
    let sum = builder.binary(BinOp::Add, param, constant).unwrap();
    let state = builder.all_home_state_map();
    builder.br(next, vec![sum], state).unwrap();
    builder.switch_to(next).unwrap();
    let next_param = builder.function().block_params(next).unwrap()[0];
    let state = builder.all_home_state_map();
    builder.ret(vec![next_param], state).unwrap();
    builder.finish()
}

fn mem_flags_function() -> Function {
    let live = LiveSet::empty();
    let mut builder = Builder::new("mem", live, &[Type::I32]);
    let recovery = builder.recovery_map(0x1000);
    let addr = builder.constant_int(Type::I64, 0x2000).unwrap();
    let value = builder
        .load(Type::I32, addr, MemAttrs::new(4, recovery))
        .unwrap();
    let zero = builder.constant_int(Type::I32, 0).unwrap();
    let flags = builder
        .nzcv_from_bin(FlagBinOp::Sub, zero, value, None)
        .unwrap();
    let _cond = builder.cond(flags, CondCode::Ne).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![value], state).unwrap();
    builder.finish()
}

#[test]
fn empty_function_needs_terminator() {
    let live = LiveSet::empty();
    let function = Function::new("empty", live, vec![]);
    let errors = function.verify().unwrap_err();
    assert!(errors.contains_kind(IrErrorKind::MissingTerminator));
}

#[test]
fn valid_simple_function_verifies() {
    let function = simple_function();
    function.verify().unwrap();
    assert_eq!(function.block_count(), 2);
    assert_eq!(function.value_count(), 4);
    assert_eq!(function.entry(), BlockId::from_raw(0));
}

#[test]
fn builder_constant_masks_and_canonicalizes() {
    let mut builder = Builder::new("consts", LiveSet::empty(), &[]);
    let small = builder.constant_int(Type::I8, 0x1ff).unwrap();
    assert_eq!(
        builder.function().constant_value(small),
        Some(Constant::Int(0xff))
    );
    let mut bytes = [0u8; 64];
    bytes[0] = 1;
    bytes[16] = 0xaa;
    let vector = builder
        .constant(Type::V128_I8, Constant::vector(&bytes).unwrap())
        .unwrap();
    let stored = builder.function().constant_value(vector).unwrap();
    let payload = stored.as_vector().unwrap();
    assert_eq!(payload[0], 1);
    assert_eq!(payload[16], 0, "tail past 128 bits is canonicalised away");
    let pred = builder
        .constant(Type::PRED8, Constant::Pred(0x00ff))
        .unwrap();
    assert_eq!(
        builder.function().constant_value(pred),
        Some(Constant::Pred(0x00ff))
    );
}

#[test]
fn builder_rejects_mismatched_constant_kind() {
    let mut builder = Builder::new("bad-const", LiveSet::empty(), &[]);
    let error = builder.constant(Type::I32, Constant::Pred(1)).unwrap_err();
    assert_eq!(error.kind(), IrErrorKind::InvalidConstant);
}

#[test]
fn builder_refuses_to_append_after_terminator() {
    let mut builder = Builder::new("term", LiveSet::empty(), &[]);
    let state = builder.all_home_state_map();
    builder.ret(vec![], state).unwrap();
    let error = builder.constant_int(Type::I32, 1).unwrap_err();
    assert_eq!(error.kind(), IrErrorKind::BlockTerminated);
}

#[test]
fn builder_rejects_a_second_terminator() {
    let mut builder = Builder::new("double-term", LiveSet::empty(), &[]);
    let state = builder.all_home_state_map();
    builder.ret(vec![], state).unwrap();
    let state = builder.all_home_state_map();
    let error = builder.ret(vec![], state).unwrap_err();
    assert_eq!(error.kind(), IrErrorKind::AlreadyTerminated);
}

#[test]
fn remove_instruction_in_use_is_rejected() {
    let mut builder = Builder::new("in-use", LiveSet::empty(), &[Type::I32]);
    let a = builder.constant_int(Type::I32, 1).unwrap();
    let b = builder.constant_int(Type::I32, 2).unwrap();
    let sum = builder.binary(BinOp::Add, a, b).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![sum], state).unwrap();
    let mut function = builder.finish();
    let inst = function.def_inst(sum).unwrap();
    let error = function.remove_inst(inst).unwrap_err();
    assert_eq!(error.kind(), IrErrorKind::InstInUse);
    function.verify().unwrap();
}

#[test]
fn insert_and_move_out_of_range_are_rejected() {
    let mut function = Function::new("range", LiveSet::empty(), vec![]);
    let error = function
        .insert_inst(
            function.entry(),
            99,
            InstKind::Constant(Constant::Int(1)),
            Some(Type::I32),
        )
        .unwrap_err();
    assert_eq!(error.kind(), IrErrorKind::OutOfRange);

    let mut builder = Builder::new("range2", LiveSet::empty(), &[Type::I32]);
    let value = builder.constant_int(Type::I32, 1).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![value], state).unwrap();
    let mut function = builder.finish();
    let inst = function.def_inst(value).unwrap();
    let error = function.move_inst(inst, function.entry(), 99).unwrap_err();
    assert_eq!(error.kind(), IrErrorKind::OutOfRange);
}

#[test]
fn removing_an_entry_parameter_is_rejected() {
    let mut builder = Builder::new("entry", LiveSet::empty(), &[Type::I32]);
    builder.add_param(Type::I32).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![], state).unwrap();
    let mut function = builder.finish();
    let error = function
        .remove_block_param(function.entry(), 0)
        .unwrap_err();
    assert_eq!(error.kind(), IrErrorKind::InvalidBlockParam);
}

#[test]
fn builder_insert_before_keeps_order_and_verifies() {
    let mut builder = Builder::new("insert", LiveSet::empty(), &[Type::I32]);
    let first = builder.constant_int(Type::I32, 1).unwrap();
    let second = builder.constant_int(Type::I32, 2).unwrap();
    let third = builder.constant_int(Type::I32, 3).unwrap();
    let last = builder.function().def_inst(third).unwrap();
    let inserted = builder
        .insert_before(
            builder.entry(),
            last,
            InstKind::Binary {
                op: BinOp::Add,
                lhs: first,
                rhs: second,
            },
            Some(Type::I32),
        )
        .unwrap();
    let value = builder.function().inst_result(inserted).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![value], state).unwrap();
    let function = builder.finish();
    let insts = function.insts(function.entry()).unwrap();
    assert_eq!(insts[2], inserted);
    assert_eq!(insts[3], last);
    function.verify().unwrap();
}

#[test]
fn builder_finish_verified_reports_errors() {
    let builder = Builder::new("unterminated", LiveSet::empty(), &[]);
    let errors = builder.finish_verified().unwrap_err();
    assert!(errors.contains_kind(IrErrorKind::MissingTerminator));
}

#[test]
fn printer_golden_simple() {
    let expected = "\
func @simple live=[x0, sp, nzcv] returns=[i32] z=v128<16xi8> p=pred<8> {
bb0(%v0: i32):
  %v2 = const 0x3 : i32
  %v3 = add %v0, %v2 : i32
  br bb1(%v3) state=s0
bb1(%v1: i32):
  ret %v1 state=s1
}
state s0: x0=home, sp=home, nzcv=home
state s1: x0=home, sp=home, nzcv=home
";
    assert_eq!(simple_function().to_text(), expected);
}

#[test]
fn printer_golden_memory_and_flags() {
    let expected = "\
func @mem live=[] returns=[i32] z=v128<16xi8> p=pred<8> {
bb0:
  %v0 = const 0x2000 : i64
  %v1 = load %v0 [guest size=4 unsigned relaxed recovery=r0] : i32
  %v2 = const 0x0 : i32
  %v3 = nzcv-from-subs %v2, %v1 <sub> : nzcv<sub>
  %v4 = cond ne %v3 : i1
  ret %v1 state=s0
}
state s0: <empty>
recovery r0: pc=0x1000 <empty>
";
    assert_eq!(mem_flags_function().to_text(), expected);
}

#[test]
fn printer_survives_malformed_ids() {
    let mut function = Function::new("bad", LiveSet::empty(), vec![]);
    let state = home_state(&mut function);
    function
        .set_terminator(
            function.entry(),
            Terminator::Br {
                target: BlockId::from_raw(99),
                args: vec![ValueId::from_raw(42)],
                state: StateMapId::from_raw(77),
            },
        )
        .unwrap();
    let _ = state;
    let text = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| function.to_text()))
        .expect("printer must not panic");
    assert!(text.contains("bb99"));
    let verification = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| function.verify()));
    assert!(verification.is_ok(), "verifier must not panic");
    assert!(verification.unwrap().is_err());
}

#[test]
fn float_types_and_constants() {
    assert_eq!(Type::F16.to_string(), "f16");
    assert_eq!(Type::F32.to_string(), "f32");
    assert_eq!(Type::F64.to_string(), "f64");
    assert_eq!(Type::float(16), Some(Type::F16));
    assert_eq!(Type::float(32), Some(Type::F32));
    assert_eq!(Type::float(64), Some(Type::F64));
    assert_eq!(Type::float(128), None);
    assert_eq!(Type::F16.float_bits(), Some(16));
    assert_eq!(Type::F16.bit_width(), Some(16));
    assert!(Type::F16.is_float() && !Type::F16.is_int());
    assert!(Type::F16.compatible(Type::F16));
    assert!(!Type::F16.compatible(Type::F32));
    // BFloat16 is its own scalar format, not an alias of binary16.
    assert_eq!(Type::BF16.to_string(), "bf16");
    assert_eq!(Type::BF16.float_bits(), Some(16));
    assert_eq!(Type::BF16.bit_width(), Some(16));
    assert!(Type::BF16.is_float() && Type::BF16.is_bf16() && !Type::BF16.is_f16());
    assert!(Type::F16.is_f16() && !Type::F16.is_bf16());
    assert!(Type::BF16.compatible(Type::BF16));
    assert!(!Type::BF16.compatible(Type::F16));
    assert_eq!(Type::V128_BF16.to_string(), "v128<8xbf16>");
    assert!(Type::V128_BF16.is_fp_vector());
    assert_eq!(Type::V128_BF16.lane_count(), Some(8));
    assert_eq!(Type::V128_BF16.fp_lane_bits(), Some(16));
    assert!(Type::V128_BF16.accepts_fp_lanes(4));
    assert!(Type::V128_BF16.accepts_fp_lanes(8));
    assert!(!Type::V128_BF16.accepts_fp_lanes(2));
    // The packed half container: eight lanes, four or eight active, an i16 compare sibling.
    assert_eq!(Type::V128_F16.to_string(), "v128<8xf16>");
    assert!(Type::V128_F16.is_fp_vector());
    assert_eq!(Type::V128_F16.lane_count(), Some(8));
    assert_eq!(Type::V128_F16.fp_lane_bits(), Some(16));
    assert!(Type::V128_F16.accepts_fp_lanes(4));
    assert!(Type::V128_F16.accepts_fp_lanes(8));
    assert!(!Type::V128_F16.accepts_fp_lanes(2));
    assert_eq!(Type::V128_F16.fp_cmp_result(), Some(Type::V128_I16));
    assert_eq!(Type::V128_F32.fp_cmp_result(), Some(Type::V128_I32));
    assert_eq!(Type::V128_F64.fp_cmp_result(), Some(Type::V128_I64));
    assert!(Type::F32.is_float() && !Type::F32.is_int());
    assert_eq!(Type::F32.bit_width(), Some(32));
    assert_eq!(Type::F64.float_bits(), Some(64));
    assert!(Type::F32.compatible(Type::F32));
    assert!(!Type::F32.compatible(Type::F64));
    assert!(!Type::F32.compatible(Type::I32));

    // Constants carry the raw pattern and are canonicalised to the format width, so -0.0 and
    // the smallest subnormal survive exactly.
    let minus_zero = Constant::f32(-0.0);
    assert_eq!(minus_zero.as_float_bits(), Some(0x8000_0000));
    assert_eq!(minus_zero.as_f32().unwrap().to_bits(), 0x8000_0000);
    assert!(minus_zero.fits(Type::F32));
    assert!(minus_zero.canonicalize(Type::F32).is_some());
    assert!(minus_zero.canonicalize(Type::I32).is_none());
    assert!(Constant::f64(1.5).fits(Type::F64));
    assert_eq!(Constant::f64(1.5).as_f64(), Some(1.5));
    assert_eq!(
        Constant::f32_bits(0x7f80_0000).as_f32().unwrap().to_bits(),
        0x7f80_0000
    );
    // A 64-bit payload does not fit binary32 and canonicalisation truncates it.
    let wide = Constant::Float(0xffff_ffff_ffff_ffff);
    assert!(!wide.fits(Type::F32));
    assert_eq!(
        wide.canonicalize(Type::F32),
        Some(Constant::Float(0xffff_ffff))
    );
    assert_eq!(
        wide.canonicalize(Type::F64),
        Some(Constant::Float(0xffff_ffff_ffff_ffff))
    );
    // Binary16 payloads: the pattern is the 16-bit encoding zero-extended, -0.0 and a NaN
    // payload survive, and canonicalisation masks everything above bit 15.
    let half = Constant::f16_bits(0x8000);
    assert_eq!(half.as_float_bits(), Some(0x8000));
    assert_eq!(half.as_f16_bits(), Some(0x8000));
    assert!(half.fits(Type::F16));
    assert_eq!(half.canonicalize(Type::F16), Some(half));
    assert_eq!(Constant::f16_bits(0x7e01).as_f16_bits(), Some(0x7e01));
    assert_eq!(
        Constant::Float(0x1_0001).canonicalize(Type::F16),
        Some(Constant::Float(1))
    );
    assert!(!Constant::Float(0x1_0000).fits(Type::F16));
    assert_eq!(Constant::f32_bits(0x3f80_0000).as_f16_bits(), None);
}

#[test]
fn binary16_operations_are_restricted_to_the_exact_ones() {
    // The scalar f16 slice is exactly the set whose result can be reproduced without rounding
    // the *decision* through another format: the arithmetic forms round once in binary32, and
    // the rounding-to-integral and min/max forms are defined directly on the half encoding.
    // Fused arithmetic has no single-rounding binary32 evaluation, so the verifier refuses it.
    let mut builder = Builder::new("half", LiveSet::empty(), &[]);
    let one = builder
        .constant_float(
            Type::F16,
            Constant::f16_bits(0x3c00).as_float_bits().unwrap(),
        )
        .unwrap();
    let sum = builder.fp_binary(FpBinaryOp::Add, one, one).unwrap();
    let _root = builder.fp_unary(FpUnaryOp::Sqrt, sum).unwrap();
    let _max = builder.fp_binary(FpBinaryOp::Max, sum, one).unwrap();
    let _numeric_min = builder.fp_binary(FpBinaryOp::MinNum, sum, one).unwrap();
    let _round = builder.fp_unary(FpUnaryOp::RoundN, sum).unwrap();
    let _cmp = builder.fp_cmp(FpCmpPred::Ge, false, sum, one).unwrap();
    let _wide = builder
        .fp_convert(FpConvertOp::WidenHalf, sum, Type::F32)
        .unwrap();
    let _narrow = builder
        .fp_convert(FpConvertOp::NarrowHalf, _wide, Type::F16)
        .unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![], state).unwrap();
    let function = builder.finish();
    function.verify().unwrap();
    let text = Printer::new(&function).to_text();
    assert!(text.contains("fcvt-half-widen %"), "{text}");
    assert!(text.contains("fcvt-half-narrow %"), "{text}");
    assert!(text.contains("f16"), "{text}");

    let mut builder = Builder::new("half-fma", LiveSet::empty(), &[]);
    let one = builder.constant_float(Type::F16, 0x3c00).unwrap();
    let _fused = builder.fp_fma(FpFmaOp::Madd, one, one, one).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![], state).unwrap();
    let function = builder.finish();
    assert!(
        function.verify().is_err(),
        "a binary16 fused multiply-add must not verify"
    );

    let mut builder = Builder::new("half-minmax", LiveSet::empty(), &[]);
    let bits = builder.constant_int(Type::I128, 0).unwrap();
    let half = builder.bitcast(bits, Type::V128_F16).unwrap();
    let _sum = builder
        .fp_vector_binary(FpBinaryOp::Add, 4, half, half)
        .unwrap();
    let _max = builder
        .fp_vector_binary(FpBinaryOp::Max, 4, half, half)
        .unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![], state).unwrap();
    let function = builder.finish();
    assert!(
        function.verify().is_err(),
        "a packed binary16 FMAX must not verify"
    );
}

#[test]
fn floating_point_function_verifies_and_prints() {
    let live = LiveSet::empty().with(StateKey::Fpsr);
    let mut builder = Builder::new("fp", live, &[Type::I1]);
    let one = builder.constant_float(Type::F64, 1.5f64.to_bits()).unwrap();
    let two = builder.constant_float(Type::F64, 2.0f64.to_bits()).unwrap();
    let sum = builder.fp_binary(FpBinaryOp::Add, one, two).unwrap();
    let root = builder.fp_unary(FpUnaryOp::Sqrt, sum).unwrap();
    let product = builder.fp_fma(FpFmaOp::Madd, root, one, two).unwrap();
    let narrow = builder
        .fp_convert(FpConvertOp::Narrow, product, Type::F32)
        .unwrap();
    let back = builder
        .fp_convert(FpConvertOp::Widen, narrow, Type::F64)
        .unwrap();
    let int = builder
        .fp_convert(FpConvertOp::FCvtzs, back, Type::I64)
        .unwrap();
    let float = builder
        .fp_convert(FpConvertOp::SCvtf, int, Type::F64)
        .unwrap();
    let lt = builder.fp_cmp(FpCmpPred::Lt, false, float, two).unwrap();
    let eq = builder.fp_cmp(FpCmpPred::Eq, true, float, two).unwrap();
    let ge = builder.fp_cmp(FpCmpPred::Ge, false, float, two).unwrap();
    let unord = builder.fp_cmp(FpCmpPred::Unord, false, float, two).unwrap();
    let c = builder.binary(BinOp::Or, ge, unord).unwrap();
    let nzcv = builder.nzcv_from_bits(lt, eq, c, unord).unwrap();
    let taken = builder.cond(nzcv, CondCode::Mi).unwrap();
    let fpsr = builder.get_state(StateKey::Fpsr).unwrap();
    builder.set_state(StateKey::Fpsr, fpsr).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![taken], state).unwrap();
    let function = builder.finish();
    function.verify().unwrap();
    let text = Printer::new(&function).to_text();
    assert!(text.contains("fadd %"), "{text}");
    assert!(text.contains("fsqrt %"), "{text}");
    assert!(text.contains("fmadd %"), "{text}");
    assert!(text.contains("fcvt-narrow %"), "{text}");
    assert!(text.contains("fcvt-widen %"), "{text}");
    assert!(text.contains("fcmp lt %"), "{text}");
    assert!(text.contains("fcmpe eq %"), "{text}");
    assert!(text.contains("nzcv-from-bits %"), "{text}");
    assert!(text.contains("f(0x3ff8000000000000)"), "{text}");
    assert!(text.contains("get-state fpsr"), "{text}");
    // The FP operands are all named by the use table.
    let uses = function.use_table();
    assert_eq!(uses.count(one), 2);
    assert_eq!(uses.count(two), 6);
    assert_eq!(uses.count(sum), 1);
    assert_eq!(uses.count(lt), 1);
}

#[test]
fn packed_floating_point_function_verifies_and_prints() {
    // One 128-bit pattern is enough: the packed operations only care about the lane format.
    let pattern = 0x4000_0000_3f80_0000_0000_0000_3f80_0000u128;
    let mut builder = Builder::new("packed-fp", LiveSet::empty(), &[Type::V128_F32]);
    let bits = builder.constant_int(Type::I128, pattern).unwrap();
    let f4 = builder.bitcast(bits, Type::V128_F32).unwrap();
    let sum = builder
        .fp_vector_binary(FpBinaryOp::Add, 4, f4, f4)
        .unwrap();
    let max = builder
        .fp_vector_binary(FpBinaryOp::MaxNum, 4, sum, f4)
        .unwrap();
    let root = builder.fp_vector_unary(FpUnaryOp::Sqrt, 4, max).unwrap();
    let fused = builder
        .fp_vector_fma(FpFmaOp::Msub, 4, root, f4, sum)
        .unwrap();
    // The compare produces the integer vector of the same lane width, not a float vector.
    let magnitudes = builder
        .fp_vector_cmp(FpCmpPred::Gt, true, 4, fused, f4)
        .unwrap();
    let ordered = builder
        .fp_vector_cmp(FpCmpPred::Unord, false, 4, fused, f4)
        .unwrap();
    let ints = builder
        .fp_vector_convert(FpConvertOp::FCvtzs, 4, fused, Type::V128_I32)
        .unwrap();
    let floats = builder
        .fp_vector_convert(FpConvertOp::SCvtf, 4, ints, Type::V128_F32)
        .unwrap();
    // The 2D shapes: two f64 lanes, and the widening/narrowing pair between the formats.
    let d2 = builder.bitcast(bits, Type::V128_F64).unwrap();
    let widened = builder
        .fp_vector_convert(FpConvertOp::Widen, 2, floats, Type::V128_F64)
        .unwrap();
    let dsum = builder
        .fp_vector_binary(FpBinaryOp::Div, 2, widened, d2)
        .unwrap();
    let narrowed = builder
        .fp_vector_convert(FpConvertOp::Narrow, 2, dsum, Type::V128_F32)
        .unwrap();
    // A mask is just bits: feed one lane of each compare into a select condition.
    let condition = builder.constant_int(Type::I1, 1).unwrap();
    let _ = (magnitudes, ordered);
    let chosen = builder.select(condition, floats, narrowed).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![chosen], state).unwrap();
    let function = builder.finish();
    function.verify().unwrap();
    let text = Printer::new(&function).to_text();
    assert!(text.contains("fadd .4s %"), "{text}");
    assert!(text.contains("fmaxnm .4s %"), "{text}");
    assert!(text.contains("fsqrt .4s %"), "{text}");
    assert!(text.contains("fmsub .4s %"), "{text}");
    assert!(text.contains("fabscmp.gt .4s %"), "{text}");
    assert!(text.contains("fcmp.unord .4s %"), "{text}");
    assert!(text.contains("fcvtzs .4s %"), "{text}");
    assert!(text.contains("scvtf .4s %"), "{text}");
    assert!(text.contains("fdiv .2d %"), "{text}");
    assert!(text.contains("fcvt-widen .2d %"), "{text}");
    assert!(text.contains("fcvt-narrow .2d %"), "{text}");
    assert!(text.contains("v128<4xf32>"), "{text}");
    assert!(text.contains("v128<2xf64>"), "{text}");
    // Every packed operand is named by the use table.
    let uses = function.use_table();
    assert_eq!(uses.count(bits), 2);
    assert_eq!(uses.count(f4), 6);
    assert_eq!(uses.count(fused), 3);
}

#[test]
fn verifier_rejects_bad_packed_floating_point_shapes() {
    // A lane count the container does not support (three f32 lanes, or one f64 lane).
    for lanes in [0u8, 1, 3, 5] {
        let mut builder = Builder::new("bad-lanes", LiveSet::empty(), &[]);
        let bits = builder.constant_int(Type::I128, 0).unwrap();
        let f4 = builder.bitcast(bits, Type::V128_F32).unwrap();
        let sum = builder
            .fp_vector_binary(FpBinaryOp::Add, lanes, f4, f4)
            .unwrap();
        let state = builder.all_home_state_map();
        builder.ret(vec![sum], state).unwrap();
        assert!(
            builder.finish().verify().is_err(),
            "packed add with {lanes} lanes must be rejected"
        );
    }

    // A packed unary whose operand is an integer vector.
    let mut builder = Builder::new("bad-packed-operand", LiveSet::empty(), &[]);
    let bits = builder.constant_int(Type::I128, 0).unwrap();
    let ints = builder.bitcast(bits, Type::V128_I32).unwrap();
    let root = builder.fp_vector_unary(FpUnaryOp::Sqrt, 4, ints).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![root], state).unwrap();
    assert!(builder.finish().verify().is_err());

    // A packed compare's mask used as a floating-point operand.
    let mut builder = Builder::new("bad-packed-cmp", LiveSet::empty(), &[]);
    let bits = builder.constant_int(Type::I128, 0).unwrap();
    let f2 = builder.bitcast(bits, Type::V128_F64).unwrap();
    let flag = builder
        .fp_vector_cmp(FpCmpPred::Eq, false, 2, f2, f2)
        .unwrap();
    let sum = builder
        .fp_vector_binary(FpBinaryOp::Add, 2, flag, f2)
        .unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![sum], state).unwrap();
    assert!(builder.finish().verify().is_err());

    // A packed conversion whose type pair is not the one the operation names.
    let mut builder = Builder::new("bad-packed-convert", LiveSet::empty(), &[]);
    let bits = builder.constant_int(Type::I128, 0).unwrap();
    let f4 = builder.bitcast(bits, Type::V128_F32).unwrap();
    let bad = builder
        .fp_vector_convert(FpConvertOp::Widen, 2, f4, Type::V128_I64)
        .unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![bad], state).unwrap();
    assert!(builder.finish().verify().is_err());

    // A widening conversion at more lanes than a binary64 container holds.
    let mut builder = Builder::new("bad-packed-widen", LiveSet::empty(), &[]);
    let bits = builder.constant_int(Type::I128, 0).unwrap();
    let f4 = builder.bitcast(bits, Type::V128_F32).unwrap();
    let bad = builder
        .fp_vector_convert(FpConvertOp::Widen, 4, f4, Type::V128_F64)
        .unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![bad], state).unwrap();
    assert!(builder.finish().verify().is_err());
}

#[test]
fn bfloat16_conversions_verify_and_arithmetic_is_refused() {
    let mut builder = Builder::new("bf16", LiveSet::empty(), &[Type::BF16]);
    let single = builder.constant_float(Type::F32, 0x3f80_0000).unwrap();
    let narrowed = builder
        .fp_convert(FpConvertOp::NarrowBf16, single, Type::BF16)
        .unwrap();
    let widened = builder
        .fp_convert(FpConvertOp::WidenBf16, narrowed, Type::F32)
        .unwrap();
    let _back = builder
        .fp_convert(FpConvertOp::NarrowBf16, widened, Type::BF16)
        .unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![narrowed], state).unwrap();
    let function = builder.finish();
    function.verify().unwrap();
    let text = Printer::new(&function).to_text();
    assert!(text.contains("bfcvt %"), "{text}");
    assert!(text.contains("bfcvt-widen %"), "{text}");
    assert!(text.contains("bf16"), "{text}");

    // The direction is fixed.
    let mut builder = Builder::new("bad-bfcvt", LiveSet::empty(), &[]);
    let value = builder.constant_float(Type::F16, 0x3c00).unwrap();
    let narrowed = builder
        .fp_convert(FpConvertOp::NarrowBf16, value, Type::BF16)
        .unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![narrowed], state).unwrap();
    assert!(builder.finish().verify().is_err());

    // There is no BFloat16 arithmetic form: a BFCVT result cannot feed FADD.
    let mut builder = Builder::new("bad-bf16-add", LiveSet::empty(), &[]);
    let a = builder.constant_float(Type::BF16, 0x3f80).unwrap();
    let b = builder.constant_float(Type::BF16, 0x4000).unwrap();
    let sum = builder.fp_binary(FpBinaryOp::Add, a, b).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![sum], state).unwrap();
    assert!(builder.finish().verify().is_err());
}

#[test]
fn scalar_round_to_odd_conversion_verifies() {
    // FCVTXN is the scalar f64 -> f32 round-to-odd narrowing.
    let mut builder = Builder::new("fcvtxn", LiveSet::empty(), &[Type::F32]);
    let value = builder.constant_float(Type::F64, 1.5f64.to_bits()).unwrap();
    let odd = builder
        .fp_convert(FpConvertOp::NarrowOdd, value, Type::F32)
        .unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![odd], state).unwrap();
    builder.finish().verify().unwrap();

    // The direction is fixed: a binary32 source is not a round-to-odd narrow.
    let mut builder = Builder::new("bad-fcvtxn", LiveSet::empty(), &[Type::F32]);
    let value = builder.constant_float(Type::F32, 0).unwrap();
    let odd = builder
        .fp_convert(FpConvertOp::NarrowOdd, value, Type::F32)
        .unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![odd], state).unwrap();
    assert!(builder.finish().verify().is_err());
}

#[test]
fn verifier_rejects_bad_floating_point_types() {
    // A cross-format binary operation.
    let mut builder = Builder::new("bad-fp-binary", LiveSet::empty(), &[]);
    let a = builder.constant_float(Type::F32, 0).unwrap();
    let b = builder.constant_float(Type::F64, 0).unwrap();
    let sum = builder.fp_binary(FpBinaryOp::Add, a, b).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![sum], state).unwrap();
    let errors = builder.finish().verify().unwrap_err();
    assert!(!errors.is_empty());

    // An integer operand to a floating-point unary operation.
    let mut builder = Builder::new("bad-fp-unary", LiveSet::empty(), &[]);
    let value = builder.constant_int(Type::I32, 1).unwrap();
    let root = builder.fp_unary(FpUnaryOp::Sqrt, value).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![root], state).unwrap();
    assert!(builder.finish().verify().is_err());

    // A conversion whose type pair is not the one the op names.
    let mut builder = Builder::new("bad-fp-convert", LiveSet::empty(), &[]);
    let value = builder.constant_int(Type::I32, 1).unwrap();
    let narrowed = builder
        .fp_convert(FpConvertOp::Narrow, value, Type::F32)
        .unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![narrowed], state).unwrap();
    assert!(builder.finish().verify().is_err());

    // A flag assembly operand that is not i1.
    let mut builder = Builder::new("bad-flags", LiveSet::empty(), &[]);
    let wide = builder.constant_int(Type::I32, 1).unwrap();
    let nzcv = builder.nzcv_from_bits(wide, wide, wide, wide).unwrap();
    let state = builder.all_home_state_map();
    builder.set_state(StateKey::Nzcv, nzcv).unwrap();
    builder.ret(vec![], state).unwrap();
    assert!(builder.finish().verify().is_err());
}

#[test]
fn fpsr_is_a_live_state_key() {
    let live = LiveSet::empty().with(StateKey::Fpcr).with(StateKey::Fpsr);
    let keys: Vec<StateKey> = live.iter().collect();
    assert_eq!(keys, vec![StateKey::Fpcr, StateKey::Fpsr]);
    assert!(StateKey::Fpsr.is_valid());
    assert_eq!(StateKey::Fpsr.name(), "fpsr");
    assert!(LiveSet::all().contains(StateKey::Fpsr));
    assert_eq!(
        StateKey::Fpsr.ty(&Function::new("t", LiveSet::empty(), Vec::new())),
        Some(Type::I32)
    );
}

#[test]
fn type_constructors_and_display() {
    assert_eq!(Type::int(5).unwrap().to_string(), "i5");
    assert_eq!(Type::int(0), None);
    assert_eq!(Type::int(129), None);
    assert_eq!(
        Type::vector(256, LaneType::I32).unwrap().to_string(),
        "v256<8xi32>"
    );
    assert_eq!(Type::vector(64, LaneType::I8), None);
    assert_eq!(Type::pred(16).unwrap().to_string(), "pred<16>");
    assert_eq!(Type::pred(7), None);
    assert_eq!(Type::nzcv(FlagKind::Sub).to_string(), "nzcv<sub>");
    assert!(Type::nzcv(FlagKind::Sub).compatible(Type::nzcv(FlagKind::Add)));
    assert!(!Type::I32.compatible(Type::I64));
}

#[test]
fn live_set_iterates_in_canonical_order() {
    let live = LiveSet::empty()
        .with(StateKey::Reg(2))
        .with(StateKey::Sp)
        .with(StateKey::Reg(0))
        .with(StateKey::Nzcv)
        .with(StateKey::Fpcr);
    let keys: Vec<StateKey> = live.iter().collect();
    assert_eq!(
        keys,
        vec![
            StateKey::Reg(0),
            StateKey::Reg(2),
            StateKey::Sp,
            StateKey::Nzcv,
            StateKey::Fpcr
        ]
    );
    assert_eq!(live.len(), 5);
    assert!(live.contains(StateKey::Sp));
    assert!(!LiveSet::empty().contains(StateKey::Nzcv));
}

#[test]
fn guest_state_ops_cover_every_state_kind() {
    let live = LiveSet::empty()
        .with(StateKey::Reg(0))
        .with(StateKey::Sp)
        .with(StateKey::V(0))
        .with(StateKey::Z(0))
        .with(StateKey::P(0))
        .with(StateKey::Nzcv)
        .with(StateKey::Fpcr);
    let mut builder = Builder::new("state-kinds", live, &[]);
    let gp = builder.get_state(StateKey::Reg(0)).unwrap();
    builder.set_state(StateKey::Reg(0), gp).unwrap();
    let sp = builder.get_state(StateKey::Sp).unwrap();
    builder.set_state(StateKey::Sp, sp).unwrap();
    let v = builder.get_state(StateKey::V(0)).unwrap();
    builder.set_state(StateKey::V(0), v).unwrap();
    let z = builder.get_state(StateKey::Z(0)).unwrap();
    builder.set_state(StateKey::Z(0), z).unwrap();
    let p = builder.get_state(StateKey::P(0)).unwrap();
    builder.set_state(StateKey::P(0), p).unwrap();
    let nzcv = builder.get_state(StateKey::Nzcv).unwrap();
    builder.set_state(StateKey::Nzcv, nzcv).unwrap();
    let fpcr = builder.get_state(StateKey::Fpcr).unwrap();
    builder.set_state(StateKey::Fpcr, fpcr).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![], state).unwrap();
    builder.finish().verify().unwrap();
}

#[test]
fn vector_state_uses_the_scalar_i128_contract() {
    let live = LiveSet::empty().with(StateKey::V(0)).with(StateKey::V(31));
    assert!(live.contains(StateKey::V(0)));
    assert!(live.contains(StateKey::V(31)));
    assert_eq!(live.len(), 2);
    let mut builder = Builder::new("vector-state", live, &[]);
    assert_eq!(
        builder.function().state_key_type(StateKey::V(0)),
        Some(Type::I128)
    );
    assert!(
        builder
            .function()
            .state_key_accepts(StateKey::V(0), Type::I128)
    );
    assert!(
        !builder
            .function()
            .state_key_accepts(StateKey::V(0), Type::V128_I8)
    );
    let value = builder.get_state(StateKey::V(0)).unwrap();
    builder.set_state(StateKey::V(31), value).unwrap();
    // State maps and recovery maps accept a V entry like any other key.
    let map = builder.state_map(vec![
        StateEntry::value(StateKey::V(0), value),
        StateEntry::home(StateKey::V(31)),
    ]);
    let recovery =
        builder.recovery_map_with(0x1000, vec![StateEntry::value(StateKey::V(0), value)]);
    let address = builder.constant_int(Type::I64, 0x2000).unwrap();
    let attrs = MemAttrs::new(16, recovery);
    let loaded = builder.load(Type::I128, address, attrs).unwrap();
    builder.store(address, loaded, attrs).unwrap();
    builder.ret(vec![], map).unwrap();
    let function = builder.finish();
    function.verify().unwrap();
    let text = function.to_text();
    assert!(text.contains("get-state v0"), "{text}");
    assert!(text.contains("set-state v31"), "{text}");
    assert!(text.contains("size=16"), "{text}");
    assert!(text.contains(": i128"), "{text}");
}

#[test]
fn use_table_counts_operands_and_terminator_arguments() {
    let function = simple_function();
    let table = function.use_table();
    // v0 = entry parameter, used by the add.
    assert_eq!(table.count(ValueId::from_raw(0)), 1);
    // v1 = block parameter, used by the return.
    assert_eq!(table.count(ValueId::from_raw(1)), 1);
    // v2 = constant, used by the add.
    assert_eq!(table.count(ValueId::from_raw(2)), 1);
    // v3 = add, used by the branch argument.
    assert_eq!(table.count(ValueId::from_raw(3)), 1);
    assert!(matches!(
        table.sites(ValueId::from_raw(3))[0],
        UseSite::Terminator { .. }
    ));
}

#[test]
fn use_table_counts_state_map_values() {
    let live = LiveSet::empty().with(StateKey::Reg(0));
    let mut function = Function::new("state-use", live, vec![]);
    let block = function.entry();
    let constant = function
        .append_inst(block, InstKind::Constant(Constant::Int(7)), Some(Type::I64))
        .unwrap();
    let value = function.inst_result(constant).unwrap();
    let state = function.add_state_map(StateMap::from_entries(vec![StateEntry::value(
        StateKey::Reg(0),
        value,
    )]));
    function
        .set_terminator(
            block,
            Terminator::Ret {
                values: vec![],
                state,
            },
        )
        .unwrap();
    let table = function.use_table();
    assert_eq!(table.count(value), 1);
    assert!(matches!(
        table.sites(value)[0],
        UseSite::StateMapEntry { .. }
    ));
    function.verify().unwrap();
}

#[test]
fn verifier_rejects_undefined_value() {
    let mut builder = Builder::new("undefined", LiveSet::empty(), &[Type::I32]);
    let good = builder.constant_int(Type::I32, 1).unwrap();
    let bad = builder
        .binary(BinOp::Add, good, ValueId::from_raw(999))
        .unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![bad], state).unwrap();
    let errors = builder.finish().verify().unwrap_err();
    assert!(errors.contains_kind(IrErrorKind::UndefinedValue));
}

#[test]
fn verifier_rejects_use_of_dead_value() {
    let mut function = Function::new("dead", LiveSet::empty(), vec![Type::I32]);
    let block = function.entry();
    let constant_inst = function
        .append_inst(block, InstKind::Constant(Constant::Int(1)), Some(Type::I32))
        .unwrap();
    let constant = function.inst_result(constant_inst).unwrap();
    function.remove_inst(constant_inst).unwrap();
    let sum_inst = function
        .append_inst(
            block,
            InstKind::Binary {
                op: BinOp::Add,
                lhs: constant,
                rhs: constant,
            },
            Some(Type::I32),
        )
        .unwrap();
    let sum = function.inst_result(sum_inst).unwrap();
    let state = home_state(&mut function);
    function
        .set_terminator(
            block,
            Terminator::Ret {
                values: vec![sum],
                state,
            },
        )
        .unwrap();
    let errors = function.verify().unwrap_err();
    assert!(errors.contains_kind(IrErrorKind::DeadValue));
}

#[test]
fn verifier_rejects_use_before_definition_in_one_block() {
    let mut builder = Builder::new("order", LiveSet::empty(), &[Type::I32]);
    let a = builder.constant_int(Type::I32, 1).unwrap();
    let b = builder.constant_int(Type::I32, 2).unwrap();
    let first = builder.binary(BinOp::Add, a, b).unwrap();
    let later = builder.binary(BinOp::Mul, a, b).unwrap();
    let mut function = builder.finish();
    let first_inst = function.def_inst(first).unwrap();
    function
        .set_inst_kind(
            first_inst,
            InstKind::Binary {
                op: BinOp::Add,
                lhs: later,
                rhs: later,
            },
        )
        .unwrap();
    let state = home_state(&mut function);
    function
        .set_terminator(
            function.entry(),
            Terminator::Ret {
                values: vec![first],
                state,
            },
        )
        .unwrap();
    let errors = function.verify().unwrap_err();
    assert!(errors.contains_kind(IrErrorKind::NotDominated));
}

#[test]
fn verifier_rejects_block_parameter_outside_dominance() {
    let live = LiveSet::empty();
    let mut builder = Builder::new("param-dom", live, &[Type::I32]);
    let then_block = builder.create_block(&[Type::I32]);
    let else_block = builder.create_block(&[Type::I32]);
    let constant = builder.constant_int(Type::I32, 7).unwrap();
    let cond = builder.constant_int(Type::I1, 1).unwrap();
    let state = builder.all_home_state_map();
    builder
        .cond_br(
            cond,
            then_block,
            vec![constant],
            else_block,
            vec![constant],
            state,
        )
        .unwrap();
    builder.switch_to(then_block).unwrap();
    let then_param = builder.function().block_params(then_block).unwrap()[0];
    let state = builder.all_home_state_map();
    builder.br(else_block, vec![then_param], state).unwrap();
    builder.switch_to(else_block).unwrap();
    let else_param = builder.function().block_params(else_block).unwrap()[0];
    let sum = builder.binary(BinOp::Add, then_param, else_param).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![sum], state).unwrap();
    let errors = builder.finish().verify().unwrap_err();
    assert!(errors.contains_kind(IrErrorKind::NotDominated));
}

#[test]
fn verifier_rejects_missing_terminator_on_extra_block() {
    let mut builder = Builder::new("missing", LiveSet::empty(), &[]);
    let _extra = builder.create_block(&[]);
    let state = builder.all_home_state_map();
    builder.ret(vec![], state).unwrap();
    let errors = builder.finish().verify().unwrap_err();
    assert!(errors.contains_kind(IrErrorKind::MissingTerminator));
}

#[test]
fn verifier_rejects_definition_in_unreachable_block() {
    let mut function = Function::new("unreachable-def", LiveSet::empty(), vec![Type::I32]);
    let entry = function.entry();
    let reachable = function.add_block(&[]);
    let dead = function.add_block(&[]);
    let state = home_state(&mut function);
    function
        .set_terminator(
            entry,
            Terminator::Br {
                target: reachable,
                args: vec![],
                state,
            },
        )
        .unwrap();
    let inst = function
        .append_inst(dead, InstKind::Constant(Constant::Int(1)), Some(Type::I32))
        .unwrap();
    let value = function.inst_result(inst).unwrap();
    let state = home_state(&mut function);
    function
        .set_terminator(dead, Terminator::Unreachable { state })
        .unwrap();
    let sum = function
        .append_inst(
            reachable,
            InstKind::Binary {
                op: BinOp::Add,
                lhs: value,
                rhs: value,
            },
            Some(Type::I32),
        )
        .unwrap();
    let sum = function.inst_result(sum).unwrap();
    let state = home_state(&mut function);
    function
        .set_terminator(
            reachable,
            Terminator::Ret {
                values: vec![sum],
                state,
            },
        )
        .unwrap();
    let errors = function.verify().unwrap_err();
    assert!(errors.contains_kind(IrErrorKind::NotDominated));
}

#[test]
fn verifier_rejects_branch_arity_mismatch() {
    let mut builder = Builder::new("arity", LiveSet::empty(), &[]);
    let target = builder.create_block(&[Type::I32, Type::I32]);
    let constant = builder.constant_int(Type::I32, 1).unwrap();
    let state = builder.all_home_state_map();
    builder.br(target, vec![constant], state).unwrap();
    builder.switch_to(target).unwrap();
    let state = builder.all_home_state_map();
    builder.unreachable(state).unwrap();
    let errors = builder.finish().verify().unwrap_err();
    assert!(errors.contains_kind(IrErrorKind::ArityMismatch));
}

#[test]
fn verifier_rejects_branch_argument_type_mismatch() {
    let mut builder = Builder::new("arg-type", LiveSet::empty(), &[]);
    let target = builder.create_block(&[Type::I32]);
    let constant = builder.constant_int(Type::I64, 1).unwrap();
    let state = builder.all_home_state_map();
    builder.br(target, vec![constant], state).unwrap();
    builder.switch_to(target).unwrap();
    let state = builder.all_home_state_map();
    builder.unreachable(state).unwrap();
    let errors = builder.finish().verify().unwrap_err();
    assert!(errors.contains_kind(IrErrorKind::TypeMismatch));
}

#[test]
fn verifier_rejects_bad_branch_target() {
    let mut function = Function::new("target", LiveSet::empty(), vec![]);
    let state = home_state(&mut function);
    function
        .set_terminator(
            function.entry(),
            Terminator::Br {
                target: BlockId::from_raw(9),
                args: vec![],
                state,
            },
        )
        .unwrap();
    let errors = function.verify().unwrap_err();
    assert!(errors.contains_kind(IrErrorKind::InvalidBlock));
}

#[test]
fn verifier_rejects_bad_state_map_id() {
    let mut function = Function::new("state-id", LiveSet::empty(), vec![]);
    function
        .set_terminator(
            function.entry(),
            Terminator::Br {
                target: function.entry(),
                args: vec![],
                state: StateMapId::from_raw(9),
            },
        )
        .unwrap();
    let errors = function.verify().unwrap_err();
    assert!(errors.contains_kind(IrErrorKind::InvalidStateMap));
}

#[test]
fn verifier_rejects_return_arity_and_type() {
    let mut builder = Builder::new("ret-arity", LiveSet::empty(), &[Type::I32]);
    let a = builder.constant_int(Type::I32, 1).unwrap();
    let b = builder.constant_int(Type::I32, 2).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![a, b], state).unwrap();
    let errors = builder.finish().verify().unwrap_err();
    assert!(errors.contains_kind(IrErrorKind::ArityMismatch));

    let mut builder = Builder::new("ret-type", LiveSet::empty(), &[Type::I32]);
    let wide = builder.constant_int(Type::I64, 1).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![wide], state).unwrap();
    let errors = builder.finish().verify().unwrap_err();
    assert!(errors.contains_kind(IrErrorKind::TypeMismatch));
}

#[test]
fn verifier_rejects_non_i1_condition() {
    let mut builder = Builder::new("cond", LiveSet::empty(), &[]);
    let then_block = builder.create_block(&[]);
    let else_block = builder.create_block(&[]);
    let cond = builder.constant_int(Type::I32, 1).unwrap();
    let state = builder.all_home_state_map();
    builder
        .cond_br(cond, then_block, vec![], else_block, vec![], state)
        .unwrap();
    builder.switch_to(then_block).unwrap();
    let state = builder.all_home_state_map();
    builder.unreachable(state).unwrap();
    builder.switch_to(else_block).unwrap();
    let state = builder.all_home_state_map();
    builder.unreachable(state).unwrap();
    let errors = builder.finish().verify().unwrap_err();
    assert!(errors.contains_kind(IrErrorKind::TypeMismatch));
}

#[test]
fn verifier_rejects_missing_live_state() {
    let live = LiveSet::empty().with(StateKey::Reg(0));
    let mut builder = Builder::new("missing-live", live, &[]);
    let state = builder.state_map(vec![]);
    builder.ret(vec![], state).unwrap();
    let errors = builder.finish().verify().unwrap_err();
    assert!(errors.contains_kind(IrErrorKind::MissingLiveState));
}

#[test]
fn verifier_rejects_duplicate_state_entry() {
    let mut builder = Builder::new("dup-state", LiveSet::empty(), &[]);
    let state = builder.state_map(vec![
        StateEntry::home(StateKey::Reg(0)),
        StateEntry::home(StateKey::Reg(0)),
    ]);
    builder.ret(vec![], state).unwrap();
    let errors = builder.finish().verify().unwrap_err();
    assert!(errors.contains_kind(IrErrorKind::DuplicateStateEntry));
}

#[test]
fn verifier_rejects_invalid_state_key() {
    let mut builder = Builder::new("bad-key", LiveSet::empty(), &[]);
    let state = builder.state_map(vec![StateEntry::home(StateKey::Reg(31))]);
    builder.ret(vec![], state).unwrap();
    let errors = builder.finish().verify().unwrap_err();
    assert!(errors.contains_kind(IrErrorKind::InvalidStateKey));
}

#[test]
fn verifier_rejects_state_value_type_mismatch() {
    let mut builder = Builder::new("state-type", LiveSet::empty(), &[]);
    let value = builder.constant_int(Type::I32, 1).unwrap();
    let state = builder.state_map(vec![StateEntry::value(StateKey::Reg(0), value)]);
    builder.ret(vec![], state).unwrap();
    let errors = builder.finish().verify().unwrap_err();
    assert!(errors.contains_kind(IrErrorKind::TypeMismatch));
}

#[test]
fn verifier_rejects_state_value_outside_dominance() {
    let live = LiveSet::empty().with(StateKey::Reg(0));
    let mut builder = Builder::new("state-dom", live, &[Type::I64]);
    let then_block = builder.create_block(&[Type::I64]);
    let else_block = builder.create_block(&[]);
    let incoming = builder.constant_int(Type::I64, 1).unwrap();
    let cond = builder.constant_int(Type::I1, 1).unwrap();
    let state = builder.all_home_state_map();
    builder
        .cond_br(cond, then_block, vec![incoming], else_block, vec![], state)
        .unwrap();
    builder.switch_to(then_block).unwrap();
    let then_param = builder.function().block_params(then_block).unwrap()[0];
    let state = builder.all_home_state_map();
    builder.br(else_block, vec![], state).unwrap();
    builder.switch_to(else_block).unwrap();
    let state = builder.state_map(vec![StateEntry::value(StateKey::Reg(0), then_param)]);
    builder.unreachable(state).unwrap();
    let errors = builder.finish().verify().unwrap_err();
    assert!(errors.contains_kind(IrErrorKind::NotDominated));
}

#[test]
fn verifier_rejects_invalid_recovery_map_id() {
    let mut builder = Builder::new("recovery", LiveSet::empty(), &[Type::I32]);
    let addr = builder.constant_int(Type::I64, 0).unwrap();
    let value = builder
        .load(
            Type::I32,
            addr,
            MemAttrs::new(4, RecoveryMapId::from_raw(9)),
        )
        .unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![value], state).unwrap();
    let errors = builder.finish().verify().unwrap_err();
    assert!(errors.contains_kind(IrErrorKind::InvalidRecoveryMap));
}

#[test]
fn verifier_rejects_invalid_memory_size_and_signed_store() {
    let mut builder = Builder::new("mem-size", LiveSet::empty(), &[Type::I32]);
    let recovery = builder.recovery_map(0);
    let addr = builder.constant_int(Type::I64, 0).unwrap();
    let mut attrs = MemAttrs::new(3, recovery);
    attrs.size = 3;
    let value = builder.load(Type::I32, addr, attrs).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![value], state).unwrap();
    let errors = builder.finish().verify().unwrap_err();
    assert!(errors.contains_kind(IrErrorKind::InvalidMemoryAccess));

    let mut builder = Builder::new("signed-store", LiveSet::empty(), &[]);
    let recovery = builder.recovery_map(0);
    let addr = builder.constant_int(Type::I64, 0).unwrap();
    let value = builder.constant_int(Type::I32, 0).unwrap();
    builder
        .store(addr, value, MemAttrs::new(4, recovery).signed())
        .unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![], state).unwrap();
    let errors = builder.finish().verify().unwrap_err();
    assert!(errors.contains_kind(IrErrorKind::InvalidMemoryAccess));
}

#[test]
fn verifier_rejects_bad_cast_width() {
    let mut builder = Builder::new("cast", LiveSet::empty(), &[Type::I32]);
    let wide = builder.constant_int(Type::I64, 1).unwrap();
    let narrow = builder.cast(CastOp::Zext, wide, Type::I32).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![narrow], state).unwrap();
    let errors = builder.finish().verify().unwrap_err();
    assert!(errors.contains_kind(IrErrorKind::TypeMismatch));
}

#[test]
fn verifier_rejects_nzcv_kind_mismatch() {
    let mut builder = Builder::new("nzcv", LiveSet::empty(), &[]);
    let a = builder.constant_int(Type::I32, 1).unwrap();
    let b = builder.constant_int(Type::I32, 2).unwrap();
    builder
        .append_value(
            InstKind::NzcvFromBin {
                kind: FlagKind::Add,
                op: FlagBinOp::Sub,
                lhs: a,
                rhs: b,
                carry_in: None,
            },
            Type::nzcv(FlagKind::Add),
        )
        .unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![], state).unwrap();
    let errors = builder.finish().verify().unwrap_err();
    assert!(errors.contains_kind(IrErrorKind::TypeMismatch));
}

#[test]
fn verifier_rejects_binary_operand_type_mismatch() {
    let mut builder = Builder::new("binary", LiveSet::empty(), &[Type::I32]);
    let narrow = builder.constant_int(Type::I32, 1).unwrap();
    let wide = builder.constant_int(Type::I64, 2).unwrap();
    let sum = builder.binary(BinOp::Add, narrow, wide).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![sum], state).unwrap();
    let errors = builder.finish().verify().unwrap_err();
    assert!(errors.contains_kind(IrErrorKind::TypeMismatch));
}

#[test]
fn verifier_rejects_missing_result_on_arithmetic() {
    let mut function = Function::new("no-result", LiveSet::empty(), vec![]);
    let block = function.entry();
    let a = function
        .append_inst(block, InstKind::Constant(Constant::Int(1)), Some(Type::I32))
        .unwrap();
    let a = function.inst_result(a).unwrap();
    let b = function
        .append_inst(block, InstKind::Constant(Constant::Int(2)), Some(Type::I32))
        .unwrap();
    let b = function.inst_result(b).unwrap();
    function
        .append_inst(
            block,
            InstKind::Binary {
                op: BinOp::Add,
                lhs: a,
                rhs: b,
            },
            None,
        )
        .unwrap();
    let state = home_state(&mut function);
    function
        .set_terminator(
            block,
            Terminator::Ret {
                values: vec![],
                state,
            },
        )
        .unwrap();
    let errors = function.verify().unwrap_err();
    assert!(errors.contains_kind(IrErrorKind::ResultMismatch));
}

#[test]
fn verifier_rejects_set_state_type_mismatch() {
    let mut builder = Builder::new("set-state", LiveSet::empty(), &[]);
    let value = builder.constant_int(Type::I32, 1).unwrap();
    builder.set_state(StateKey::Reg(0), value).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![], state).unwrap();
    let errors = builder.finish().verify().unwrap_err();
    assert!(errors.contains_kind(IrErrorKind::TypeMismatch));
}

#[test]
fn verifier_rejects_get_state_result_type_mismatch() {
    let mut builder = Builder::new("get-state", LiveSet::empty(), &[]);
    builder
        .append_value(
            InstKind::GetState {
                key: StateKey::Reg(0),
            },
            Type::I32,
        )
        .unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![], state).unwrap();
    let errors = builder.finish().verify().unwrap_err();
    assert!(errors.contains_kind(IrErrorKind::TypeMismatch));
}

#[test]
fn verifier_rejects_cond_on_non_nzcv_value() {
    let mut builder = Builder::new("cond-input", LiveSet::empty(), &[]);
    let input = builder.constant_int(Type::I1, 1).unwrap();
    builder
        .append_value(
            InstKind::Cond {
                nzcv: input,
                cond: CondCode::Eq,
            },
            Type::I1,
        )
        .unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![], state).unwrap();
    let errors = builder.finish().verify().unwrap_err();
    assert!(errors.contains_kind(IrErrorKind::TypeMismatch));
}

#[test]
fn verifier_rejects_load_address_type() {
    let mut builder = Builder::new("addr", LiveSet::empty(), &[Type::I32]);
    let recovery = builder.recovery_map(0);
    let addr = builder.constant_int(Type::I32, 0).unwrap();
    let value = builder
        .load(Type::I32, addr, MemAttrs::new(4, recovery))
        .unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![value], state).unwrap();
    let errors = builder.finish().verify().unwrap_err();
    assert!(errors.contains_kind(IrErrorKind::TypeMismatch));
}

#[test]
fn verifier_rejects_indirect_call_target_type() {
    let mut builder = Builder::new("call-target", LiveSet::empty(), &[]);
    let next = builder.create_block(&[]);
    let target = builder.constant_int(Type::I32, 0).unwrap();
    let state = builder.all_home_state_map();
    builder
        .call(CallTarget::Indirect(target), vec![], next, vec![], state)
        .unwrap();
    builder.switch_to(next).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![], state).unwrap();
    let errors = builder.finish().verify().unwrap_err();
    assert!(errors.contains_kind(IrErrorKind::TypeMismatch));
}

#[test]
fn verifier_rejects_recovery_map_value_type() {
    let mut builder = Builder::new("recovery-type", LiveSet::empty(), &[Type::I32]);
    let recovery = builder.recovery_map(0);
    let addr = builder.constant_int(Type::I64, 0).unwrap();
    let value = builder
        .load(Type::I32, addr, MemAttrs::new(4, recovery))
        .unwrap();
    let wrong = builder.constant_int(Type::I32, 1).unwrap();
    let recovery2 = builder.recovery_map_with(4, vec![StateEntry::value(StateKey::Reg(0), wrong)]);
    let _ = builder
        .load(Type::I32, addr, MemAttrs::new(4, recovery2))
        .unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![value], state).unwrap();
    let errors = builder.finish().verify().unwrap_err();
    assert!(errors.contains_kind(IrErrorKind::TypeMismatch));
}

#[test]
fn verifier_rejects_select_arm_type_mismatch() {
    let mut builder = Builder::new("select", LiveSet::empty(), &[Type::I32]);
    let cond = builder.constant_int(Type::I1, 1).unwrap();
    let then_value = builder.constant_int(Type::I32, 1).unwrap();
    let else_value = builder.constant_int(Type::I64, 2).unwrap();
    let selected = builder.select(cond, then_value, else_value).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![selected], state).unwrap();
    let errors = builder.finish().verify().unwrap_err();
    assert!(errors.contains_kind(IrErrorKind::TypeMismatch));
}

#[test]
fn verifier_accepts_well_formed_call_terminator() {
    let mut function = Function::new("call", LiveSet::empty(), vec![]);
    let block = function.entry();
    let addr = function
        .append_inst(
            block,
            InstKind::Constant(Constant::Int(0x4000)),
            Some(Type::I64),
        )
        .unwrap();
    let addr = function.inst_result(addr).unwrap();
    let next = function.add_block(&[]);
    let state = home_state(&mut function);
    function
        .set_terminator(
            block,
            Terminator::Call {
                target: CallTarget::Indirect(addr),
                args: vec![],
                next,
                next_args: vec![],
                state,
            },
        )
        .unwrap();
    let state = home_state(&mut function);
    function
        .set_terminator(
            next,
            Terminator::Ret {
                values: vec![],
                state,
            },
        )
        .unwrap();
    function.verify().unwrap();
}

#[test]
fn remove_block_param_rewrites_all_edges() {
    let mut builder = Builder::new("coalesce", LiveSet::empty(), &[Type::I32]);
    let next = builder.create_block(&[Type::I32]);
    let constant = builder.constant_int(Type::I32, 5).unwrap();
    let state = builder.all_home_state_map();
    builder.br(next, vec![constant], state).unwrap();
    builder.switch_to(next).unwrap();
    let param = builder.function().block_params(next).unwrap()[0];
    let state = builder.all_home_state_map();
    builder.ret(vec![param], state).unwrap();
    let mut function = builder.finish();
    let param = function.block_params(next).unwrap()[0];
    assert_eq!(function.replace_all_uses(param, constant), 1);
    function.remove_block_param(next, 0).unwrap();
    assert!(function.block_params(next).unwrap().is_empty());
    assert!(
        function
            .terminator(function.entry())
            .unwrap()
            .args_for(next)
            .unwrap()
            .is_empty()
    );
    function.verify().unwrap();
}

#[test]
fn replace_all_uses_rewrites_state_maps() {
    let live = LiveSet::empty().with(StateKey::Reg(0));
    let mut function = Function::new("replace", live, vec![]);
    let block = function.entry();
    let first_inst = function
        .append_inst(block, InstKind::Constant(Constant::Int(1)), Some(Type::I64))
        .unwrap();
    let first = function.inst_result(first_inst).unwrap();
    let state = function.add_state_map(StateMap::from_entries(vec![StateEntry::value(
        StateKey::Reg(0),
        first,
    )]));
    function
        .set_terminator(
            block,
            Terminator::Ret {
                values: vec![],
                state,
            },
        )
        .unwrap();
    function.verify().unwrap();
    let second_inst = function
        .append_inst(block, InstKind::Constant(Constant::Int(2)), Some(Type::I64))
        .unwrap();
    let second = function.inst_result(second_inst).unwrap();
    assert_eq!(function.replace_all_uses(first, second), 1);
    let map = function.state_map(state).unwrap();
    assert_eq!(
        map.get(StateKey::Reg(0)).unwrap().location,
        StateLocation::Value(second)
    );
    function.verify().unwrap();
}

#[test]
fn move_inst_reorders_instructions() {
    let mut builder = Builder::new("move", LiveSet::empty(), &[Type::I32]);
    let first = builder.constant_int(Type::I32, 1).unwrap();
    let second = builder.constant_int(Type::I32, 2).unwrap();
    let sum = builder.binary(BinOp::Add, first, second).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![sum], state).unwrap();
    let mut function = builder.finish();
    let second_inst = function.def_inst(second).unwrap();
    function
        .move_inst(second_inst, function.entry(), 0)
        .unwrap();
    function.verify().unwrap();
    assert_eq!(function.insts(function.entry()).unwrap()[0], second_inst);
}

#[test]
fn unreachable_block_dominance_is_not_enforced() {
    // Documented behaviour: unreachable blocks are structurally checked but have no dominance
    // relationship. A value from the entry may appear there without tripping the verifier.
    let mut function = Function::new("unreachable", LiveSet::empty(), vec![]);
    let entry = function.entry();
    let constant_inst = function
        .append_inst(entry, InstKind::Constant(Constant::Int(1)), Some(Type::I32))
        .unwrap();
    let constant = function.inst_result(constant_inst).unwrap();
    let state = home_state(&mut function);
    function
        .set_terminator(
            entry,
            Terminator::Ret {
                values: vec![],
                state,
            },
        )
        .unwrap();
    let dead = function.add_block(&[]);
    function
        .append_inst(
            dead,
            InstKind::Binary {
                op: BinOp::Add,
                lhs: constant,
                rhs: constant,
            },
            Some(Type::I32),
        )
        .unwrap();
    let state = home_state(&mut function);
    function
        .set_terminator(dead, Terminator::Unreachable { state })
        .unwrap();
    function.verify().unwrap();
}

#[test]
fn removed_instruction_is_not_visible_and_leaves_no_dangling_uses() {
    let mut function = Function::new("removed", LiveSet::empty(), vec![]);
    let block = function.entry();
    let inst = function
        .append_inst(block, InstKind::Constant(Constant::Int(1)), Some(Type::I32))
        .unwrap();
    let value = function.inst_result(inst).unwrap();
    assert!(function.inst(inst).is_some());
    function.remove_inst(inst).unwrap();
    assert!(function.inst(inst).is_none());
    assert_eq!(function.value_def(value), Some(ValueDef::Dead));
    let state = home_state(&mut function);
    function
        .set_terminator(block, Terminator::Unreachable { state })
        .unwrap();
    function.verify().unwrap();
}

#[test]
fn verifier_rejects_result_presence_mismatch() {
    let mut builder = Builder::new("result", LiveSet::empty(), &[]);
    // Store has no result, but ask the builder for one.
    let addr = builder.constant_int(Type::I64, 0).unwrap();
    let value = builder.constant_int(Type::I32, 0).unwrap();
    let recovery = builder.recovery_map(0);
    builder
        .append_value(
            InstKind::Store {
                addr,
                value,
                mem: MemAttrs::new(4, recovery),
            },
            Type::I32,
        )
        .unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![], state).unwrap();
    let errors = builder.finish().verify().unwrap_err();
    assert!(errors.contains_kind(IrErrorKind::ResultMismatch));
}

#[test]
fn verifier_rejects_predicate_constant_beyond_lanes() {
    let mut builder = Builder::new("pred", LiveSet::empty(), &[]);
    builder
        .constant(Type::PRED8, Constant::Pred(0x1_0000))
        .unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![], state).unwrap();
    let errors = builder.finish().verify().unwrap_err();
    assert!(errors.contains_kind(IrErrorKind::InvalidConstant));
}

#[test]
fn verifier_accepts_legal_predicate_constant() {
    let mut builder = Builder::new("pred-ok", LiveSet::empty(), &[]);
    builder
        .constant(Type::PRED8, Constant::Pred(0x00ff))
        .unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![], state).unwrap();
    builder.finish().verify().unwrap();
}

#[test]
fn tpidr_el0_is_a_first_class_state_key() {
    let live = LiveSet::empty()
        .with(StateKey::Reg(0))
        .with(StateKey::TpidrEl0);
    assert!(live.contains(StateKey::TpidrEl0));
    assert_eq!(live.len(), 2);
    assert_eq!(
        live.iter().collect::<Vec<_>>(),
        vec![StateKey::Reg(0), StateKey::TpidrEl0],
        "tpidr_el0 iterates last"
    );
    assert_eq!(StateKey::TpidrEl0.name(), "tpidr_el0");
    assert!(StateKey::TpidrEl0.is_valid());

    let mut builder = Builder::new("tpidr", live, &[]);
    let thread_pointer = builder.get_state(StateKey::TpidrEl0).unwrap();
    assert_eq!(
        builder.function().value_type(thread_pointer),
        Some(Type::I64)
    );
    builder.set_state(StateKey::Reg(0), thread_pointer).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![], state).unwrap();
    let function = builder.finish();
    function.verify().unwrap();
    let text = function.to_text();
    assert!(text.contains("get-state tpidr_el0"), "{text}");
    assert!(text.contains("tpidr_el0=home"), "{text}");

    // Writing the key is architecturally meaningful and type-checked.
    let mut builder = Builder::new("tpidr-write", LiveSet::empty(), &[]);
    let value = builder.constant_int(Type::I64, 0x1234).unwrap();
    builder.set_state(StateKey::TpidrEl0, value).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![], state).unwrap();
    builder.finish().verify().unwrap();

    let mut builder = Builder::new("tpidr-bad-write", LiveSet::empty(), &[]);
    let narrow = builder.constant_int(Type::I32, 1).unwrap();
    builder.set_state(StateKey::TpidrEl0, narrow).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![], state).unwrap();
    let errors = builder.finish().verify().unwrap_err();
    assert!(errors.contains_kind(IrErrorKind::TypeMismatch));
}

#[test]
fn builder_and_printer_cover_count_reverse_and_high_multiply() {
    let mut builder = Builder::new("bitops", LiveSet::empty(), &[]);
    let value = builder
        .constant_int(Type::I64, 0x0123_4567_89ab_cdef)
        .unwrap();
    let amount = builder.constant_int(Type::I64, 3).unwrap();
    let clz = builder.unary(UnaryOp::Clz, value).unwrap();
    let rbit = builder.unary(UnaryOp::Rbit, value).unwrap();
    let rev = builder.reverse_bytes(value, 4).unwrap();
    let high = builder.mul_high(true, value, amount).unwrap();
    assert_eq!(builder.function().value_type(clz), Some(Type::I64));
    assert_eq!(builder.function().value_type(rbit), Some(Type::I64));
    assert_eq!(builder.function().value_type(rev), Some(Type::I64));
    assert_eq!(builder.function().value_type(high), Some(Type::I64));
    builder.set_state(StateKey::Reg(0), clz).unwrap();
    builder.set_state(StateKey::Reg(1), rbit).unwrap();
    builder.set_state(StateKey::Reg(2), rev).unwrap();
    builder.set_state(StateKey::Reg(3), high).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![], state).unwrap();
    let function = builder.finish();
    function.verify().unwrap();
    let text = function.to_text();
    assert!(text.contains("clz %"), "{text}");
    assert!(text.contains("rbit %"), "{text}");
    assert!(
        text.contains("rev-bytes %") && text.contains("group=4"),
        "{text}"
    );
    assert!(text.contains("smulh %"), "{text}");
}

#[test]
fn verifier_rejects_invalid_byte_reversal_shapes() {
    // A group size other than 2, 4 or 8 is not representable.
    let mut builder = Builder::new("rev-group", LiveSet::empty(), &[]);
    let value = builder.constant_int(Type::I32, 1).unwrap();
    builder.reverse_bytes(value, 3).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![], state).unwrap();
    let errors = builder.finish().verify().unwrap_err();
    assert!(errors.contains_kind(IrErrorKind::TypeMismatch));

    // The type width must be a whole number of groups.
    let mut builder = Builder::new("rev-width", LiveSet::empty(), &[]);
    let value = builder.constant_int(Type::I32, 1).unwrap();
    builder.reverse_bytes(value, 8).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![], state).unwrap();
    let errors = builder.finish().verify().unwrap_err();
    assert!(errors.contains_kind(IrErrorKind::TypeMismatch));

    let mut builder = Builder::new("rev-odd", LiveSet::empty(), &[]);
    let value = builder.constant_int(Type::int(7).unwrap(), 1).unwrap();
    builder.reverse_bytes(value, 2).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![], state).unwrap();
    let errors = builder.finish().verify().unwrap_err();
    assert!(errors.contains_kind(IrErrorKind::TypeMismatch));
}

#[test]
fn verifier_checks_high_multiply_operand_widths() {
    let mut builder = Builder::new("mulhigh", LiveSet::empty(), &[]);
    let wide = builder.constant_int(Type::I64, 1).unwrap();
    let narrow = builder.constant_int(Type::I32, 2).unwrap();
    let value = builder.binary(BinOp::UMulHigh, wide, narrow).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![value], state).unwrap();
    let errors = builder.finish().verify().unwrap_err();
    assert!(errors.contains_kind(IrErrorKind::TypeMismatch));
}

#[test]
fn terminated_block_rejects_new_parameters() {
    let mut function = Function::new("param", LiveSet::empty(), vec![]);
    let block = function.entry();
    let param = function.add_block_param(block, Type::I32).unwrap();
    let state = home_state(&mut function);
    function
        .set_terminator(
            block,
            Terminator::Ret {
                values: vec![],
                state,
            },
        )
        .unwrap();
    let error = function.add_block_param(block, Type::I64).unwrap_err();
    assert_eq!(error.kind(), IrErrorKind::BlockTerminated);
    assert_eq!(function.value_type(param), Some(Type::I32));
    function.verify().unwrap();
}

#[test]
fn vector_integer_operations_name_their_lane() {
    let live = LiveSet::empty().with(StateKey::V(0)).with(StateKey::V(1));
    let mut builder = Builder::new("vector-ops", live, &[]);
    let lhs = builder.get_state(StateKey::V(0)).unwrap();
    let rhs = builder.get_state(StateKey::V(1)).unwrap();
    for lane in [VectorLane::B, VectorLane::H, VectorLane::S, VectorLane::D] {
        assert!(matches!(lane.bits(), 8 | 16 | 32 | 64));
        assert_eq!(lane.lanes() * lane.bits(), 128);
        for q in [false, true] {
            let mut ops = vec![
                VectorBinOp::Add,
                VectorBinOp::Sub,
                VectorBinOp::And,
                VectorBinOp::Orr,
                VectorBinOp::Eor,
                VectorBinOp::Sqadd,
                VectorBinOp::Uqadd,
                VectorBinOp::Sqsub,
                VectorBinOp::Uqsub,
            ];
            // The multiply, minimum/maximum, absolute-difference and halving forms exist only
            // at 8-, 16- and 32-bit lanes.
            if lane != VectorLane::D {
                ops.extend([
                    VectorBinOp::Mul,
                    VectorBinOp::Smax,
                    VectorBinOp::Umax,
                    VectorBinOp::Smin,
                    VectorBinOp::Umin,
                    VectorBinOp::Sabd,
                    VectorBinOp::Uabd,
                    VectorBinOp::Shadd,
                    VectorBinOp::Uhadd,
                    VectorBinOp::Shsub,
                    VectorBinOp::Uhsub,
                    VectorBinOp::Srhadd,
                    VectorBinOp::Urhadd,
                ]);
            }
            for op in ops {
                assert!(op.supports_lane(lane), "{op:?} at {}", lane.name());
                assert_eq!(
                    op.is_lane_wise(),
                    !matches!(op, VectorBinOp::And | VectorBinOp::Orr | VectorBinOp::Eor)
                );
                let value = builder.vector_bin(op, lane, q, lhs, rhs).unwrap();
                assert_eq!(builder.function().value_type(value), Some(Type::I128));
                builder.set_state(StateKey::V(2), value).unwrap();
            }
            if lane != VectorLane::D {
                let reduced = builder
                    .vector_reduce(VectorReduceOp::Addv, lane, q, lhs)
                    .unwrap();
                assert_eq!(
                    builder.function().value_type(reduced),
                    Some(lane.int_type())
                );
                let wide = builder.cast(CastOp::Zext, reduced, Type::I128).unwrap();
                builder.set_state(StateKey::V(5), wide).unwrap();
            }
            let gpr = builder.get_state(StateKey::Reg(0)).unwrap();
            let source = if lane.int_type() == Type::I64 {
                gpr
            } else {
                builder.cast(CastOp::Trunc, gpr, lane.int_type()).unwrap()
            };
            let splat = builder.vector_dup(lane, q, source).unwrap();
            assert_eq!(builder.function().value_type(splat), Some(Type::I128));
            builder.set_state(StateKey::V(3), splat).unwrap();
            let cmp = builder
                .vector_cmp_zero(CmpPred::Sgt, lane, q, splat)
                .unwrap();
            assert_eq!(builder.function().value_type(cmp), Some(Type::I128));
            builder.set_state(StateKey::V(4), cmp).unwrap();
        }
    }
    let state = builder.all_home_state_map();
    builder.ret(vec![], state).unwrap();
    let function = builder.finish();
    function.verify().unwrap();
    let text = function.to_text();
    assert!(text.contains("vadd .b"), "{text}");
    assert!(text.contains("vsub .d"), "{text}");
    assert!(text.contains("vmul .b"), "{text}");
    // The bitwise forms are lane-independent, so the printer omits the lane suffix.
    assert!(text.contains("vand %"), "{text}");
    assert!(text.contains("vorr %"), "{text}");
    assert!(text.contains("veor %"), "{text}");
    assert!(text.contains("vdup .h"), "{text}");
    assert!(text.contains("vcmp .sgt.s"), "{text}");
    assert!(text.contains("vsmax .b"), "{text}");
    assert!(text.contains("vuabd .h"), "{text}");
    assert!(text.contains("vsqadd .d"), "{text}");
    assert!(text.contains("vurhadd .s"), "{text}");
    assert!(text.contains("vaddv .h"), "{text}");
    // Both operands of a vector binary op are uses, so liveness and DCE see them. Two Q
    // settings, the 9 operations that take every lane and the 13 that stop at 32-bit lanes:
    // 3 * 2 * 22 + 1 * 2 * 9 = 150 uses of each operand, plus the 3 * 2 reductions, which
    // read only the left container.
    let uses = function.use_table();
    let lhs_uses = uses.count(lhs);
    let rhs_uses = uses.count(rhs);
    assert_eq!(rhs_uses, 150, "right operand uses: {rhs_uses}");
    assert_eq!(lhs_uses, rhs_uses + 6, "left operand uses: {lhs_uses}");
}

#[test]
fn a_64_bit_lane_vector_multiply_is_malformed() {
    // A64 has no 64-bit lane vector MUL, so the IR refuses it instead of defining a semantic
    // the architecture cannot encode.
    let mut builder = Builder::new("vector-bad-mul", LiveSet::empty(), &[]);
    let lhs = builder.get_state(StateKey::V(0)).unwrap();
    let rhs = builder.get_state(StateKey::V(1)).unwrap();
    let bad = builder
        .vector_bin(VectorBinOp::Mul, VectorLane::D, true, lhs, rhs)
        .unwrap();
    builder.set_state(StateKey::V(2), bad).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![], state).unwrap();
    let function = builder.finish();
    let errors = function.verify().unwrap_err();
    assert!(
        errors
            .errors()
            .iter()
            .any(|error| error.kind() == IrErrorKind::TypeMismatch),
        "{errors:?}"
    );
}

#[test]
fn vector_operations_reject_mismatched_containers() {
    // A broadcast source must be exactly one lane wide; the verifier reports the mismatch.
    let mut builder = Builder::new("vector-bad", LiveSet::empty(), &[]);
    let gpr = builder.get_state(StateKey::Reg(0)).unwrap();
    let bad = builder
        .append_value(
            InstKind::VectorDup {
                lane: VectorLane::B,
                q: true,
                value: gpr,
            },
            Type::I128,
        )
        .unwrap();
    builder.set_state(StateKey::V(0), bad).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![], state).unwrap();
    let function = builder.finish();
    let errors = function.verify().unwrap_err();
    assert!(
        errors
            .errors()
            .iter()
            .any(|error| error.kind() == IrErrorKind::TypeMismatch),
        "{errors:?}"
    );
}
