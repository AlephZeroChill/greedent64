//! COP1 / FPU Cranelift IR lowering (FR=0/FR=1 exact FGR layout, branchless C.cond, conversions).

use super::emit::{CpuHelpers, GprCache, emit_exec_helper};
use crate::device;
use cranelift_codegen::ir::condcodes::FloatCC;
use cranelift_codegen::ir::{InstBuilder, MemFlagsData, Value, types};
use cranelift_frontend::FunctionBuilder;

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_cop1_op(
    fb: &mut FunctionBuilder,
    h: &CpuHelpers,
    regs: &mut GprCache,
    pending_cycles: &mut u64,
    pc: u64,
    op: u32,
    ds_tag: u8,
    ds_target: Value,
    after_pc: Option<u64>,
) {
    let trusted = MemFlagsData::new().with_notrap();
    let fmt = (op >> 21) & 0x1F;
    let ft = ((op >> 16) & 0x1F) as usize;
    let fs = ((op >> 11) & 0x1F) as usize;
    let fd = ((op >> 6) & 0x1F) as usize;
    let funct = op & 0x3F;

    match fmt {
        0 => {
            if ft != 0 {
                let w = fb
                    .ins()
                    .load(types::I32, trusted, h.dev_ptr, h.fgr_word_offset(fs));
                regs.write(ft, fb.ins().sextend(types::I64, w));
            }
        }
        1 => {
            if ft != 0 {
                let d = fb
                    .ins()
                    .load(types::I64, trusted, h.dev_ptr, h.fgr_fs_offset(fs));
                regs.write(ft, d);
            }
        }
        4 => {
            let v = regs.read(fb, h, ft);
            let w = fb.ins().ireduce(types::I32, v);
            fb.ins().store(trusted, w, h.dev_ptr, h.fgr_word_offset(fs));
        }
        5 => {
            let v = regs.read(fb, h, ft);
            fb.ins().store(trusted, v, h.dev_ptr, h.fgr_fs_offset(fs));
        }
        16 => {
            // Single-precision F32 (matches fpu_instructions.rs: fs uses fs_index, ft/fd use raw index, fd clears upper 32 bits)
            let load_fs = |fb: &mut FunctionBuilder| {
                fb.ins()
                    .load(types::F32, trusted, h.dev_ptr, h.fgr_fs_offset(fs))
            };
            let load_ft = |fb: &mut FunctionBuilder| {
                fb.ins()
                    .load(types::F32, trusted, h.dev_ptr, h.fgr_raw_offset(ft))
            };
            let store_s = |fb: &mut FunctionBuilder, val: Value| {
                let bits32 = fb.ins().bitcast(types::I32, MemFlagsData::new(), val);
                let bits64 = fb.ins().uextend(types::I64, bits32);
                fb.ins()
                    .store(trusted, bits64, h.dev_ptr, h.fgr_raw_offset(fd));
            };
            match funct {
                0 => {
                    let a = load_fs(fb);
                    let b = load_ft(fb);
                    let r = fb.ins().fadd(a, b);
                    store_s(fb, r);
                }
                1 => {
                    let a = load_fs(fb);
                    let b = load_ft(fb);
                    let r = fb.ins().fsub(a, b);
                    store_s(fb, r);
                }
                2 => {
                    let a = load_fs(fb);
                    let b = load_ft(fb);
                    let r = fb.ins().fmul(a, b);
                    store_s(fb, r);
                }
                3 => {
                    let a = load_fs(fb);
                    let b = load_ft(fb);
                    let r = fb.ins().fdiv(a, b);
                    store_s(fb, r);
                }
                4 => {
                    let a = load_fs(fb);
                    let r = fb.ins().sqrt(a);
                    store_s(fb, r);
                }
                5 => {
                    let a = load_fs(fb);
                    let r = fb.ins().fabs(a);
                    store_s(fb, r);
                }
                6 => {
                    // MOV.S copies all 64 bits of fgr[fs_index(fs)] into fgr[fd] (matches fpu_instructions::mov_s)
                    let v = fb
                        .ins()
                        .load(types::I64, trusted, h.dev_ptr, h.fgr_fs_offset(fs));
                    fb.ins().store(trusted, v, h.dev_ptr, h.fgr_raw_offset(fd));
                }
                7 => {
                    let a = load_fs(fb);
                    let r = fb.ins().fneg(a);
                    store_s(fb, r);
                }
                8..=15 => {
                    let a = load_fs(fb);
                    let rounded = match funct & 3 {
                        0 => fb.ins().nearest(a),
                        1 => fb.ins().trunc(a),
                        2 => fb.ins().ceil(a),
                        _ => fb.ins().floor(a),
                    };
                    let i64v = fb.ins().fcvt_to_sint_sat(types::I64, rounded);
                    let out = if funct < 12 {
                        i64v
                    } else {
                        let i32v = fb.ins().ireduce(types::I32, i64v);
                        fb.ins().uextend(types::I64, i32v)
                    };
                    fb.ins()
                        .store(trusted, out, h.dev_ptr, h.fgr_raw_offset(fd));
                }
                33 => {
                    let a = load_fs(fb);
                    let r = fb.ins().fpromote(types::F64, a);
                    fb.ins().store(trusted, r, h.dev_ptr, h.fgr_raw_offset(fd));
                }
                48..=63 => {
                    let a = load_fs(fb);
                    let b = load_ft(fb);
                    emit_fpu_c_cond(fb, h, a, b, op & 7);
                }
                _ => emit_exec_helper(
                    fb,
                    h,
                    regs,
                    pending_cycles,
                    pc,
                    op,
                    ds_tag,
                    ds_target,
                    after_pc,
                ),
            }
        }
        17 => {
            // Double-precision F64 (matches fpu_instructions.rs: fs uses fs_index, ft/fd use raw index)
            let load_fs = |fb: &mut FunctionBuilder| {
                fb.ins()
                    .load(types::F64, trusted, h.dev_ptr, h.fgr_fs_offset(fs))
            };
            let load_ft = |fb: &mut FunctionBuilder| {
                fb.ins()
                    .load(types::F64, trusted, h.dev_ptr, h.fgr_raw_offset(ft))
            };
            let store_d = |fb: &mut FunctionBuilder, val: Value| {
                fb.ins()
                    .store(trusted, val, h.dev_ptr, h.fgr_raw_offset(fd));
            };
            match funct {
                0 => {
                    let a = load_fs(fb);
                    let b = load_ft(fb);
                    let r = fb.ins().fadd(a, b);
                    store_d(fb, r);
                }
                1 => {
                    let a = load_fs(fb);
                    let b = load_ft(fb);
                    let r = fb.ins().fsub(a, b);
                    store_d(fb, r);
                }
                2 => {
                    let a = load_fs(fb);
                    let b = load_ft(fb);
                    let r = fb.ins().fmul(a, b);
                    store_d(fb, r);
                }
                3 => {
                    let a = load_fs(fb);
                    let b = load_ft(fb);
                    let r = fb.ins().fdiv(a, b);
                    store_d(fb, r);
                }
                4 => {
                    let a = load_fs(fb);
                    let r = fb.ins().sqrt(a);
                    store_d(fb, r);
                }
                5 => {
                    let a = load_fs(fb);
                    let r = fb.ins().fabs(a);
                    store_d(fb, r);
                }
                6 => {
                    let a = load_fs(fb);
                    store_d(fb, a);
                }
                7 => {
                    let a = load_fs(fb);
                    let r = fb.ins().fneg(a);
                    store_d(fb, r);
                }
                8..=15 => {
                    let a = load_fs(fb);
                    let rounded = match funct & 3 {
                        0 => fb.ins().nearest(a),
                        1 => fb.ins().trunc(a),
                        2 => fb.ins().ceil(a),
                        _ => fb.ins().floor(a),
                    };
                    let i64v = fb.ins().fcvt_to_sint_sat(types::I64, rounded);
                    let out = if funct < 12 {
                        i64v
                    } else {
                        let i32v = fb.ins().ireduce(types::I32, i64v);
                        fb.ins().uextend(types::I64, i32v)
                    };
                    fb.ins()
                        .store(trusted, out, h.dev_ptr, h.fgr_raw_offset(fd));
                }
                32 => {
                    let a = load_fs(fb);
                    let r = fb.ins().fdemote(types::F32, a);
                    let bits32 = fb.ins().bitcast(types::I32, MemFlagsData::new(), r);
                    let bits64 = fb.ins().uextend(types::I64, bits32);
                    fb.ins()
                        .store(trusted, bits64, h.dev_ptr, h.fgr_raw_offset(fd));
                }
                48..=63 => {
                    let a = load_fs(fb);
                    let b = load_ft(fb);
                    emit_fpu_c_cond(fb, h, a, b, op & 7);
                }
                _ => emit_exec_helper(
                    fb,
                    h,
                    regs,
                    pending_cycles,
                    pc,
                    op,
                    ds_tag,
                    ds_target,
                    after_pc,
                ),
            }
        }
        20 => match funct {
            32 => {
                let a = fb
                    .ins()
                    .load(types::I32, trusted, h.dev_ptr, h.fgr_fs_offset(fs));
                let r = fb.ins().fcvt_from_sint(types::F32, a);
                let bits32 = fb.ins().bitcast(types::I32, MemFlagsData::new(), r);
                let bits64 = fb.ins().uextend(types::I64, bits32);
                fb.ins()
                    .store(trusted, bits64, h.dev_ptr, h.fgr_raw_offset(fd));
            }
            33 => {
                let a = fb
                    .ins()
                    .load(types::I32, trusted, h.dev_ptr, h.fgr_fs_offset(fs));
                let r = fb.ins().fcvt_from_sint(types::F64, a);
                fb.ins().store(trusted, r, h.dev_ptr, h.fgr_raw_offset(fd));
            }
            _ => emit_exec_helper(
                fb,
                h,
                regs,
                pending_cycles,
                pc,
                op,
                ds_tag,
                ds_target,
                after_pc,
            ),
        },
        21 => match funct {
            32 => {
                let a = fb
                    .ins()
                    .load(types::I64, trusted, h.dev_ptr, h.fgr_fs_offset(fs));
                let r = fb.ins().fcvt_from_sint(types::F32, a);
                let bits32 = fb.ins().bitcast(types::I32, MemFlagsData::new(), r);
                let bits64 = fb.ins().uextend(types::I64, bits32);
                fb.ins()
                    .store(trusted, bits64, h.dev_ptr, h.fgr_raw_offset(fd));
            }
            33 => {
                let a = fb
                    .ins()
                    .load(types::I64, trusted, h.dev_ptr, h.fgr_fs_offset(fs));
                let r = fb.ins().fcvt_from_sint(types::F64, a);
                fb.ins().store(trusted, r, h.dev_ptr, h.fgr_raw_offset(fd));
            }
            _ => emit_exec_helper(
                fb,
                h,
                regs,
                pending_cycles,
                pc,
                op,
                ds_tag,
                ds_target,
                after_pc,
            ),
        },
        _ => emit_exec_helper(
            fb,
            h,
            regs,
            pending_cycles,
            pc,
            op,
            ds_tag,
            ds_target,
            after_pc,
        ),
    }
}

#[inline]
fn emit_fpu_c_cond(fb: &mut FunctionBuilder, h: &CpuHelpers, a: Value, b: Value, cond: u32) {
    let trusted = MemFlagsData::new().with_notrap();
    let fcr = fb.ins().load(types::I32, trusted, h.dev_ptr, h.off_fcr31);
    let cleared = fb
        .ins()
        .band_imm_s(fcr, !(device::cop1::FCR31_CMP_BIT as i64));
    let new_fcr = match cond {
        0 => cleared,
        _ => {
            let fcc = match cond {
                1 => FloatCC::Unordered,
                2 => FloatCC::Equal,
                3 => FloatCC::UnorderedOrEqual,
                4 => FloatCC::LessThan,
                5 => FloatCC::UnorderedOrLessThan,
                6 => FloatCC::LessThanOrEqual,
                _ => FloatCC::UnorderedOrLessThanOrEqual,
            };
            let cmp = fb.ins().fcmp(fcc, a, b);
            let set = fb
                .ins()
                .bor_imm_s(cleared, device::cop1::FCR31_CMP_BIT as i64);
            fb.ins().select(cmp, set, cleared)
        }
    };
    fb.ins().store(trusted, new_fcr, h.dev_ptr, h.off_fcr31);
}
