//! Cranelift IR emission for R4300i ALU, branches, direct-RDRAM fast-mem, and GPR caching.

use super::cop1::emit_cop1_op;
use super::helpers::branch_target_u64;
use super::{
    BYTE_XOR, COP0_STATUS_WRITE_MASK, DS_NONE, EXIT_CONTINUE, EXIT_EVENT, EXIT_INTERP_STEP,
    HALF_XOR, L1_CACHE_MASK, L1Entry, MEM_LB, MEM_LBU, MEM_LD, MEM_LDC1, MEM_LH, MEM_LHU, MEM_LW,
    MEM_LWC1, MEM_LWU, MEM_SB, MEM_SD, MEM_SDC1, MEM_SH, MEM_SW, MEM_SWC1, flush_cycles,
};
use crate::device;
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{InstBuilder, MemFlagsData, Type, Value, types};
use cranelift_frontend::{FunctionBuilder, Variable};
use rustc_hash::FxHashMap;
use std::mem::size_of;

// ============================================================================
// Dirty-only per-block lazy GPR cache (tiny slow-path flushes!)
// ============================================================================

pub(super) struct GprCache {
    vals: [Option<Value>; 32],
    dirty_mask: u32,
}

impl GprCache {
    pub(super) fn new() -> Self {
        Self {
            vals: [None; 32],
            dirty_mask: 0,
        }
    }

    pub(super) fn reset(&mut self) {
        self.vals = [None; 32];
        self.dirty_mask = 0;
    }

    #[inline]
    pub(super) fn read(&mut self, fb: &mut FunctionBuilder, h: &CpuHelpers, r: usize) -> Value {
        if r == 0 {
            return fb.ins().iconst(types::I64, 0);
        }
        if let Some(v) = self.vals[r] {
            return v;
        }
        let trusted = MemFlagsData::new().with_notrap();
        let v = fb
            .ins()
            .load(types::I64, trusted, h.dev_ptr, h.off_gpr + (r as i32) * 8);
        self.vals[r] = Some(v);
        v
    }

    #[inline]
    pub(super) fn write(&mut self, r: usize, v: Value) {
        if r != 0 {
            self.vals[r] = Some(v);
            self.dirty_mask |= 1u32 << r;
        }
    }

    /// Store ONLY dirty registers to `device.cpu.gpr` without clearing cache (for cold `slow_blk`).
    pub(super) fn flush_dirty_nonmut(&self, fb: &mut FunctionBuilder, h: &CpuHelpers) {
        let trusted = MemFlagsData::new().with_notrap();
        let mut m = self.dirty_mask;
        while m != 0 {
            let r = m.trailing_zeros() as usize;
            m &= m - 1;
            if let Some(v) = self.vals[r] {
                fb.ins()
                    .store(trusted, v, h.dev_ptr, h.off_gpr + (r as i32) * 8);
            }
        }
    }

    /// Store ONLY dirty registers and reset cache (at block boundaries / arbitrary helper calls).
    pub(super) fn flush_and_reset(&mut self, fb: &mut FunctionBuilder, h: &CpuHelpers) {
        self.flush_dirty_nonmut(fb, h);
        self.reset();
    }
}

// ============================================================================
// IR emission helpers
// ============================================================================

pub(super) struct CpuHelpers {
    pub(super) fr_mode: bool,
    pub(super) allow_tail_chain: bool,
    pub(super) count_per_op: u32,
    pub(super) rdram_mask: u64,
    pub(super) rdram_range_mask: u64,
    pub(super) ptr_ty: Type,
    pub(super) tail_sig: cranelift_codegen::ir::SigRef,
    pub(super) dev_ptr: Value,
    pub(super) ctx_ptr: Value,
    pub(super) rdram_ptr: Value,
    pub(super) l1_ptr: Value,
    pub(super) ret_blk: cranelift_codegen::ir::Block,
    pub(super) off_gpr: i32,
    pub(super) off_hi: i32,
    pub(super) off_lo: i32,
    pub(super) off_cop0_latch: i32,
    pub(super) off_cop0_regs: i32,
    pub(super) off_cop0_status: i32,
    pub(super) off_cop0_cause: i32,
    pub(super) off_mi_intr: i32,
    pub(super) off_mi_mask: i32,
    pub(super) off_fgr: i32,
    pub(super) off_fcr31: i32,
    pub(super) off_code_flags: i32,
    pub(super) off_rdram_dirty: i32,
    pub(super) off_jit_dirty: i32,
    pub(super) off_ctx_cycles: i32,
    pub(super) off_ctx_next_event: i32,
    pub(super) off_ctx_pc: i32,
    pub(super) off_ctx_exit: i32,
    pub(super) v_cycles: Variable,
    pub(super) v_next_event: Variable,
    pub(super) h_mem_slow: cranelift_codegen::ir::FuncRef,
    pub(super) h_mtc0: cranelift_codegen::ir::FuncRef,
    pub(super) h_exec_op: cranelift_codegen::ir::FuncRef,
    pub(super) h_div: cranelift_codegen::ir::FuncRef,
    pub(super) h_divu: cranelift_codegen::ir::FuncRef,
    pub(super) h_dmult: cranelift_codegen::ir::FuncRef,
    pub(super) h_dmultu: cranelift_codegen::ir::FuncRef,
    pub(super) h_ddiv: cranelift_codegen::ir::FuncRef,
    pub(super) h_ddivu: cranelift_codegen::ir::FuncRef,
}

impl CpuHelpers {
    pub(super) fn emit_return_imm(&self, fb: &mut FunctionBuilder, pc: u64, reason: u8) {
        let pc_val = fb.ins().iconst(types::I64, pc as i64);
        self.emit_return_val(fb, pc_val, reason);
    }

    fn emit_return_val(&self, fb: &mut FunctionBuilder, pc_val: Value, reason: u8) {
        let trusted = MemFlagsData::new().with_notrap();
        let c = fb.use_var(self.v_cycles);
        let r = fb.ins().iconst(types::I8, reason as i64);
        fb.ins()
            .store(trusted, c, self.ctx_ptr, self.off_ctx_cycles);
        fb.ins()
            .store(trusted, pc_val, self.ctx_ptr, self.off_ctx_pc);
        fb.ins().store(trusted, r, self.ctx_ptr, self.off_ctx_exit);
        fb.ins().return_(&[]);
    }

    /// Jump to an internal loop block (checking `cycles <= next_event` on backward edges!)
    /// or tail-call chain via `L1` for external targets.
    pub(super) fn emit_jump_or_chain(
        &self,
        fb: &mut FunctionBuilder,
        regs: &mut GprCache,
        pc_blocks: &FxHashMap<u64, cranelift_codegen::ir::Block>,
        cur_pc: u64,
        target: u64,
    ) {
        regs.flush_and_reset(fb, self);
        if let Some(&blk) = pc_blocks.get(&target) {
            if target <= cur_pc {
                let c = fb.use_var(self.v_cycles);
                let ne = fb.use_var(self.v_next_event);
                let over = fb.ins().icmp(IntCC::UnsignedGreaterThan, c, ne);
                let exit_blk = fb.create_block();
                fb.ins().brif(over, exit_blk, &[], blk, &[]);
                fb.switch_to_block(exit_blk);
                self.emit_return_imm(fb, target, EXIT_EVENT);
            } else {
                fb.ins().jump(blk, &[]);
            }
        } else {
            self.emit_chain_imm(fb, regs, target);
        }
    }

    pub(super) fn emit_chain_imm(&self, fb: &mut FunctionBuilder, regs: &GprCache, pc: u64) {
        regs.flush_dirty_nonmut(fb, self);
        if !self.allow_tail_chain {
            self.emit_return_imm(fb, pc, EXIT_CONTINUE);
            return;
        }
        let trusted = MemFlagsData::new().with_notrap();
        let cur_c = fb.use_var(self.v_cycles);
        let cur_ne = fb.use_var(self.v_next_event);
        let c_ok = fb.ins().icmp(IntCC::UnsignedLessThanOrEqual, cur_c, cur_ne);
        let dirty = fb
            .ins()
            .load(types::I8, trusted, self.dev_ptr, self.off_jit_dirty);
        let d_ok = fb.ins().icmp_imm_s(IntCC::Equal, dirty, 0);
        let can_chain = fb.ins().band(c_ok, d_ok);

        let l1_off = ((((pc >> 2) as usize) & L1_CACHE_MASK) * size_of::<L1Entry>()) as i32;
        let slot_pc = fb.ins().load(types::I64, trusted, self.l1_ptr, l1_off);
        let pc_ok = fb.ins().icmp_imm_s(IntCC::Equal, slot_pc, pc as i64);
        let hit = fb.ins().band(can_chain, pc_ok);

        let chain_blk = fb.create_block();
        let miss_blk = fb.create_block();
        fb.ins().brif(hit, chain_blk, &[], miss_blk, &[]);

        fb.switch_to_block(chain_blk);
        let slot_fn = fb.ins().load(self.ptr_ty, trusted, self.l1_ptr, l1_off + 8);
        fb.ins().return_call_indirect(
            self.tail_sig,
            slot_fn,
            &[
                self.dev_ptr,
                self.ctx_ptr,
                self.rdram_ptr,
                cur_c,
                cur_ne,
                self.l1_ptr,
            ],
        );

        fb.switch_to_block(miss_blk);
        self.emit_return_imm(fb, pc, EXIT_CONTINUE);
    }

    pub(super) fn emit_chain_val(&self, fb: &mut FunctionBuilder, regs: &GprCache, pc_val: Value) {
        regs.flush_dirty_nonmut(fb, self);
        if !self.allow_tail_chain {
            self.emit_return_val(fb, pc_val, EXIT_CONTINUE);
            return;
        }
        let trusted = MemFlagsData::new().with_notrap();
        let cur_c = fb.use_var(self.v_cycles);
        let cur_ne = fb.use_var(self.v_next_event);
        let c_ok = fb.ins().icmp(IntCC::UnsignedLessThanOrEqual, cur_c, cur_ne);
        let dirty = fb
            .ins()
            .load(types::I8, trusted, self.dev_ptr, self.off_jit_dirty);
        let d_ok = fb.ins().icmp_imm_s(IntCC::Equal, dirty, 0);
        let can_chain = fb.ins().band(c_ok, d_ok);

        let shifted = fb.ins().ushr_imm_s(pc_val, 2);
        let idx = fb.ins().band_imm_s(shifted, L1_CACHE_MASK as i64);
        let byte_off = fb.ins().ishl_imm_s(idx, 4);
        let slot_ptr = fb.ins().iadd(self.l1_ptr, byte_off);
        let slot_pc = fb.ins().load(types::I64, trusted, slot_ptr, 0);
        let pc_ok = fb.ins().icmp(IntCC::Equal, slot_pc, pc_val);
        let hit = fb.ins().band(can_chain, pc_ok);

        let chain_blk = fb.create_block();
        let miss_blk = fb.create_block();
        fb.ins().brif(hit, chain_blk, &[], miss_blk, &[]);

        fb.switch_to_block(chain_blk);
        let slot_fn = fb.ins().load(self.ptr_ty, trusted, slot_ptr, 8);
        fb.ins().return_call_indirect(
            self.tail_sig,
            slot_fn,
            &[
                self.dev_ptr,
                self.ctx_ptr,
                self.rdram_ptr,
                cur_c,
                cur_ne,
                self.l1_ptr,
            ],
        );

        fb.switch_to_block(miss_blk);
        self.emit_return_val(fb, pc_val, EXIT_CONTINUE);
    }

    #[inline]
    pub(super) fn fgr_word_offset(&self, reg: usize) -> i32 {
        if self.fr_mode {
            self.off_fgr + (reg as i32) * 8
        } else {
            self.off_fgr + ((reg & !1) as i32) * 8 + ((reg & 1) as i32) * 4
        }
    }

    #[inline]
    pub(super) fn fgr_fs_offset(&self, reg: usize) -> i32 {
        let idx = if self.fr_mode { reg } else { reg & !1 };
        self.off_fgr + (idx as i32) * 8
    }

    #[inline]
    pub(super) fn fgr_raw_offset(&self, reg: usize) -> i32 {
        self.off_fgr + (reg as i32) * 8
    }
}

pub(super) enum CpuBranch {
    Always(u64),
    Cond(Value, u64),
    Indirect(Value, Option<usize>),
}

pub(super) fn emit_cpu_branch_eval(
    fb: &mut FunctionBuilder,
    h: &CpuHelpers,
    regs: &mut GprCache,
    pc: u64,
    op: u32,
) -> CpuBranch {
    let rs = ((op >> 21) & 0x1F) as usize;
    let rt = ((op >> 16) & 0x1F) as usize;
    let rd = ((op >> 11) & 0x1F) as usize;
    let fall_pc = pc.wrapping_add(8);

    match op >> 26 {
        0 => match op & 0x3F {
            8 => CpuBranch::Indirect(regs.read(fb, h, rs), None),
            9 => CpuBranch::Indirect(regs.read(fb, h, rs), if rd != 0 { Some(rd) } else { None }),
            _ => unreachable!(),
        },
        2 => CpuBranch::Always(branch_target_u64(pc, op).unwrap()),
        3 => {
            let lp = fb.ins().iconst(types::I64, fall_pc as i64);
            regs.write(31, lp);
            CpuBranch::Always(branch_target_u64(pc, op).unwrap())
        }
        1 => {
            let a = regs.read(fb, h, rs);
            let target = branch_target_u64(pc, op).unwrap();
            let cond = match rt {
                0 | 2 | 16 | 18 => fb.ins().icmp_imm_s(IntCC::SignedLessThan, a, 0),
                1 | 3 | 17 | 19 => fb.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, a, 0),
                _ => unreachable!(),
            };
            if matches!(rt, 16..=19) {
                let lp = fb.ins().iconst(types::I64, fall_pc as i64);
                regs.write(31, lp);
            }
            CpuBranch::Cond(cond, target)
        }
        4 | 20 => {
            let target = branch_target_u64(pc, op).unwrap();
            if rs == rt {
                CpuBranch::Always(target)
            } else {
                let a = regs.read(fb, h, rs);
                let b = regs.read(fb, h, rt);
                CpuBranch::Cond(fb.ins().icmp(IntCC::Equal, a, b), target)
            }
        }
        5 | 21 => {
            let target = branch_target_u64(pc, op).unwrap();
            let a = regs.read(fb, h, rs);
            let b = regs.read(fb, h, rt);
            CpuBranch::Cond(fb.ins().icmp(IntCC::NotEqual, a, b), target)
        }
        6 | 22 => {
            let target = branch_target_u64(pc, op).unwrap();
            let a = regs.read(fb, h, rs);
            CpuBranch::Cond(
                fb.ins().icmp_imm_s(IntCC::SignedLessThanOrEqual, a, 0),
                target,
            )
        }
        7 | 23 => {
            let target = branch_target_u64(pc, op).unwrap();
            let a = regs.read(fb, h, rs);
            CpuBranch::Cond(fb.ins().icmp_imm_s(IntCC::SignedGreaterThan, a, 0), target)
        }
        17 => {
            let trusted = MemFlagsData::new().with_notrap();
            let target = branch_target_u64(pc, op).unwrap();
            let fcr31 = fb.ins().load(types::I32, trusted, h.dev_ptr, h.off_fcr31);
            let bit = fb
                .ins()
                .band_imm_s(fcr31, device::cop1::FCR31_CMP_BIT as i64);
            let cond = if (rt & 1) != 0 {
                fb.ins().icmp_imm_s(IntCC::NotEqual, bit, 0)
            } else {
                fb.ins().icmp_imm_s(IntCC::Equal, bit, 0)
            };
            CpuBranch::Cond(cond, target)
        }
        _ => unreachable!(),
    }
}

/// Ultra-compact direct-RDRAM KSEG0 load: 1 range+alignment check + 1 native load!
#[allow(clippy::too_many_arguments)]
fn emit_fast_load(
    fb: &mut FunctionBuilder,
    h: &CpuHelpers,
    regs: &mut GprCache,
    pending_cycles: &mut u64,
    pc: u64,
    op: u32,
    kind: u8,
    ds_tag: u8,
    ds_target: Value,
    after_pc: Option<u64>,
) {
    let trusted = MemFlagsData::new().with_notrap();
    let rs = ((op >> 21) & 0x1F) as usize;
    let rt = ((op >> 16) & 0x1F) as usize;
    let imm = op as u16 as i16 as i64;

    let base = regs.read(fb, h, rs);
    let virt = if imm == 0 {
        base
    } else {
        fb.ins().iadd_imm_s(base, imm)
    };

    let align_mask: u64 = match kind {
        MEM_LB | MEM_LBU => 0,
        MEM_LH | MEM_LHU => 1,
        MEM_LD | MEM_LDC1 => 7,
        _ => 3,
    };
    let kseg0_mask = h.rdram_range_mask | align_mask;
    let seg = fb.ins().band_imm_s(virt, kseg0_mask as i64);
    let is_fast = fb
        .ins()
        .icmp_imm_s(IntCC::Equal, seg, 0xFFFF_FFFF_8000_0000u64 as i64);

    let fast_blk = fb.create_block();
    let slow_blk = fb.create_block();
    let merge_blk = fb.create_block();
    let returns_gpr = !matches!(kind, MEM_LWC1 | MEM_LDC1) && rt != 0;
    if returns_gpr {
        fb.append_block_param(merge_blk, types::I64);
    }

    fb.ins().brif(is_fast, fast_blk, &[], slow_blk, &[]);

    // --- Fast direct RDRAM load (1-3 native instructions!) ---
    fb.switch_to_block(fast_blk);
    let phys = fb.ins().band_imm_s(virt, h.rdram_mask as i64);
    match kind {
        MEM_LW | MEM_LWU => {
            let addr = fb.ins().iadd(h.rdram_ptr, phys);
            let w = fb.ins().load(types::I32, trusted, addr, 0);
            if returns_gpr {
                let res = if kind == MEM_LW {
                    fb.ins().sextend(types::I64, w)
                } else {
                    fb.ins().uextend(types::I64, w)
                };
                fb.ins().jump(merge_blk, &[res.into()]);
            } else {
                fb.ins().jump(merge_blk, &[]);
            }
        }
        MEM_LB | MEM_LBU => {
            let off = if BYTE_XOR != 0 {
                fb.ins().bxor_imm_s(phys, BYTE_XOR)
            } else {
                phys
            };
            let addr = fb.ins().iadd(h.rdram_ptr, off);
            let b = fb.ins().load(types::I8, trusted, addr, 0);
            if returns_gpr {
                let res = if kind == MEM_LB {
                    fb.ins().sextend(types::I64, b)
                } else {
                    fb.ins().uextend(types::I64, b)
                };
                fb.ins().jump(merge_blk, &[res.into()]);
            } else {
                fb.ins().jump(merge_blk, &[]);
            }
        }
        MEM_LH | MEM_LHU => {
            let off = if HALF_XOR != 0 {
                fb.ins().bxor_imm_s(phys, HALF_XOR)
            } else {
                phys
            };
            let addr = fb.ins().iadd(h.rdram_ptr, off);
            let hv = fb.ins().load(types::I16, trusted, addr, 0);
            if returns_gpr {
                let res = if kind == MEM_LH {
                    fb.ins().sextend(types::I64, hv)
                } else {
                    fb.ins().uextend(types::I64, hv)
                };
                fb.ins().jump(merge_blk, &[res.into()]);
            } else {
                fb.ins().jump(merge_blk, &[]);
            }
        }
        MEM_LD => {
            let addr = fb.ins().iadd(h.rdram_ptr, phys);
            let hi32 = fb.ins().load(types::I32, trusted, addr, 0);
            let lo32 = fb.ins().load(types::I32, trusted, addr, 4);
            if returns_gpr {
                let hi64 = fb.ins().uextend(types::I64, hi32);
                let lo64 = fb.ins().uextend(types::I64, lo32);
                let sh = fb.ins().ishl_imm_s(hi64, 32);
                let res = fb.ins().bor(sh, lo64);
                fb.ins().jump(merge_blk, &[res.into()]);
            } else {
                fb.ins().jump(merge_blk, &[]);
            }
        }
        MEM_LWC1 => {
            let addr = fb.ins().iadd(h.rdram_ptr, phys);
            let w = fb.ins().load(types::I32, trusted, addr, 0);
            fb.ins().store(trusted, w, h.dev_ptr, h.fgr_word_offset(rt));
            fb.ins().jump(merge_blk, &[]);
        }
        MEM_LDC1 => {
            let addr = fb.ins().iadd(h.rdram_ptr, phys);
            let hi32 = fb.ins().load(types::I32, trusted, addr, 0);
            let lo32 = fb.ins().load(types::I32, trusted, addr, 4);
            let hi64 = fb.ins().uextend(types::I64, hi32);
            let lo64 = fb.ins().uextend(types::I64, lo32);
            let sh = fb.ins().ishl_imm_s(hi64, 32);
            let res = fb.ins().bor(sh, lo64);
            fb.ins().store(trusted, res, h.dev_ptr, h.fgr_fs_offset(rt));
            fb.ins().jump(merge_blk, &[]);
        }
        _ => unreachable!(),
    }

    // --- Cold slow path (MMIO / KSEG1 / TLB / unaligned) ---
    fb.switch_to_block(slow_blk);
    regs.flush_dirty_nonmut(fb, h);
    let cur_c = fb.use_var(h.v_cycles);
    let slow_c = if *pending_cycles != 0 {
        fb.ins().iadd_imm_s(cur_c, *pending_cycles as i64)
    } else {
        cur_c
    };
    fb.ins().store(trusted, slow_c, h.ctx_ptr, h.off_ctx_cycles);

    let meta = (kind as u32) | ((ds_tag as u32) << 8);
    let op_v = fb.ins().iconst(types::I32, op as i64);
    let meta_v = fb.ins().iconst(types::I32, meta as i64);
    let pc_v = fb.ins().iconst(types::I64, pc as i64);
    let after_v = fb.ins().iconst(types::I64, after_pc.unwrap_or(0) as i64);
    let call = fb.ins().call(
        h.h_mem_slow,
        &[h.dev_ptr, h.ctx_ptr, op_v, meta_v, pc_v, ds_target, after_v],
    );
    let exited = fb.inst_results(call)[0];
    let new_c = fb
        .ins()
        .load(types::I64, trusted, h.ctx_ptr, h.off_ctx_cycles);
    let new_ne = fb
        .ins()
        .load(types::I64, trusted, h.ctx_ptr, h.off_ctx_next_event);
    let adj_c = if *pending_cycles != 0 {
        fb.ins().iadd_imm_s(new_c, -(*pending_cycles as i64))
    } else {
        new_c
    };
    fb.def_var(h.v_cycles, adj_c);
    fb.def_var(h.v_next_event, new_ne);

    if returns_gpr {
        let slow_val = fb
            .ins()
            .load(types::I64, trusted, h.dev_ptr, h.off_gpr + (rt as i32) * 8);
        fb.ins()
            .brif(exited, h.ret_blk, &[], merge_blk, &[slow_val.into()]);
    } else {
        fb.ins().brif(exited, h.ret_blk, &[], merge_blk, &[]);
    }

    fb.switch_to_block(merge_blk);
    if returns_gpr {
        let val = fb.block_params(merge_blk)[0];
        regs.write(rt, val);
    }
}

/// Ultra-compact direct-RDRAM KSEG0 store with 2-instruction `code_page_flags` SMC guard!
#[allow(clippy::too_many_arguments)]
fn emit_fast_store(
    fb: &mut FunctionBuilder,
    h: &CpuHelpers,
    regs: &mut GprCache,
    pending_cycles: &mut u64,
    pc: u64,
    op: u32,
    kind: u8,
    ds_tag: u8,
    ds_target: Value,
    after_pc: Option<u64>,
) {
    let trusted = MemFlagsData::new().with_notrap();
    let rs = ((op >> 21) & 0x1F) as usize;
    let rt = ((op >> 16) & 0x1F) as usize;
    let imm = op as u16 as i16 as i64;

    let base = regs.read(fb, h, rs);
    let virt = if imm == 0 {
        base
    } else {
        fb.ins().iadd_imm_s(base, imm)
    };

    let align_mask: u64 = match kind {
        MEM_SB => 0,
        MEM_SH => 1,
        MEM_SD | MEM_SDC1 => 7,
        _ => 3,
    };
    let kseg0_mask = h.rdram_range_mask | align_mask;
    let seg = fb.ins().band_imm_s(virt, kseg0_mask as i64);
    let is_kseg0 = fb
        .ins()
        .icmp_imm_s(IntCC::Equal, seg, 0xFFFF_FFFF_8000_0000u64 as i64);

    // `phys` is always in `0..rdram_len` (<= 8 MiB -> page in 0..2048), safe to probe inline!
    let phys = fb.ins().band_imm_s(virt, h.rdram_mask as i64);
    let page_idx = fb.ins().ushr_imm_s(phys, 12);
    let flag_ptr = fb.ins().iadd(h.dev_ptr, page_idx);
    let is_code = fb
        .ins()
        .load(types::I8, trusted, flag_ptr, h.off_code_flags);
    let not_code = fb.ins().icmp_imm_s(IntCC::Equal, is_code, 0);
    let is_fast = fb.ins().band(is_kseg0, not_code);
    let gpr_val = if matches!(kind, MEM_SW | MEM_SB | MEM_SH | MEM_SD) {
        Some(regs.read(fb, h, rt))
    } else {
        None
    };

    let fast_blk = fb.create_block();
    let slow_blk = fb.create_block();
    let merge_blk = fb.create_block();
    fb.ins().brif(is_fast, fast_blk, &[], slow_blk, &[]);

    // --- Fast direct RDRAM store (1-3 native instructions + 1-byte dirty-page mark!) ---
    fb.switch_to_block(fast_blk);
    let dirty_one = fb.ins().iconst(types::I8, 1);
    fb.ins()
        .store(trusted, dirty_one, flag_ptr, h.off_rdram_dirty);
    match kind {
        MEM_SW => {
            let v64 = gpr_val.unwrap();
            let v32 = fb.ins().ireduce(types::I32, v64);
            let addr = fb.ins().iadd(h.rdram_ptr, phys);
            fb.ins().store(trusted, v32, addr, 0);
        }
        MEM_SWC1 => {
            let v32 = fb
                .ins()
                .load(types::I32, trusted, h.dev_ptr, h.fgr_word_offset(rt));
            let addr = fb.ins().iadd(h.rdram_ptr, phys);
            fb.ins().store(trusted, v32, addr, 0);
        }
        MEM_SB => {
            let v64 = gpr_val.unwrap();
            let v8 = fb.ins().ireduce(types::I8, v64);
            let off = if BYTE_XOR != 0 {
                fb.ins().bxor_imm_s(phys, BYTE_XOR)
            } else {
                phys
            };
            let addr = fb.ins().iadd(h.rdram_ptr, off);
            fb.ins().store(trusted, v8, addr, 0);
        }
        MEM_SH => {
            let v64 = gpr_val.unwrap();
            let v16 = fb.ins().ireduce(types::I16, v64);
            let off = if HALF_XOR != 0 {
                fb.ins().bxor_imm_s(phys, HALF_XOR)
            } else {
                phys
            };
            let addr = fb.ins().iadd(h.rdram_ptr, off);
            fb.ins().store(trusted, v16, addr, 0);
        }
        MEM_SD | MEM_SDC1 => {
            let v64 = if kind == MEM_SDC1 {
                fb.ins()
                    .load(types::I64, trusted, h.dev_ptr, h.fgr_fs_offset(rt))
            } else {
                gpr_val.unwrap()
            };
            let hi64 = fb.ins().ushr_imm_s(v64, 32);
            let hi32 = fb.ins().ireduce(types::I32, hi64);
            let lo32 = fb.ins().ireduce(types::I32, v64);
            let addr = fb.ins().iadd(h.rdram_ptr, phys);
            fb.ins().store(trusted, hi32, addr, 0);
            fb.ins().store(trusted, lo32, addr, 4);
        }
        _ => unreachable!(),
    }
    fb.ins().jump(merge_blk, &[]);

    // --- Cold slow path (code page store / MMIO / KSEG1 / TLB / unaligned) ---
    fb.switch_to_block(slow_blk);
    regs.flush_dirty_nonmut(fb, h);
    let cur_c = fb.use_var(h.v_cycles);
    let slow_c = if *pending_cycles != 0 {
        fb.ins().iadd_imm_s(cur_c, *pending_cycles as i64)
    } else {
        cur_c
    };
    fb.ins().store(trusted, slow_c, h.ctx_ptr, h.off_ctx_cycles);

    let meta = (kind as u32) | ((ds_tag as u32) << 8);
    let op_v = fb.ins().iconst(types::I32, op as i64);
    let meta_v = fb.ins().iconst(types::I32, meta as i64);
    let pc_v = fb.ins().iconst(types::I64, pc as i64);
    let after_v = fb.ins().iconst(types::I64, after_pc.unwrap_or(0) as i64);
    let call = fb.ins().call(
        h.h_mem_slow,
        &[h.dev_ptr, h.ctx_ptr, op_v, meta_v, pc_v, ds_target, after_v],
    );
    let exited = fb.inst_results(call)[0];
    let new_c = fb
        .ins()
        .load(types::I64, trusted, h.ctx_ptr, h.off_ctx_cycles);
    let new_ne = fb
        .ins()
        .load(types::I64, trusted, h.ctx_ptr, h.off_ctx_next_event);
    let adj_c = if *pending_cycles != 0 {
        fb.ins().iadd_imm_s(new_c, -(*pending_cycles as i64))
    } else {
        new_c
    };
    fb.def_var(h.v_cycles, adj_c);
    fb.def_var(h.v_next_event, new_ne);

    fb.ins().brif(exited, h.ret_blk, &[], merge_blk, &[]);
    fb.switch_to_block(merge_blk);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_exec_helper(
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
    debug_assert!(
        after_pc.is_some() || ds_tag != DS_NONE,
        "emit_exec_helper requires valid after_pc or branch delay-slot ds_target"
    );
    let trusted = MemFlagsData::new().with_notrap();
    regs.flush_and_reset(fb, h);
    flush_cycles(fb, h, pending_cycles);
    let cur_c = fb.use_var(h.v_cycles);
    fb.ins().store(trusted, cur_c, h.ctx_ptr, h.off_ctx_cycles);

    let op_v = fb.ins().iconst(types::I32, op as i64);
    let pc_v = fb.ins().iconst(types::I64, pc as i64);
    let ds_v = fb.ins().iconst(types::I8, ds_tag as i64);
    let call = fb.ins().call(
        h.h_exec_op,
        &[h.dev_ptr, h.ctx_ptr, op_v, pc_v, ds_v, ds_target],
    );
    let status = fb.inst_results(call)[0];
    let new_c = fb
        .ins()
        .load(types::I64, trusted, h.ctx_ptr, h.off_ctx_cycles);
    let new_ne = fb
        .ins()
        .load(types::I64, trusted, h.ctx_ptr, h.off_ctx_next_event);
    fb.def_var(h.v_cycles, new_c);
    fb.def_var(h.v_next_event, new_ne);

    let cont_blk = fb.create_block();
    let check_ev_blk = fb.create_block();
    let is_exc = fb.ins().icmp_imm_s(IntCC::Equal, status, 1);
    fb.ins().brif(is_exc, h.ret_blk, &[], check_ev_blk, &[]);

    fb.switch_to_block(check_ev_blk);
    let is_ev = fb.ins().icmp_imm_s(IntCC::NotEqual, status, 0);
    let ev_blk = fb.create_block();
    fb.ins().brif(is_ev, ev_blk, &[], cont_blk, &[]);

    fb.switch_to_block(ev_blk);
    let final_c = fb.ins().iadd_imm_s(new_c, h.count_per_op as i64);
    fb.def_var(h.v_cycles, final_c);
    let over = fb.ins().icmp(IntCC::UnsignedGreaterThan, final_c, new_ne);
    let r_ev = fb.ins().iconst(types::I8, EXIT_EVENT as i64);
    let r_cont = fb.ins().iconst(types::I8, EXIT_CONTINUE as i64);
    let reason = fb.ins().select(over, r_ev, r_cont);
    let next_pc_v = match after_pc {
        Some(npc) => fb.ins().iconst(types::I64, npc as i64),
        None => ds_target,
    };
    fb.ins()
        .store(trusted, final_c, h.ctx_ptr, h.off_ctx_cycles);
    fb.ins().store(trusted, next_pc_v, h.ctx_ptr, h.off_ctx_pc);
    fb.ins().store(trusted, reason, h.ctx_ptr, h.off_ctx_exit);
    fb.ins().return_(&[]);

    fb.switch_to_block(cont_blk);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_cpu_op(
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
    if op == 0 {
        return;
    }
    let trusted = MemFlagsData::new().with_notrap();
    let rs = ((op >> 21) & 0x1F) as usize;
    let rt = ((op >> 16) & 0x1F) as usize;
    let rd = ((op >> 11) & 0x1F) as usize;
    let sa = ((op >> 6) & 0x1F) as i64;
    let imm_u16 = (op & 0xFFFF) as u16;
    let imm_i16 = imm_u16 as i16;

    match op >> 26 {
        0 => {
            let funct = op & 0x3F;
            match funct {
                0 => {
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        let v32 = fb.ins().ireduce(types::I32, v);
                        let s = if sa == 0 {
                            v32
                        } else {
                            fb.ins().ishl_imm_s(v32, sa)
                        };
                        let res = fb.ins().sextend(types::I64, s);
                        regs.write(rd, res);
                    }
                }
                2 => {
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        let v32 = fb.ins().ireduce(types::I32, v);
                        let s = if sa == 0 {
                            v32
                        } else {
                            fb.ins().ushr_imm_s(v32, sa)
                        };
                        let res = fb.ins().sextend(types::I64, s);
                        regs.write(rd, res);
                    }
                }
                3 => {
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        let s64 = if sa == 0 {
                            v
                        } else {
                            fb.ins().sshr_imm_s(v, sa)
                        };
                        let s32 = fb.ins().ireduce(types::I32, s64);
                        let res = fb.ins().sextend(types::I64, s32);
                        regs.write(rd, res);
                    }
                }
                4 => {
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        let a = regs.read(fb, h, rs);
                        let v32 = fb.ins().ireduce(types::I32, v);
                        let a32 = fb.ins().ireduce(types::I32, a);
                        let s = fb.ins().ishl(v32, a32);
                        let res = fb.ins().sextend(types::I64, s);
                        regs.write(rd, res);
                    }
                }
                6 => {
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        let a = regs.read(fb, h, rs);
                        let v32 = fb.ins().ireduce(types::I32, v);
                        let a32 = fb.ins().ireduce(types::I32, a);
                        let s = fb.ins().ushr(v32, a32);
                        let res = fb.ins().sextend(types::I64, s);
                        regs.write(rd, res);
                    }
                }
                7 => {
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        let a = regs.read(fb, h, rs);
                        let amt = fb.ins().band_imm_s(a, 31);
                        let s64 = fb.ins().sshr(v, amt);
                        let s32 = fb.ins().ireduce(types::I32, s64);
                        let res = fb.ins().sextend(types::I64, s32);
                        regs.write(rd, res);
                    }
                }
                15 => {} // SYNC
                16 => {
                    if rd != 0 {
                        let v = fb.ins().load(types::I64, trusted, h.dev_ptr, h.off_hi);
                        regs.write(rd, v);
                    }
                }
                17 => {
                    let v = regs.read(fb, h, rs);
                    fb.ins().store(trusted, v, h.dev_ptr, h.off_hi);
                }
                18 => {
                    if rd != 0 {
                        let v = fb.ins().load(types::I64, trusted, h.dev_ptr, h.off_lo);
                        regs.write(rd, v);
                    }
                }
                19 => {
                    let v = regs.read(fb, h, rs);
                    fb.ins().store(trusted, v, h.dev_ptr, h.off_lo);
                }
                20 => {
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        let a = regs.read(fb, h, rs);
                        regs.write(rd, fb.ins().ishl(v, a));
                    }
                }
                22 => {
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        let a = regs.read(fb, h, rs);
                        regs.write(rd, fb.ins().ushr(v, a));
                    }
                }
                23 => {
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        let a = regs.read(fb, h, rs);
                        regs.write(rd, fb.ins().sshr(v, a));
                    }
                }
                24 => {
                    // MULT (exact VR4300 quirk)
                    let a = regs.read(fb, h, rs);
                    let b = regs.read(fb, h, rt);
                    let b_shl = fb.ins().ishl_imm_s(b, 29);
                    let b_se = fb.ins().sshr_imm_s(b_shl, 29);
                    let prod = fb.ins().imul(a, b_se);
                    let lo32 = fb.ins().ireduce(types::I32, prod);
                    let lo = fb.ins().sextend(types::I64, lo32);
                    let hi_sh = fb.ins().sshr_imm_s(prod, 32);
                    let hi32 = fb.ins().ireduce(types::I32, hi_sh);
                    let hi = fb.ins().sextend(types::I64, hi32);
                    fb.ins().store(trusted, lo, h.dev_ptr, h.off_lo);
                    fb.ins().store(trusted, hi, h.dev_ptr, h.off_hi);
                }
                25 => {
                    let a = regs.read(fb, h, rs);
                    let b = regs.read(fb, h, rt);
                    let a32 = fb.ins().ireduce(types::I32, a);
                    let b32 = fb.ins().ireduce(types::I32, b);
                    let au = fb.ins().uextend(types::I64, a32);
                    let bu = fb.ins().uextend(types::I64, b32);
                    let prod = fb.ins().imul(au, bu);
                    let lo32 = fb.ins().ireduce(types::I32, prod);
                    let lo = fb.ins().sextend(types::I64, lo32);
                    let hi_sh = fb.ins().ushr_imm_s(prod, 32);
                    let hi32 = fb.ins().ireduce(types::I32, hi_sh);
                    let hi = fb.ins().sextend(types::I64, hi32);
                    fb.ins().store(trusted, lo, h.dev_ptr, h.off_lo);
                    fb.ins().store(trusted, hi, h.dev_ptr, h.off_hi);
                }
                26 => {
                    let a = regs.read(fb, h, rs);
                    let b = regs.read(fb, h, rt);
                    fb.ins().call(h.h_div, &[h.dev_ptr, a, b]);
                }
                27 => {
                    let a = regs.read(fb, h, rs);
                    let b = regs.read(fb, h, rt);
                    fb.ins().call(h.h_divu, &[h.dev_ptr, a, b]);
                }
                28 => {
                    let a = regs.read(fb, h, rs);
                    let b = regs.read(fb, h, rt);
                    fb.ins().call(h.h_dmult, &[h.dev_ptr, a, b]);
                }
                29 => {
                    let a = regs.read(fb, h, rs);
                    let b = regs.read(fb, h, rt);
                    fb.ins().call(h.h_dmultu, &[h.dev_ptr, a, b]);
                }
                30 => {
                    let a = regs.read(fb, h, rs);
                    let b = regs.read(fb, h, rt);
                    fb.ins().call(h.h_ddiv, &[h.dev_ptr, a, b]);
                }
                31 => {
                    let a = regs.read(fb, h, rs);
                    let b = regs.read(fb, h, rt);
                    fb.ins().call(h.h_ddivu, &[h.dev_ptr, a, b]);
                }
                33 => {
                    if rd != 0 {
                        let a = regs.read(fb, h, rs);
                        let b = regs.read(fb, h, rt);
                        let a32 = fb.ins().ireduce(types::I32, a);
                        let b32 = fb.ins().ireduce(types::I32, b);
                        let sum = fb.ins().iadd(a32, b32);
                        regs.write(rd, fb.ins().sextend(types::I64, sum));
                    }
                }
                35 => {
                    if rd != 0 {
                        let a = regs.read(fb, h, rs);
                        let b = regs.read(fb, h, rt);
                        let a32 = fb.ins().ireduce(types::I32, a);
                        let b32 = fb.ins().ireduce(types::I32, b);
                        let diff = fb.ins().isub(a32, b32);
                        regs.write(rd, fb.ins().sextend(types::I64, diff));
                    }
                }
                36 => {
                    if rd != 0 {
                        let a = regs.read(fb, h, rs);
                        let b = regs.read(fb, h, rt);
                        regs.write(rd, fb.ins().band(a, b));
                    }
                }
                37 => {
                    if rd != 0 {
                        let a = regs.read(fb, h, rs);
                        let b = regs.read(fb, h, rt);
                        regs.write(rd, fb.ins().bor(a, b));
                    }
                }
                38 => {
                    if rd != 0 {
                        let a = regs.read(fb, h, rs);
                        let b = regs.read(fb, h, rt);
                        regs.write(rd, fb.ins().bxor(a, b));
                    }
                }
                39 => {
                    if rd != 0 {
                        let a = regs.read(fb, h, rs);
                        let b = regs.read(fb, h, rt);
                        let o = fb.ins().bor(a, b);
                        regs.write(rd, fb.ins().bnot(o));
                    }
                }
                42 => {
                    if rd != 0 {
                        let a = regs.read(fb, h, rs);
                        let b = regs.read(fb, h, rt);
                        let c = fb.ins().icmp(IntCC::SignedLessThan, a, b);
                        regs.write(rd, fb.ins().uextend(types::I64, c));
                    }
                }
                43 => {
                    if rd != 0 {
                        let a = regs.read(fb, h, rs);
                        let b = regs.read(fb, h, rt);
                        let c = fb.ins().icmp(IntCC::UnsignedLessThan, a, b);
                        regs.write(rd, fb.ins().uextend(types::I64, c));
                    }
                }
                45 => {
                    if rd != 0 {
                        let a = regs.read(fb, h, rs);
                        let b = regs.read(fb, h, rt);
                        regs.write(rd, fb.ins().iadd(a, b));
                    }
                }
                47 => {
                    if rd != 0 {
                        let a = regs.read(fb, h, rs);
                        let b = regs.read(fb, h, rt);
                        regs.write(rd, fb.ins().isub(a, b));
                    }
                }
                56 => {
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        regs.write(
                            rd,
                            if sa == 0 {
                                v
                            } else {
                                fb.ins().ishl_imm_s(v, sa)
                            },
                        );
                    }
                }
                58 => {
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        regs.write(
                            rd,
                            if sa == 0 {
                                v
                            } else {
                                fb.ins().ushr_imm_s(v, sa)
                            },
                        );
                    }
                }
                59 => {
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        regs.write(
                            rd,
                            if sa == 0 {
                                v
                            } else {
                                fb.ins().sshr_imm_s(v, sa)
                            },
                        );
                    }
                }
                60 => {
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        regs.write(rd, fb.ins().ishl_imm_s(v, sa + 32));
                    }
                }
                62 => {
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        regs.write(rd, fb.ins().ushr_imm_s(v, sa + 32));
                    }
                }
                63 => {
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        regs.write(rd, fb.ins().sshr_imm_s(v, sa + 32));
                    }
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
        9 => {
            if rt != 0 {
                let a = regs.read(fb, h, rs);
                let a32 = fb.ins().ireduce(types::I32, a);
                let sum = if imm_i16 == 0 {
                    a32
                } else {
                    fb.ins().iadd_imm_s(a32, imm_i16 as i64)
                };
                regs.write(rt, fb.ins().sextend(types::I64, sum));
            }
        }
        10 => {
            if rt != 0 {
                let a = regs.read(fb, h, rs);
                let c = fb
                    .ins()
                    .icmp_imm_s(IntCC::SignedLessThan, a, imm_i16 as i64);
                regs.write(rt, fb.ins().uextend(types::I64, c));
            }
        }
        11 => {
            if rt != 0 {
                let a = regs.read(fb, h, rs);
                let c = fb
                    .ins()
                    .icmp_imm_s(IntCC::UnsignedLessThan, a, imm_i16 as i64);
                regs.write(rt, fb.ins().uextend(types::I64, c));
            }
        }
        12 => {
            if rt != 0 {
                let a = regs.read(fb, h, rs);
                regs.write(rt, fb.ins().band_imm_s(a, imm_u16 as i64));
            }
        }
        13 => {
            if rt != 0 {
                let a = regs.read(fb, h, rs);
                regs.write(rt, fb.ins().bor_imm_s(a, imm_u16 as i64));
            }
        }
        14 => {
            if rt != 0 {
                let a = regs.read(fb, h, rs);
                regs.write(rt, fb.ins().bxor_imm_s(a, imm_u16 as i64));
            }
        }
        15 => {
            if rt != 0 {
                let val = ((imm_u16 as u32) << 16) as i32 as i64;
                regs.write(rt, fb.ins().iconst(types::I64, val));
            }
        }
        25 => {
            if rt != 0 {
                let a = regs.read(fb, h, rs);
                regs.write(rt, fb.ins().iadd_imm_s(a, imm_i16 as i64));
            }
        }
        32 => emit_fast_load(
            fb,
            h,
            regs,
            pending_cycles,
            pc,
            op,
            MEM_LB,
            ds_tag,
            ds_target,
            after_pc,
        ),
        33 => emit_fast_load(
            fb,
            h,
            regs,
            pending_cycles,
            pc,
            op,
            MEM_LH,
            ds_tag,
            ds_target,
            after_pc,
        ),
        35 => emit_fast_load(
            fb,
            h,
            regs,
            pending_cycles,
            pc,
            op,
            MEM_LW,
            ds_tag,
            ds_target,
            after_pc,
        ),
        36 => emit_fast_load(
            fb,
            h,
            regs,
            pending_cycles,
            pc,
            op,
            MEM_LBU,
            ds_tag,
            ds_target,
            after_pc,
        ),
        37 => emit_fast_load(
            fb,
            h,
            regs,
            pending_cycles,
            pc,
            op,
            MEM_LHU,
            ds_tag,
            ds_target,
            after_pc,
        ),
        39 => emit_fast_load(
            fb,
            h,
            regs,
            pending_cycles,
            pc,
            op,
            MEM_LWU,
            ds_tag,
            ds_target,
            after_pc,
        ),
        55 => emit_fast_load(
            fb,
            h,
            regs,
            pending_cycles,
            pc,
            op,
            MEM_LD,
            ds_tag,
            ds_target,
            after_pc,
        ),
        40 => emit_fast_store(
            fb,
            h,
            regs,
            pending_cycles,
            pc,
            op,
            MEM_SB,
            ds_tag,
            ds_target,
            after_pc,
        ),
        41 => emit_fast_store(
            fb,
            h,
            regs,
            pending_cycles,
            pc,
            op,
            MEM_SH,
            ds_tag,
            ds_target,
            after_pc,
        ),
        43 => emit_fast_store(
            fb,
            h,
            regs,
            pending_cycles,
            pc,
            op,
            MEM_SW,
            ds_tag,
            ds_target,
            after_pc,
        ),
        63 => emit_fast_store(
            fb,
            h,
            regs,
            pending_cycles,
            pc,
            op,
            MEM_SD,
            ds_tag,
            ds_target,
            after_pc,
        ),
        49 => emit_fast_load(
            fb,
            h,
            regs,
            pending_cycles,
            pc,
            op,
            MEM_LWC1,
            ds_tag,
            ds_target,
            after_pc,
        ),
        53 => emit_fast_load(
            fb,
            h,
            regs,
            pending_cycles,
            pc,
            op,
            MEM_LDC1,
            ds_tag,
            ds_target,
            after_pc,
        ),
        57 => emit_fast_store(
            fb,
            h,
            regs,
            pending_cycles,
            pc,
            op,
            MEM_SWC1,
            ds_tag,
            ds_target,
            after_pc,
        ),
        61 => emit_fast_store(
            fb,
            h,
            regs,
            pending_cycles,
            pc,
            op,
            MEM_SDC1,
            ds_tag,
            ds_target,
            after_pc,
        ),
        16 => match rs {
            0 => {
                if rt != 0 {
                    if rd == device::cop0::COP0_COUNT_REG {
                        flush_cycles(fb, h, pending_cycles);
                        let c = fb.use_var(h.v_cycles);
                        let sh = fb.ins().ushr_imm_s(c, 1);
                        let v32 = fb.ins().ireduce(types::I32, sh);
                        regs.write(rt, fb.ins().sextend(types::I64, v32));
                    } else if rd != 1 && !matches!(rd, 7 | 21 | 22 | 23 | 24 | 25 | 31) {
                        let v32 = fb.ins().load(
                            types::I32,
                            trusted,
                            h.dev_ptr,
                            h.off_cop0_regs + (rd as i32) * 8,
                        );
                        regs.write(rt, fb.ins().sextend(types::I64, v32));
                    } else {
                        emit_exec_helper(
                            fb,
                            h,
                            regs,
                            pending_cycles,
                            pc,
                            op,
                            ds_tag,
                            ds_target,
                            after_pc,
                        );
                    }
                }
            }
            4 => {
                if rd == device::cop0::COP0_STATUS_REG {
                    let val = regs.read(fb, h, rt);
                    let old_status =
                        fb.ins()
                            .load(types::I64, trusted, h.dev_ptr, h.off_cop0_status);
                    let kept = fb
                        .ins()
                        .band_imm_s(old_status, !(COP0_STATUS_WRITE_MASK as i64));
                    let masked = fb.ins().band_imm_s(val, COP0_STATUS_WRITE_MASK as i64);
                    let new_status = fb.ins().bor(kept, masked);

                    let diff = fb.ins().bxor(old_status, new_status);
                    let fpu_chg = fb.ins().band_imm_s(
                        diff,
                        (device::cop0::COP0_STATUS_CU1 | device::cop0::COP0_STATUS_FR) as i64,
                    );
                    let fpu_same = fb.ins().icmp_imm_s(IntCC::Equal, fpu_chg, 0);

                    let ie_bits = fb.ins().band_imm_s(
                        new_status,
                        (device::cop0::COP0_STATUS_IE
                            | device::cop0::COP0_STATUS_EXL
                            | device::cop0::COP0_STATUS_ERL) as i64,
                    );
                    let ie_blocked = fb.ins().icmp_imm_s(
                        IntCC::NotEqual,
                        ie_bits,
                        device::cop0::COP0_STATUS_IE as i64,
                    );

                    let mi_intr = fb.ins().load(types::I32, trusted, h.dev_ptr, h.off_mi_intr);
                    let mi_mask = fb.ins().load(types::I32, trusted, h.dev_ptr, h.off_mi_mask);
                    let mi_and = fb.ins().band(mi_intr, mi_mask);
                    let no_mi = fb.ins().icmp_imm_s(IntCC::Equal, mi_and, 0);

                    let cause = fb
                        .ins()
                        .load(types::I64, trusted, h.dev_ptr, h.off_cop0_cause);
                    let ip_and = fb.ins().band(new_status, cause);
                    let ip_masked = fb
                        .ins()
                        .band_imm_s(ip_and, device::cop0::COP0_CAUSE_IP_MASK as i64);
                    let no_ip = fb.ins().icmp_imm_s(IntCC::Equal, ip_masked, 0);

                    let no_pending = fb.ins().band(no_mi, no_ip);
                    let no_int = fb.ins().bor(ie_blocked, no_pending);
                    let fast_ok = fb.ins().band(fpu_same, no_int);

                    let fast_blk = fb.create_block();
                    let slow_blk = fb.create_block();
                    let merge_blk = fb.create_block();
                    flush_cycles(fb, h, pending_cycles);
                    fb.ins().brif(fast_ok, fast_blk, &[], slow_blk, &[]);

                    fb.switch_to_block(fast_blk);
                    fb.ins().store(trusted, val, h.dev_ptr, h.off_cop0_latch);
                    fb.ins()
                        .store(trusted, new_status, h.dev_ptr, h.off_cop0_status);
                    fb.ins().jump(merge_blk, &[]);

                    fb.switch_to_block(slow_blk);
                    regs.flush_dirty_nonmut(fb, h);
                    let sc = fb.use_var(h.v_cycles);
                    fb.ins().store(trusted, sc, h.ctx_ptr, h.off_ctx_cycles);
                    let op_v = fb.ins().iconst(types::I32, op as i64);
                    let pc_v = fb.ins().iconst(types::I64, pc as i64);
                    let after_v = fb
                        .ins()
                        .iconst(types::I64, after_pc.unwrap_or(pc + 4) as i64);
                    let call = fb
                        .ins()
                        .call(h.h_mtc0, &[h.dev_ptr, h.ctx_ptr, op_v, pc_v, after_v]);
                    let exited = fb.inst_results(call)[0];
                    let new_c = fb
                        .ins()
                        .load(types::I64, trusted, h.ctx_ptr, h.off_ctx_cycles);
                    let new_ne =
                        fb.ins()
                            .load(types::I64, trusted, h.ctx_ptr, h.off_ctx_next_event);
                    fb.def_var(h.v_cycles, new_c);
                    fb.def_var(h.v_next_event, new_ne);
                    fb.ins().brif(exited, h.ret_blk, &[], merge_blk, &[]);

                    fb.switch_to_block(merge_blk);
                } else {
                    emit_exec_helper(
                        fb,
                        h,
                        regs,
                        pending_cycles,
                        pc,
                        op,
                        ds_tag,
                        ds_target,
                        after_pc,
                    );
                }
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
        17 => emit_cop1_op(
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
        47 => {
            // DCache writeback/invalidate ops (0x01, 0x11, 0x15, 0x19) are guaranteed no-ops
            // in direct-RDRAM mode on KSEG0/KSEG1 (which never TLB-fault).
            let base = regs.read(fb, h, rs);
            let imm_se = op as u16 as i16 as i64;
            let virt = if imm_se == 0 {
                base
            } else {
                fb.ins().iadd_imm_s(base, imm_se)
            };
            let seg = fb.ins().band_imm_s(virt, 0xFFFF_FFFF_C000_0000u64 as i64);
            let is_kseg = fb
                .ins()
                .icmp_imm_s(IntCC::Equal, seg, 0xFFFF_FFFF_8000_0000u64 as i64);
            let ok_blk = fb.create_block();
            let slow_blk = fb.create_block();
            fb.ins().brif(is_kseg, ok_blk, &[], slow_blk, &[]);
            fb.switch_to_block(slow_blk);
            regs.flush_dirty_nonmut(fb, h);
            let cur_c = fb.use_var(h.v_cycles);
            let sc = if *pending_cycles != 0 {
                fb.ins().iadd_imm_s(cur_c, *pending_cycles as i64)
            } else {
                cur_c
            };
            fb.def_var(h.v_cycles, sc);
            h.emit_return_imm(fb, pc, EXIT_INTERP_STEP);
            fb.switch_to_block(ok_blk);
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
