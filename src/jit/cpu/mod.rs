//! KISS cross-platform Cranelift R4300i CPU JIT (x86-64 & AArch64, Windows/macOS/Linux).
//!
//! Design goals:
//! - Direct KSEG0 RDRAM fast-mem (`1` range+alignment check + `1` native load/store) with a 2 KiB
//!   inline `code_page_flags` table so stores to data pages never trap and SMC stores to code pages
//!   automatically invalidate compiled code.
//! - Block-boundary event polling only (no mid-block cycle-slack bailouts or software I/D-cache
//!   simulation in JIT code; `GOPHER64_NO_CPU_JIT=1` preserves the cycle-exact interpreter).
//! - Compact single-block (plus tight inner loop) synchronous compilation with dirty-only GPR
//!   flushing so hot code stays tiny and resident in host L1i/L2 cache with zero worker-thread
//!   contention.
//! - Direct & indirect tail-call block chaining (`CallConv::Tail` + `return_call_indirect`) via a
//!   128K-entry direct-mapped L1 dispatch table.
//! - Hash-verified savestate/rollback reloading (zero recompiles on same-stage rollback) and
//!   bounded `JITModule::free_memory()` code-cache reclamation.

use crate::device;
use crate::jit::{CPU_JIT_PAGE_WORDS, CPU_JIT_PAGES, CpuTracking};
use cranelift_codegen::Context;
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{AbiParam, InstBuilder, MemFlagsData, Type, types};
use cranelift_codegen::isa::CallConv;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_jit::JITModule;
use cranelift_module::{FuncId, Linkage, Module};
use rustc_hash::FxHashMap;
use std::mem::{ManuallyDrop, offset_of};

const WORDS_PER_PAGE: usize = 1024;
const MAX_BLOCK_INSNS: usize = 64;
const MAX_LOOP_BLOCKS: usize = 8;
const COMPILE_THRESHOLD: u16 = 12;
const TIER1_PROMOTE_THRESHOLD: u16 = 128;
const MAX_ORPHANED_COMPILES: u64 = 32_000;
/// 128K direct-mapped entries (512 KiB guest PC span) eliminates L1 wraparound collisions
/// across large 4P / Smash Remix Expansion Pak code footprints (`0x8000_0000..0x8055_0000`).
const L1_CACHE_SIZE: usize = 131072;
const L1_CACHE_MASK: usize = L1_CACHE_SIZE - 1;
const COP0_STATUS_WRITE_MASK: u64 = 0b11111111010101111111111111111111;

const EXIT_CONTINUE: u8 = 0;
const EXIT_EVENT: u8 = 1;
const EXIT_INTERP_STEP: u8 = 2;
const EXIT_EXCEPTION: u8 = 3;
const EXIT_COLD_BLOCK: u8 = 4;

// Slow memory access kinds
const MEM_LB: u8 = 0;
const MEM_LBU: u8 = 1;
const MEM_LH: u8 = 2;
const MEM_LHU: u8 = 3;
const MEM_LW: u8 = 4;
const MEM_LWU: u8 = 5;
const MEM_LD: u8 = 6;
const MEM_SB: u8 = 7;
const MEM_SH: u8 = 8;
const MEM_SW: u8 = 9;
const MEM_SD: u8 = 10;
const MEM_LWC1: u8 = 11;
const MEM_SWC1: u8 = 12;
const MEM_LDC1: u8 = 13;
const MEM_SDC1: u8 = 14;

// Delay-slot tag passed to helpers that can raise exceptions
const DS_NONE: u8 = 0;
const DS_TAKEN: u8 = 1;
const DS_NOT_TAKEN: u8 = 2;

const EMPTY_L1_PC: u64 = u64::MAX;

#[cfg(target_endian = "little")]
const BYTE_XOR: i64 = 3;
#[cfg(target_endian = "big")]
const BYTE_XOR: i64 = 0;

#[cfg(target_endian = "little")]
const HALF_XOR: i64 = 2;
#[cfg(target_endian = "big")]
const HALF_XOR: i64 = 0;

#[repr(C)]
struct CpuJitCtx {
    cycles: u64,
    next_event: u64,
    pc: u64,
    exit_reason: u8,
    had_external_io: u8,
    _pad: [u8; 6],
}

type CpuTrampolineFn = unsafe extern "C" fn(
    *mut device::Device, // dev_ptr
    *mut CpuJitCtx,      // ctx_ptr
    *mut u8,             // rdram_ptr
    u64,                 // cycles
    u64,                 // next_event
    *const L1Entry,      // l1_ptr
    usize,               // entry_fn (CallConv::Tail code pointer)
);

#[repr(C)]
#[derive(Copy, Clone)]
struct L1Entry {
    pc: u64,
    func: usize,
}

struct CpuPage {
    entries: Box<[usize; WORDS_PER_PAGE]>,
    compiled_mask: [u64; 16],
    tier1_mask: [u64; 16],
    code_words: [u64; 16],
    hits: Box<[u16; WORDS_PER_PAGE]>,
    compiled_count: u16,
    flush_count: u16,
    words_hash: u64,
}

#[inline]
fn hash_page_words(page_slice: &[u8], words_mask: &[u64; 16]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for (chunk, &chunk_mask) in words_mask.iter().enumerate() {
        let mut mask = chunk_mask;
        while mask != 0 {
            let bit = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let off = ((chunk << 6) | bit) << 2;
            if off + 4 <= page_slice.len() {
                let w = u32::from_ne_bytes(page_slice[off..off + 4].try_into().unwrap()) as u64;
                h ^= w;
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        }
    }
    h
}

struct CpuCompiler {
    module: ManuallyDrop<JITModule>,
    ctx: Context,
    fb_ctx: FunctionBuilderContext,
    next_fn_id: u64,
    fn_mem_slow: FuncId,
    fn_mtc0: FuncId,
    fn_exec_op: FuncId,
    fn_div: FuncId,
    fn_divu: FuncId,
    fn_dmult: FuncId,
    fn_dmultu: FuncId,
    fn_ddiv: FuncId,
    fn_ddivu: FuncId,
}

impl Drop for CpuCompiler {
    fn drop(&mut self) {
        unsafe {
            let m = ManuallyDrop::take(&mut self.module);
            m.free_memory();
        }
    }
}

pub struct CpuJit {
    _trampoline_compiler: CpuCompiler,
    trampoline: CpuTrampolineFn,
    compiler_t0: CpuCompiler,
    compiler_t1: CpuCompiler,
    allow_tail_chain: bool,
    count_per_op: u32,
    orphaned_compiles: u64,
    l1: Box<[L1Entry; L1_CACHE_SIZE]>,
    pages: Vec<Option<CpuPage>>,
    stats_enabled: bool,
    stat_compiles: u64,
    stat_tier1_compiles: u64,
    stat_flushes: u64,
    stat_false_dirty: u64,
    stat_flush_alls: u64,
    stat_reclaims: u64,
}

// SAFETY: CpuJit is exclusively owned by a single Device (never shared concurrently).
unsafe impl Send for CpuJit {}

mod cop1;
mod emit;
mod helpers;
mod verify;

use emit::{CpuBranch, CpuHelpers, GprCache, emit_cpu_branch_eval, emit_cpu_op};
use helpers::{
    branch_target_u64, cpu_helper_ddiv, cpu_helper_ddivu, cpu_helper_div, cpu_helper_divu,
    cpu_helper_dmult, cpu_helper_dmultu, cpu_helper_exec_op, cpu_helper_mem_slow, cpu_helper_mtc0,
    discover_block_or_loop, flush_and_invalidate_dcache, flush_dcache_line_at,
    is_block_exit_to_interp, is_branch_likely, is_branch_or_jump, is_memory_opcode,
    is_unsafe_delay_slot, op_is_pure_inline, read_rdram_word,
};

// ============================================================================
// Cranelift compiler & helpers
// ============================================================================

fn make_tail_sig(ptr_ty: Type) -> cranelift_codegen::ir::Signature {
    let mut sig = cranelift_codegen::ir::Signature::new(CallConv::Tail);
    sig.params.push(AbiParam::new(ptr_ty)); // dev_ptr
    sig.params.push(AbiParam::new(ptr_ty)); // ctx_ptr
    sig.params.push(AbiParam::new(ptr_ty)); // rdram_ptr
    sig.params.push(AbiParam::new(types::I64)); // cycles
    sig.params.push(AbiParam::new(types::I64)); // next_event
    sig.params.push(AbiParam::new(ptr_ty)); // l1_ptr
    sig
}

impl CpuCompiler {
    fn new(opt_level: &str) -> Self {
        let symbols: &[(&str, *const u8)] = &[
            ("cpu_helper_mem_slow", cpu_helper_mem_slow as *const u8),
            ("cpu_helper_mtc0", cpu_helper_mtc0 as *const u8),
            ("cpu_helper_exec_op", cpu_helper_exec_op as *const u8),
            ("cpu_helper_div", cpu_helper_div as *const u8),
            ("cpu_helper_divu", cpu_helper_divu as *const u8),
            ("cpu_helper_dmult", cpu_helper_dmult as *const u8),
            ("cpu_helper_dmultu", cpu_helper_dmultu as *const u8),
            ("cpu_helper_ddiv", cpu_helper_ddiv as *const u8),
            ("cpu_helper_ddivu", cpu_helper_ddivu as *const u8),
        ];

        let mut module = crate::jit::create_jit_module(symbols, opt_level);
        let ptr_ty = module.target_config().pointer_type();
        let c_conv = module.isa().default_call_conv();

        let decl = |m: &mut JITModule, name: &str, params: &[Type], ret: Option<Type>| {
            let mut sig = cranelift_codegen::ir::Signature::new(c_conv);
            for &ty in params {
                sig.params.push(AbiParam::new(ty));
            }
            if let Some(r) = ret {
                sig.returns.push(AbiParam::new(r));
            }
            m.declare_function(name, Linkage::Import, &sig)
                .expect("declare CPU helper")
        };

        let fn_mem_slow = decl(
            &mut module,
            "cpu_helper_mem_slow",
            &[
                ptr_ty,
                ptr_ty,
                types::I32,
                types::I32,
                types::I64,
                types::I64,
                types::I64,
            ],
            Some(types::I8),
        );
        let fn_mtc0 = decl(
            &mut module,
            "cpu_helper_mtc0",
            &[ptr_ty, ptr_ty, types::I32, types::I64, types::I64],
            Some(types::I8),
        );
        let fn_exec_op = decl(
            &mut module,
            "cpu_helper_exec_op",
            &[
                ptr_ty,
                ptr_ty,
                types::I32,
                types::I64,
                types::I8,
                types::I64,
            ],
            Some(types::I8),
        );
        let fn_div = decl(
            &mut module,
            "cpu_helper_div",
            &[ptr_ty, types::I64, types::I64],
            None,
        );
        let fn_divu = decl(
            &mut module,
            "cpu_helper_divu",
            &[ptr_ty, types::I64, types::I64],
            None,
        );
        let fn_dmult = decl(
            &mut module,
            "cpu_helper_dmult",
            &[ptr_ty, types::I64, types::I64],
            None,
        );
        let fn_dmultu = decl(
            &mut module,
            "cpu_helper_dmultu",
            &[ptr_ty, types::I64, types::I64],
            None,
        );
        let fn_ddiv = decl(
            &mut module,
            "cpu_helper_ddiv",
            &[ptr_ty, types::I64, types::I64],
            None,
        );
        let fn_ddivu = decl(
            &mut module,
            "cpu_helper_ddivu",
            &[ptr_ty, types::I64, types::I64],
            None,
        );

        let ctx = module.make_context();
        Self {
            module: ManuallyDrop::new(module),
            ctx,
            fb_ctx: FunctionBuilderContext::new(),
            next_fn_id: 0,
            fn_mem_slow,
            fn_mtc0,
            fn_exec_op,
            fn_div,
            fn_divu,
            fn_dmult,
            fn_dmultu,
            fn_ddiv,
            fn_ddivu,
        }
    }

    fn compile_trampoline(&mut self) -> CpuTrampolineFn {
        let ptr_ty = self.module.target_config().pointer_type();
        let c_conv = self.module.isa().default_call_conv();
        self.ctx.clear();
        let mut sig = cranelift_codegen::ir::Signature::new(c_conv);
        sig.params.push(AbiParam::new(ptr_ty)); // dev_ptr
        sig.params.push(AbiParam::new(ptr_ty)); // ctx_ptr
        sig.params.push(AbiParam::new(ptr_ty)); // rdram_ptr
        sig.params.push(AbiParam::new(types::I64)); // cycles
        sig.params.push(AbiParam::new(types::I64)); // next_event
        sig.params.push(AbiParam::new(ptr_ty)); // l1_ptr
        sig.params.push(AbiParam::new(ptr_ty)); // entry_fn
        self.ctx.func.signature = sig;

        let func_id = self
            .module
            .declare_function("cpu_trampoline", Linkage::Local, &self.ctx.func.signature)
            .expect("declare trampoline");
        let tail_sig = self.ctx.func.import_signature(make_tail_sig(ptr_ty));

        {
            let mut fb = FunctionBuilder::new(&mut self.ctx.func, &mut self.fb_ctx);
            let entry = fb.create_block();
            fb.append_block_params_for_function_params(entry);
            fb.switch_to_block(entry);
            let p = fb.block_params(entry);
            let dev = p[0];
            let ctx = p[1];
            let rdram = p[2];
            let cyc = p[3];
            let ne = p[4];
            let l1 = p[5];
            let target = p[6];
            fb.ins()
                .call_indirect(tail_sig, target, &[dev, ctx, rdram, cyc, ne, l1]);
            fb.ins().return_(&[]);
            fb.seal_all_blocks();
            fb.finalize(self.module.target_config());
        }

        self.module
            .define_function(func_id, &mut self.ctx)
            .expect("define trampoline");
        self.module
            .finalize_definitions()
            .expect("finalize trampoline");
        let ptr = self.module.get_finalized_function(func_id);
        unsafe { std::mem::transmute::<*const u8, CpuTrampolineFn>(ptr) }
    }

    fn compile_block(
        &mut self,
        rdram: &[u8],
        entry_pc: u64,
        fr_mode: bool,
        allow_tail_chain: bool,
        count_per_op: u32,
    ) -> (usize, [u64; 16]) {
        let page_base = entry_pc & !0xFFF;
        let rdram_len = rdram.len() as u64;
        let (sorted_leaders, uses_cop1) = discover_block_or_loop(rdram, entry_pc);
        let mut words_mask = [0u64; 16];
        let ptr_ty = self.module.target_config().pointer_type();

        self.ctx.clear();
        self.ctx.func.signature = make_tail_sig(ptr_ty);

        let fn_name = format!("cpu_fn_{}_{:08x}", self.next_fn_id, entry_pc as u32);
        self.next_fn_id += 1;
        let func_id = self
            .module
            .declare_function(&fn_name, Linkage::Local, &self.ctx.func.signature)
            .expect("declare CPU JIT fn");

        let tail_sig = self.ctx.func.import_signature(make_tail_sig(ptr_ty));
        let h_mem_slow = self
            .module
            .declare_func_in_func(self.fn_mem_slow, &mut self.ctx.func);
        let h_mtc0 = self
            .module
            .declare_func_in_func(self.fn_mtc0, &mut self.ctx.func);
        let h_exec_op = self
            .module
            .declare_func_in_func(self.fn_exec_op, &mut self.ctx.func);
        let h_div = self
            .module
            .declare_func_in_func(self.fn_div, &mut self.ctx.func);
        let h_divu = self
            .module
            .declare_func_in_func(self.fn_divu, &mut self.ctx.func);
        let h_dmult = self
            .module
            .declare_func_in_func(self.fn_dmult, &mut self.ctx.func);
        let h_dmultu = self
            .module
            .declare_func_in_func(self.fn_dmultu, &mut self.ctx.func);
        let h_ddiv = self
            .module
            .declare_func_in_func(self.fn_ddiv, &mut self.ctx.func);
        let h_ddivu = self
            .module
            .declare_func_in_func(self.fn_ddivu, &mut self.ctx.func);

        {
            let mut fb = FunctionBuilder::new(&mut self.ctx.func, &mut self.fb_ctx);
            let prologue = fb.create_block();
            fb.append_block_params_for_function_params(prologue);
            let ret_blk = fb.create_block();

            fb.switch_to_block(prologue);
            let p = fb.block_params(prologue);
            let dev_ptr = p[0];
            let ctx_ptr = p[1];
            let rdram_ptr = p[2];
            let init_cycles = p[3];
            let init_next_event = p[4];
            let l1_ptr = p[5];

            let v_cycles = fb.declare_var(types::I64);
            let v_next_event = fb.declare_var(types::I64);
            fb.def_var(v_cycles, init_cycles);
            fb.def_var(v_next_event, init_next_event);

            let h = CpuHelpers {
                fr_mode,
                allow_tail_chain,
                count_per_op,
                rdram_mask: rdram_len - 1,
                rdram_range_mask: !(rdram_len - 1),
                ptr_ty,
                tail_sig,
                dev_ptr,
                ctx_ptr,
                rdram_ptr,
                l1_ptr,
                ret_blk,
                off_gpr: offset_of!(device::Device, cpu.gpr) as i32,
                off_hi: offset_of!(device::Device, cpu.hi) as i32,
                off_lo: offset_of!(device::Device, cpu.lo) as i32,
                off_cop0_latch: offset_of!(device::Device, cpu.cop0.reg_latch) as i32,
                off_cop0_regs: offset_of!(device::Device, cpu.cop0.regs) as i32,
                off_cop0_status: (offset_of!(device::Device, cpu.cop0.regs)
                    + device::cop0::COP0_STATUS_REG * 8) as i32,
                off_cop0_cause: (offset_of!(device::Device, cpu.cop0.regs)
                    + device::cop0::COP0_CAUSE_REG * 8) as i32,
                off_mi_intr: (offset_of!(device::Device, mi.regs) + device::mi::MI_INTR_REG * 4)
                    as i32,
                off_mi_mask: (offset_of!(device::Device, mi.regs)
                    + device::mi::MI_INTR_MASK_REG * 4) as i32,
                off_fgr: offset_of!(device::Device, cpu.cop1.fgr) as i32,
                off_fcr31: offset_of!(device::Device, cpu.cop1.fcr31) as i32,
                off_code_flags: offset_of!(device::Device, jit.cpu_tracking.code_page_flags) as i32,
                off_rdram_dirty: offset_of!(device::Device, jit.cpu_tracking.rdram_dirty) as i32,
                off_jit_dirty: offset_of!(device::Device, jit.cpu_tracking.any_dirty) as i32,
                off_ctx_cycles: offset_of!(CpuJitCtx, cycles) as i32,
                off_ctx_next_event: offset_of!(CpuJitCtx, next_event) as i32,
                off_ctx_pc: offset_of!(CpuJitCtx, pc) as i32,
                off_ctx_exit: offset_of!(CpuJitCtx, exit_reason) as i32,
                v_cycles,
                v_next_event,
                h_mem_slow,
                h_mtc0,
                h_exec_op,
                h_div,
                h_divu,
                h_dmult,
                h_dmultu,
                h_ddiv,
                h_ddivu,
            };

            let trusted = MemFlagsData::new().with_notrap();

            if uses_cop1 {
                let status = fb
                    .ins()
                    .load(types::I64, trusted, dev_ptr, h.off_cop0_status);
                let mask = (device::cop0::COP0_STATUS_CU1 | device::cop0::COP0_STATUS_FR) as i64;
                let expected = (device::cop0::COP0_STATUS_CU1
                    | if fr_mode {
                        device::cop0::COP0_STATUS_FR
                    } else {
                        0
                    }) as i64;
                let masked = fb.ins().band_imm_s(status, mask);
                let ok = fb.ins().icmp_imm_s(IntCC::Equal, masked, expected);
                let ok_blk = fb.create_block();
                let bad_blk = fb.create_block();
                fb.ins().brif(ok, ok_blk, &[], bad_blk, &[]);

                fb.switch_to_block(bad_blk);
                h.emit_return_imm(&mut fb, entry_pc, EXIT_COLD_BLOCK);

                fb.switch_to_block(ok_blk);
            }

            let mut pc_blocks: FxHashMap<u64, cranelift_codegen::ir::Block> = FxHashMap::default();
            for &lpc in &sorted_leaders {
                pc_blocks.insert(lpc, fb.create_block());
            }
            fb.ins().jump(pc_blocks[&entry_pc], &[]);

            let mut regs = GprCache::new();
            for &start_pc in &sorted_leaders {
                fb.switch_to_block(pc_blocks[&start_pc]);
                regs.reset();

                let start_wi = ((start_pc & 0xFFF) >> 2) as usize;
                words_mask[start_wi >> 6] |= 1u64 << (start_wi & 63);

                let mut pc = start_pc;
                let mut insn_count = 0usize;
                let mut pending_cycles: u64 = 0;

                loop {
                    if (pc & !0xFFF) != page_base || insn_count >= MAX_BLOCK_INSNS {
                        flush_cycles(&mut fb, &h, &mut pending_cycles);
                        h.emit_chain_imm(&mut fb, &regs, pc);
                        break;
                    }

                    let op = read_rdram_word(rdram, pc & 0x1FFF_FFFF);
                    let wi = ((pc & 0xFFF) >> 2) as usize;
                    words_mask[wi >> 6] |= 1u64 << (wi & 63);

                    if is_block_exit_to_interp(op) {
                        regs.flush_and_reset(&mut fb, &h);
                        flush_cycles(&mut fb, &h, &mut pending_cycles);
                        h.emit_return_imm(&mut fb, pc, EXIT_INTERP_STEP);
                        break;
                    }

                    if is_branch_or_jump(op) {
                        let ds_pc = pc.wrapping_add(4);
                        if (ds_pc & !0xFFF) != page_base {
                            regs.flush_and_reset(&mut fb, &h);
                            flush_cycles(&mut fb, &h, &mut pending_cycles);
                            h.emit_return_imm(&mut fb, pc, EXIT_INTERP_STEP);
                            break;
                        }
                        let ds_op = read_rdram_word(rdram, ds_pc & 0x1FFF_FFFF);
                        let dwi = ((ds_pc & 0xFFF) >> 2) as usize;
                        words_mask[dwi >> 6] |= 1u64 << (dwi & 63);

                        if is_unsafe_delay_slot(ds_op) {
                            regs.flush_and_reset(&mut fb, &h);
                            flush_cycles(&mut fb, &h, &mut pending_cycles);
                            h.emit_return_imm(&mut fb, pc, EXIT_INTERP_STEP);
                            break;
                        }

                        let is_idle = ds_op == 0
                            && match op >> 26 {
                                2 | 3 => branch_target_u64(pc, op) == Some(pc),
                                1 | 4 | 5 | 6 | 7 | 20 | 21 | 22 | 23 | 17 => {
                                    (op as u16 as i16) == -1
                                }
                                _ => false,
                            };

                        let branch = emit_cpu_branch_eval(&mut fb, &h, &mut regs, pc, op);
                        pending_cycles += count_per_op as u64;
                        let fall_pc = pc.wrapping_add(8);

                        if is_branch_likely(op) {
                            let (cond, target) = match branch {
                                CpuBranch::Cond(c, t) => (c, t),
                                _ => unreachable!(),
                            };
                            regs.flush_and_reset(&mut fb, &h);
                            flush_cycles(&mut fb, &h, &mut pending_cycles);

                            let taken_blk = fb.create_block();
                            let discard_blk = fb.create_block();
                            fb.ins().brif(cond, taken_blk, &[], discard_blk, &[]);

                            fb.switch_to_block(taken_blk);
                            let mut tc = 0u64;
                            let tv = fb.ins().iconst(types::I64, target as i64);
                            emit_cpu_op(
                                &mut fb,
                                &h,
                                &mut regs,
                                &mut tc,
                                ds_pc,
                                ds_op,
                                DS_TAKEN,
                                tv,
                                Some(target),
                            );
                            tc += count_per_op as u64;
                            flush_cycles(&mut fb, &h, &mut tc);
                            h.emit_jump_or_chain(&mut fb, &mut regs, &pc_blocks, pc, target);

                            fb.switch_to_block(discard_blk);
                            regs.reset();
                            h.emit_jump_or_chain(&mut fb, &mut regs, &pc_blocks, pc, fall_pc);
                        } else {
                            match branch {
                                CpuBranch::Always(target) => {
                                    if is_idle {
                                        regs.flush_and_reset(&mut fb, &h);
                                        let ne = fb.use_var(h.v_next_event);
                                        let done = fb.ins().iadd_imm_s(ne, 1);
                                        fb.def_var(h.v_cycles, done);
                                        h.emit_return_imm(&mut fb, target, EXIT_EVENT);
                                    } else {
                                        let tv = fb.ins().iconst(types::I64, target as i64);
                                        emit_cpu_op(
                                            &mut fb,
                                            &h,
                                            &mut regs,
                                            &mut pending_cycles,
                                            ds_pc,
                                            ds_op,
                                            DS_TAKEN,
                                            tv,
                                            Some(target),
                                        );
                                        pending_cycles += count_per_op as u64;
                                        flush_cycles(&mut fb, &h, &mut pending_cycles);
                                        h.emit_jump_or_chain(
                                            &mut fb, &mut regs, &pc_blocks, pc, target,
                                        );
                                    }
                                }
                                CpuBranch::Indirect(target_val, link_rd) => {
                                    let align = fb.ins().band_imm_s(target_val, 3);
                                    let bad = fb.ins().icmp_imm_s(IntCC::NotEqual, align, 0);
                                    let bad_blk = fb.create_block();
                                    let ok_blk = fb.create_block();
                                    fb.ins().brif(bad, bad_blk, &[], ok_blk, &[]);

                                    fb.switch_to_block(bad_blk);
                                    regs.flush_dirty_nonmut(&mut fb, &h);
                                    let mut undo =
                                        pending_cycles.saturating_sub(count_per_op as u64);
                                    flush_cycles(&mut fb, &h, &mut undo);
                                    h.emit_return_imm(&mut fb, pc, EXIT_INTERP_STEP);

                                    fb.switch_to_block(ok_blk);
                                    if let Some(rd) = link_rd {
                                        let lp = fb.ins().iconst(types::I64, fall_pc as i64);
                                        regs.write(rd, lp);
                                    }
                                    emit_cpu_op(
                                        &mut fb,
                                        &h,
                                        &mut regs,
                                        &mut pending_cycles,
                                        ds_pc,
                                        ds_op,
                                        DS_TAKEN,
                                        target_val,
                                        None,
                                    );
                                    pending_cycles += count_per_op as u64;
                                    flush_cycles(&mut fb, &h, &mut pending_cycles);
                                    h.emit_chain_val(&mut fb, &regs, target_val);
                                }
                                CpuBranch::Cond(cond, target) => {
                                    if is_idle {
                                        regs.flush_and_reset(&mut fb, &h);
                                        flush_cycles(&mut fb, &h, &mut pending_cycles);
                                        let taken_blk = fb.create_block();
                                        let fall_blk = fb.create_block();
                                        fb.ins().brif(cond, taken_blk, &[], fall_blk, &[]);

                                        fb.switch_to_block(taken_blk);
                                        let ne = fb.use_var(h.v_next_event);
                                        let done = fb.ins().iadd_imm_s(ne, 1);
                                        fb.def_var(h.v_cycles, done);
                                        h.emit_return_imm(&mut fb, target, EXIT_EVENT);

                                        fb.switch_to_block(fall_blk);
                                        let mut fc = count_per_op as u64;
                                        flush_cycles(&mut fb, &h, &mut fc);
                                        h.emit_jump_or_chain(
                                            &mut fb, &mut regs, &pc_blocks, pc, fall_pc,
                                        );
                                    } else if !op_is_pure_inline(ds_op) {
                                        regs.flush_and_reset(&mut fb, &h);
                                        flush_cycles(&mut fb, &h, &mut pending_cycles);
                                        let taken_blk = fb.create_block();
                                        let fall_blk = fb.create_block();
                                        fb.ins().brif(cond, taken_blk, &[], fall_blk, &[]);

                                        fb.switch_to_block(taken_blk);
                                        let mut c1 = 0u64;
                                        let tv = fb.ins().iconst(types::I64, target as i64);
                                        emit_cpu_op(
                                            &mut fb,
                                            &h,
                                            &mut regs,
                                            &mut c1,
                                            ds_pc,
                                            ds_op,
                                            DS_TAKEN,
                                            tv,
                                            Some(target),
                                        );
                                        c1 += count_per_op as u64;
                                        flush_cycles(&mut fb, &h, &mut c1);
                                        h.emit_jump_or_chain(
                                            &mut fb, &mut regs, &pc_blocks, pc, target,
                                        );

                                        fb.switch_to_block(fall_blk);
                                        regs.reset();
                                        let mut c2 = 0u64;
                                        let fv = fb.ins().iconst(types::I64, fall_pc as i64);
                                        emit_cpu_op(
                                            &mut fb,
                                            &h,
                                            &mut regs,
                                            &mut c2,
                                            ds_pc,
                                            ds_op,
                                            DS_NOT_TAKEN,
                                            fv,
                                            Some(fall_pc),
                                        );
                                        c2 += count_per_op as u64;
                                        flush_cycles(&mut fb, &h, &mut c2);
                                        h.emit_jump_or_chain(
                                            &mut fb, &mut regs, &pc_blocks, pc, fall_pc,
                                        );
                                    } else {
                                        let zero = fb.ins().iconst(types::I64, 0);
                                        emit_cpu_op(
                                            &mut fb,
                                            &h,
                                            &mut regs,
                                            &mut pending_cycles,
                                            ds_pc,
                                            ds_op,
                                            DS_NONE,
                                            zero,
                                            None,
                                        );
                                        pending_cycles += count_per_op as u64;
                                        regs.flush_and_reset(&mut fb, &h);
                                        flush_cycles(&mut fb, &h, &mut pending_cycles);

                                        let taken_blk = fb.create_block();
                                        let fall_blk = fb.create_block();
                                        fb.ins().brif(cond, taken_blk, &[], fall_blk, &[]);

                                        fb.switch_to_block(taken_blk);
                                        h.emit_jump_or_chain(
                                            &mut fb, &mut regs, &pc_blocks, pc, target,
                                        );

                                        fb.switch_to_block(fall_blk);
                                        h.emit_jump_or_chain(
                                            &mut fb, &mut regs, &pc_blocks, pc, fall_pc,
                                        );
                                    }
                                }
                            }
                        }
                        break;
                    }

                    let next_pc = pc.wrapping_add(4);
                    let zero = fb.ins().iconst(types::I64, 0);
                    emit_cpu_op(
                        &mut fb,
                        &h,
                        &mut regs,
                        &mut pending_cycles,
                        pc,
                        op,
                        DS_NONE,
                        zero,
                        Some(next_pc),
                    );
                    pending_cycles += count_per_op as u64;
                    insn_count += 1;

                    if let Some(&next_blk) = pc_blocks.get(&next_pc) {
                        regs.flush_and_reset(&mut fb, &h);
                        flush_cycles(&mut fb, &h, &mut pending_cycles);
                        fb.ins().jump(next_blk, &[]);
                        break;
                    }
                    pc = next_pc;
                }
            }

            fb.switch_to_block(ret_blk);
            fb.ins().return_(&[]);

            fb.seal_all_blocks();
            fb.finalize(self.module.target_config());
        }

        self.module
            .define_function(func_id, &mut self.ctx)
            .expect("define CPU JIT fn");
        self.module
            .finalize_definitions()
            .expect("finalize CPU JIT");

        let code_ptr = self.module.get_finalized_function(func_id) as usize;
        (code_ptr, words_mask)
    }
}

#[inline]
fn flush_cycles(fb: &mut FunctionBuilder, h: &CpuHelpers, pending: &mut u64) {
    if *pending != 0 {
        let c = fb.use_var(h.v_cycles);
        let nc = fb.ins().iadd_imm_s(c, *pending as i64);
        fb.def_var(h.v_cycles, nc);
        *pending = 0;
    }
}

// ============================================================================
// CpuJit state management (synchronous compile, targeted L1 clear, reclaim)
// ============================================================================

impl CpuJit {
    #[cold]
    #[inline(never)]
    pub fn new(sync_only: bool) -> Self {
        let allow_tail_chain = !sync_only
            && std::env::var_os("GREEDENT64_NO_TAIL_CHAIN").is_none()
            && std::env::var_os("GOPHER64_NO_TAIL_CHAIN").is_none();
        let count_per_op: u32 = if sync_only {
            1
        } else {
            std::env::var("GREEDENT64_COUNT_PER_OP")
                .or_else(|_| std::env::var("GOPHER64_COUNT_PER_OP"))
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1)
                .clamp(1, 8)
        };
        let mut trampoline_compiler = CpuCompiler::new("none");
        let trampoline = trampoline_compiler.compile_trampoline();
        let compiler_t0 = CpuCompiler::new("none");
        let compiler_t1 = CpuCompiler::new("speed");

        let mut pages = Vec::with_capacity(CPU_JIT_PAGES);
        pages.resize_with(CPU_JIT_PAGES, || None);

        Self {
            _trampoline_compiler: trampoline_compiler,
            trampoline,
            compiler_t0,
            compiler_t1,
            allow_tail_chain,
            count_per_op,
            orphaned_compiles: 0,
            l1: Box::new(
                [L1Entry {
                    pc: EMPTY_L1_PC,
                    func: 0,
                }; L1_CACHE_SIZE],
            ),
            pages,
            stats_enabled: std::env::var_os("GREEDENT64_JIT_STATS").is_some()
                || std::env::var_os("GOPHER64_JIT_STATS").is_some(),
            stat_compiles: 0,
            stat_tier1_compiles: 0,
            stat_flushes: 0,
            stat_false_dirty: 0,
            stat_flush_alls: 0,
            stat_reclaims: 0,
        }
    }

    #[inline]
    fn hash_rdram_page_words(rdram: &[u8], page_idx: usize, words_mask: &[u64; 16]) -> u64 {
        let base = page_idx << 12;
        if base + 4096 <= rdram.len() {
            hash_page_words(&rdram[base..base + 4096], words_mask)
        } else if base < rdram.len() {
            hash_page_words(&rdram[base..], words_mask)
        } else {
            0
        }
    }

    #[inline]
    fn clear_page_from_l1(&mut self, page_idx: usize, compiled_mask: &[u64; 16]) {
        let page_base_idx = (page_idx << 10) & L1_CACHE_MASK;
        for (chunk, &chunk_mask) in compiled_mask.iter().enumerate() {
            let mut m = chunk_mask;
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                m &= m - 1;
                let l1_idx = (page_base_idx + (chunk << 6) + bit) & L1_CACHE_MASK;
                if ((self.l1[l1_idx].pc & 0x1FFF_FFFF) >> 12) as usize == page_idx {
                    self.l1[l1_idx] = L1Entry {
                        pc: EMPTY_L1_PC,
                        func: 0,
                    };
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn reclaim_code_cache(&mut self, tracking: &mut CpuTracking) {
        self.stat_reclaims += 1;
        self.l1.fill(L1Entry {
            pc: EMPTY_L1_PC,
            func: 0,
        });
        for page in &mut self.pages {
            *page = None;
        }
        tracking.code_pages = [0; CPU_JIT_PAGE_WORDS];
        tracking.code_page_flags.fill(0);
        tracking.code_words.fill([0; 16]);
        tracking.dirty_pages = [0; CPU_JIT_PAGE_WORDS];
        self.compiler_t0 = CpuCompiler::new("none");
        self.compiler_t1 = CpuCompiler::new("speed");
        self.orphaned_compiles = 0;
    }

    #[cold]
    #[inline(never)]
    pub(super) fn flush_dirty(&mut self, rdram: &[u8], tracking: &mut CpuTracking) {
        if tracking.invalidate_all {
            self.stat_flush_alls += 1;
            self.l1.fill(L1Entry {
                pc: EMPTY_L1_PC,
                func: 0,
            });
            for page in &mut self.pages {
                if let Some(p) = page.take() {
                    self.orphaned_compiles += p.compiled_count as u64;
                }
            }
            tracking.code_pages = [0; CPU_JIT_PAGE_WORDS];
            tracking.code_page_flags.fill(0);
            tracking.code_words.fill([0; 16]);
            tracking.dirty_pages = [0; CPU_JIT_PAGE_WORDS];
            tracking.invalidate_all = false;
            tracking.verify_all = false;
            if self.orphaned_compiles >= MAX_ORPHANED_COMPILES {
                self.reclaim_code_cache(tracking);
            }
            return;
        }

        if tracking.verify_all {
            tracking.verify_all = false;
            for w in 0..CPU_JIT_PAGE_WORDS {
                tracking.dirty_pages[w] |= tracking.code_pages[w];
            }
        }

        for w in 0..CPU_JIT_PAGE_WORDS {
            let mut mask = tracking.dirty_pages[w];
            if mask == 0 {
                continue;
            }
            tracking.dirty_pages[w] = 0;
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let page_idx = (w << 6) | bit;
                let mut compiled_to_clear: Option<[u64; 16]> = None;
                if let Some(page) = &mut self.pages[page_idx] {
                    if page.compiled_count > 0 {
                        let live = Self::hash_rdram_page_words(rdram, page_idx, &page.code_words);
                        if live == page.words_hash {
                            self.stat_false_dirty += 1;
                            continue;
                        }
                        compiled_to_clear = Some(page.compiled_mask);
                    }
                    self.orphaned_compiles += page.compiled_count as u64;
                    page.compiled_count = 0;
                    page.flush_count = page.flush_count.saturating_add(1);
                    page.code_words = [0; 16];
                    page.words_hash = 0;
                    page.entries.fill(0);
                    page.compiled_mask = [0; 16];
                    page.tier1_mask = [0; 16];
                    page.hits.fill(0);
                }
                if let Some(cm) = compiled_to_clear {
                    self.clear_page_from_l1(page_idx, &cm);
                }
                tracking.code_pages[w] &= !(1u64 << bit);
                tracking.code_page_flags[page_idx] = 0;
                tracking.code_words[page_idx] = [0; 16];
                self.stat_flushes += 1;
            }
        }
        if self.orphaned_compiles >= MAX_ORPHANED_COMPILES {
            self.reclaim_code_cache(tracking);
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn lookup_or_compile(
        &mut self,
        rdram: &[u8],
        tracking: &mut CpuTracking,
        entry_pc: u64,
        fr_mode: bool,
        force_compile: bool,
        allow_tier1_promote: bool,
        allow_tail_chain: bool,
    ) -> usize {
        let phys = entry_pc & 0x1FFF_FFFF;
        let page_idx = (phys >> 12) as usize;
        let word_idx = ((phys & 0xFFF) >> 2) as usize;
        let chunk = word_idx >> 6;
        let bit = 1u64 << (word_idx & 63);

        let page = self.pages[page_idx].get_or_insert_with(|| CpuPage {
            entries: Box::new([0; WORDS_PER_PAGE]),
            compiled_mask: [0; 16],
            tier1_mask: [0; 16],
            code_words: [0; 16],
            hits: Box::new([0; WORDS_PER_PAGE]),
            compiled_count: 0,
            flush_count: 0,
            words_hash: 0,
        });

        let func = page.entries[word_idx];
        if func != 0 {
            if (page.tier1_mask[chunk] & bit) != 0 {
                if allow_tail_chain {
                    let l1_idx = ((entry_pc >> 2) as usize) & L1_CACHE_MASK;
                    self.l1[l1_idx].func = func;
                    self.l1[l1_idx].pc = entry_pc;
                }
                return func;
            }

            // Tier-0 compiled block: count hits and promote hot blocks to Tier-1 (opt_level=speed)
            // outside of rollback resimulation bursts, bounded per frame to prevent frame hitches.
            let c = page.hits[word_idx].saturating_add(1);
            page.hits[word_idx] = c;
            if c < TIER1_PROMOTE_THRESHOLD
                || !allow_tier1_promote
                || tracking.tier1_promote_budget == 0
            {
                return func;
            }

            tracking.tier1_promote_budget -= 1;
            let (f1, _) = self.compiler_t1.compile_block(
                rdram,
                entry_pc,
                fr_mode,
                allow_tail_chain,
                self.count_per_op,
            );
            let page = self.pages[page_idx].as_mut().unwrap();
            page.entries[word_idx] = f1;
            page.tier1_mask[chunk] |= bit;
            self.orphaned_compiles += 1;
            self.stat_tier1_compiles += 1;

            if allow_tail_chain {
                let l1_idx = ((entry_pc >> 2) as usize) & L1_CACHE_MASK;
                self.l1[l1_idx].func = f1;
                self.l1[l1_idx].pc = entry_pc;
            }
            return f1;
        }

        if !force_compile {
            let c = page.hits[word_idx].saturating_add(1);
            page.hits[word_idx] = c;
            let threshold = if page.flush_count >= 16 {
                64
            } else {
                COMPILE_THRESHOLD
            };
            if c < threshold || tracking.tier0_compile_budget == 0 {
                return 0;
            }
            tracking.tier0_compile_budget -= 1;
        }

        // First compile: always compile with Tier-0 (`opt_level=none` / fastalloc) so cold
        // blocks avoid synchronous `regalloc2::ion` + `EgraphPass` frame hitches in both local
        // play and rollback/netplay, while remaining 100% bit-identical to Tier-1. Hot blocks
        // promote to Tier-1 (`opt_level=speed`) with a tight per-frame budget once hits >= 128.
        let (f, words_mask) = self.compiler_t0.compile_block(
            rdram,
            entry_pc,
            fr_mode,
            allow_tail_chain,
            self.count_per_op,
        );

        let page = self.pages[page_idx].as_mut().unwrap();
        if page.entries[word_idx] == 0 {
            page.compiled_count = page.compiled_count.saturating_add(1);
        }
        page.entries[word_idx] = f;
        page.compiled_mask[chunk] |= bit;
        page.hits[word_idx] = 1;
        for k in 0..16 {
            page.code_words[k] |= words_mask[k];
            tracking.code_words[page_idx][k] |= words_mask[k];
        }
        tracking.code_pages[page_idx >> 6] |= 1u64 << (page_idx & 63);
        tracking.code_page_flags[page_idx] = 1;
        page.words_hash = Self::hash_rdram_page_words(rdram, page_idx, &page.code_words);

        self.stat_compiles += 1;
        if self.stats_enabled && self.stat_compiles.is_multiple_of(500) {
            eprintln!(
                "[CPU-JIT] compiles={} tier1={} page_flushes={} false_dirty={} flush_alls={} reclaims={} last_pc={:#x}",
                self.stat_compiles,
                self.stat_tier1_compiles,
                self.stat_flushes,
                self.stat_false_dirty,
                self.stat_flush_alls,
                self.stat_reclaims,
                entry_pc
            );
        }
        f
    }
}

// ============================================================================
// Single-step interpreter helper (for cold blocks, ERET/SYSCALL/CACHE, non-KSEG0)
// ============================================================================

#[inline(never)]
fn step_cpu_interpreter_one(device: &mut device::Device) {
    device.cpu.gpr[0] = 0;
    let (cached, err);
    (device.cpu.pc_phys, cached, err) =
        device::memory::translate_address(device, device.cpu.pc, device::memory::AccessType::Read);
    if err {
        return;
    }

    let opcode = if cached.is_some()
        && (device.cpu.pc & 0xFFFF_FFFF_FF00_0000) == 0xFFFF_FFFF_8000_0000
        && (device.cpu.pc_phys as usize) + 4 <= device.rdram.mem.len()
    {
        read_rdram_word(&device.rdram.mem, device.cpu.pc_phys)
    } else {
        device.memory.memory_map_read[(device.cpu.pc_phys >> 16) as usize](
            device,
            device.cpu.pc_phys,
            device::memory::AccessSize::Word,
        )
    };

    let mem_op = is_memory_opcode(opcode);
    let mem_virt = if mem_op && (opcode >> 26) != 47 {
        let rs = ((opcode >> 21) & 0x1F) as usize;
        let imm = opcode as u16 as i16 as i64 as u64;
        device.cpu.gpr[rs].wrapping_add(imm)
    } else {
        0
    };

    device::cpu::decode_opcode(device, opcode)(device, opcode);

    // Keep RDRAM coherent if this interpreter instruction touched DCache
    if mem_op {
        if (opcode >> 26) == 47 {
            // Only Store-Tag (0x09) and Create-Dirty-Exclusive (0x0D) can mark a DCache line valid
            if matches!((opcode >> 16) & 0x1F, 0x09 | 0x0D) {
                flush_and_invalidate_dcache(device);
            }
        } else {
            flush_dcache_line_at(device, mem_virt);
            flush_dcache_line_at(device, mem_virt.wrapping_add(4));
        }
    }

    match device.cpu.branch_state.state {
        device::cpu::State::Step => device.cpu.pc += 4,
        device::cpu::State::Take => {
            device.cpu.pc += 4;
            device.cpu.branch_state.state = device::cpu::State::DelaySlotTaken;
        }
        device::cpu::State::NotTaken => {
            device.cpu.pc += 4;
            device.cpu.branch_state.state = device::cpu::State::DelaySlotNotTaken;
        }
        device::cpu::State::DelaySlotTaken => {
            device.cpu.pc = device.cpu.branch_state.pc;
            device.cpu.branch_state.state = device::cpu::State::Step;
        }
        device::cpu::State::DelaySlotNotTaken => {
            device.cpu.pc += 4;
            device.cpu.branch_state.state = device::cpu::State::Step;
        }
        device::cpu::State::Discard => {
            device.cpu.pc += 8;
            device.cpu.branch_state.state = device::cpu::State::Step;
        }
        device::cpu::State::Exception => {
            device.cpu.branch_state.state = device::cpu::State::Step;
        }
        device::cpu::State::TakeAddressError => {
            device.cpu.pc += 4;
            device.cpu.branch_state.state = device::cpu::State::DelaySlotAddressError;
        }
        device::cpu::State::DelaySlotAddressError => {
            device.cpu.pc = device.cpu.branch_state.pc;
            device.cpu.branch_state.state = device::cpu::State::Step;
            device::exceptions::address_error_exception(device, device.cpu.pc);
        }
    }
    device::cop0::add_cycles(device, 1);

    if device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] > device.cpu.next_event_count {
        device::events::trigger_event(device);
    }
}

/// Execute one non-branch instruction inside a cold KSEG0 basic block with exact JIT cycle,
/// direct-RDRAM, and helper-exit semantics so cold interpretation is 100% bit- and cycle-identical
/// to Cranelift Tier-0/Tier-1 compiled code (zero rollback or netplay divergence).
/// Returns `true` iff `ctx` was populated with an early block exit (`EXIT_*`).
#[allow(clippy::too_many_arguments)]
fn exec_cold_jit_op(
    device: &mut device::Device,
    ctx: &mut CpuJitCtx,
    op: u32,
    instr_pc: u64,
    ds_tag: u8,
    ds_target: u64,
    after_pc: Option<u64>,
    step_cycles: u64,
) -> bool {
    if op == 0 {
        return false;
    }

    let major = op >> 26;
    let rs = ((op >> 21) & 0x1F) as usize;
    let rt = ((op >> 16) & 0x1F) as usize;
    let rd = ((op >> 11) & 0x1F) as usize;

    // Aligned KSEG0 loads & stores: match `emit_fast_load` / `emit_fast_store` directly
    // (direct RDRAM access, zero DCache cycles, inline `rdram_dirty` + SMC check).
    let mem_kind: Option<(u8, u64, bool)> = match major {
        32 => Some((MEM_LB, 0, false)),
        36 => Some((MEM_LBU, 0, false)),
        33 => Some((MEM_LH, 1, false)),
        37 => Some((MEM_LHU, 1, false)),
        35 => Some((MEM_LW, 3, false)),
        39 => Some((MEM_LWU, 3, false)),
        55 => Some((MEM_LD, 7, false)),
        49 => Some((MEM_LWC1, 3, true)),
        53 => Some((MEM_LDC1, 7, true)),
        40 => Some((MEM_SB, 0, false)),
        41 => Some((MEM_SH, 1, false)),
        43 => Some((MEM_SW, 3, false)),
        63 => Some((MEM_SD, 7, false)),
        57 => Some((MEM_SWC1, 3, true)),
        61 => Some((MEM_SDC1, 7, true)),
        _ => None,
    };

    if let Some((kind, align_mask, is_cop1)) = mem_kind {
        if is_cop1
            && (device.cpu.cop0.regs[device::cop0::COP0_STATUS_REG] & device::cop0::COP0_STATUS_CU1)
                == 0
        {
            ctx.pc = instr_pc;
            ctx.exit_reason = EXIT_INTERP_STEP;
            return true;
        }
        let imm = op as u16 as i16 as i64 as u64;
        let virt = device.cpu.gpr[rs].wrapping_add(imm);
        let rdram_len = device.rdram.mem.len() as u64;
        let range_mask = !(rdram_len - 1);
        if (virt & (range_mask | align_mask)) == 0xFFFF_FFFF_8000_0000 {
            let phys = (virt & (rdram_len - 1)) as usize;
            match kind {
                MEM_LB => {
                    if rt != 0 {
                        let b = device.rdram.mem[phys ^ (BYTE_XOR as usize)] as i8;
                        device.cpu.gpr[rt] = b as i64 as u64;
                    }
                    return false;
                }
                MEM_LBU => {
                    if rt != 0 {
                        device.cpu.gpr[rt] = device.rdram.mem[phys ^ (BYTE_XOR as usize)] as u64;
                    }
                    return false;
                }
                MEM_LH => {
                    if rt != 0 {
                        let off = phys ^ (HALF_XOR as usize);
                        let h =
                            i16::from_ne_bytes(device.rdram.mem[off..off + 2].try_into().unwrap());
                        device.cpu.gpr[rt] = h as i64 as u64;
                    }
                    return false;
                }
                MEM_LHU => {
                    if rt != 0 {
                        let off = phys ^ (HALF_XOR as usize);
                        let h =
                            u16::from_ne_bytes(device.rdram.mem[off..off + 2].try_into().unwrap());
                        device.cpu.gpr[rt] = h as u64;
                    }
                    return false;
                }
                MEM_LW => {
                    if rt != 0 {
                        let w = i32::from_ne_bytes(
                            device.rdram.mem[phys..phys + 4].try_into().unwrap(),
                        );
                        device.cpu.gpr[rt] = w as i64 as u64;
                    }
                    return false;
                }
                MEM_LWU => {
                    if rt != 0 {
                        let w = u32::from_ne_bytes(
                            device.rdram.mem[phys..phys + 4].try_into().unwrap(),
                        );
                        device.cpu.gpr[rt] = w as u64;
                    }
                    return false;
                }
                MEM_LD => {
                    if rt != 0 {
                        let hi = u32::from_ne_bytes(
                            device.rdram.mem[phys..phys + 4].try_into().unwrap(),
                        ) as u64;
                        let lo = u32::from_ne_bytes(
                            device.rdram.mem[phys + 4..phys + 8].try_into().unwrap(),
                        ) as u64;
                        device.cpu.gpr[rt] = (hi << 32) | lo;
                    }
                    return false;
                }
                MEM_LWC1 => {
                    let w =
                        u32::from_ne_bytes(device.rdram.mem[phys..phys + 4].try_into().unwrap());
                    device::cop1::set_fpr_word(device, rt as u32, w);
                    return false;
                }
                MEM_LDC1 => {
                    let hi =
                        u32::from_ne_bytes(device.rdram.mem[phys..phys + 4].try_into().unwrap())
                            as u64;
                    let lo = u32::from_ne_bytes(
                        device.rdram.mem[phys + 4..phys + 8].try_into().unwrap(),
                    ) as u64;
                    device::cop1::set_fpr_dword(device, rt as u32, (hi << 32) | lo);
                    return false;
                }
                MEM_SB | MEM_SH | MEM_SW | MEM_SD | MEM_SWC1 | MEM_SDC1 => {
                    let page_idx = phys >> 12;
                    if device.jit.cpu_tracking.code_page_flags[page_idx] == 0 {
                        device.jit.cpu_tracking.rdram_dirty[page_idx] = 1;
                        match kind {
                            MEM_SB => {
                                device.rdram.mem[phys ^ (BYTE_XOR as usize)] =
                                    device.cpu.gpr[rt] as u8;
                            }
                            MEM_SH => {
                                let off = phys ^ (HALF_XOR as usize);
                                device.rdram.mem[off..off + 2]
                                    .copy_from_slice(&(device.cpu.gpr[rt] as u16).to_ne_bytes());
                            }
                            MEM_SW => {
                                device.rdram.mem[phys..phys + 4]
                                    .copy_from_slice(&(device.cpu.gpr[rt] as u32).to_ne_bytes());
                            }
                            MEM_SWC1 => {
                                let w = device::cop1::get_fpr_word(device, rt as u32);
                                device.rdram.mem[phys..phys + 4].copy_from_slice(&w.to_ne_bytes());
                            }
                            MEM_SD | MEM_SDC1 => {
                                let v = if kind == MEM_SDC1 {
                                    device::cop1::get_fpr_dword(device, rt as u32)
                                } else {
                                    device.cpu.gpr[rt]
                                };
                                device.rdram.mem[phys..phys + 4]
                                    .copy_from_slice(&((v >> 32) as u32).to_ne_bytes());
                                device.rdram.mem[phys + 4..phys + 8]
                                    .copy_from_slice(&(v as u32).to_ne_bytes());
                            }
                            _ => unreachable!(),
                        }
                        return false;
                    }
                }
                _ => unreachable!(),
            }
        }

        // Slow path: non-KSEG0 / unaligned / OOB / SMC-flagged code page
        let meta = (kind as u32) | ((ds_tag as u32) << 8);
        let exited = cpu_helper_mem_slow(
            device as *mut device::Device,
            ctx as *mut CpuJitCtx,
            op,
            meta,
            instr_pc,
            ds_target,
            after_pc.unwrap_or(0),
        );
        return exited != 0;
    }

    match major {
        // COP0 (MFC0 / MTC0)
        16 => match rs {
            0 => {
                if rt != 0 {
                    if rd == device::cop0::COP0_COUNT_REG {
                        device.cpu.gpr[rt] = ((ctx.cycles >> 1) as u32 as i32) as i64 as u64;
                        return false;
                    } else if rd != 1 && !matches!(rd, 7 | 21 | 22 | 23 | 24 | 25 | 31) {
                        device.cpu.gpr[rt] = (device.cpu.cop0.regs[rd] as i32) as i64 as u64;
                        return false;
                    }
                } else {
                    return false;
                }
            }
            4 if rd == device::cop0::COP0_STATUS_REG => {
                let val = device.cpu.gpr[rt];
                let old_status = device.cpu.cop0.regs[device::cop0::COP0_STATUS_REG];
                let new_status =
                    (old_status & !COP0_STATUS_WRITE_MASK) | (val & COP0_STATUS_WRITE_MASK);
                let fpu_same = ((old_status ^ new_status)
                    & (device::cop0::COP0_STATUS_CU1 | device::cop0::COP0_STATUS_FR))
                    == 0;
                let ie_bits = new_status
                    & (device::cop0::COP0_STATUS_IE
                        | device::cop0::COP0_STATUS_EXL
                        | device::cop0::COP0_STATUS_ERL);
                let ie_blocked = ie_bits != device::cop0::COP0_STATUS_IE;
                let no_mi = (device.mi.regs[device::mi::MI_INTR_REG]
                    & device.mi.regs[device::mi::MI_INTR_MASK_REG])
                    == 0;
                let no_ip = (new_status
                    & device.cpu.cop0.regs[device::cop0::COP0_CAUSE_REG]
                    & device::cop0::COP0_CAUSE_IP_MASK)
                    == 0;
                if fpu_same && (ie_blocked || (no_mi && no_ip)) {
                    device.cpu.cop0.reg_latch = val;
                    device.cpu.cop0.regs[device::cop0::COP0_STATUS_REG] = new_status;
                    return false;
                }
                let exited = cpu_helper_mtc0(
                    device as *mut device::Device,
                    ctx as *mut CpuJitCtx,
                    op,
                    instr_pc,
                    after_pc.unwrap_or(instr_pc.wrapping_add(4)),
                );
                return exited != 0;
            }
            _ => {}
        },
        // COP1
        17 => {
            if (device.cpu.cop0.regs[device::cop0::COP0_STATUS_REG] & device::cop0::COP0_STATUS_CU1)
                == 0
            {
                ctx.pc = instr_pc;
                ctx.exit_reason = EXIT_INTERP_STEP;
                return true;
            }
            if op_is_pure_inline(op) {
                device::cpu::decode_opcode(device, op)(device, op);
                device.cpu.gpr[0] = 0;
                return false;
            }
        }
        // CACHE (DCache ops on KSEG0/KSEG1 are guaranteed no-ops in direct-RDRAM mode)
        47 => {
            let imm = op as u16 as i16 as i64 as u64;
            let virt = device.cpu.gpr[rs].wrapping_add(imm);
            if (virt & 0xFFFF_FFFF_C000_0000) == 0xFFFF_FFFF_8000_0000 {
                return false;
            }
            ctx.pc = instr_pc;
            ctx.exit_reason = EXIT_INTERP_STEP;
            return true;
        }
        // MULT / MULTU / DIV / DIVU / DMULT / DMULTU / DDIV / DDIVU: exact VR4300 hi/lo, 0 extra cycles
        0 if matches!(op & 0x3F, 24..=31) => {
            let saved_count = device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG];
            device::cpu::decode_opcode(device, op)(device, op);
            device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] = saved_count;
            return false;
        }
        _ if op_is_pure_inline(op) => {
            device::cpu::decode_opcode(device, op)(device, op);
            device.cpu.gpr[0] = 0;
            return false;
        }
        _ => {}
    }

    // Fallback helper (exact match to `emit_exec_helper`: ADDI/ADD/SUB overflow, LWL/LWR/SWL/SWR, etc.)
    let status = cpu_helper_exec_op(
        device as *mut device::Device,
        ctx as *mut CpuJitCtx,
        op,
        instr_pc,
        ds_tag,
        ds_target,
    );
    if status == 1 {
        return true;
    }
    if status != 0 {
        ctx.cycles = ctx.cycles.wrapping_add(step_cycles);
        ctx.pc = after_pc.unwrap_or(ds_target);
        ctx.exit_reason = if ctx.cycles > ctx.next_event {
            EXIT_EVENT
        } else {
            EXIT_CONTINUE
        };
        return true;
    }
    false
}

/// Execute one cold KSEG0 basic block with exact JIT block-boundary and cycle semantics.
#[inline(never)]
fn step_cpu_cold_block(device: &mut device::Device, ctx: &mut CpuJitCtx, count_per_op: u32) {
    let step_cycles = count_per_op as u64;
    let mut pc = ctx.pc;
    let page_base = pc & !0xFFF;
    let mut insn_count = 0usize;
    ctx.exit_reason = EXIT_CONTINUE;
    device.cpu.gpr[0] = 0;

    loop {
        if (pc & !0xFFF) != page_base || insn_count >= MAX_BLOCK_INSNS {
            ctx.pc = pc;
            ctx.exit_reason = EXIT_CONTINUE;
            return;
        }

        let op = read_rdram_word(&device.rdram.mem, pc & 0x1FFF_FFFF);
        if is_block_exit_to_interp(op) {
            ctx.pc = pc;
            ctx.exit_reason = EXIT_INTERP_STEP;
            return;
        }

        if is_branch_or_jump(op) {
            let ds_pc = pc.wrapping_add(4);
            if (ds_pc & !0xFFF) != page_base {
                ctx.pc = pc;
                ctx.exit_reason = EXIT_INTERP_STEP;
                return;
            }
            let ds_op = read_rdram_word(&device.rdram.mem, ds_pc & 0x1FFF_FFFF);
            if is_unsafe_delay_slot(ds_op) {
                ctx.pc = pc;
                ctx.exit_reason = EXIT_INTERP_STEP;
                return;
            }

            let major = op >> 26;
            if major == 17
                && (device.cpu.cop0.regs[device::cop0::COP0_STATUS_REG]
                    & device::cop0::COP0_STATUS_CU1)
                    == 0
            {
                ctx.pc = pc;
                ctx.exit_reason = EXIT_INTERP_STEP;
                return;
            }

            let rs = ((op >> 21) & 0x1F) as usize;
            let rt = ((op >> 16) & 0x1F) as usize;
            let rd = ((op >> 11) & 0x1F) as usize;
            let fall_pc = pc.wrapping_add(8);

            let is_idle = ds_op == 0
                && match major {
                    2 | 3 => branch_target_u64(pc, op) == Some(pc),
                    1 | 4 | 5 | 6 | 7 | 20 | 21 | 22 | 23 | 17 => (op as u16 as i16) == -1,
                    _ => false,
                };

            let (taken, target, link_reg, is_indirect) = match major {
                0 => match op & 0x3F {
                    8 => (true, device.cpu.gpr[rs], None, true),
                    9 => (
                        true,
                        device.cpu.gpr[rs],
                        if rd != 0 { Some(rd) } else { None },
                        true,
                    ),
                    _ => unreachable!(),
                },
                2 => (true, branch_target_u64(pc, op).unwrap(), None, false),
                3 => (true, branch_target_u64(pc, op).unwrap(), Some(31), false),
                1 => {
                    let a = device.cpu.gpr[rs] as i64;
                    let cond = match rt {
                        0 | 2 | 16 | 18 => a < 0,
                        1 | 3 | 17 | 19 => a >= 0,
                        _ => unreachable!(),
                    };
                    let link = if matches!(rt, 16..=19) {
                        Some(31)
                    } else {
                        None
                    };
                    (cond, branch_target_u64(pc, op).unwrap(), link, false)
                }
                4 | 20 => (
                    rs == rt || device.cpu.gpr[rs] == device.cpu.gpr[rt],
                    branch_target_u64(pc, op).unwrap(),
                    None,
                    false,
                ),
                5 | 21 => (
                    device.cpu.gpr[rs] != device.cpu.gpr[rt],
                    branch_target_u64(pc, op).unwrap(),
                    None,
                    false,
                ),
                6 | 22 => (
                    (device.cpu.gpr[rs] as i64) <= 0,
                    branch_target_u64(pc, op).unwrap(),
                    None,
                    false,
                ),
                7 | 23 => (
                    (device.cpu.gpr[rs] as i64) > 0,
                    branch_target_u64(pc, op).unwrap(),
                    None,
                    false,
                ),
                17 => {
                    let cmp = (device.cpu.cop1.fcr31 & device::cop1::FCR31_CMP_BIT) != 0;
                    let cond = if (rt & 1) != 0 { cmp } else { !cmp };
                    (cond, branch_target_u64(pc, op).unwrap(), None, false)
                }
                _ => unreachable!(),
            };

            if is_indirect && (target & 3) != 0 {
                ctx.pc = pc;
                ctx.exit_reason = EXIT_INTERP_STEP;
                return;
            }

            if let Some(lr) = link_reg {
                device.cpu.gpr[lr] = fall_pc;
            }
            ctx.cycles = ctx.cycles.wrapping_add(step_cycles);

            if is_branch_likely(op) && !taken {
                ctx.pc = fall_pc;
                ctx.exit_reason = EXIT_CONTINUE;
                return;
            }

            if !is_branch_likely(op) && is_idle && taken {
                ctx.cycles = ctx.next_event.wrapping_add(1);
                ctx.pc = target;
                ctx.exit_reason = EXIT_EVENT;
                return;
            }

            let (ds_tag, ds_after) = if taken {
                (DS_TAKEN, if is_indirect { None } else { Some(target) })
            } else {
                (DS_NOT_TAKEN, Some(fall_pc))
            };
            if exec_cold_jit_op(
                device,
                ctx,
                ds_op,
                ds_pc,
                ds_tag,
                target,
                ds_after,
                step_cycles,
            ) {
                return;
            }
            ctx.cycles = ctx.cycles.wrapping_add(step_cycles);
            ctx.pc = if taken { target } else { fall_pc };
            ctx.exit_reason = EXIT_CONTINUE;
            return;
        }

        let next_pc = pc.wrapping_add(4);
        if exec_cold_jit_op(device, ctx, op, pc, DS_NONE, 0, Some(next_pc), step_cycles) {
            return;
        }
        ctx.cycles = ctx.cycles.wrapping_add(step_cycles);
        insn_count += 1;
        pc = next_pc;
    }
}

// ============================================================================
// Main CPU JIT execution loop & differential verifier
// ============================================================================

pub fn run(device: &mut device::Device) {
    if device.jit.verify_cpu {
        verify::run_verified(device);
        return;
    }

    flush_and_invalidate_dcache(device);

    let mut jit = device
        .jit
        .cpu
        .take()
        .unwrap_or_else(|| Box::new(CpuJit::new(false)));

    device.cpu.running = true;

    let mut ctx = CpuJitCtx {
        cycles: device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG],
        next_event: device.cpu.next_event_count,
        pc: device.cpu.pc,
        exit_reason: EXIT_CONTINUE,
        had_external_io: 0,
        _pad: [0; 6],
    };

    let rdram_limit = device.rdram.mem.len() as u64;
    let rdram_ptr = device.rdram.mem.as_mut_ptr();
    let trampoline = jit.trampoline;
    let allow_tail = jit.allow_tail_chain;

    while device.cpu.running {
        let mut ran_block = false;
        if !device.jit.cpu_tracking.any_dirty
            && device.cpu.branch_state.state == device::cpu::State::Step
        {
            let pc = ctx.pc;
            let entry = jit.l1[((pc >> 2) as usize) & L1_CACHE_MASK];
            if entry.pc == pc {
                unsafe {
                    trampoline(
                        device as *mut device::Device,
                        &mut ctx as *mut CpuJitCtx,
                        rdram_ptr,
                        ctx.cycles,
                        ctx.next_event,
                        jit.l1.as_ptr(),
                        entry.func,
                    );
                }
                ran_block = true;
            }
        }

        if !ran_block {
            if device.jit.cpu_tracking.any_dirty {
                let was_verify_all = device.jit.cpu_tracking.verify_all;
                jit.flush_dirty(&device.rdram.mem, &mut device.jit.cpu_tracking);
                device.jit.cpu_tracking.any_dirty = false;
                if was_verify_all {
                    // Savestate/rollback loaded: sync its DCache lines into RDRAM immediately
                    flush_and_invalidate_dcache(device);
                }
            }

            let pc = ctx.pc;
            let phys = pc & 0x1FFF_FFFF;
            if (pc & 0xFFFF_FFFF_FF00_0000) != 0xFFFF_FFFF_8000_0000
                || (pc & 3) != 0
                || phys >= rdram_limit
                || device.cpu.branch_state.state != device::cpu::State::Step
            {
                device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] = ctx.cycles;
                device.cpu.pc = ctx.pc;
                step_cpu_interpreter_one(device);
                ctx.cycles = device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG];
                ctx.next_event = device.cpu.next_event_count;
                ctx.pc = device.cpu.pc;
                continue;
            }

            let fr_mode = (device.cpu.cop0.regs[device::cop0::COP0_STATUS_REG]
                & device::cop0::COP0_STATUS_FR)
                != 0;
            let allow_tier1_promote = !crate::rollback::is_resimulating(device);
            let func = jit.lookup_or_compile(
                &device.rdram.mem,
                &mut device.jit.cpu_tracking,
                pc,
                fr_mode,
                false,
                allow_tier1_promote,
                allow_tail,
            );
            if func == 0 {
                // Cold block (< COMPILE_THRESHOLD hits or per-frame Tier-0 budget reached):
                // interpret 1 basic block with exact JIT cycle/RDRAM semantics so rollback
                // and netplay stay 100% bit-identical without synchronous compile stalls.
                step_cpu_cold_block(device, &mut ctx, jit.count_per_op);
            } else {
                unsafe {
                    trampoline(
                        device as *mut device::Device,
                        &mut ctx as *mut CpuJitCtx,
                        rdram_ptr,
                        ctx.cycles,
                        ctx.next_event,
                        jit.l1.as_ptr(),
                        func,
                    );
                }
            }
        }

        if ctx.exit_reason == EXIT_COLD_BLOCK {
            // Compiled block's COP1 CU1/FR prologue guard failed: execute the block with exact
            // JIT cycle/RDRAM semantics (`step_cpu_cold_block`) so non-COP1 prefix ops do not
            // incur interpreter DCache cycles before reaching the COP1 op.
            step_cpu_cold_block(device, &mut ctx, jit.count_per_op);
        }

        match ctx.exit_reason {
            EXIT_CONTINUE => {
                if ctx.cycles > ctx.next_event {
                    device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] = ctx.cycles;
                    device.cpu.pc = ctx.pc;
                    device::events::trigger_event(device);
                    ctx.cycles = device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG];
                    ctx.next_event = device.cpu.next_event_count;
                    ctx.pc = device.cpu.pc;
                }
            }
            EXIT_EVENT => {
                device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] = ctx.cycles;
                device.cpu.pc = ctx.pc;
                if device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] > device.cpu.next_event_count
                {
                    device::events::trigger_event(device);
                }
                ctx.cycles = device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG];
                ctx.next_event = device.cpu.next_event_count;
                ctx.pc = device.cpu.pc;
            }
            EXIT_INTERP_STEP => {
                device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] = ctx.cycles;
                device.cpu.pc = ctx.pc;
                step_cpu_interpreter_one(device);
                while device.cpu.running
                    && device.cpu.branch_state.state != device::cpu::State::Step
                {
                    step_cpu_interpreter_one(device);
                }
                ctx.cycles = device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG];
                ctx.next_event = device.cpu.next_event_count;
                ctx.pc = device.cpu.pc;
            }
            EXIT_EXCEPTION => {
                device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] = ctx.cycles;
                device.cpu.pc = ctx.pc;
                if device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] > device.cpu.next_event_count
                {
                    device::events::trigger_event(device);
                }
                ctx.cycles = device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG];
                ctx.next_event = device.cpu.next_event_count;
                ctx.pc = device.cpu.pc;
            }
            _ => unreachable!(),
        }
    }

    device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] = ctx.cycles;
    device.cpu.pc = ctx.pc;
    device.jit.cpu = Some(jit);
}
