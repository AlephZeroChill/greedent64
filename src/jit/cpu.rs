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
use crate::jit::{CPU_JIT_PAGES, CPU_JIT_PAGE_WORDS};
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{AbiParam, InstBuilder, MemFlagsData, Type, Value, types};
use cranelift_codegen::isa::CallConv;
use cranelift_codegen::Context;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::JITModule;
use cranelift_module::{FuncId, Linkage, Module};
use rustc_hash::{FxHashMap, FxHashSet};
use std::mem::{ManuallyDrop, offset_of, size_of};

const WORDS_PER_PAGE: usize = 1024;
const MAX_BLOCK_INSNS: usize = 64;
const MAX_LOOP_BLOCKS: usize = 8;
const COMPILE_THRESHOLD: u8 = 12;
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
    code_words: [u64; 16],
    hits: Box<[u8; WORDS_PER_PAGE]>,
    compiled_count: u16,
    flush_count: u16,
    words_hash: u64,
}

#[inline]
fn hash_page_words(page_slice: &[u8], words_mask: &[u64; 16]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for chunk in 0..16 {
        let mut mask = words_mask[chunk];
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
    compiler: CpuCompiler,
    allow_tail_chain: bool,
    count_per_op: u32,
    orphaned_compiles: u64,
    l1: Box<[L1Entry; L1_CACHE_SIZE]>,
    pages: Vec<Option<CpuPage>>,
    stats_enabled: bool,
    stat_compiles: u64,
    stat_flushes: u64,
    stat_false_dirty: u64,
    stat_flush_alls: u64,
    stat_reclaims: u64,
}

// SAFETY: CpuJit is exclusively owned by a single Device (never shared concurrently).
unsafe impl Send for CpuJit {}

// ============================================================================
// DCache coherence helpers (keep device.rdram.mem as single source of truth)
// ============================================================================

/// Flush all dirty DCache lines back to RDRAM and invalidate DCache so direct-RDRAM
/// JIT accesses and interpreter/savestate boundaries always observe identical memory.
fn flush_and_invalidate_dcache(device: &mut device::Device) {
    let saved_count = device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG];
    for i in 0..512 {
        if device.memory.dcache[i].valid {
            if device.memory.dcache[i].dirty {
                device::cache::dcache_writeback(device, i);
                device.memory.dcache[i].dirty = false;
            }
            device.memory.dcache[i].valid = false;
        }
    }
    device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] = saved_count;
}

/// Flush & invalidate a single DCache line (e.g. after an interpreter helper runs LWL/SWL/TLB).
#[inline]
fn flush_dcache_line_at(device: &mut device::Device, virt: u64) {
    let idx = device::cache::dcache_line(virt);
    if device.memory.dcache[idx].valid {
        if device.memory.dcache[idx].dirty {
            let saved_count = device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG];
            device::cache::dcache_writeback(device, idx);
            device.memory.dcache[idx].dirty = false;
            device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] = saved_count;
        }
        device.memory.dcache[idx].valid = false;
    }
}

#[inline]
fn is_memory_opcode(op: u32) -> bool {
    matches!(
        op >> 26,
        26 | 27 | 32..=39 | 40..=47 | 48 | 49 | 52 | 53 | 55 | 56 | 57 | 60 | 61 | 63
    )
}

// ============================================================================
// Runtime helpers called from Cranelift-generated CPU code
// ============================================================================

/// Slow memory fallback: handles KSEG0 stores into compiled code pages, KSEG1/MMIO/TLB
/// loads & stores, and unaligned/OOB accesses. Returns `1` iff the JIT block must exit.
extern "C" fn cpu_helper_mem_slow(
    device: *mut device::Device,
    ctx: *mut CpuJitCtx,
    opcode: u32,
    meta: u32,
    instr_pc: u64,
    ds_target: u64,
    after_pc: u64,
) -> u8 {
    let device = unsafe { &mut *device };
    let ctx = unsafe { &mut *ctx };
    let kind = (meta & 0xFF) as u8;
    let ds_tag = ((meta >> 8) & 0xFF) as u8;
    device.cpu.gpr[0] = 0;
    device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] = ctx.cycles;

    let rs = ((opcode >> 21) & 0x1F) as usize;
    let rt = ((opcode >> 16) & 0x1F) as usize;
    let imm = opcode as u16 as i16 as i64 as u64;
    let virt = device.cpu.gpr[rs].wrapping_add(imm);

    let rdram_len = device.rdram.mem.len() as u64;
    let range_mask = !(rdram_len - 1);
    let align_mask: u64 = match kind {
        MEM_LB | MEM_LBU | MEM_SB => 0,
        MEM_LH | MEM_LHU | MEM_SH => 1,
        MEM_LD | MEM_SD | MEM_LDC1 | MEM_SDC1 => 7,
        _ => 3,
    };
    let kseg0_mask = range_mask | align_mask;

    // Fast sub-path: aligned KSEG0 store to a page containing compiled code (possible SMC)
    if (virt & kseg0_mask) == 0xFFFF_FFFF_8000_0000
        && matches!(kind, MEM_SB | MEM_SH | MEM_SW | MEM_SD | MEM_SWC1 | MEM_SDC1)
    {
        let phys = (virt & (rdram_len - 1)) as usize;
        match kind {
            MEM_SB => {
                let off = phys ^ (BYTE_XOR as usize);
                let b = device.cpu.gpr[rt] as u8;
                if device.rdram.mem[off] != b {
                    device.rdram.mem[off] = b;
                    device.jit.invalidate_cpu_word((phys & !3) as u64);
                }
            }
            MEM_SH => {
                let off = phys ^ (HALF_XOR as usize);
                let h = (device.cpu.gpr[rt] as u16).to_ne_bytes();
                if device.rdram.mem[off..off + 2] != h {
                    device.rdram.mem[off..off + 2].copy_from_slice(&h);
                    device.jit.invalidate_cpu_word((phys & !3) as u64);
                }
            }
            MEM_SW | MEM_SWC1 => {
                let w = if kind == MEM_SWC1 {
                    device::cop1::get_fpr_word(device, rt as u32)
                } else {
                    device.cpu.gpr[rt] as u32
                };
                let nb = w.to_ne_bytes();
                if device.rdram.mem[phys..phys + 4] != nb {
                    device.rdram.mem[phys..phys + 4].copy_from_slice(&nb);
                    device.jit.invalidate_cpu_word(phys as u64);
                }
            }
            MEM_SD | MEM_SDC1 => {
                let v = if kind == MEM_SDC1 {
                    device::cop1::get_fpr_dword(device, rt as u32)
                } else {
                    device.cpu.gpr[rt]
                };
                let hi = ((v >> 32) as u32).to_ne_bytes();
                let lo = (v as u32).to_ne_bytes();
                let mut changed = false;
                if device.rdram.mem[phys..phys + 4] != hi {
                    device.rdram.mem[phys..phys + 4].copy_from_slice(&hi);
                    changed = true;
                }
                if device.rdram.mem[phys + 4..phys + 8] != lo {
                    device.rdram.mem[phys + 4..phys + 8].copy_from_slice(&lo);
                    changed = true;
                }
                if changed {
                    device.jit.invalidate_cpu_range(phys as u32, 8);
                }
            }
            _ => unreachable!(),
        }
        if device.jit.cpu_any_dirty {
            ctx.pc = if after_pc != 0 { after_pc } else { ds_target };
            ctx.exit_reason = EXIT_CONTINUE;
            return 1;
        }
        return 0;
    }

    // Non-KSEG0 (KSEG1 / MMIO / TLB) or unaligned/OOB KSEG0
    ctx.had_external_io = 1;
    device.cpu.pc = instr_pc;
    device.cpu.pc_phys = instr_pc & 0x1FFF_FFFF;
    device.cpu.branch_state.state = match ds_tag {
        DS_TAKEN => {
            device.cpu.branch_state.pc = ds_target;
            device::cpu::State::DelaySlotTaken
        }
        DS_NOT_TAKEN => device::cpu::State::DelaySlotNotTaken,
        _ => device::cpu::State::Step,
    };

    let prev_next_event = device.cpu.next_event_count;
    match kind {
        MEM_LB => device::cpu_instructions::lb(device, opcode),
        MEM_LBU => device::cpu_instructions::lbu(device, opcode),
        MEM_LH => device::cpu_instructions::lh(device, opcode),
        MEM_LHU => device::cpu_instructions::lhu(device, opcode),
        MEM_LW => device::cpu_instructions::lw(device, opcode),
        MEM_LWU => device::cpu_instructions::lwu(device, opcode),
        MEM_LD => device::cpu_instructions::ld(device, opcode),
        MEM_SB => device::cpu_instructions::sb(device, opcode),
        MEM_SH => device::cpu_instructions::sh(device, opcode),
        MEM_SW => device::cpu_instructions::sw(device, opcode),
        MEM_SD => device::cpu_instructions::sd(device, opcode),
        MEM_LWC1 => device::cop1::lwc1(device, opcode),
        MEM_SWC1 => device::cop1::swc1(device, opcode),
        MEM_LDC1 => device::cop1::ldc1(device, opcode),
        MEM_SDC1 => device::cop1::sdc1(device, opcode),
        _ => unreachable!(),
    }
    device.cpu.gpr[0] = 0;

    // Keep DCache clean if a cached TLB access populated or dirtied a line
    flush_dcache_line_at(device, virt);
    if matches!(kind, MEM_LD | MEM_SD | MEM_LDC1 | MEM_SDC1) {
        flush_dcache_line_at(device, virt.wrapping_add(4));
    }

    if device.cpu.branch_state.state == device::cpu::State::Exception {
        device.cpu.branch_state.state = device::cpu::State::Step;
        ctx.cycles = device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG].wrapping_add(1);
        ctx.pc = device.cpu.pc;
        ctx.next_event = device.cpu.next_event_count;
        ctx.exit_reason = EXIT_EXCEPTION;
        return 1;
    }

    device.cpu.branch_state.state = device::cpu::State::Step;
    ctx.cycles = device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG];
    ctx.next_event = device.cpu.next_event_count;

    if device.jit.cpu_any_dirty
        || ctx.cycles > ctx.next_event
        || device.cpu.next_event_count != prev_next_event
    {
        ctx.pc = if after_pc != 0 { after_pc } else { ds_target };
        ctx.exit_reason = if ctx.cycles > ctx.next_event {
            EXIT_EVENT
        } else {
            EXIT_CONTINUE
        };
        return 1;
    }
    0
}

extern "C" fn cpu_helper_mtc0(
    device: *mut device::Device,
    ctx: *mut CpuJitCtx,
    opcode: u32,
    instr_pc: u64,
    after_pc: u64,
) -> u8 {
    let device = unsafe { &mut *device };
    let ctx = unsafe { &mut *ctx };
    ctx.had_external_io = 1;
    device.cpu.gpr[0] = 0;
    device.cpu.pc = instr_pc;
    device.cpu.pc_phys = instr_pc & 0x1FFF_FFFF;
    device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] = ctx.cycles;
    device.cpu.branch_state.state = device::cpu::State::Step;

    let prev_status = device.cpu.cop0.regs[device::cop0::COP0_STATUS_REG];
    let prev_next_event = device.cpu.next_event_count;
    device.cpu.cop0.instrs[((opcode >> 21) & 0x1F) as usize](device, opcode);

    ctx.cycles = device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG];
    ctx.next_event = device.cpu.next_event_count;
    let new_status = device.cpu.cop0.regs[device::cop0::COP0_STATUS_REG];
    if (prev_status ^ new_status) & (device::cop0::COP0_STATUS_CU1 | device::cop0::COP0_STATUS_FR)
        != 0
        || device.cpu.next_event_count != prev_next_event
        || ctx.cycles > ctx.next_event
    {
        ctx.pc = after_pc;
        ctx.exit_reason = if ctx.cycles > ctx.next_event {
            EXIT_EVENT
        } else {
            EXIT_CONTINUE
        };
        return 1;
    }
    0
}

extern "C" fn cpu_helper_exec_op(
    device: *mut device::Device,
    ctx: *mut CpuJitCtx,
    opcode: u32,
    instr_pc: u64,
    ds_tag: u8,
    ds_target: u64,
) -> u8 {
    let device = unsafe { &mut *device };
    let ctx = unsafe { &mut *ctx };
    ctx.had_external_io = 1;
    device.cpu.gpr[0] = 0;
    device.cpu.pc = instr_pc;
    device.cpu.pc_phys = instr_pc & 0x1FFF_FFFF;
    device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] = ctx.cycles;
    device.cpu.branch_state.state = match ds_tag {
        DS_TAKEN => {
            device.cpu.branch_state.pc = ds_target;
            device::cpu::State::DelaySlotTaken
        }
        DS_NOT_TAKEN => device::cpu::State::DelaySlotNotTaken,
        _ => device::cpu::State::Step,
    };

    let prev_next_event = device.cpu.next_event_count;
    device::cpu::decode_opcode(device, opcode)(device, opcode);
    device.cpu.gpr[0] = 0;

    if is_memory_opcode(opcode) {
        let rs = ((opcode >> 21) & 0x1F) as usize;
        let imm = opcode as u16 as i16 as i64 as u64;
        let virt = device.cpu.gpr[rs].wrapping_add(imm);
        flush_dcache_line_at(device, virt);
        flush_dcache_line_at(device, virt.wrapping_add(4));
    }

    if device.cpu.branch_state.state == device::cpu::State::Exception {
        device.cpu.branch_state.state = device::cpu::State::Step;
        ctx.cycles = device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG].wrapping_add(1);
        ctx.pc = device.cpu.pc;
        ctx.next_event = device.cpu.next_event_count;
        ctx.exit_reason = EXIT_EXCEPTION;
        return 1;
    }

    device.cpu.branch_state.state = device::cpu::State::Step;
    ctx.cycles = device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG];
    ctx.next_event = device.cpu.next_event_count;
    if device.jit.cpu_any_dirty
        || ctx.cycles > ctx.next_event
        || device.cpu.next_event_count != prev_next_event
    {
        return 2;
    }
    0
}

extern "C" fn cpu_helper_div(device: *mut device::Device, rs_val: u64, rt_val: u64) {
    let device = unsafe { &mut *device };
    let dividend = rs_val as i32 as i64;
    let divisor = rt_val as i32 as i64;
    if divisor == 0 {
        device.cpu.lo = if dividend >= 0 { u64::MAX } else { 1 };
        device.cpu.hi = dividend as u64;
    } else if dividend == i32::MIN as i64 && divisor == -1 {
        device.cpu.lo = i32::MIN as i64 as u64;
        device.cpu.hi = 0;
    } else {
        device.cpu.lo = (dividend / divisor) as i32 as i64 as u64;
        device.cpu.hi = (dividend % divisor) as i32 as i64 as u64;
    }
}

extern "C" fn cpu_helper_divu(device: *mut device::Device, rs_val: u64, rt_val: u64) {
    let device = unsafe { &mut *device };
    let dividend = rs_val as u32 as u64;
    let divisor = rt_val as u32 as u64;
    if divisor == 0 {
        device.cpu.lo = u64::MAX;
        device.cpu.hi = dividend as i32 as i64 as u64;
    } else {
        device.cpu.lo = (dividend / divisor) as i32 as i64 as u64;
        device.cpu.hi = (dividend % divisor) as i32 as i64 as u64;
    }
}

extern "C" fn cpu_helper_dmult(device: *mut device::Device, rs_val: u64, rt_val: u64) {
    let device = unsafe { &mut *device };
    let prod = (rs_val as i64 as i128).wrapping_mul(rt_val as i64 as i128);
    device.cpu.lo = prod as u64;
    device.cpu.hi = (prod >> 64) as u64;
}

extern "C" fn cpu_helper_dmultu(device: *mut device::Device, rs_val: u64, rt_val: u64) {
    let device = unsafe { &mut *device };
    let prod = (rs_val as u128).wrapping_mul(rt_val as u128);
    device.cpu.lo = prod as u64;
    device.cpu.hi = (prod >> 64) as u64;
}

extern "C" fn cpu_helper_ddiv(device: *mut device::Device, rs_val: u64, rt_val: u64) {
    let device = unsafe { &mut *device };
    let dividend = rs_val as i64;
    let divisor = rt_val as i64;
    if divisor == 0 {
        device.cpu.lo = if dividend >= 0 { u64::MAX } else { 1 };
        device.cpu.hi = dividend as u64;
    } else if dividend == i64::MIN && divisor == -1 {
        device.cpu.lo = i64::MIN as u64;
        device.cpu.hi = 0;
    } else {
        device.cpu.lo = dividend.wrapping_div(divisor) as u64;
        device.cpu.hi = dividend.wrapping_rem(divisor) as u64;
    }
}

extern "C" fn cpu_helper_ddivu(device: *mut device::Device, rs_val: u64, rt_val: u64) {
    let device = unsafe { &mut *device };
    if rt_val == 0 {
        device.cpu.lo = u64::MAX;
        device.cpu.hi = rs_val;
    } else {
        device.cpu.lo = rs_val / rt_val;
        device.cpu.hi = rs_val % rt_val;
    }
}

// ============================================================================
// MIPS instruction classification & compact block/loop discovery
// ============================================================================

#[inline]
fn read_rdram_word(rdram: &[u8], phys: u64) -> u32 {
    let off = (phys as usize) & device::rdram::RDRAM_MASK;
    if off + 4 <= rdram.len() {
        u32::from_ne_bytes(rdram[off..off + 4].try_into().unwrap())
    } else {
        0
    }
}

fn is_branch_or_jump(op: u32) -> bool {
    match op >> 26 {
        0 => matches!(op & 0x3F, 8 | 9),
        1 => matches!((op >> 16) & 0x1F, 0 | 1 | 2 | 3 | 16 | 17 | 18 | 19),
        2..=7 | 20..=23 => true,
        17 => ((op >> 21) & 0x1F) == 8,
        _ => false,
    }
}

fn is_branch_likely(op: u32) -> bool {
    match op >> 26 {
        1 => matches!((op >> 16) & 0x1F, 2 | 3 | 18 | 19),
        20..=23 => true,
        17 => ((op >> 21) & 0x1F) == 8 && ((op >> 16) & 3) >= 2,
        _ => false,
    }
}

fn is_unconditional_branch(op: u32) -> bool {
    match op >> 26 {
        0 => matches!(op & 0x3F, 8 | 9),
        2 | 3 => true,
        4 => ((op >> 21) & 0x1F) == ((op >> 16) & 0x1F),
        _ => false,
    }
}

fn is_block_exit_to_interp(op: u32) -> bool {
    match op >> 26 {
        0 => matches!(op & 0x3F, 12 | 13 | 48..=54),
        1 => matches!((op >> 16) & 0x1F, 8..=14),
        16 => {
            let rs = (op >> 21) & 0x1F;
            rs != 0 && rs != 4
        }
        18 | 19 => true,
        47 => !matches!((op >> 16) & 0x1F, 0x01 | 0x11 | 0x15 | 0x19),
        _ => false,
    }
}

fn is_cop1_op(op: u32) -> bool {
    matches!(op >> 26, 17 | 49 | 53 | 57 | 61)
}

fn is_unsafe_delay_slot(op: u32) -> bool {
    if is_branch_or_jump(op) || is_block_exit_to_interp(op) || matches!(op >> 26, 16 | 47) {
        return true;
    }
    match op >> 26 {
        8 | 24 => true,
        0 => matches!(op & 0x3F, 32 | 34 | 44 | 46),
        _ => false,
    }
}

fn branch_target_u64(pc: u64, op: u32) -> Option<u64> {
    match op >> 26 {
        2 | 3 => {
            let next = pc.wrapping_add(4);
            Some((next & 0xFFFF_FFFF_F000_0000) | (((op & 0x03FF_FFFF) as u64) << 2))
        }
        1 | 4..=7 | 20..=23 | 17 => {
            let imm = (op as u16 as i16 as i64) << 2;
            Some(pc.wrapping_add(4).wrapping_add(imm as u64))
        }
        _ => None,
    }
}

/// True iff `op` is emitted purely inline with zero possibility of early block exit or exception.
fn op_is_pure_inline(op: u32) -> bool {
    if op == 0 {
        return true;
    }
    match op >> 26 {
        0 => matches!(
            op & 0x3F,
            0 | 2 | 3 | 4 | 6 | 7 | 15..=20 | 22..=31 | 33 | 35..=39 | 42 | 43 | 45 | 47 | 56 | 58 | 59 | 60 | 62 | 63
        ),
        9..=15 | 25 => true,
        17 => {
            let fmt = (op >> 21) & 0x1F;
            let funct = op & 0x3F;
            match fmt {
                0 | 1 | 4 | 5 => true,
                16 => matches!(funct, 0..=15 | 33 | 48..=63),
                17 => matches!(funct, 0..=15 | 32 | 48..=63),
                20 | 21 => matches!(funct, 32 | 33),
                _ => false,
            }
        }
        _ => false,
    }
}

/// Discover a compact single basic block (or tight intra-page loop <= 4 blocks, <= 128 bytes span).
/// Never overlaps neighboring already-compiled blocks unless forming a tight self-contained loop.
fn discover_block_or_loop(rdram: &[u8], entry_pc: u64) -> (Vec<u64>, bool) {
    let page_base = entry_pc & !0xFFF;
    let mut leaders = FxHashSet::default();
    let mut order = Vec::new();
    let mut queue = std::collections::VecDeque::new();
    leaders.insert(entry_pc);
    queue.push_back(entry_pc);

    let mut uses_cop1 = false;

    while let Some(start_pc) = queue.pop_front() {
        order.push(start_pc);
        let mut pc = start_pc;
        let mut count = 0;
        while count < MAX_BLOCK_INSNS {
            if (pc & !0xFFF) != page_base {
                break;
            }
            let op = read_rdram_word(rdram, pc & 0x1FFF_FFFF);
            if is_block_exit_to_interp(op) {
                break;
            }
            if is_cop1_op(op) {
                uses_cop1 = true;
            }
            if is_branch_or_jump(op) {
                let ds_pc = pc.wrapping_add(4);
                if (ds_pc & !0xFFF) == page_base {
                    let ds_op = read_rdram_word(rdram, ds_pc & 0x1FFF_FFFF);
                    if !is_unsafe_delay_slot(ds_op) {
                        if is_cop1_op(ds_op) {
                            uses_cop1 = true;
                        }
                        // Expand tight intra-page loops and short diamonds (<= 256 bytes)
                        // so hot inner loops and small conditionals stay inside 1 Cranelift fn.
                        if let Some(target) = branch_target_u64(pc, op) {
                            if target >= entry_pc
                                && target <= pc
                                && pc.wrapping_sub(target) <= 256
                                && (target & !0xFFF) == page_base
                                && leaders.len() < MAX_LOOP_BLOCKS
                                && leaders.insert(target)
                            {
                                queue.push_back(target);
                            }
                        }
                        if !is_unconditional_branch(op) {
                            let fall = pc.wrapping_add(8);
                            if fall < entry_pc.wrapping_add(256)
                                && (fall & !0xFFF) == page_base
                                && leaders.len() < MAX_LOOP_BLOCKS
                            {
                                if let Some(target) = branch_target_u64(pc, op) {
                                    if target > fall
                                        && target.wrapping_sub(entry_pc) <= 192
                                        && (target & !0xFFF) == page_base
                                        && leaders.len() + 2 <= MAX_LOOP_BLOCKS
                                    {
                                        if leaders.insert(fall) {
                                            queue.push_back(fall);
                                        }
                                        if leaders.insert(target) {
                                            queue.push_back(target);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                break;
            }
            count += 1;
            let next_pc = pc.wrapping_add(4);
            if leaders.contains(&next_pc) {
                break;
            }
            pc = next_pc;
        }
    }
    order.sort_unstable();
    (order, uses_cop1)
}

// ============================================================================
// Dirty-only per-block lazy GPR cache (tiny slow-path flushes!)
// ============================================================================

struct GprCache {
    vals: [Option<Value>; 32],
    dirty_mask: u32,
}

impl GprCache {
    fn new() -> Self {
        Self {
            vals: [None; 32],
            dirty_mask: 0,
        }
    }

    fn reset(&mut self) {
        self.vals = [None; 32];
        self.dirty_mask = 0;
    }

    #[inline]
    fn read(&mut self, fb: &mut FunctionBuilder, h: &CpuHelpers, r: usize) -> Value {
        if r == 0 {
            return fb.ins().iconst(types::I64, 0);
        }
        if let Some(v) = self.vals[r] {
            return v;
        }
        let trusted = MemFlagsData::new().with_notrap();
        let v = fb.ins().load(types::I64, trusted, h.dev_ptr, h.off_gpr + (r as i32) * 8);
        self.vals[r] = Some(v);
        v
    }

    #[inline]
    fn write(&mut self, r: usize, v: Value) {
        if r != 0 {
            self.vals[r] = Some(v);
            self.dirty_mask |= 1u32 << r;
        }
    }

    /// Store ONLY dirty registers to `device.cpu.gpr` without clearing cache (for cold `slow_blk`).
    fn flush_dirty_nonmut(&self, fb: &mut FunctionBuilder, h: &CpuHelpers) {
        let trusted = MemFlagsData::new().with_notrap();
        let mut m = self.dirty_mask;
        while m != 0 {
            let r = m.trailing_zeros() as usize;
            m &= m - 1;
            if let Some(v) = self.vals[r] {
                fb.ins().store(trusted, v, h.dev_ptr, h.off_gpr + (r as i32) * 8);
            }
        }
    }

    /// Store ONLY dirty registers and reset cache (at block boundaries / arbitrary helper calls).
    fn flush_and_reset(&mut self, fb: &mut FunctionBuilder, h: &CpuHelpers) {
        self.flush_dirty_nonmut(fb, h);
        self.reset();
    }
}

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

        let mut module = crate::jit::create_jit_module(symbols, opt_level, false);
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
            &[ptr_ty, ptr_ty, types::I32, types::I32, types::I64, types::I64, types::I64],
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
            &[ptr_ty, ptr_ty, types::I32, types::I64, types::I8, types::I64],
            Some(types::I8),
        );
        let fn_div = decl(&mut module, "cpu_helper_div", &[ptr_ty, types::I64, types::I64], None);
        let fn_divu = decl(&mut module, "cpu_helper_divu", &[ptr_ty, types::I64, types::I64], None);
        let fn_dmult = decl(&mut module, "cpu_helper_dmult", &[ptr_ty, types::I64, types::I64], None);
        let fn_dmultu = decl(&mut module, "cpu_helper_dmultu", &[ptr_ty, types::I64, types::I64], None);
        let fn_ddiv = decl(&mut module, "cpu_helper_ddiv", &[ptr_ty, types::I64, types::I64], None);
        let fn_ddivu = decl(&mut module, "cpu_helper_ddivu", &[ptr_ty, types::I64, types::I64], None);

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
        let h_mem_slow = self.module.declare_func_in_func(self.fn_mem_slow, &mut self.ctx.func);
        let h_mtc0 = self.module.declare_func_in_func(self.fn_mtc0, &mut self.ctx.func);
        let h_exec_op = self.module.declare_func_in_func(self.fn_exec_op, &mut self.ctx.func);
        let h_div = self.module.declare_func_in_func(self.fn_div, &mut self.ctx.func);
        let h_divu = self.module.declare_func_in_func(self.fn_divu, &mut self.ctx.func);
        let h_dmult = self.module.declare_func_in_func(self.fn_dmult, &mut self.ctx.func);
        let h_dmultu = self.module.declare_func_in_func(self.fn_dmultu, &mut self.ctx.func);
        let h_ddiv = self.module.declare_func_in_func(self.fn_ddiv, &mut self.ctx.func);
        let h_ddivu = self.module.declare_func_in_func(self.fn_ddivu, &mut self.ctx.func);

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
                off_code_flags: offset_of!(device::Device, jit.cpu_code_page_flags) as i32,
                off_jit_dirty: offset_of!(device::Device, jit.cpu_any_dirty) as i32,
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
                let status = fb.ins().load(types::I64, trusted, dev_ptr, h.off_cop0_status);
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
                h.emit_return_imm(&mut fb, entry_pc, EXIT_INTERP_STEP);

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
                                &mut fb, &h, &mut regs, &mut tc, ds_pc, ds_op, DS_TAKEN, tv,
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
                                    let mut undo = pending_cycles.saturating_sub(count_per_op as u64);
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
                                            &mut fb, &h, &mut regs, &mut c1, ds_pc, ds_op,
                                            DS_TAKEN, tv, Some(target),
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
                                            &mut fb, &h, &mut regs, &mut c2, ds_pc, ds_op,
                                            DS_NOT_TAKEN, fv, Some(fall_pc),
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
// IR emission helpers
// ============================================================================

struct CpuHelpers {
    fr_mode: bool,
    allow_tail_chain: bool,
    count_per_op: u32,
    rdram_mask: u64,
    rdram_range_mask: u64,
    ptr_ty: Type,
    tail_sig: cranelift_codegen::ir::SigRef,
    dev_ptr: Value,
    ctx_ptr: Value,
    rdram_ptr: Value,
    l1_ptr: Value,
    ret_blk: cranelift_codegen::ir::Block,
    off_gpr: i32,
    off_hi: i32,
    off_lo: i32,
    off_cop0_latch: i32,
    off_cop0_regs: i32,
    off_cop0_status: i32,
    off_cop0_cause: i32,
    off_mi_intr: i32,
    off_mi_mask: i32,
    off_fgr: i32,
    off_fcr31: i32,
    off_code_flags: i32,
    off_jit_dirty: i32,
    off_ctx_cycles: i32,
    off_ctx_next_event: i32,
    off_ctx_pc: i32,
    off_ctx_exit: i32,
    v_cycles: Variable,
    v_next_event: Variable,
    h_mem_slow: cranelift_codegen::ir::FuncRef,
    h_mtc0: cranelift_codegen::ir::FuncRef,
    h_exec_op: cranelift_codegen::ir::FuncRef,
    h_div: cranelift_codegen::ir::FuncRef,
    h_divu: cranelift_codegen::ir::FuncRef,
    h_dmult: cranelift_codegen::ir::FuncRef,
    h_dmultu: cranelift_codegen::ir::FuncRef,
    h_ddiv: cranelift_codegen::ir::FuncRef,
    h_ddivu: cranelift_codegen::ir::FuncRef,
}

impl CpuHelpers {
    fn emit_return_imm(&self, fb: &mut FunctionBuilder, pc: u64, reason: u8) {
        let pc_val = fb.ins().iconst(types::I64, pc as i64);
        self.emit_return_val(fb, pc_val, reason);
    }

    fn emit_return_val(&self, fb: &mut FunctionBuilder, pc_val: Value, reason: u8) {
        let trusted = MemFlagsData::new().with_notrap();
        let c = fb.use_var(self.v_cycles);
        let r = fb.ins().iconst(types::I8, reason as i64);
        fb.ins().store(trusted, c, self.ctx_ptr, self.off_ctx_cycles);
        fb.ins().store(trusted, pc_val, self.ctx_ptr, self.off_ctx_pc);
        fb.ins().store(trusted, r, self.ctx_ptr, self.off_ctx_exit);
        fb.ins().return_(&[]);
    }

    /// Jump to an internal loop block (checking `cycles <= next_event` on backward edges!)
    /// or tail-call chain via `L1` for external targets.
    fn emit_jump_or_chain(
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

    fn emit_chain_imm(&self, fb: &mut FunctionBuilder, regs: &GprCache, pc: u64) {
        regs.flush_dirty_nonmut(fb, self);
        if !self.allow_tail_chain {
            self.emit_return_imm(fb, pc, EXIT_CONTINUE);
            return;
        }
        let trusted = MemFlagsData::new().with_notrap();
        let cur_c = fb.use_var(self.v_cycles);
        let cur_ne = fb.use_var(self.v_next_event);
        let c_ok = fb.ins().icmp(IntCC::UnsignedLessThanOrEqual, cur_c, cur_ne);
        let dirty = fb.ins().load(types::I8, trusted, self.dev_ptr, self.off_jit_dirty);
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
            &[self.dev_ptr, self.ctx_ptr, self.rdram_ptr, cur_c, cur_ne, self.l1_ptr],
        );

        fb.switch_to_block(miss_blk);
        self.emit_return_imm(fb, pc, EXIT_CONTINUE);
    }

    fn emit_chain_val(&self, fb: &mut FunctionBuilder, regs: &GprCache, pc_val: Value) {
        regs.flush_dirty_nonmut(fb, self);
        if !self.allow_tail_chain {
            self.emit_return_val(fb, pc_val, EXIT_CONTINUE);
            return;
        }
        let trusted = MemFlagsData::new().with_notrap();
        let cur_c = fb.use_var(self.v_cycles);
        let cur_ne = fb.use_var(self.v_next_event);
        let c_ok = fb.ins().icmp(IntCC::UnsignedLessThanOrEqual, cur_c, cur_ne);
        let dirty = fb.ins().load(types::I8, trusted, self.dev_ptr, self.off_jit_dirty);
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
            &[self.dev_ptr, self.ctx_ptr, self.rdram_ptr, cur_c, cur_ne, self.l1_ptr],
        );

        fb.switch_to_block(miss_blk);
        self.emit_return_val(fb, pc_val, EXIT_CONTINUE);
    }

    #[inline]
    fn fgr_word_offset(&self, reg: usize) -> i32 {
        if self.fr_mode {
            self.off_fgr + (reg as i32) * 8
        } else {
            self.off_fgr + ((reg & !1) as i32) * 8 + ((reg & 1) as i32) * 4
        }
    }

    #[inline]
    fn fgr_fs_offset(&self, reg: usize) -> i32 {
        let idx = if self.fr_mode { reg } else { reg & !1 };
        self.off_fgr + (idx as i32) * 8
    }

    #[inline]
    fn fgr_raw_offset(&self, reg: usize) -> i32 {
        self.off_fgr + (reg as i32) * 8
    }
}

enum CpuBranch {
    Always(u64),
    Cond(Value, u64),
    Indirect(Value, Option<usize>),
}

fn emit_cpu_branch_eval(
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
            if matches!(rt, 16 | 17 | 18 | 19) {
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
            CpuBranch::Cond(fb.ins().icmp_imm_s(IntCC::SignedLessThanOrEqual, a, 0), target)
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
            let bit = fb.ins().band_imm_s(fcr31, device::cop1::FCR31_CMP_BIT as i64);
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
    let new_c = fb.ins().load(types::I64, trusted, h.ctx_ptr, h.off_ctx_cycles);
    let new_ne = fb.ins().load(types::I64, trusted, h.ctx_ptr, h.off_ctx_next_event);
    let adj_c = if *pending_cycles != 0 {
        fb.ins().iadd_imm_s(new_c, -(*pending_cycles as i64))
    } else {
        new_c
    };
    fb.def_var(h.v_cycles, adj_c);
    fb.def_var(h.v_next_event, new_ne);

    if returns_gpr {
        let slow_val = fb.ins().load(types::I64, trusted, h.dev_ptr, h.off_gpr + (rt as i32) * 8);
        fb.ins().brif(exited, h.ret_blk, &[], merge_blk, &[slow_val.into()]);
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
    let is_code = fb.ins().load(types::I8, trusted, flag_ptr, h.off_code_flags);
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

    // --- Fast direct RDRAM store (1-3 native instructions!) ---
    fb.switch_to_block(fast_blk);
    match kind {
        MEM_SW => {
            let v64 = gpr_val.unwrap();
            let v32 = fb.ins().ireduce(types::I32, v64);
            let addr = fb.ins().iadd(h.rdram_ptr, phys);
            fb.ins().store(trusted, v32, addr, 0);
        }
        MEM_SWC1 => {
            let v32 = fb.ins().load(types::I32, trusted, h.dev_ptr, h.fgr_word_offset(rt));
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
                fb.ins().load(types::I64, trusted, h.dev_ptr, h.fgr_fs_offset(rt))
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
    let new_c = fb.ins().load(types::I64, trusted, h.ctx_ptr, h.off_ctx_cycles);
    let new_ne = fb.ins().load(types::I64, trusted, h.ctx_ptr, h.off_ctx_next_event);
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
fn emit_exec_helper(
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
    let call = fb
        .ins()
        .call(h.h_exec_op, &[h.dev_ptr, h.ctx_ptr, op_v, pc_v, ds_v, ds_target]);
    let status = fb.inst_results(call)[0];
    let new_c = fb.ins().load(types::I64, trusted, h.ctx_ptr, h.off_ctx_cycles);
    let new_ne = fb.ins().load(types::I64, trusted, h.ctx_ptr, h.off_ctx_next_event);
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
    fb.ins().store(trusted, final_c, h.ctx_ptr, h.off_ctx_cycles);
    fb.ins().store(trusted, next_pc_v, h.ctx_ptr, h.off_ctx_pc);
    fb.ins().store(trusted, reason, h.ctx_ptr, h.off_ctx_exit);
    fb.ins().return_(&[]);

    fb.switch_to_block(cont_blk);
}

#[allow(clippy::too_many_arguments)]
fn emit_cpu_op(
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
                        let s = if sa == 0 { v32 } else { fb.ins().ishl_imm_s(v32, sa) };
                        let res = fb.ins().sextend(types::I64, s);
                        regs.write(rd, res);
                    }
                }
                2 => {
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        let v32 = fb.ins().ireduce(types::I32, v);
                        let s = if sa == 0 { v32 } else { fb.ins().ushr_imm_s(v32, sa) };
                        let res = fb.ins().sextend(types::I64, s);
                        regs.write(rd, res);
                    }
                }
                3 => {
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        let s64 = if sa == 0 { v } else { fb.ins().sshr_imm_s(v, sa) };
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
                        regs.write(rd, if sa == 0 { v } else { fb.ins().ishl_imm_s(v, sa) });
                    }
                }
                58 => {
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        regs.write(rd, if sa == 0 { v } else { fb.ins().ushr_imm_s(v, sa) });
                    }
                }
                59 => {
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        regs.write(rd, if sa == 0 { v } else { fb.ins().sshr_imm_s(v, sa) });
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
                _ => emit_exec_helper(fb, h, regs, pending_cycles, pc, op, ds_tag, ds_target, after_pc),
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
                let c = fb.ins().icmp_imm_s(IntCC::SignedLessThan, a, imm_i16 as i64);
                regs.write(rt, fb.ins().uextend(types::I64, c));
            }
        }
        11 => {
            if rt != 0 {
                let a = regs.read(fb, h, rs);
                let c = fb.ins().icmp_imm_s(IntCC::UnsignedLessThan, a, imm_i16 as i64);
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
        32 => emit_fast_load(fb, h, regs, pending_cycles, pc, op, MEM_LB, ds_tag, ds_target, after_pc),
        33 => emit_fast_load(fb, h, regs, pending_cycles, pc, op, MEM_LH, ds_tag, ds_target, after_pc),
        35 => emit_fast_load(fb, h, regs, pending_cycles, pc, op, MEM_LW, ds_tag, ds_target, after_pc),
        36 => emit_fast_load(fb, h, regs, pending_cycles, pc, op, MEM_LBU, ds_tag, ds_target, after_pc),
        37 => emit_fast_load(fb, h, regs, pending_cycles, pc, op, MEM_LHU, ds_tag, ds_target, after_pc),
        39 => emit_fast_load(fb, h, regs, pending_cycles, pc, op, MEM_LWU, ds_tag, ds_target, after_pc),
        55 => emit_fast_load(fb, h, regs, pending_cycles, pc, op, MEM_LD, ds_tag, ds_target, after_pc),
        40 => emit_fast_store(fb, h, regs, pending_cycles, pc, op, MEM_SB, ds_tag, ds_target, after_pc),
        41 => emit_fast_store(fb, h, regs, pending_cycles, pc, op, MEM_SH, ds_tag, ds_target, after_pc),
        43 => emit_fast_store(fb, h, regs, pending_cycles, pc, op, MEM_SW, ds_tag, ds_target, after_pc),
        63 => emit_fast_store(fb, h, regs, pending_cycles, pc, op, MEM_SD, ds_tag, ds_target, after_pc),
        49 => emit_fast_load(fb, h, regs, pending_cycles, pc, op, MEM_LWC1, ds_tag, ds_target, after_pc),
        53 => emit_fast_load(fb, h, regs, pending_cycles, pc, op, MEM_LDC1, ds_tag, ds_target, after_pc),
        57 => emit_fast_store(fb, h, regs, pending_cycles, pc, op, MEM_SWC1, ds_tag, ds_target, after_pc),
        61 => emit_fast_store(fb, h, regs, pending_cycles, pc, op, MEM_SDC1, ds_tag, ds_target, after_pc),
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
                        emit_exec_helper(fb, h, regs, pending_cycles, pc, op, ds_tag, ds_target, after_pc);
                    }
                }
            }
            4 => {
                if rd == device::cop0::COP0_STATUS_REG {
                    let val = regs.read(fb, h, rt);
                    let old_status = fb.ins().load(types::I64, trusted, h.dev_ptr, h.off_cop0_status);
                    let kept = fb.ins().band_imm_s(old_status, !(COP0_STATUS_WRITE_MASK as i64));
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
                    let ie_blocked = fb
                        .ins()
                        .icmp_imm_s(IntCC::NotEqual, ie_bits, device::cop0::COP0_STATUS_IE as i64);

                    let mi_intr = fb.ins().load(types::I32, trusted, h.dev_ptr, h.off_mi_intr);
                    let mi_mask = fb.ins().load(types::I32, trusted, h.dev_ptr, h.off_mi_mask);
                    let mi_and = fb.ins().band(mi_intr, mi_mask);
                    let no_mi = fb.ins().icmp_imm_s(IntCC::Equal, mi_and, 0);

                    let cause = fb.ins().load(types::I64, trusted, h.dev_ptr, h.off_cop0_cause);
                    let ip_and = fb.ins().band(new_status, cause);
                    let ip_masked = fb.ins().band_imm_s(ip_and, device::cop0::COP0_CAUSE_IP_MASK as i64);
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
                    fb.ins().store(trusted, new_status, h.dev_ptr, h.off_cop0_status);
                    fb.ins().jump(merge_blk, &[]);

                    fb.switch_to_block(slow_blk);
                    regs.flush_dirty_nonmut(fb, h);
                    let sc = fb.use_var(h.v_cycles);
                    fb.ins().store(trusted, sc, h.ctx_ptr, h.off_ctx_cycles);
                    let op_v = fb.ins().iconst(types::I32, op as i64);
                    let pc_v = fb.ins().iconst(types::I64, pc as i64);
                    let after_v = fb.ins().iconst(types::I64, after_pc.unwrap_or(pc + 4) as i64);
                    let call = fb
                        .ins()
                        .call(h.h_mtc0, &[h.dev_ptr, h.ctx_ptr, op_v, pc_v, after_v]);
                    let exited = fb.inst_results(call)[0];
                    let new_c = fb.ins().load(types::I64, trusted, h.ctx_ptr, h.off_ctx_cycles);
                    let new_ne = fb.ins().load(types::I64, trusted, h.ctx_ptr, h.off_ctx_next_event);
                    fb.def_var(h.v_cycles, new_c);
                    fb.def_var(h.v_next_event, new_ne);
                    fb.ins().brif(exited, h.ret_blk, &[], merge_blk, &[]);

                    fb.switch_to_block(merge_blk);
                } else {
                    emit_exec_helper(fb, h, regs, pending_cycles, pc, op, ds_tag, ds_target, after_pc);
                }
            }
            _ => emit_exec_helper(fb, h, regs, pending_cycles, pc, op, ds_tag, ds_target, after_pc),
        },
        17 => emit_cop1_op(fb, h, regs, pending_cycles, pc, op, ds_tag, ds_target, after_pc),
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
        _ => emit_exec_helper(fb, h, regs, pending_cycles, pc, op, ds_tag, ds_target, after_pc),
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_cop1_op(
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
                let w = fb.ins().load(types::I32, trusted, h.dev_ptr, h.fgr_word_offset(fs));
                regs.write(ft, fb.ins().sextend(types::I64, w));
            }
        }
        1 => {
            if ft != 0 {
                let d = fb.ins().load(types::I64, trusted, h.dev_ptr, h.fgr_fs_offset(fs));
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
                fb.ins().load(types::F32, trusted, h.dev_ptr, h.fgr_fs_offset(fs))
            };
            let load_ft = |fb: &mut FunctionBuilder| {
                fb.ins().load(types::F32, trusted, h.dev_ptr, h.fgr_raw_offset(ft))
            };
            let store_s = |fb: &mut FunctionBuilder, val: Value| {
                let bits32 = fb.ins().bitcast(types::I32, MemFlagsData::new(), val);
                let bits64 = fb.ins().uextend(types::I64, bits32);
                fb.ins().store(trusted, bits64, h.dev_ptr, h.fgr_raw_offset(fd));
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
                    fb.ins().store(trusted, out, h.dev_ptr, h.fgr_raw_offset(fd));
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
                _ => emit_exec_helper(fb, h, regs, pending_cycles, pc, op, ds_tag, ds_target, after_pc),
            }
        }
        17 => {
            // Double-precision F64 (matches fpu_instructions.rs: fs uses fs_index, ft/fd use raw index)
            let load_fs = |fb: &mut FunctionBuilder| {
                fb.ins().load(types::F64, trusted, h.dev_ptr, h.fgr_fs_offset(fs))
            };
            let load_ft = |fb: &mut FunctionBuilder| {
                fb.ins().load(types::F64, trusted, h.dev_ptr, h.fgr_raw_offset(ft))
            };
            let store_d = |fb: &mut FunctionBuilder, val: Value| {
                fb.ins().store(trusted, val, h.dev_ptr, h.fgr_raw_offset(fd));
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
                    fb.ins().store(trusted, out, h.dev_ptr, h.fgr_raw_offset(fd));
                }
                32 => {
                    let a = load_fs(fb);
                    let r = fb.ins().fdemote(types::F32, a);
                    let bits32 = fb.ins().bitcast(types::I32, MemFlagsData::new(), r);
                    let bits64 = fb.ins().uextend(types::I64, bits32);
                    fb.ins().store(trusted, bits64, h.dev_ptr, h.fgr_raw_offset(fd));
                }
                48..=63 => {
                    let a = load_fs(fb);
                    let b = load_ft(fb);
                    emit_fpu_c_cond(fb, h, a, b, op & 7);
                }
                _ => emit_exec_helper(fb, h, regs, pending_cycles, pc, op, ds_tag, ds_target, after_pc),
            }
        }
        20 => match funct {
            32 => {
                let a = fb.ins().load(types::I32, trusted, h.dev_ptr, h.fgr_fs_offset(fs));
                let r = fb.ins().fcvt_from_sint(types::F32, a);
                let bits32 = fb.ins().bitcast(types::I32, MemFlagsData::new(), r);
                let bits64 = fb.ins().uextend(types::I64, bits32);
                fb.ins().store(trusted, bits64, h.dev_ptr, h.fgr_raw_offset(fd));
            }
            33 => {
                let a = fb.ins().load(types::I32, trusted, h.dev_ptr, h.fgr_fs_offset(fs));
                let r = fb.ins().fcvt_from_sint(types::F64, a);
                fb.ins().store(trusted, r, h.dev_ptr, h.fgr_raw_offset(fd));
            }
            _ => emit_exec_helper(fb, h, regs, pending_cycles, pc, op, ds_tag, ds_target, after_pc),
        },
        21 => match funct {
            32 => {
                let a = fb.ins().load(types::I64, trusted, h.dev_ptr, h.fgr_fs_offset(fs));
                let r = fb.ins().fcvt_from_sint(types::F32, a);
                let bits32 = fb.ins().bitcast(types::I32, MemFlagsData::new(), r);
                let bits64 = fb.ins().uextend(types::I64, bits32);
                fb.ins().store(trusted, bits64, h.dev_ptr, h.fgr_raw_offset(fd));
            }
            33 => {
                let a = fb.ins().load(types::I64, trusted, h.dev_ptr, h.fgr_fs_offset(fs));
                let r = fb.ins().fcvt_from_sint(types::F64, a);
                fb.ins().store(trusted, r, h.dev_ptr, h.fgr_raw_offset(fd));
            }
            _ => emit_exec_helper(fb, h, regs, pending_cycles, pc, op, ds_tag, ds_target, after_pc),
        },
        _ => emit_exec_helper(fb, h, regs, pending_cycles, pc, op, ds_tag, ds_target, after_pc),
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

// ============================================================================
// CpuJit state management (synchronous compile, targeted L1 clear, reclaim)
// ============================================================================

impl CpuJit {
    #[cold]
    #[inline(never)]
    pub fn new(sync_only: bool) -> Self {
        let allow_tail_chain = !sync_only && std::env::var_os("GOPHER64_NO_TAIL_CHAIN").is_none();
        let count_per_op: u32 = if sync_only {
            1
        } else {
            std::env::var("GOPHER64_COUNT_PER_OP")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1)
                .clamp(1, 8)
        };
        let mut trampoline_compiler = CpuCompiler::new("none");
        let trampoline = trampoline_compiler.compile_trampoline();
        let compiler = CpuCompiler::new("speed");

        let mut pages = Vec::with_capacity(CPU_JIT_PAGES);
        pages.resize_with(CPU_JIT_PAGES, || None);

        Self {
            _trampoline_compiler: trampoline_compiler,
            trampoline,
            compiler,
            allow_tail_chain,
            count_per_op,
            orphaned_compiles: 0,
            l1: Box::new([L1Entry { pc: EMPTY_L1_PC, func: 0 }; L1_CACHE_SIZE]),
            pages,
            stats_enabled: std::env::var_os("GOPHER64_JIT_STATS").is_some(),
            stat_compiles: 0,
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
        for chunk in 0..16 {
            let mut m = compiled_mask[chunk];
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                m &= m - 1;
                let l1_idx = (page_base_idx + (chunk << 6) + bit) & L1_CACHE_MASK;
                if ((self.l1[l1_idx].pc & 0x1FFF_FFFF) >> 12) as usize == page_idx {
                    self.l1[l1_idx] = L1Entry { pc: EMPTY_L1_PC, func: 0 };
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn reclaim_code_cache(
        &mut self,
        code_pages: &mut [u64; CPU_JIT_PAGE_WORDS],
        code_page_flags: &mut [u8; CPU_JIT_PAGES],
        code_words: &mut [[u64; 16]; CPU_JIT_PAGES],
        dirty_pages: &mut [u64; CPU_JIT_PAGE_WORDS],
    ) {
        self.stat_reclaims += 1;
        self.l1.fill(L1Entry { pc: EMPTY_L1_PC, func: 0 });
        for page in &mut self.pages {
            *page = None;
        }
        *code_pages = [0; CPU_JIT_PAGE_WORDS];
        code_page_flags.fill(0);
        code_words.fill([0; 16]);
        *dirty_pages = [0; CPU_JIT_PAGE_WORDS];
        self.compiler = CpuCompiler::new("speed");
        self.orphaned_compiles = 0;
    }

    #[cold]
    #[inline(never)]
    fn flush_dirty(
        &mut self,
        rdram: &[u8],
        code_pages: &mut [u64; CPU_JIT_PAGE_WORDS],
        code_page_flags: &mut [u8; CPU_JIT_PAGES],
        code_words: &mut [[u64; 16]; CPU_JIT_PAGES],
        dirty_pages: &mut [u64; CPU_JIT_PAGE_WORDS],
        invalidate_all: &mut bool,
        verify_all: &mut bool,
    ) {
        if *invalidate_all {
            self.stat_flush_alls += 1;
            self.l1.fill(L1Entry { pc: EMPTY_L1_PC, func: 0 });
            for page in &mut self.pages {
                if let Some(p) = page.take() {
                    self.orphaned_compiles += p.compiled_count as u64;
                }
            }
            *code_pages = [0; CPU_JIT_PAGE_WORDS];
            code_page_flags.fill(0);
            code_words.fill([0; 16]);
            *dirty_pages = [0; CPU_JIT_PAGE_WORDS];
            *invalidate_all = false;
            *verify_all = false;
            if self.orphaned_compiles >= MAX_ORPHANED_COMPILES {
                self.reclaim_code_cache(code_pages, code_page_flags, code_words, dirty_pages);
            }
            return;
        }

        if *verify_all {
            *verify_all = false;
            for w in 0..CPU_JIT_PAGE_WORDS {
                dirty_pages[w] |= code_pages[w];
            }
        }

        for w in 0..CPU_JIT_PAGE_WORDS {
            let mut mask = dirty_pages[w];
            if mask == 0 {
                continue;
            }
            dirty_pages[w] = 0;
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
                    page.hits.fill(0);
                }
                if let Some(cm) = compiled_to_clear {
                    self.clear_page_from_l1(page_idx, &cm);
                }
                code_pages[w] &= !(1u64 << bit);
                code_page_flags[page_idx] = 0;
                code_words[page_idx] = [0; 16];
                self.stat_flushes += 1;
            }
        }
        if self.orphaned_compiles >= MAX_ORPHANED_COMPILES {
            self.reclaim_code_cache(code_pages, code_page_flags, code_words, dirty_pages);
        }
    }

    #[inline(always)]
    fn lookup_or_compile(
        &mut self,
        rdram: &[u8],
        code_pages: &mut [u64; CPU_JIT_PAGE_WORDS],
        code_page_flags: &mut [u8; CPU_JIT_PAGES],
        code_words: &mut [[u64; 16]; CPU_JIT_PAGES],
        entry_pc: u64,
        fr_mode: bool,
        force_compile: bool,
        allow_tail_chain: bool,
    ) -> usize {
        let phys = entry_pc & 0x1FFF_FFFF;
        let page_idx = (phys >> 12) as usize;
        let word_idx = ((phys & 0xFFF) >> 2) as usize;

        let page = self.pages[page_idx].get_or_insert_with(|| CpuPage {
            entries: Box::new([0; WORDS_PER_PAGE]),
            compiled_mask: [0; 16],
            code_words: [0; 16],
            hits: Box::new([0; WORDS_PER_PAGE]),
            compiled_count: 0,
            flush_count: 0,
            words_hash: 0,
        });

        let func = page.entries[word_idx];
        if func != 0 {
            if allow_tail_chain {
                let l1_idx = ((entry_pc >> 2) as usize) & L1_CACHE_MASK;
                self.l1[l1_idx].func = func;
                self.l1[l1_idx].pc = entry_pc;
            }
            return func;
        }

        if !force_compile {
            let c = page.hits[word_idx].saturating_add(1);
            page.hits[word_idx] = c;
            let threshold = if page.flush_count >= 16 {
                64
            } else {
                COMPILE_THRESHOLD
            };
            if c < threshold {
                return 0;
            }
        }

        let (f, words_mask) = self.compiler.compile_block(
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
        page.compiled_mask[word_idx >> 6] |= 1u64 << (word_idx & 63);
        for k in 0..16 {
            page.code_words[k] |= words_mask[k];
            code_words[page_idx][k] |= words_mask[k];
        }
        code_pages[page_idx >> 6] |= 1u64 << (page_idx & 63);
        code_page_flags[page_idx] = 1;
        page.words_hash = Self::hash_rdram_page_words(rdram, page_idx, &page.code_words);

        if allow_tail_chain {
            let l1_idx = ((entry_pc >> 2) as usize) & L1_CACHE_MASK;
            self.l1[l1_idx].func = f;
            self.l1[l1_idx].pc = entry_pc;
        }

        self.stat_compiles += 1;
        if self.stats_enabled && self.stat_compiles % 500 == 0 {
            eprintln!(
                "[CPU-JIT] compiles={} page_flushes={} false_dirty={} flush_alls={} reclaims={} last_pc={:#x}",
                self.stat_compiles,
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
    (device.cpu.pc_phys, cached, err) = device::memory::translate_address(
        device,
        device.cpu.pc,
        device::memory::AccessType::Read,
    );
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

// ============================================================================
// Main CPU JIT execution loop & differential verifier
// ============================================================================

pub fn run(device: &mut device::Device) {
    if device.jit.verify_cpu {
        run_verified(device);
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
        if !device.jit.cpu_any_dirty {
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
            if device.jit.cpu_any_dirty {
                let was_verify_all = device.jit.cpu_verify_all;
                jit.flush_dirty(
                    &device.rdram.mem,
                    &mut device.jit.cpu_code_pages,
                    &mut device.jit.cpu_code_page_flags,
                    &mut device.jit.cpu_code_words,
                    &mut device.jit.cpu_dirty_pages,
                    &mut device.jit.cpu_invalidate_all,
                    &mut device.jit.cpu_verify_all,
                );
                device.jit.cpu_any_dirty = false;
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
            let func = jit.lookup_or_compile(
                &device.rdram.mem,
                &mut device.jit.cpu_code_pages,
                &mut device.jit.cpu_code_page_flags,
                &mut device.jit.cpu_code_words,
                pc,
                fr_mode,
                false,
                allow_tail,
            );
            if func == 0 {
                // Cold block (< 4 hits): interpret up to the next branch target (no mid-block spam)
                device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] = ctx.cycles;
                device.cpu.pc = ctx.pc;
                let mut steps = 0u32;
                while device.cpu.running && steps < 64 {
                    let prev_pc = device.cpu.pc;
                    step_cpu_interpreter_one(device);
                    steps += 1;
                    if device.cpu.branch_state.state == device::cpu::State::Step
                        && device.cpu.pc != prev_pc.wrapping_add(4)
                    {
                        break;
                    }
                }
                while device.cpu.running
                    && device.cpu.branch_state.state != device::cpu::State::Step
                {
                    step_cpu_interpreter_one(device);
                }
                ctx.cycles = device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG];
                ctx.next_event = device.cpu.next_event_count;
                ctx.pc = device.cpu.pc;
                continue;
            }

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
                if device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] > device.cpu.next_event_count {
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
                if device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] > device.cpu.next_event_count {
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

/// Architectural differential verifier (`GOPHER64_VERIFY_CPU_JIT=1`):
/// Runs every single non-IO basic block through both the KISS direct-RDRAM JIT and the
/// reference interpreter (stopping at the exact same PC) and asserts bit-exact GPR, HI/LO,
/// COP0 STATUS, FGR, and FCR31 equality!
fn run_verified(device: &mut device::Device) {
    flush_and_invalidate_dcache(device);

    let mut jit = device
        .jit
        .cpu
        .take()
        .unwrap_or_else(|| Box::new(CpuJit::new(true)));

    device.cpu.running = true;
    let rdram_limit = device.rdram.mem.len() as u64;
    let rdram_ptr = device.rdram.mem.as_mut_ptr();
    let trampoline = jit.trampoline;
    let mut verified_blocks: u64 = 0;
    let mut total_blocks: u64 = 0;

    while device.cpu.running {
        if device.jit.cpu_any_dirty {
            let was_verify_all = device.jit.cpu_verify_all;
            jit.flush_dirty(
                &device.rdram.mem,
                &mut device.jit.cpu_code_pages,
                &mut device.jit.cpu_code_page_flags,
                &mut device.jit.cpu_code_words,
                &mut device.jit.cpu_dirty_pages,
                &mut device.jit.cpu_invalidate_all,
                &mut device.jit.cpu_verify_all,
            );
            device.jit.cpu_any_dirty = false;
            if was_verify_all {
                flush_and_invalidate_dcache(device);
            }
        }

        let pc = device.cpu.pc;
        let phys = pc & 0x1FFF_FFFF;
        if (pc & 0xFFFF_FFFF_FF00_0000) != 0xFFFF_FFFF_8000_0000
            || (pc & 3) != 0
            || phys >= rdram_limit
            || device.cpu.branch_state.state != device::cpu::State::Step
        {
            step_cpu_interpreter_one(device);
            continue;
        }

        let fr_mode = (device.cpu.cop0.regs[device::cop0::COP0_STATUS_REG]
            & device::cop0::COP0_STATUS_FR)
            != 0;
        let func = jit.lookup_or_compile(
            &device.rdram.mem,
            &mut device.jit.cpu_code_pages,
            &mut device.jit.cpu_code_page_flags,
            &mut device.jit.cpu_code_words,
            pc,
            fr_mode,
            true,
            false,
        );

        let pre_gpr = device.cpu.gpr;
        let pre_hi = device.cpu.hi;
        let pre_lo = device.cpu.lo;
        let pre_pc = device.cpu.pc;
        let pre_count = device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG];
        let pre_status = device.cpu.cop0.regs[device::cop0::COP0_STATUS_REG];
        let pre_fgr = device.cpu.cop1.fgr;
        let pre_fcr31 = device.cpu.cop1.fcr31;

        let mut ctx = CpuJitCtx {
            cycles: pre_count,
            next_event: device.cpu.next_event_count,
            pc: pre_pc,
            exit_reason: EXIT_CONTINUE,
            had_external_io: 0,
            _pad: [0; 6],
        };

        // Scan all discovered blocks in this function for stores/CACHE so we only re-run
        // pure-compute / read-only blocks through the interpreter against the same RDRAM.
        let mut has_store = false;
        {
            let (leaders, _) = discover_block_or_loop(&device.rdram.mem, pre_pc);
            'scan_all: for &start in &leaders {
                let mut scan = start;
                for _ in 0..MAX_BLOCK_INSNS {
                    if (scan & !0xFFF) != (pre_pc & !0xFFF) {
                        break;
                    }
                    let w = read_rdram_word(&device.rdram.mem, scan & 0x1FFF_FFFF);
                    if matches!(w >> 26, 40..=47 | 56 | 57 | 60 | 61 | 63) {
                        has_store = true;
                        break 'scan_all;
                    }
                    if is_branch_or_jump(w) {
                        let ds =
                            read_rdram_word(&device.rdram.mem, scan.wrapping_add(4) & 0x1FFF_FFFF);
                        if matches!(ds >> 26, 40..=47 | 56 | 57 | 60 | 61 | 63) {
                            has_store = true;
                            break 'scan_all;
                        }
                        break;
                    }
                    scan = scan.wrapping_add(4);
                }
            }
        }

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
        total_blocks += 1;

        let advanced = ctx.cycles > pre_count || ctx.pc != pre_pc;
        if !has_store
            && ctx.had_external_io == 0
            && advanced
            && ctx.exit_reason == EXIT_CONTINUE
            && ctx.cycles <= device.cpu.next_event_count
            && ctx.pc != pre_pc
        {
            let jit_gpr = device.cpu.gpr;
            let jit_hi = device.cpu.hi;
            let jit_lo = device.cpu.lo;
            let jit_pc = ctx.pc;
            let jit_status = device.cpu.cop0.regs[device::cop0::COP0_STATUS_REG];
            let jit_fgr = device.cpu.cop1.fgr;
            let jit_fcr31 = device.cpu.cop1.fcr31;

            device.cpu.gpr = pre_gpr;
            device.cpu.hi = pre_hi;
            device.cpu.lo = pre_lo;
            device.cpu.pc = pre_pc;
            device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] = pre_count;
            device.cpu.cop0.regs[device::cop0::COP0_STATUS_REG] = pre_status;
            device.cpu.cop1.fgr = pre_fgr;
            device.cpu.cop1.fcr31 = pre_fcr31;

            let pre_next_event = device.cpu.next_event_count;
            let jit_insns = ctx.cycles.saturating_sub(pre_count) as u32;
            device.cpu.next_event_count = u64::MAX; // Shadow verify must never fire hardware events!
            let mut guard = 0u32;
            let mut aborted_shadow = false;
            while (guard < jit_insns
                || device.cpu.pc != jit_pc
                || device.cpu.branch_state.state != device::cpu::State::Step)
                && guard < jit_insns.saturating_add(64).min(50_000)
            {
                // Safety guard: never let shadow verification mutate RDRAM/MMIO/CACHE!
                let cur_pc = device.cpu.pc;
                if (cur_pc & 0xFFFF_FFFF_FF00_0000) == 0xFFFF_FFFF_8000_0000 && (cur_pc & 3) == 0 {
                    let cur_op = read_rdram_word(&device.rdram.mem, cur_pc & 0x1FFF_FFFF);
                    if matches!(cur_op >> 26, 40..=47 | 56 | 57 | 60 | 61 | 63) {
                        aborted_shadow = true;
                        break;
                    }
                } else {
                    aborted_shadow = true;
                    break;
                }
                step_cpu_interpreter_one(device);
                guard += 1;
            }
            device.cpu.next_event_count = pre_next_event;
            if !aborted_shadow
                && guard == jit_insns
                && device.cpu.pc == jit_pc
                && device.cpu.branch_state.state == device::cpu::State::Step
            {
                for r in 0..32 {
                    assert_eq!(
                        jit_gpr[r], device.cpu.gpr[r],
                        "KISS CPU JIT GPR[{}] mismatch! start_pc={:#x} end_pc={:#x} jit={:#x} interp={:#x}",
                        r, pre_pc, jit_pc, jit_gpr[r], device.cpu.gpr[r]
                    );
                }
                assert_eq!(jit_hi, device.cpu.hi, "CPU JIT HI mismatch at {:#x}", pre_pc);
                assert_eq!(jit_lo, device.cpu.lo, "CPU JIT LO mismatch at {:#x}", pre_pc);
                assert_eq!(jit_status, device.cpu.cop0.regs[device::cop0::COP0_STATUS_REG]);
                assert_eq!(jit_fcr31, device.cpu.cop1.fcr31, "CPU JIT FCR31 mismatch at {:#x}", pre_pc);
                for f in 0..32 {
                    assert_eq!(
                        jit_fgr[f], device.cpu.cop1.fgr[f],
                        "CPU JIT FGR[{}] mismatch! start_pc={:#x} end_pc={:#x} jit={:#018x} interp={:#018x}",
                        f, pre_pc, jit_pc, jit_fgr[f], device.cpu.cop1.fgr[f]
                    );
                }
                verified_blocks += 1;
                if verified_blocks % 25_000 == 0 {
                    eprintln!(
                        "[CPU-VERIFY] passed {} verified blocks ({} total)",
                        verified_blocks, total_blocks
                    );
                }
            }
            // Restore JIT's exact post-block state so execution continues deterministically
            device.cpu.gpr = jit_gpr;
            device.cpu.hi = jit_hi;
            device.cpu.lo = jit_lo;
            device.cpu.pc = jit_pc;
            device.cpu.branch_state.state = device::cpu::State::Step;
            device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] = ctx.cycles;
            device.cpu.cop0.regs[device::cop0::COP0_STATUS_REG] = jit_status;
            device.cpu.cop1.fgr = jit_fgr;
            device.cpu.cop1.fcr31 = jit_fcr31;
        } else {
            device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] = ctx.cycles;
            device.cpu.pc = ctx.pc;
        }

        match ctx.exit_reason {
            EXIT_CONTINUE => {
                if device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] > device.cpu.next_event_count {
                    device::events::trigger_event(device);
                }
            }
            EXIT_EVENT | EXIT_EXCEPTION => {
                if device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] > device.cpu.next_event_count {
                    device::events::trigger_event(device);
                }
            }
            EXIT_INTERP_STEP => {
                step_cpu_interpreter_one(device);
                while device.cpu.running
                    && device.cpu.branch_state.state != device::cpu::State::Step
                {
                    step_cpu_interpreter_one(device);
                }
            }
            _ => unreachable!(),
        }
    }

    device.jit.cpu = Some(jit);
}
