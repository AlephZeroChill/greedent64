use crate::device;
use crate::jit::{CPU_JIT_PAGES, CPU_JIT_PAGE_WORDS};
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{AbiParam, InstBuilder, MemFlagsData, Type, Value, types};
use cranelift_codegen::isa::CallConv;
use cranelift_codegen::Context;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::JITModule;
use cranelift_module::{FuncId, Linkage, Module};
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;
use std::mem::{ManuallyDrop, offset_of, size_of};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, mpsc};
use std::thread::JoinHandle;

const WORDS_PER_PAGE: usize = 1024;
const MAX_SUPERBLOCK_BLOCKS: usize = 4;
const MAX_BLOCK_INSNS: usize = 40;
const COMPILE_THRESHOLD: u8 = 48;
const ASYNC_COMPILE_THRESHOLD: u8 = 64;
const CYCLES_PER_FRAME: u64 = 1_562_500;
const MAX_COMPILES_PER_FRAME: u32 = 12;
/// Reclaim executable JITModule mmap memory once this many orphaned compiled blocks accumulate
/// across flushes/overlay reloads so long sessions stay strictly memory-bounded.
const MAX_ORPHANED_COMPILES: u64 = 48_000;
/// 131072 direct-mapped entries (512 KiB guest PC span) eliminates L1 wraparound collisions
/// across large 4P / Smash Remix Expansion Pak code footprints (`0x8000_0000..0x8055_0000`).
const L1_CACHE_SIZE: usize = 131072;
const L1_CACHE_MASK: usize = L1_CACHE_SIZE - 1;
const COP0_STATUS_WRITE_MASK: u64 = 0b11111111010101111111111111111111;

const EXIT_CONTINUE: u8 = 0;
const EXIT_NEAR_EVENT: u8 = 1;
const EXIT_EVENT: u8 = 2;
const EXIT_INTERP_STEP: u8 = 3;
const EXIT_EXCEPTION: u8 = 4;

// Slow memory access kinds
const MEM_LB: u8 = 0;
const MEM_LBU: u8 = 1;
const MEM_LH: u8 = 2;
const MEM_LHU: u8 = 3;
const MEM_LW: u8 = 4;
const MEM_LWU: u8 = 5;
const MEM_SB: u8 = 6;
const MEM_SH: u8 = 7;
const MEM_SW: u8 = 8;
const MEM_LWC1: u8 = 9;
const MEM_SWC1: u8 = 10;

// Delay-slot tag passed to helpers that can raise exceptions
const DS_NONE: u8 = 0;
const DS_TAKEN: u8 = 1;
const DS_NOT_TAKEN: u8 = 2;

#[repr(C)]
struct CpuJitCtx {
    cycles: u64,
    next_event: u64,
    pc: u64,
    exit_reason: u8,
    had_external_io: u8,
    _pad: [u8; 6],
}

/// Entry trampoline bridging host C ABI (`extern "C"`) into `CallConv::Tail` CPU JIT blocks.
type CpuTrampolineFn = unsafe extern "C" fn(
    *mut device::Device,
    *mut CpuJitCtx,
    u64,            // cycles
    u64,            // next_event
    *const L1Entry, // l1_ptr
    usize,          // entry_fn (CallConv::Tail code pointer)
);

#[repr(C)]
#[derive(Copy, Clone)]
struct L1Entry {
    pc: u64,
    /// `0` when empty; otherwise a `CallConv::Tail` compiled superblock pointer.
    func: usize,
}

struct CpuPage {
    entries: Box<[usize; WORDS_PER_PAGE]>,
    compiled_mask: [u64; 16],
    queued_mask: [u64; 16],
    /// Exact 4-byte MIPS instruction words decoded across all compiled blocks on this page.
    /// Allows skipping false-positive page flushes when mutable data shares a 32-byte line.
    code_words: [u64; 16],
    hits: Box<[u8; WORDS_PER_PAGE]>,
    epoch: u32,
    compiled_count: u16,
    flush_count: u16,
    /// FNV-1a hash of every 4-byte word in `code_words` when last installed.
    words_hash: u64,
}

struct CompileJob {
    entry_pc: u64,
    fr_mode: bool,
    epoch: u64,
    page_epoch: u32,
    page_bytes: Box<[u8; 4096]>,
    compiled_mask: [u64; 16],
}

enum WorkerMsg {
    Compile(CompileJob),
    Reset(mpsc::SyncSender<()>),
}

struct CompileResult {
    entry_pc: u64,
    epoch: u64,
    page_epoch: u32,
    func: usize,
    words_mask: [u64; 16],
    /// 64-bit FNV-1a hash of every 4-byte instruction word in `words_mask` at compile time.
    /// Verified against live RDRAM in `drain_results` before installation so an overlay
    /// load/DMA while a background job is in flight can NEVER install stale machine code!
    words_hash: u64,
}

/// Fast 64-bit FNV-1a hash of the exact 4-byte words selected by `words_mask` inside a 4 KiB page.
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
    fn_icache_fill: FuncId,
    fn_mem_slow: FuncId,
    fn_mtc0: FuncId,
    fn_exec_op: FuncId,
    fn_c_cond_s: FuncId,
    fn_c_cond_d: FuncId,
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
    /// Dedicated persistent module holding ONLY the tiny `extern "C"` -> `CallConv::Tail` trampoline.
    _trampoline_compiler: CpuCompiler,
    trampoline: CpuTrampolineFn,
    /// Synchronous fallback/verify compiler (reclaimable independently of the trampoline).
    local_compiler: CpuCompiler,
    /// Background 2-tier compiler threads (opt-out via `GOPHER64_NO_ASYNC_JIT=1`).
    job_txs: Vec<mpsc::Sender<WorkerMsg>>,
    result_rx: Option<mpsc::Receiver<CompileResult>>,
    workers: Vec<JoinHandle<()>>,
    rr_worker: usize,
    active_epoch: Arc<AtomicU64>,
    epoch: u64,
    allow_tail_chain: bool,
    budget_window_start: u64,
    budget_compiles: u32,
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

impl Drop for CpuJit {
    fn drop(&mut self) {
        self.job_txs.clear();
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

// ============================================================================
// Runtime helpers called from Cranelift-generated R4300i code
// ============================================================================

/// Fast ICache fill for JIT execution: preserves exact cycle counts, valid/tag,
/// `words`, and RDP RDRAM checks, while skipping the 8x `decode_opcode` table
/// lookups that only the interpreter uses.
/// Returns 1 if the fill pushed cycles within `remaining_cycles` of `next_event`
/// (in which case the caller must exit with `EXIT_INTERP_STEP` before executing `instr_pc`).
extern "C" fn cpu_helper_icache_fill(
    device: *mut device::Device,
    ctx: *mut CpuJitCtx,
    line_index: u32,
    instr_pc: u64,
    remaining_cycles: u32,
) -> u8 {
    let device = unsafe { &mut *device };
    let ctx = unsafe { &mut *ctx };
    let line = line_index as usize;
    let phys_address = instr_pc & 0x1FFF_FFFF;
    device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] = ctx.cycles;

    let tag = (phys_address & !0xFFF) as u32;
    let cache_address = ((tag | (device.memory.icache[line].index) as u32) & 0x1ffffffc) as u64;
    if cache_address < 0x03f0_0000 {
        device::cop0::add_cycles(
            device,
            8 + const { 8 * device::rdram::rdram_cycles_per_word(32) },
        );
        device.memory.icache[line].valid = true;
        device.memory.icache[line].tag = tag;
        let masked = cache_address as usize & device::rdram::RDRAM_MASK;
        crate::ui::video::check_rdram_read(masked as u32, 32);
        if masked + 32 <= device.rdram.mem.len() {
            for i in 0..8 {
                let off = masked + i * 4;
                device.memory.icache[line].words[i] =
                    u32::from_ne_bytes(device.rdram.mem[off..off + 4].try_into().unwrap());
            }
        } else {
            device.memory.icache[line].words = [0; 8];
        }
    } else {
        ctx.had_external_io = 1;
        device::cache::icache_fill(device, line, phys_address);
    }

    ctx.cycles = device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG];
    if remaining_cycles > 0 && ctx.cycles + (remaining_cycles as u64) > ctx.next_event {
        ctx.pc = instr_pc;
        ctx.exit_reason = EXIT_INTERP_STEP;
        return 1;
    }
    0
}

/// Unified slow-path memory helper: handles both KSEG0 RDRAM DCache misses and
/// KSEG1 / MMIO / TLB accesses.
/// `meta` packs: `kind` (bits 0..8), `ds_tag` (bits 8..16), `remaining_cycles` (bits 16..32).
/// Returns 0 to continue in the JIT block, or 1 if the JIT must immediately return
/// (in which case `ctx.exit_reason`, `ctx.pc`, and `ctx.cycles` are already finalized).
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
    let remaining_cycles = (meta >> 16) as u64;
    device.cpu.gpr[0] = 0;
    device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] = ctx.cycles;

    let rs = ((opcode >> 21) & 0x1F) as usize;
    let imm = opcode as u16 as i16 as i64 as u64;
    let virt = device.cpu.gpr[rs].wrapping_add(imm);

    // Fast sub-path: aligned, sign-extended KSEG0 RDRAM DCache miss (no AddressError/TLB, no MMIO)
    let kseg0_mask: u64 = match kind {
        MEM_LB | MEM_LBU | MEM_SB => 0xFFFF_FFFF_FF00_0000,
        MEM_LH | MEM_LHU | MEM_SH => 0xFFFF_FFFF_FF00_0001,
        _ => 0xFFFF_FFFF_FF00_0003,
    };
    if (virt & kseg0_mask) == 0xFFFF_FFFF_8000_0000 {
        let line = device::cache::dcache_line(virt);
        if device.memory.dcache[line].valid && device.memory.dcache[line].dirty {
            ctx.had_external_io = 1;
        }
        match kind {
            MEM_LB => device::cpu_instructions::lb(device, opcode),
            MEM_LBU => device::cpu_instructions::lbu(device, opcode),
            MEM_LH => device::cpu_instructions::lh(device, opcode),
            MEM_LHU => device::cpu_instructions::lhu(device, opcode),
            MEM_LW => device::cpu_instructions::lw(device, opcode),
            MEM_LWU => device::cpu_instructions::lwu(device, opcode),
            MEM_SB => device::cpu_instructions::sb(device, opcode),
            MEM_SH => device::cpu_instructions::sh(device, opcode),
            MEM_SW => device::cpu_instructions::sw(device, opcode),
            MEM_LWC1 => device::cop1::lwc1(device, opcode),
            MEM_SWC1 => device::cop1::swc1(device, opcode),
            _ => unreachable!(),
        }
        device.cpu.gpr[0] = 0;
        if device.cpu.branch_state.state == device::cpu::State::Exception {
            device.cpu.branch_state.state = device::cpu::State::Step;
            device::cop0::add_cycles(device, 1);
            ctx.cycles = device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG];
            ctx.pc = device.cpu.pc;
            ctx.next_event = device.cpu.next_event_count;
            ctx.exit_reason = EXIT_EXCEPTION;
            return 1;
        }
        ctx.cycles = device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG];
        if device.jit.cpu_any_dirty || ctx.cycles + 1 + remaining_cycles > ctx.next_event {
            ctx.cycles += 1;
            ctx.pc = if after_pc != 0 { after_pc } else { ds_target };
            ctx.exit_reason = if ctx.cycles > ctx.next_event {
                EXIT_EVENT
            } else if !device.jit.cpu_any_dirty {
                EXIT_NEAR_EVENT
            } else {
                EXIT_CONTINUE
            };
            return 1;
        }
        return 0;
    }

    // Non-KSEG0: KSEG1 / MMIO / TLB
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
        MEM_SB => device::cpu_instructions::sb(device, opcode),
        MEM_SH => device::cpu_instructions::sh(device, opcode),
        MEM_SW => device::cpu_instructions::sw(device, opcode),
        MEM_LWC1 => device::cop1::lwc1(device, opcode),
        MEM_SWC1 => device::cop1::swc1(device, opcode),
        _ => unreachable!(),
    }
    device.cpu.gpr[0] = 0;

    if device.cpu.branch_state.state == device::cpu::State::Exception {
        device.cpu.branch_state.state = device::cpu::State::Step;
        device::cop0::add_cycles(device, 1);
        ctx.cycles = device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG];
        ctx.pc = device.cpu.pc;
        ctx.next_event = device.cpu.next_event_count;
        ctx.exit_reason = EXIT_EXCEPTION;
        return 1;
    }

    device.cpu.branch_state.state = device::cpu::State::Step;
    ctx.cycles = device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG];
    ctx.next_event = device.cpu.next_event_count;

    if device.cpu.next_event_count != prev_next_event
        || ctx.cycles + 1 + remaining_cycles > ctx.next_event
        || device.jit.cpu_any_dirty
    {
        ctx.cycles += 1;
        ctx.pc = if after_pc != 0 { after_pc } else { ds_target };
        ctx.exit_reason = if ctx.cycles > ctx.next_event {
            EXIT_EVENT
        } else if !device.jit.cpu_any_dirty && ctx.cycles + remaining_cycles > ctx.next_event {
            EXIT_NEAR_EVENT
        } else {
            EXIT_CONTINUE
        };
        return 1;
    }
    0
}

/// Fast COP0 MTC0 helper (`__osDisableInt` / `__osRestoreInt` stay inside the JIT block
/// unless an interrupt fires, `CU1`/`FR` changes, or `COUNT`/`COMPARE` shifts `next_event`).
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

    let prev_next_event = device.cpu.next_event_count;
    let prev_status = device.cpu.cop0.regs[device::cop0::COP0_STATUS_REG];

    let func = device::cpu::decode_opcode(device, opcode);
    func(device, opcode);
    device.cpu.gpr[0] = 0;

    if device.cpu.branch_state.state == device::cpu::State::Exception {
        device.cpu.branch_state.state = device::cpu::State::Step;
        device::cop0::add_cycles(device, 1);
        ctx.cycles = device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG];
        ctx.pc = device.cpu.pc;
        ctx.next_event = device.cpu.next_event_count;
        ctx.exit_reason = EXIT_EXCEPTION;
        return 1;
    }

    ctx.cycles = device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG];
    ctx.next_event = device.cpu.next_event_count;
    let new_status = device.cpu.cop0.regs[device::cop0::COP0_STATUS_REG];
    let fpu_mode_changed = ((prev_status ^ new_status)
        & (device::cop0::COP0_STATUS_CU1 | device::cop0::COP0_STATUS_FR))
        != 0;

    if fpu_mode_changed
        || device.cpu.next_event_count != prev_next_event
        || ctx.cycles + 1 + 256 > ctx.next_event
    {
        ctx.cycles += 1;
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

/// Generic fallback helper for rare single instructions (lwl/lwr/swl/swr/ld/sd/ldc1/sdc1/
/// ll/sc/addi/add/sub/dadd/dsub/trap/rare FPU).
/// Returns: 0 = ok, 1 = exception raised, 2 = event/dirty exit needed after this instruction.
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
    let func = device::cpu::decode_opcode(device, opcode);
    func(device, opcode);
    device.cpu.gpr[0] = 0;

    if device.cpu.branch_state.state == device::cpu::State::Exception {
        device.cpu.branch_state.state = device::cpu::State::Step;
        device::cop0::add_cycles(device, 1);
        ctx.cycles = device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG];
        ctx.pc = device.cpu.pc;
        ctx.next_event = device.cpu.next_event_count;
        return 1;
    }

    device.cpu.branch_state.state = device::cpu::State::Step;
    ctx.cycles = device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG];
    ctx.next_event = device.cpu.next_event_count;

    if device.cpu.next_event_count != prev_next_event
        || ctx.cycles + 1 + 256 > ctx.next_event
        || device.jit.cpu_any_dirty
    {
        return 2;
    }
    0
}

/// Exact COP1 single-precision compare (preserves subnormals via `total_cmp`).
extern "C" fn cpu_helper_c_cond_s(device: *mut device::Device, opcode: u32) {
    let device = unsafe { &mut *device };
    let cond = opcode & 0xF;
    let fs_idx = device::cop1::fs_index(device, (opcode >> 11) & 0x1F);
    let ft_idx = ((opcode >> 16) & 0x1F) as usize;
    let a = f32::from_bits(device.cpu.cop1.fgr[fs_idx] as u32);
    let b = f32::from_bits(device.cpu.cop1.fgr[ft_idx] as u32);
    let hit = if a.is_nan() || b.is_nan() {
        (cond & 1) != 0
    } else if (a.to_bits() | b.to_bits()) << 1 == 0 {
        (cond & 2) != 0
    } else {
        match a.total_cmp(&b) {
            std::cmp::Ordering::Equal => (cond & 2) != 0,
            std::cmp::Ordering::Less => (cond & 4) != 0,
            std::cmp::Ordering::Greater => false,
        }
    };
    if hit {
        device.cpu.cop1.fcr31 |= device::cop1::FCR31_CMP_BIT;
    } else {
        device.cpu.cop1.fcr31 &= !device::cop1::FCR31_CMP_BIT;
    }
}

/// Exact COP1 double-precision compare (preserves subnormals via `total_cmp`).
extern "C" fn cpu_helper_c_cond_d(device: *mut device::Device, opcode: u32) {
    let device = unsafe { &mut *device };
    let cond = opcode & 0xF;
    let fs_idx = device::cop1::fs_index(device, (opcode >> 11) & 0x1F);
    let ft_idx = ((opcode >> 16) & 0x1F) as usize;
    let a = f64::from_bits(device.cpu.cop1.fgr[fs_idx]);
    let b = f64::from_bits(device.cpu.cop1.fgr[ft_idx]);
    let hit = if a.is_nan() || b.is_nan() {
        (cond & 1) != 0
    } else if (a.to_bits() | b.to_bits()) << 1 == 0 {
        (cond & 2) != 0
    } else {
        match a.total_cmp(&b) {
            std::cmp::Ordering::Equal => (cond & 2) != 0,
            std::cmp::Ordering::Less => (cond & 4) != 0,
            std::cmp::Ordering::Greater => false,
        }
    };
    if hit {
        device.cpu.cop1.fcr31 |= device::cop1::FCR31_CMP_BIT;
    } else {
        device.cpu.cop1.fcr31 &= !device::cop1::FCR31_CMP_BIT;
    }
}

extern "C" fn cpu_helper_div(device: *mut device::Device, rs_val: u64, rt_val: u64) {
    let device = unsafe { &mut *device };
    let d = rt_val as i32;
    let n = rs_val as i32;
    if d != 0 {
        device.cpu.lo = n.wrapping_div(d) as i64 as u64;
        device.cpu.hi = n.wrapping_rem(d) as i64 as u64;
    } else {
        device.cpu.lo = if n < 0 { 1 } else { u64::MAX };
        device.cpu.hi = n as i64 as u64;
    }
}

extern "C" fn cpu_helper_divu(device: *mut device::Device, rs_val: u64, rt_val: u64) {
    let device = unsafe { &mut *device };
    let d = rt_val as u32;
    let n = rs_val as u32;
    if d != 0 {
        device.cpu.lo = (n / d) as i32 as i64 as u64;
        device.cpu.hi = (n % d) as i32 as i64 as u64;
    } else {
        device.cpu.lo = u64::MAX;
        device.cpu.hi = n as i32 as i64 as u64;
    }
}

extern "C" fn cpu_helper_dmult(device: *mut device::Device, rs_val: u64, rt_val: u64) {
    let device = unsafe { &mut *device };
    let res = ((rs_val as i64 as i128) * (rt_val as i64 as i128)) as u128;
    device.cpu.lo = res as u64;
    device.cpu.hi = (res >> 64) as u64;
}

extern "C" fn cpu_helper_dmultu(device: *mut device::Device, rs_val: u64, rt_val: u64) {
    let device = unsafe { &mut *device };
    let res = (rs_val as u128) * (rt_val as u128);
    device.cpu.lo = res as u64;
    device.cpu.hi = (res >> 64) as u64;
}

extern "C" fn cpu_helper_ddiv(device: *mut device::Device, rs_val: u64, rt_val: u64) {
    let device = unsafe { &mut *device };
    let d = rt_val as i64;
    let n = rs_val as i64;
    if d != 0 {
        device.cpu.lo = ((n as i128) / (d as i128)) as u64;
        device.cpu.hi = ((n as i128) % (d as i128)) as u64;
    } else {
        device.cpu.lo = if n < 0 { 1 } else { u64::MAX };
        device.cpu.hi = rs_val;
    }
}

extern "C" fn cpu_helper_ddivu(device: *mut device::Device, rs_val: u64, rt_val: u64) {
    let device = unsafe { &mut *device };
    if rt_val != 0 {
        device.cpu.lo = rs_val / rt_val;
        device.cpu.hi = rs_val % rt_val;
    } else {
        device.cpu.lo = u64::MAX;
        device.cpu.hi = rs_val;
    }
}

// ============================================================================
// Opcode classification helpers
// ============================================================================

#[inline(always)]
fn read_page_word(page_bytes: &[u8; 4096], pc: u64) -> u32 {
    let idx = (pc & 0xFFC) as usize;
    u32::from_ne_bytes(page_bytes[idx..idx + 4].try_into().unwrap())
}

fn read_rdram_word(rdram: &[u8], phys: u64) -> u32 {
    let idx = phys as usize;
    if idx + 4 <= rdram.len() {
        u32::from_ne_bytes(rdram[idx..idx + 4].try_into().unwrap())
    } else {
        0
    }
}

fn copy_page_bytes(rdram: &[u8], page_idx: usize) -> Box<[u8; 4096]> {
    let mut buf = Box::new([0u8; 4096]);
    let base = page_idx << 12;
    if base + 4096 <= rdram.len() {
        buf.copy_from_slice(&rdram[base..base + 4096]);
    } else if base < rdram.len() {
        let len = rdram.len() - base;
        buf[..len].copy_from_slice(&rdram[base..base + len]);
    }
    buf
}

fn is_branch_or_jump(op: u32) -> bool {
    match op >> 26 {
        0 => matches!(op & 0x3F, 8 | 9), // JR, JALR
        1 => matches!((op >> 16) & 0x1F, 0 | 1 | 2 | 3 | 16 | 17 | 18 | 19),
        2 | 3 | 4 | 5 | 6 | 7 | 20 | 21 | 22 | 23 => true,
        17 => ((op >> 21) & 0x1F) == 8 && ((op >> 16) & 0x1F) < 4, // BC1F/T/FL/TL
        _ => false,
    }
}

fn is_branch_likely(op: u32) -> bool {
    match op >> 26 {
        1 => matches!((op >> 16) & 0x1F, 2 | 3 | 18 | 19),
        20 | 21 | 22 | 23 => true,
        17 => ((op >> 21) & 0x1F) == 8 && matches!((op >> 16) & 0x1F, 2 | 3),
        _ => false,
    }
}

fn is_unconditional_branch(op: u32) -> bool {
    match op >> 26 {
        0 => matches!(op & 0x3F, 8 | 9), // JR, JALR
        2 | 3 => true,                   // J, JAL
        _ => false,
    }
}

fn is_jal(op: u32) -> bool {
    (op >> 26) == 3
}

/// Instructions that must terminate the block and execute via interpreter (COP0 except
/// mfc0/mtc0, cache, syscall, break, COP2, ctc1).
fn is_block_exit_to_interp(op: u32) -> bool {
    match op >> 26 {
        0 => matches!(op & 0x3F, 12 | 13), // SYSCALL, BREAK
        16 => !matches!((op >> 21) & 0x1F, 0 | 4), // Allow MFC0 (0) and MTC0 (4) inline!
        18 => true,                        // COP2
        47 => true,                        // CACHE
        17 => ((op >> 21) & 0x1F) == 6,    // CTC1 (may raise FPE or change MXCSR/FPCR)
        _ => false,
    }
}

fn is_cop1_op(op: u32) -> bool {
    matches!(op >> 26, 17 | 49 | 53 | 57 | 61)
}

/// Instructions that should not be inlined inside a delay slot (defer the branch+ds to interpreter).
fn is_unsafe_delay_slot(op: u32) -> bool {
    if is_branch_or_jump(op) || is_block_exit_to_interp(op) || (op >> 26) == 16 {
        return true;
    }
    match op >> 26 {
        // Overflow/trap instructions
        8 | 24 => true,
        0 => matches!(op & 0x3F, 32 | 34 | 44 | 46 | 48 | 49 | 50 | 51 | 52 | 54),
        1 => matches!((op >> 16) & 0x1F, 8 | 9 | 10 | 11 | 12 | 14),
        // Complex memory / unaligned / 64-bit / atomic ops
        26 | 27 | 34 | 38 | 42 | 44 | 45 | 46 | 48 | 52 | 53 | 55 | 56 | 60 | 61 | 63 => true,
        _ => false,
    }
}

fn branch_target_u64(pc: u64, op: u32) -> Option<u64> {
    match op >> 26 {
        2 | 3 => Some(((pc.wrapping_add(4)) & 0xFFFF_FFFF_F000_0000) | (((op & 0x3FF_FFFF) << 2) as u64)),
        1 | 4 | 5 | 6 | 7 | 20 | 21 | 22 | 23 | 17 => {
            let imm = (op as u16 as i16 as i64 as u64) << 2;
            Some(pc.wrapping_add(imm).wrapping_add(4))
        }
        _ => None, // JR / JALR
    }
}

/// Base cycle cost for a single instruction assuming cache HITS.
/// (Cold ICache/DCache misses dynamically check `ctx.cycles + remaining > ctx.next_event`
/// and exit cleanly, keeping entry slack ~10 cycles instead of ~500 cycles!)
fn base_hit_cycles(op: u32) -> u64 {
    match op >> 26 {
        0 => match op & 0x3F {
            24 | 25 => 1 + 4,  // MULT/MULTU
            26 | 27 => 1 + 36, // DIV/DIVU
            28 | 29 => 1 + 7,  // DMULT/DMULTU
            30 | 31 => 1 + 68, // DDIV/DDIVU
            _ => 1,
        },
        // Single-word loads add +1 on DCache hit; stores add 0 extra on hit
        32 | 33 | 35 | 36 | 37 | 39 | 49 => 2,
        40 | 41 | 43 | 57 => 1,
        // Rare helper-executed memory ops exit if near event inside cpu_helper_exec_op
        26 | 27 | 34 | 38 | 42 | 44 | 45 | 46 | 48 | 52 | 53 | 55 | 56 | 60 | 61 | 63 => 161,
        17 => match (op >> 21) & 0x1F {
            16 => match op & 0x3F {
                0 | 1 | 5 => 1 + 2,
                2 | 9..=15 | 33 | 36 | 37 => 1 + 4,
                3 | 4 => 1 + 28,
                _ => 1,
            },
            17 => match op & 0x3F {
                0 | 1 | 5 => 1 + 2,
                2 => 1 + 7,
                3 | 4 => 1 + 57,
                9..=15 | 32 | 36 | 37 => 1 + 4,
                _ => 1,
            },
            20 | 21 => 1 + 4,
            _ => 1,
        },
        _ => 1,
    }
}

/// Discover intra-page reachable basic block leaders starting at `entry_pc`.
/// Avoids duplicating blocks that are already compiled (`compiled_mask`) since tail-call
/// chaining jumps straight into them in ~2 ns.
fn discover_cpu_blocks(
    page_bytes: &[u8; 4096],
    _compiled_mask: &[u64; 16],
    entry_pc: u64,
) -> FxHashSet<u64> {
    let page_base = entry_pc & !0xFFF;
    let mut leaders = FxHashSet::default();
    let mut queue = VecDeque::new();
    let mut visited = [false; WORDS_PER_PAGE];

    leaders.insert(entry_pc);
    queue.push_back(entry_pc);

    while let Some(start_pc) = queue.pop_front() {
        if leaders.len() > MAX_SUPERBLOCK_BLOCKS {
            break;
        }
        let mut pc = start_pc;
        let mut count = 0;
        while count < MAX_BLOCK_INSNS {
            if (pc & !0xFFF) != page_base {
                break;
            }
            let idx = ((pc & 0xFFF) >> 2) as usize;
            if visited[idx] {
                break;
            }
            visited[idx] = true;
            count += 1;

            let op = read_page_word(page_bytes, pc);
            if is_block_exit_to_interp(op) {
                break;
            }
            if is_branch_or_jump(op) {
                let ds_pc = pc.wrapping_add(4);
                // Keep delay slot inside same page; otherwise defer to interpreter
                if (ds_pc & !0xFFF) != page_base {
                    break;
                }
                let ds_op = read_page_word(page_bytes, ds_pc);
                if is_unsafe_delay_slot(ds_op) {
                    break;
                }

                // Follow nearby intra-page targets (±192 bytes) so tight loops stay inside
                // one superblock while keeping compile latency sub-millisecond!
                if !is_jal(op) {
                    if let Some(target) = branch_target_u64(pc, op) {
                        let dist = target.abs_diff(entry_pc);
                        if (target & !0xFFF) == page_base
                            && dist <= 192
                            && leaders.len() < MAX_SUPERBLOCK_BLOCKS
                        {
                            if leaders.insert(target) {
                                queue.push_back(target);
                            }
                        }
                    }
                }
                if !is_unconditional_branch(op) {
                    let fall = pc.wrapping_add(8);
                    let dist = fall.abs_diff(entry_pc);
                    if (fall & !0xFFF) == page_base
                        && dist <= 192
                        && leaders.len() < MAX_SUPERBLOCK_BLOCKS
                    {
                        if leaders.insert(fall) {
                            queue.push_back(fall);
                        }
                    }
                }
                break;
            }
            pc = pc.wrapping_add(4);
        }
    }

    leaders
}

/// Record GPRs read and written by a single MIPS instruction (bitmask over regs 1..31).
fn scan_insn_gprs(op: u32, used: &mut u32, written: &mut u32) {
    if op == 0 {
        return;
    }
    let op_hi = op >> 26;
    let rs = 1u32 << ((op >> 21) & 0x1F);
    let rt = 1u32 << ((op >> 16) & 0x1F);
    let rd = 1u32 << ((op >> 11) & 0x1F);
    match op_hi {
        0 => match op & 0x3F {
            0 | 2 | 3 => {
                *used |= rt;
                *written |= rd;
            }
            8 => {
                *used |= rs;
            }
            9 => {
                *used |= rs;
                *written |= rd;
            }
            15 => {}
            16 | 18 => {
                *written |= rd;
            }
            17 | 19 => {
                *used |= rs;
            }
            24..=31 => {
                *used |= rs | rt;
            }
            _ => {
                *used |= rs | rt;
                *written |= rd;
            }
        },
        1 => {
            *used |= rs;
            if matches!((op >> 16) & 0x1F, 16 | 17 | 18 | 19) {
                *written |= 1u32 << 31;
            }
        }
        2 => {}
        3 => {
            *written |= 1u32 << 31;
        }
        4 | 5 | 20 | 21 => {
            *used |= rs | rt;
        }
        6 | 7 | 22 | 23 => {
            *used |= rs;
        }
        15 => {
            *written |= rt;
        }
        8..=14 | 24 | 25 => {
            *used |= rs;
            *written |= rt;
        }
        16 => match (op >> 21) & 0x1F {
            0 => *written |= rt,
            4 => *used |= rt,
            _ => {}
        },
        17 => match (op >> 21) & 0x1F {
            0 | 1 | 2 => *written |= rt,
            4 | 5 | 6 => *used |= rt,
            _ => {}
        },
        // Loads (note LWL/LWR/LDL/LDR also read rt)
        26 | 27 | 34 | 38 => {
            *used |= rs | rt;
            *written |= rt;
        }
        32 | 33 | 35 | 36 | 37 | 39 | 48 | 52 | 55 => {
            *used |= rs;
            *written |= rt;
        }
        // Stores (SC/SCD also write rt)
        56 | 60 => {
            *used |= rs | rt;
            *written |= rt;
        }
        40..=46 | 63 => {
            *used |= rs | rt;
        }
        // COP1 memory ops only read integer base rs
        49 | 53 | 57 | 61 => {
            *used |= rs;
        }
        47 => {
            *used |= rs;
        }
        _ => {
            *used |= rs | rt;
            *written |= rt | rd;
        }
    }
}

/// Pre-scan all blocks in a superblock to compute `(used_gprs, written_gprs, has_loop, uses_cop1)`.
/// Mirrors `compile_superblock`'s exact iteration bounds so `uses_cop1` never misses an instruction.
fn scan_superblock_gprs(
    page_bytes: &[u8; 4096],
    page_base: u64,
    sorted_leaders: &[u64],
    leaders: &FxHashSet<u64>,
) -> (u32, u32, bool, bool) {
    let mut used = 0u32;
    let mut written = 0u32;
    let mut has_loop = false;
    let mut uses_cop1 = false;
    for &start_pc in sorted_leaders {
        let mut pc = start_pc;
        let mut count = 0;
        while count < MAX_BLOCK_INSNS {
            if (pc & !0xFFF) != page_base {
                break;
            }
            let op = read_page_word(page_bytes, pc);
            if is_block_exit_to_interp(op) {
                break;
            }
            if is_cop1_op(op) {
                uses_cop1 = true;
            }
            scan_insn_gprs(op, &mut used, &mut written);
            if is_branch_or_jump(op) {
                if let Some(target) = branch_target_u64(pc, op) {
                    if target <= pc && leaders.contains(&target) {
                        has_loop = true;
                    }
                }
                let ds_pc = pc.wrapping_add(4);
                if (ds_pc & !0xFFF) == page_base {
                    let ds_op = read_page_word(page_bytes, ds_pc);
                    if !is_unsafe_delay_slot(ds_op) {
                        if is_cop1_op(ds_op) {
                            uses_cop1 = true;
                        }
                        scan_insn_gprs(ds_op, &mut used, &mut written);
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
    used &= !1;
    written &= !1;
    // Guarantee every written GPR has an SSA variable initialized in prologue
    used |= written;
    (used, written, has_loop, uses_cop1)
}

/// Pre-scan a single basic block to compute its base cache-hit cycle slack (typically ~8-15 cycles).
/// Cold ICache/DCache misses dynamically check `ctx.cycles + remaining > ctx.next_event`, preserving
/// 100% cycle-exact event timing without falling back to the interpreter hundreds of cycles early!
fn compute_block_slack(
    page_bytes: &[u8; 4096],
    start_pc: u64,
    page_base: u64,
    leaders: &FxHashSet<u64>,
) -> u64 {
    let mut pc = start_pc;
    let mut slack = 0u64;
    let mut count = 0;

    while count < MAX_BLOCK_INSNS {
        if (pc & !0xFFF) != page_base {
            break;
        }
        let op = read_page_word(page_bytes, pc);
        if is_block_exit_to_interp(op) {
            break;
        }
        if is_branch_or_jump(op) {
            slack += 1;
            let ds_pc = pc.wrapping_add(4);
            if (ds_pc & !0xFFF) == page_base {
                if (ds_pc >> 5) != (pc >> 5) {
                    slack += 56; // rare delay-slot line crossing: guard upfront so we never exit mid-delay-slot
                }
                let ds_op = read_page_word(page_bytes, ds_pc);
                if !is_unsafe_delay_slot(ds_op) {
                    slack += base_hit_cycles(ds_op);
                }
            }
            break;
        }
        slack += base_hit_cycles(op);
        count += 1;
        let next_pc = pc.wrapping_add(4);
        if leaders.contains(&next_pc) {
            break;
        }
        pc = next_pc;
    }

    slack.max(1)
}

const EMPTY_L1_PC: u64 = 1;

fn cpu_helper_symbols() -> Vec<(&'static str, *const u8)> {
    vec![
        ("cpu_helper_icache_fill", cpu_helper_icache_fill as *const u8),
        ("cpu_helper_mem_slow", cpu_helper_mem_slow as *const u8),
        ("cpu_helper_mtc0", cpu_helper_mtc0 as *const u8),
        ("cpu_helper_exec_op", cpu_helper_exec_op as *const u8),
        ("cpu_helper_c_cond_s", cpu_helper_c_cond_s as *const u8),
        ("cpu_helper_c_cond_d", cpu_helper_c_cond_d as *const u8),
        ("cpu_helper_div", cpu_helper_div as *const u8),
        ("cpu_helper_divu", cpu_helper_divu as *const u8),
        ("cpu_helper_dmult", cpu_helper_dmult as *const u8),
        ("cpu_helper_dmultu", cpu_helper_dmultu as *const u8),
        ("cpu_helper_ddiv", cpu_helper_ddiv as *const u8),
        ("cpu_helper_ddivu", cpu_helper_ddivu as *const u8),
    ]
}

fn make_tail_sig(ptr_ty: Type) -> cranelift_codegen::ir::Signature {
    let mut sig = cranelift_codegen::ir::Signature::new(CallConv::Tail);
    sig.params.push(AbiParam::new(ptr_ty)); // dev_ptr
    sig.params.push(AbiParam::new(ptr_ty)); // ctx_ptr
    sig.params.push(AbiParam::new(types::I64)); // cycles
    sig.params.push(AbiParam::new(types::I64)); // next_event
    sig.params.push(AbiParam::new(ptr_ty)); // l1_ptr
    sig
}

impl CpuCompiler {
    #[cold]
    #[inline(never)]
    fn new(opt_level: &str, fast_regalloc: bool) -> Self {
        let symbols = cpu_helper_symbols();
        let mut module = super::create_jit_module(&symbols, opt_level, fast_regalloc);
        let ptr_ty = module.target_config().pointer_type();

        let decl = |m: &mut JITModule, name: &str, params: &[Type], rets: &[Type]| -> FuncId {
            let mut sig = m.make_signature();
            for &p in params {
                sig.params.push(AbiParam::new(p));
            }
            for &r in rets {
                sig.returns.push(AbiParam::new(r));
            }
            m.declare_function(name, Linkage::Import, &sig)
                .expect("declare CPU helper")
        };

        let fn_icache_fill = decl(
            &mut module,
            "cpu_helper_icache_fill",
            &[ptr_ty, ptr_ty, types::I32, types::I64, types::I32],
            &[types::I8],
        );
        let fn_mem_slow = decl(
            &mut module,
            "cpu_helper_mem_slow",
            &[ptr_ty, ptr_ty, types::I32, types::I32, types::I64, types::I64, types::I64],
            &[types::I8],
        );
        let fn_mtc0 = decl(
            &mut module,
            "cpu_helper_mtc0",
            &[ptr_ty, ptr_ty, types::I32, types::I64, types::I64],
            &[types::I8],
        );
        let fn_exec_op = decl(
            &mut module,
            "cpu_helper_exec_op",
            &[ptr_ty, ptr_ty, types::I32, types::I64, types::I8, types::I64],
            &[types::I8],
        );
        let fn_c_cond_s = decl(&mut module, "cpu_helper_c_cond_s", &[ptr_ty, types::I32], &[]);
        let fn_c_cond_d = decl(&mut module, "cpu_helper_c_cond_d", &[ptr_ty, types::I32], &[]);
        let fn_div = decl(&mut module, "cpu_helper_div", &[ptr_ty, types::I64, types::I64], &[]);
        let fn_divu = decl(&mut module, "cpu_helper_divu", &[ptr_ty, types::I64, types::I64], &[]);
        let fn_dmult = decl(&mut module, "cpu_helper_dmult", &[ptr_ty, types::I64, types::I64], &[]);
        let fn_dmultu = decl(&mut module, "cpu_helper_dmultu", &[ptr_ty, types::I64, types::I64], &[]);
        let fn_ddiv = decl(&mut module, "cpu_helper_ddiv", &[ptr_ty, types::I64, types::I64], &[]);
        let fn_ddivu = decl(&mut module, "cpu_helper_ddivu", &[ptr_ty, types::I64, types::I64], &[]);

        let ctx = module.make_context();
        Self {
            module: ManuallyDrop::new(module),
            ctx,
            fb_ctx: FunctionBuilderContext::new(),
            next_fn_id: 0,
            fn_icache_fill,
            fn_mem_slow,
            fn_mtc0,
            fn_exec_op,
            fn_c_cond_s,
            fn_c_cond_d,
            fn_div,
            fn_divu,
            fn_dmult,
            fn_dmultu,
            fn_ddiv,
            fn_ddivu,
        }
    }

    /// Compile the tiny host-ABI (`extern "C"`) -> `CallConv::Tail` entry trampoline.
    fn compile_trampoline(&mut self) -> CpuTrampolineFn {
        let ptr_ty = self.module.target_config().pointer_type();
        self.ctx.clear();
        self.ctx.func.signature = self.module.make_signature();
        self.ctx.func.signature.params.push(AbiParam::new(ptr_ty)); // dev
        self.ctx.func.signature.params.push(AbiParam::new(ptr_ty)); // ctx
        self.ctx.func.signature.params.push(AbiParam::new(types::I64)); // cycles
        self.ctx.func.signature.params.push(AbiParam::new(types::I64)); // next_event
        self.ctx.func.signature.params.push(AbiParam::new(ptr_ty)); // l1_ptr
        self.ctx.func.signature.params.push(AbiParam::new(ptr_ty)); // entry_fn

        let func_id = self
            .module
            .declare_function("cpu_jit_trampoline", Linkage::Local, &self.ctx.func.signature)
            .expect("declare trampoline");

        let tail_sig = self.ctx.func.import_signature(make_tail_sig(ptr_ty));
        let mut fb = FunctionBuilder::new(&mut self.ctx.func, &mut self.fb_ctx);
        let blk = fb.create_block();
        fb.append_block_params_for_function_params(blk);
        fb.switch_to_block(blk);
        let params = fb.block_params(blk).to_vec();
        fb.ins().call_indirect(
            tail_sig,
            params[5],
            &[params[0], params[1], params[2], params[3], params[4]],
        );
        fb.ins().return_(&[]);
        fb.seal_all_blocks();
        fb.finalize(self.module.target_config());

        self.module
            .define_function(func_id, &mut self.ctx)
            .expect("define trampoline");
        self.module.finalize_definitions().expect("finalize trampoline");
        let ptr = self.module.get_finalized_function(func_id);
        unsafe { std::mem::transmute::<*const u8, CpuTrampolineFn>(ptr) }
    }

    #[cold]
    #[inline(never)]
    fn compile_superblock(
        &mut self,
        page_bytes: &[u8; 4096],
        compiled_mask: &[u64; 16],
        entry_pc: u64,
        fr_mode: bool,
        allow_tail_chain: bool,
    ) -> (usize, [u64; 16]) {
        let page_base = entry_pc & !0xFFF;
        let leaders = discover_cpu_blocks(page_bytes, compiled_mask, entry_pc);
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
        let h_icache_fill = self.module.declare_func_in_func(self.fn_icache_fill, &mut self.ctx.func);
        let h_mem_slow = self.module.declare_func_in_func(self.fn_mem_slow, &mut self.ctx.func);
        let h_mtc0 = self.module.declare_func_in_func(self.fn_mtc0, &mut self.ctx.func);
        let h_exec_op = self.module.declare_func_in_func(self.fn_exec_op, &mut self.ctx.func);
        let h_c_cond_s = self.module.declare_func_in_func(self.fn_c_cond_s, &mut self.ctx.func);
        let h_c_cond_d = self.module.declare_func_in_func(self.fn_c_cond_d, &mut self.ctx.func);
        let h_div = self.module.declare_func_in_func(self.fn_div, &mut self.ctx.func);
        let h_divu = self.module.declare_func_in_func(self.fn_divu, &mut self.ctx.func);
        let h_dmult = self.module.declare_func_in_func(self.fn_dmult, &mut self.ctx.func);
        let h_dmultu = self.module.declare_func_in_func(self.fn_dmultu, &mut self.ctx.func);
        let h_ddiv = self.module.declare_func_in_func(self.fn_ddiv, &mut self.ctx.func);
        let h_ddivu = self.module.declare_func_in_func(self.fn_ddivu, &mut self.ctx.func);

        let mut sorted_leaders: Vec<u64> = leaders.iter().copied().collect();
        sorted_leaders.sort_unstable();
        let (used_gprs, written_gprs, has_loop, uses_cop1) =
            scan_superblock_gprs(page_bytes, page_base, &sorted_leaders, &leaders);
        // Only promote GPRs to cross-block SSA variables for tight loops that fit in host
        // registers without spilling (<=7 GPRs); wide/branching blocks use lazy per-block
        // caching so untaken paths never pay prologue load / exit store overhead!
        let use_ssa_gprs = has_loop && used_gprs.count_ones() <= 7;

        let mut fb = FunctionBuilder::new(&mut self.ctx.func, &mut self.fb_ctx);
        let prologue = fb.create_block();
        let ret_blk = fb.create_block();
        fb.append_block_params_for_function_params(prologue);
        fb.switch_to_block(prologue);

        let params = fb.block_params(prologue);
        let dev_ptr = params[0];
        let ctx_ptr = params[1];
        let init_cycles = params[2];
        let init_next_event = params[3];
        let l1_ptr = params[4];

        let v_cycles = fb.declare_var(types::I64);
        let v_next_event = fb.declare_var(types::I64);
        fb.def_var(v_cycles, init_cycles);
        fb.def_var(v_next_event, init_next_event);

        let h = CpuHelpers {
            fr_mode,
            allow_tail_chain,
            ptr_ty,
            tail_sig,
            dev_ptr,
            ctx_ptr,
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
            off_mi_intr: (offset_of!(device::Device, mi.regs) + device::mi::MI_INTR_REG * 4) as i32,
            off_mi_mask: (offset_of!(device::Device, mi.regs) + device::mi::MI_INTR_MASK_REG * 4) as i32,
            off_fgr: offset_of!(device::Device, cpu.cop1.fgr) as i32,
            off_fcr31: offset_of!(device::Device, cpu.cop1.fcr31) as i32,
            off_icache: offset_of!(device::Device, memory.icache) as i32,
            off_icache_valid: offset_of!(device::cache::ICache, valid) as i32,
            off_icache_tag: offset_of!(device::cache::ICache, tag) as i32,
            icache_stride: size_of::<device::cache::ICache>() as i32,
            off_dcache: offset_of!(device::Device, memory.dcache) as i32,
            off_dcache_valid: offset_of!(device::cache::DCache, valid) as i32,
            off_dcache_dirty: offset_of!(device::cache::DCache, dirty) as i32,
            off_dcache_tag: offset_of!(device::cache::DCache, tag) as i32,
            off_dcache_words: offset_of!(device::cache::DCache, words) as i32,
            dcache_stride: size_of::<device::cache::DCache>() as i64,
            off_jit_dirty: offset_of!(device::Device, jit.cpu_any_dirty) as i32,
            off_ctx_cycles: offset_of!(CpuJitCtx, cycles) as i32,
            off_ctx_next_event: offset_of!(CpuJitCtx, next_event) as i32,
            off_ctx_pc: offset_of!(CpuJitCtx, pc) as i32,
            off_ctx_exit: offset_of!(CpuJitCtx, exit_reason) as i32,
            v_cycles,
            v_next_event,
            h_icache_fill,
            h_mem_slow,
            h_mtc0,
            h_exec_op,
            h_c_cond_s,
            h_c_cond_d,
            h_div,
            h_divu,
            h_dmult,
            h_dmultu,
            h_ddiv,
            h_ddivu,
        };

        let trusted = MemFlagsData::new().with_notrap();

        // If any block in this superblock uses COP1, check CU1=1 and FR==fr_mode once up front!
        if uses_cop1 {
            let status = fb.ins().load(types::I64, trusted, dev_ptr, h.off_cop0_status);
            let mask = (device::cop0::COP0_STATUS_CU1 | device::cop0::COP0_STATUS_FR) as i64;
            let expected = (device::cop0::COP0_STATUS_CU1
                | if fr_mode { device::cop0::COP0_STATUS_FR } else { 0 }) as i64;
            let masked = fb.ins().band_imm_s(status, mask);
            let ok = fb.ins().icmp_imm_s(IntCC::Equal, masked, expected);
            let ok_blk = fb.create_block();
            let bad_blk = fb.create_block();
            fb.ins().brif(ok, ok_blk, &[], bad_blk, &[]);

            fb.switch_to_block(bad_blk);
            h.emit_return_imm(&mut fb, entry_pc, EXIT_INTERP_STEP);

            fb.switch_to_block(ok_blk);
        }

        // Initialize hybrid GPR cache: cross-block SSA for tight loops (<=7 regs), lazy per-block otherwise.
        let mut regs = if use_ssa_gprs {
            SsaGprCache::init_ssa(&mut fb, &h, used_gprs, written_gprs)
        } else {
            SsaGprCache::init_lazy()
        };

        let mut pc_blocks: FxHashMap<u64, cranelift_codegen::ir::Block> = FxHashMap::default();
        for &lpc in &sorted_leaders {
            pc_blocks.insert(lpc, fb.create_block());
        }

        fb.ins().jump(pc_blocks[&entry_pc], &[]);

        for &start_pc in &sorted_leaders {
            let blk = pc_blocks[&start_pc];
            fb.switch_to_block(blk);
            regs.begin_block();
            // Always record every leader's word in `words_mask` (even for immediate
            // interp-exit stubs like `CACHE` or unsafe delay slots) so overlay overwrites
            // are always tracked!
            let start_wi = ((start_pc & 0xFFF) >> 2) as usize;
            words_mask[start_wi >> 6] |= 1u64 << (start_wi & 63);

            // Check cycle slack once per basic block -> guarantees 100% cycle-exact event timing
            // with ZERO per-instruction event checks!
            let slack = compute_block_slack(page_bytes, start_pc, page_base, &leaders);
            let cur_c = fb.use_var(h.v_cycles);
            let bound = fb.ins().iadd_imm_s(cur_c, slack as i64);
            let ne = fb.use_var(h.v_next_event);
            let near = fb.ins().icmp(IntCC::UnsignedGreaterThan, bound, ne);
            let near_blk = fb.create_block();
            let body_blk = fb.create_block();
            fb.ins().brif(near, near_blk, &[], body_blk, &[]);

            fb.switch_to_block(near_blk);
            regs.flush_all(&mut fb, &h);
            h.emit_return_imm(&mut fb, start_pc, EXIT_NEAR_EVENT);

            fb.switch_to_block(body_blk);

            let mut cyc = CycleAcc::new(slack as u32);
            let mut last_iline = u64::MAX;
            let mut pc = start_pc;
            let mut insn_count = 0;

            loop {
                if (pc & !0xFFF) != page_base || insn_count >= MAX_BLOCK_INSNS {
                    cyc.flush_to_var(&mut fb, &h);
                    h.emit_chain_imm(&mut fb, &regs, pc);
                    break;
                }

                let op = read_page_word(page_bytes, pc);
                let wi = ((pc & 0xFFF) >> 2) as usize;
                words_mask[wi >> 6] |= 1u64 << (wi & 63);

                if is_block_exit_to_interp(op) {
                    regs.flush_all(&mut fb, &h);
                    cyc.flush_to_var(&mut fb, &h);
                    h.emit_return_imm(&mut fb, pc, EXIT_INTERP_STEP);
                    break;
                }

                // Emit inline ICache line tag check whenever we enter a new 32-byte line
                let iline = pc >> 5;
                if iline != last_iline {
                    emit_icache_check(&mut fb, &h, &regs, &mut cyc, pc, slack as u32);
                    last_iline = iline;
                }

                if is_branch_or_jump(op) {
                    let ds_pc = pc.wrapping_add(4);
                    if (ds_pc & !0xFFF) != page_base {
                        regs.flush_all(&mut fb, &h);
                        cyc.flush_to_var(&mut fb, &h);
                        h.emit_return_imm(&mut fb, pc, EXIT_INTERP_STEP);
                        break;
                    }
                    let ds_op = read_page_word(page_bytes, ds_pc);
                    let dwi = ((ds_pc & 0xFFF) >> 2) as usize;
                    words_mask[dwi >> 6] |= 1u64 << (dwi & 63);
                    if is_unsafe_delay_slot(ds_op) {
                        regs.flush_all(&mut fb, &h);
                        cyc.flush_to_var(&mut fb, &h);
                        h.emit_return_imm(&mut fb, pc, EXIT_INTERP_STEP);
                        break;
                    }

                    // Check idle-loop pattern statically: branch-to-self with NOP delay slot
                    let is_idle = ds_op == 0
                        && match op >> 26 {
                            2 | 3 => branch_target_u64(pc, op) == Some(pc),
                            1 | 4 | 5 | 6 | 7 | 20 | 21 | 22 | 23 | 17 => (op as u16 as i16) == -1,
                            _ => false,
                        };

                    // Evaluate branch condition / indirect target / link BEFORE delay slot
                    let branch = emit_cpu_branch_eval(&mut fb, &h, &mut regs, pc, op);
                    cyc.add(1); // branch instruction base cycle

                    let fall_pc = pc.wrapping_add(8);
                    let ds_needs_icache = (ds_pc >> 5) != last_iline;

                    if is_branch_likely(op) {
                        // Branch-likely: if NOT taken, discard delay slot (0 extra cycles, jump to fall_pc)!
                        let (cond, target) = match branch {
                            CpuBranch::Cond(c, t) => (c, t),
                            _ => unreachable!(),
                        };
                        regs.flush_boundary(&mut fb, &h);
                        cyc.flush_to_var(&mut fb, &h);

                        let taken_blk = fb.create_block();
                        let discard_blk = fb.create_block();
                        fb.ins().brif(cond, taken_blk, &[], discard_blk, &[]);

                        // Not-taken path: discard delay slot
                        fb.switch_to_block(discard_blk);
                        if let Some(&fb_blk) = pc_blocks.get(&fall_pc) {
                            fb.ins().jump(fb_blk, &[]);
                        } else {
                            h.emit_chain_imm(&mut fb, &regs, fall_pc);
                        }

                        // Taken path: run idle-loop fast-forward if applicable, then delay slot
                        fb.switch_to_block(taken_blk);
                        regs.begin_block();
                        let mut ds_cyc = CycleAcc::new(1);
                        if is_idle {
                            let ne = fb.use_var(h.v_next_event);
                            fb.def_var(h.v_cycles, ne);
                        }
                        if ds_needs_icache {
                            emit_icache_check(&mut fb, &h, &regs, &mut ds_cyc, ds_pc, 0);
                        }
                        let ds_target_val = fb.ins().iconst(types::I64, target as i64);
                        emit_cpu_op(
                            &mut fb,
                            &h,
                            &mut regs,
                            &mut ds_cyc,
                            ds_pc,
                            ds_op,
                            DS_TAKEN,
                            ds_target_val,
                            Some(target),
                        );
                        ds_cyc.add(1);
                        ds_cyc.flush_to_var(&mut fb, &h);
                        if is_idle {
                            regs.flush_all(&mut fb, &h);
                            h.emit_return_imm(&mut fb, target, EXIT_EVENT);
                        } else if let Some(&tb) = pc_blocks.get(&target) {
                            regs.flush_boundary(&mut fb, &h);
                            fb.ins().jump(tb, &[]);
                        } else {
                            h.emit_chain_imm(&mut fb, &regs, target);
                        }
                        break;
                    }

                    // Normal (non-likely) branch/jump
                    match branch {
                        CpuBranch::Always(target) => {
                            if is_idle {
                                cyc.flush_to_var(&mut fb, &h);
                                let ne = fb.use_var(h.v_next_event);
                                fb.def_var(h.v_cycles, ne);
                            }
                            if ds_needs_icache {
                                emit_icache_check(&mut fb, &h, &regs, &mut cyc, ds_pc, 0);
                            }
                            let ds_target_val = fb.ins().iconst(types::I64, target as i64);
                            emit_cpu_op(
                                &mut fb,
                                &h,
                                &mut regs,
                                &mut cyc,
                                ds_pc,
                                ds_op,
                                DS_TAKEN,
                                ds_target_val,
                                Some(target),
                            );
                            cyc.add(1);
                            cyc.flush_to_var(&mut fb, &h);
                            if is_idle {
                                regs.flush_all(&mut fb, &h);
                                h.emit_return_imm(&mut fb, target, EXIT_EVENT);
                            } else if let Some(&tb) = pc_blocks.get(&target) {
                                regs.flush_boundary(&mut fb, &h);
                                fb.ins().jump(tb, &[]);
                            } else {
                                h.emit_chain_imm(&mut fb, &regs, target);
                            }
                        }
                        CpuBranch::Indirect(target_val, link_rd) => {
                            // Misaligned jr/jalr -> exit BEFORE branch to interpreter so TakeAddressError is exact
                            let align = fb.ins().band_imm_s(target_val, 3);
                            let bad = fb.ins().icmp_imm_s(IntCC::NotEqual, align, 0);
                            let bad_blk = fb.create_block();
                            let ok_blk = fb.create_block();
                            fb.ins().brif(bad, bad_blk, &[], ok_blk, &[]);

                            fb.switch_to_block(bad_blk);
                            let mut undo_cyc = cyc;
                            undo_cyc.pending = undo_cyc.pending.saturating_sub(1);
                            regs.flush_all_nonmut(&mut fb, &h);
                            undo_cyc.flush_to_var(&mut fb, &h);
                            h.emit_return_imm(&mut fb, pc, EXIT_INTERP_STEP);

                            fb.switch_to_block(ok_blk);
                            if let Some(rd) = link_rd {
                                let lp = fb.ins().iconst(types::I64, fall_pc as i64);
                                regs.write(&mut fb, &h, rd, lp);
                            }
                            if ds_needs_icache {
                                emit_icache_check(&mut fb, &h, &regs, &mut cyc, ds_pc, 0);
                            }
                            emit_cpu_op(
                                &mut fb,
                                &h,
                                &mut regs,
                                &mut cyc,
                                ds_pc,
                                ds_op,
                                DS_TAKEN,
                                target_val,
                                None,
                            );
                            cyc.add(1);
                            cyc.flush_to_var(&mut fb, &h);
                            h.emit_chain_val(&mut fb, &regs, target_val);
                        }
                        CpuBranch::Cond(cond, target) => {
                            if is_idle {
                                regs.flush_boundary(&mut fb, &h);
                                cyc.flush_to_var(&mut fb, &h);
                                let taken_blk = fb.create_block();
                                let fall_blk = fb.create_block();
                                fb.ins().brif(cond, taken_blk, &[], fall_blk, &[]);

                                fb.switch_to_block(taken_blk);
                                regs.begin_block();
                                let ne = fb.use_var(h.v_next_event);
                                fb.def_var(h.v_cycles, ne);
                                let mut ds_cyc = CycleAcc::new(1);
                                if ds_needs_icache {
                                    emit_icache_check(&mut fb, &h, &regs, &mut ds_cyc, ds_pc, 0);
                                }
                                ds_cyc.add(1); // delay slot NOP
                                ds_cyc.flush_to_var(&mut fb, &h);
                                regs.flush_all(&mut fb, &h);
                                h.emit_return_imm(&mut fb, target, EXIT_EVENT);

                                fb.switch_to_block(fall_blk);
                                regs.begin_block();
                                let mut ds_cyc2 = CycleAcc::new(1);
                                if ds_needs_icache {
                                    emit_icache_check(&mut fb, &h, &regs, &mut ds_cyc2, ds_pc, 0);
                                }
                                ds_cyc2.add(1); // delay slot NOP
                                ds_cyc2.flush_to_var(&mut fb, &h);
                                if let Some(&fb_blk) = pc_blocks.get(&fall_pc) {
                                    fb.ins().jump(fb_blk, &[]);
                                } else {
                                    h.emit_chain_imm(&mut fb, &regs, fall_pc);
                                }
                            } else {
                                if ds_needs_icache {
                                    emit_icache_check(&mut fb, &h, &regs, &mut cyc, ds_pc, 0);
                                }
                                if op_can_exit_in_ds(ds_op) {
                                    regs.flush_boundary(&mut fb, &h);
                                    cyc.flush_to_var(&mut fb, &h);
                                    let taken_blk = fb.create_block();
                                    let fall_blk = fb.create_block();
                                    fb.ins().brif(cond, taken_blk, &[], fall_blk, &[]);

                                    fb.switch_to_block(taken_blk);
                                    regs.begin_block();
                                    let mut c1 = CycleAcc::new(1);
                                    let tv = fb.ins().iconst(types::I64, target as i64);
                                    emit_cpu_op(&mut fb, &h, &mut regs, &mut c1, ds_pc, ds_op, DS_TAKEN, tv, Some(target));
                                    c1.add(1);
                                    c1.flush_to_var(&mut fb, &h);
                                    if let Some(&tb) = pc_blocks.get(&target) {
                                        regs.flush_boundary(&mut fb, &h);
                                        fb.ins().jump(tb, &[]);
                                    } else {
                                        h.emit_chain_imm(&mut fb, &regs, target);
                                    }

                                    fb.switch_to_block(fall_blk);
                                    regs.begin_block();
                                    let mut c2 = CycleAcc::new(1);
                                    let fv = fb.ins().iconst(types::I64, fall_pc as i64);
                                    emit_cpu_op(&mut fb, &h, &mut regs, &mut c2, ds_pc, ds_op, DS_NOT_TAKEN, fv, Some(fall_pc));
                                    c2.add(1);
                                    c2.flush_to_var(&mut fb, &h);
                                    if let Some(&fb_blk) = pc_blocks.get(&fall_pc) {
                                        regs.flush_boundary(&mut fb, &h);
                                        fb.ins().jump(fb_blk, &[]);
                                    } else {
                                        h.emit_chain_imm(&mut fb, &regs, fall_pc);
                                    }
                                } else {
                                    let zero = fb.ins().iconst(types::I64, 0);
                                    emit_cpu_op(&mut fb, &h, &mut regs, &mut cyc, ds_pc, ds_op, DS_NONE, zero, None);
                                    cyc.add(1);
                                    regs.flush_boundary(&mut fb, &h);
                                    cyc.flush_to_var(&mut fb, &h);

                                    let taken_blk = match pc_blocks.get(&target) {
                                        Some(&b) => b,
                                        None => {
                                            let b = fb.create_block();
                                            let cur = fb.current_block().unwrap();
                                            fb.switch_to_block(b);
                                            h.emit_chain_imm(&mut fb, &regs, target);
                                            fb.switch_to_block(cur);
                                            b
                                        }
                                    };
                                    let fall_blk = match pc_blocks.get(&fall_pc) {
                                        Some(&b) => b,
                                        None => {
                                            let b = fb.create_block();
                                            let cur = fb.current_block().unwrap();
                                            fb.switch_to_block(b);
                                            h.emit_chain_imm(&mut fb, &regs, fall_pc);
                                            fb.switch_to_block(cur);
                                            b
                                        }
                                    };
                                    fb.ins().brif(cond, taken_blk, &[], fall_blk, &[]);
                                }
                            }
                        }
                    }
                    break;
                }

                // Normal straight-line instruction
                let next_pc = pc.wrapping_add(4);
                let zero = fb.ins().iconst(types::I64, 0);
                emit_cpu_op(&mut fb, &h, &mut regs, &mut cyc, pc, op, DS_NONE, zero, Some(next_pc));
                cyc.add(1);
                insn_count += 1;

                if leaders.contains(&next_pc) {
                    regs.flush_boundary(&mut fb, &h);
                    cyc.flush_to_var(&mut fb, &h);
                    fb.ins().jump(pc_blocks[&next_pc], &[]);
                    break;
                }
                pc = next_pc;
            }
        }

        fb.switch_to_block(ret_blk);
        fb.ins().return_(&[]);

        fb.seal_all_blocks();
        fb.finalize(self.module.target_config());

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

// ============================================================================
// CpuJit implementation (async background compiler pool + L1/page tables)
// ============================================================================

impl CpuJit {
    #[cold]
    #[inline(never)]
    pub fn new(sync_only: bool) -> Self {
        let use_async = !sync_only && std::env::var_os("GOPHER64_NO_ASYNC_JIT").is_none();
        let allow_tail_chain = !sync_only && std::env::var_os("GOPHER64_NO_TAIL_CHAIN").is_none();
        let mut trampoline_compiler = CpuCompiler::new("none", false);
        let trampoline = trampoline_compiler.compile_trampoline();
        let local_compiler = CpuCompiler::new("none", false);

        let active_epoch = Arc::new(AtomicU64::new(0));
        let mut job_txs = Vec::new();
        let mut workers = Vec::new();
        let result_rx = if !use_async {
            None
        } else {
            let (res_tx, res_rx) = mpsc::channel::<CompileResult>();
            let n_workers = std::thread::available_parallelism()
                .map(|n| n.get().saturating_sub(1))
                .unwrap_or(2)
                .clamp(1, 4);
            for idx in 0..n_workers {
                let (job_tx, job_rx) = mpsc::channel::<WorkerMsg>();
                let r_tx = res_tx.clone();
                let epoch_ref = Arc::clone(&active_epoch);
                let tail_flag = allow_tail_chain;
                let handle = std::thread::Builder::new()
                    .name(format!("gopher64-jit-{idx}"))
                    .spawn(move || {
                        let mut size_compiler = CpuCompiler::new("speed_and_size", false);
                        let mut opt_compiler = CpuCompiler::new("speed", false);
                        while let Ok(msg) = job_rx.recv() {
                            match msg {
                                WorkerMsg::Reset(ack) => {
                                    size_compiler = CpuCompiler::new("speed_and_size", false);
                                    opt_compiler = CpuCompiler::new("speed", false);
                                    let _ = ack.send(());
                                }
                                WorkerMsg::Compile(job) => {
                                    if job.epoch != epoch_ref.load(Ordering::Relaxed) {
                                        continue;
                                    }
                                    let page_base = job.entry_pc & !0xFFF;
                                    let leaders = discover_cpu_blocks(&job.page_bytes, &job.compiled_mask, job.entry_pc);
                                    let mut sorted_leaders: Vec<u64> = leaders.iter().copied().collect();
                                    sorted_leaders.sort_unstable();
                                    let (_, _, has_loop, _) = scan_superblock_gprs(&job.page_bytes, page_base, &sorted_leaders, &leaders);
                                    let compiler = if has_loop { &mut opt_compiler } else { &mut size_compiler };
                                    let (func, words_mask) = compiler.compile_superblock(
                                        &job.page_bytes,
                                        &job.compiled_mask,
                                        job.entry_pc,
                                        job.fr_mode,
                                        tail_flag,
                                    );
                                    let words_hash = hash_page_words(&job.page_bytes[..], &words_mask);
                                    if r_tx
                                        .send(CompileResult {
                                            entry_pc: job.entry_pc,
                                            epoch: job.epoch,
                                            page_epoch: job.page_epoch,
                                            func,
                                            words_mask,
                                            words_hash,
                                        })
                                        .is_err()
                                    {
                                        break;
                                    }
                                }
                            }
                        }
                    })
                    .expect("spawn CPU JIT compiler worker");
                job_txs.push(job_tx);
                workers.push(handle);
            }
            Some(res_rx)
        };

        let mut pages = Vec::with_capacity(CPU_JIT_PAGES);
        pages.resize_with(CPU_JIT_PAGES, || None);

        Self {
            _trampoline_compiler: trampoline_compiler,
            trampoline,
            local_compiler,
            job_txs,
            result_rx,
            workers,
            rr_worker: 0,
            active_epoch,
            epoch: 0,
            allow_tail_chain,
            budget_window_start: 0,
            budget_compiles: 0,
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

    /// Returns true iff every compiled 4-byte instruction word in `words_mask` is coherent
    /// between `icache` and `rdram` (ignoring mutable data words that share a 32-byte line).
    #[inline]
    fn icache_words_coherent(
        icache: &[device::cache::ICache; 512],
        rdram: &[u8],
        page_idx: usize,
        words_mask: &[u64; 16],
    ) -> bool {
        let page_phys = (page_idx as u64) << 12;
        let page_tag = (page_phys & !0xFFF) as u32;
        for chunk in 0..16 {
            let mut m = words_mask[chunk];
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                m &= m - 1;
                let wi = (chunk << 6) | bit;
                let phys_addr = page_phys | ((wi as u64) << 2);
                let ic_idx = ((phys_addr >> 5) & 0x1FF) as usize;
                let entry = &icache[ic_idx];
                if entry.valid && (entry.tag & 0x1FFF_FFFC) == page_tag {
                    let off = phys_addr as usize;
                    if off + 4 <= rdram.len() {
                        let w = u32::from_ne_bytes(rdram[off..off + 4].try_into().unwrap());
                        if entry.words[wi & 7] != w {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }

    /// Clear ONLY the compiled entries belonging to `page_idx` from the 65536-entry L1 table,
    /// avoiding a 1 MiB memset and cross-page tail-chain thrashing on single-page flushes.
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

    /// Install any finished background-compiled blocks into `pages`, `l1`, and code bitmaps,
    /// verifying that live RDRAM bytes still match `res.words_hash` so overlay reloads / DMAs
    /// during async compilation can NEVER install stale machine code!
    #[inline(always)]
    fn drain_results(
        &mut self,
        rdram: &[u8],
        icache: &[device::cache::ICache; 512],
        code_pages: &mut [u64; CPU_JIT_PAGE_WORDS],
        code_words: &mut [[u64; 16]; CPU_JIT_PAGES],
    ) {
        let Some(rx) = &self.result_rx else {
            return;
        };
        while let Ok(res) = rx.try_recv() {
            if res.epoch != self.epoch {
                self.orphaned_compiles += 1;
                continue;
            }
            let phys = res.entry_pc & 0x1FFF_FFFF;
            let page_idx = (phys >> 12) as usize;
            let word_idx = ((phys & 0xFFF) >> 2) as usize;
            let Some(page) = &mut self.pages[page_idx] else {
                self.orphaned_compiles += 1;
                continue;
            };
            if page.epoch != res.page_epoch {
                self.orphaned_compiles += 1;
                continue;
            }
            page.queued_mask[word_idx >> 6] &= !(1u64 << (word_idx & 63));
            let live_hash = Self::hash_rdram_page_words(rdram, page_idx, &res.words_mask);
            if live_hash != res.words_hash
                || !Self::icache_words_coherent(icache, rdram, page_idx, &res.words_mask)
            {
                // RDRAM overlay changed or I-Cache holds stale un-invalidated words: discard!
                self.orphaned_compiles += 1;
                continue;
            }
            if page.entries[word_idx] == 0 {
                page.compiled_count = page.compiled_count.saturating_add(1);
            }
            page.entries[word_idx] = res.func;
            page.compiled_mask[word_idx >> 6] |= 1u64 << (word_idx & 63);
            for k in 0..16 {
                page.code_words[k] |= res.words_mask[k];
                code_words[page_idx][k] |= res.words_mask[k];
            }
            code_pages[page_idx >> 6] |= 1u64 << (page_idx & 63);
            page.words_hash = Self::hash_rdram_page_words(rdram, page_idx, &page.code_words);

            let l1_idx = ((res.entry_pc >> 2) as usize) & L1_CACHE_MASK;
            self.l1[l1_idx].func = res.func;
            self.l1[l1_idx].pc = res.entry_pc;

            self.stat_compiles += 1;
            if self.stats_enabled && self.stat_compiles % 500 == 0 {
                eprintln!(
                    "[CPU-JIT] compiles={} page_flushes={} false_dirty={} flush_alls={} reclaims={} last_pc={:#x}",
                    self.stat_compiles, self.stat_flushes, self.stat_false_dirty, self.stat_flush_alls, self.stat_reclaims, res.entry_pc
                );
            }
        }
    }

    /// Reclaim executable `JITModule` memory in workers and `local_compiler` once enough
    /// orphaned blocks accumulate, keeping memory strictly bounded over long play sessions.
    #[cold]
    #[inline(never)]
    fn reclaim_code_cache(
        &mut self,
        code_pages: &mut [u64; CPU_JIT_PAGE_WORDS],
        code_words: &mut [[u64; 16]; CPU_JIT_PAGES],
        dirty_pages: &mut [u64; CPU_JIT_PAGE_WORDS],
    ) {
        self.stat_reclaims += 1;
        self.epoch = self.epoch.wrapping_add(1);
        self.active_epoch.store(self.epoch, Ordering::Relaxed);
        self.l1.fill(L1Entry { pc: EMPTY_L1_PC, func: 0 });
        for page in &mut self.pages {
            *page = None;
        }
        *code_pages = [0; CPU_JIT_PAGE_WORDS];
        code_words.fill([0; 16]);
        *dirty_pages = [0; CPU_JIT_PAGE_WORDS];
        if let Some(rx) = &self.result_rx {
            while rx.try_recv().is_ok() {}
        }
        for tx in &self.job_txs {
            let (ack_tx, ack_rx) = mpsc::sync_channel(1);
            if tx.send(WorkerMsg::Reset(ack_tx)).is_ok() {
                let _ = ack_rx.recv();
            }
        }
        self.local_compiler = CpuCompiler::new("none", false);
        self.orphaned_compiles = 0;
    }

    #[cold]
    #[inline(never)]
    fn flush_dirty(
        &mut self,
        rdram: &[u8],
        icache: &[device::cache::ICache; 512],
        code_pages: &mut [u64; CPU_JIT_PAGE_WORDS],
        code_words: &mut [[u64; 16]; CPU_JIT_PAGES],
        dirty_pages: &mut [u64; CPU_JIT_PAGE_WORDS],
        invalidate_all: &mut bool,
        verify_all: &mut bool,
    ) {
        if *invalidate_all {
            self.stat_flush_alls += 1;
            self.epoch = self.epoch.wrapping_add(1);
            self.active_epoch.store(self.epoch, Ordering::Relaxed);
            self.l1.fill(L1Entry { pc: EMPTY_L1_PC, func: 0 });
            for page in &mut self.pages {
                if let Some(p) = page.take() {
                    self.orphaned_compiles += p.compiled_count as u64;
                }
            }
            *code_pages = [0; CPU_JIT_PAGE_WORDS];
            code_words.fill([0; 16]);
            *dirty_pages = [0; CPU_JIT_PAGE_WORDS];
            *invalidate_all = false;
            *verify_all = false;
            if self.orphaned_compiles >= MAX_ORPHANED_COMPILES {
                self.reclaim_code_cache(code_pages, code_words, dirty_pages);
            }
            return;
        }

        // On savestate/rollback load: mark all active code pages dirty so the exact-word
        // check below only flushes pages whose compiled instruction words actually changed.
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
                        if live == page.words_hash
                            && Self::icache_words_coherent(icache, rdram, page_idx, &page.code_words)
                        {
                            // False-positive dirty (e.g. mutable data sharing a 32-byte line with
                            // code, or CACHE/savestate on unchanged code): keep compiled code intact!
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
                    page.epoch = page.epoch.wrapping_add(1);
                    page.entries.fill(0);
                    page.compiled_mask = [0; 16];
                    page.queued_mask = [0; 16];
                    page.hits.fill(0);
                }
                if let Some(cm) = compiled_to_clear {
                    self.clear_page_from_l1(page_idx, &cm);
                }
                code_pages[w] &= !(1u64 << bit);
                code_words[page_idx] = [0; 16];
                self.stat_flushes += 1;
            }
        }
        if self.orphaned_compiles >= MAX_ORPHANED_COMPILES {
            self.reclaim_code_cache(code_pages, code_words, dirty_pages);
        }
    }

    /// Look up a compiled block or queue it asynchronously for background 2-tier compilation
    /// (falls back to capped synchronous compilation when `GOPHER64_NO_ASYNC_JIT=1`).
    #[inline(always)]
    fn lookup_or_queue(
        &mut self,
        rdram: &[u8],
        icache: &[device::cache::ICache; 512],
        code_pages: &mut [u64; CPU_JIT_PAGE_WORDS],
        code_words: &mut [[u64; 16]; CPU_JIT_PAGES],
        entry_pc: u64,
        fr_mode: bool,
        cur_cycles: u64,
    ) -> usize {
        self.drain_results(rdram, icache, code_pages, code_words);

        let phys = entry_pc & 0x1FFF_FFFF;
        let page_idx = (phys >> 12) as usize;
        let word_idx = ((phys & 0xFFF) >> 2) as usize;

        let page = self.pages[page_idx].get_or_insert_with(|| CpuPage {
            entries: Box::new([0; WORDS_PER_PAGE]),
            compiled_mask: [0; 16],
            queued_mask: [0; 16],
            code_words: [0; 16],
            hits: Box::new([0; WORDS_PER_PAGE]),
            epoch: 0,
            compiled_count: 0,
            flush_count: 0,
            words_hash: 0,
        });

        let func = page.entries[word_idx];
        if func != 0 {
            let l1_idx = ((entry_pc >> 2) as usize) & L1_CACHE_MASK;
            self.l1[l1_idx].func = func;
            self.l1[l1_idx].pc = entry_pc;
            return func;
        }

        let c = page.hits[word_idx].saturating_add(1);
        page.hits[word_idx] = c;

        if !self.job_txs.is_empty() {
            // Back off compilation on genuinely self-modifying pages so hot SMC never saturates workers.
            let threshold = if page.flush_count >= 16 {
                128
            } else {
                ASYNC_COMPILE_THRESHOLD
            };
            if c >= threshold {
                let qword = word_idx >> 6;
                let qbit = 1u64 << (word_idx & 63);
                if (page.queued_mask[qword] & qbit) == 0 {
                    page.queued_mask[qword] |= qbit;
                    let job = CompileJob {
                        entry_pc,
                        fr_mode,
                        epoch: self.epoch,
                        page_epoch: page.epoch,
                        page_bytes: copy_page_bytes(rdram, page_idx),
                        compiled_mask: page.compiled_mask,
                    };
                    let tx = &self.job_txs[self.rr_worker % self.job_txs.len()];
                    self.rr_worker = self.rr_worker.wrapping_add(1);
                    let _ = tx.send(WorkerMsg::Compile(job));
                }
            }
            return 0;
        }

        // Single-threaded synchronous compilation fallback with per-frame cap
        if c < COMPILE_THRESHOLD {
            return 0;
        }
        if cur_cycles.saturating_sub(self.budget_window_start) >= CYCLES_PER_FRAME {
            self.budget_window_start = cur_cycles;
            self.budget_compiles = 0;
        }
        if self.budget_compiles >= MAX_COMPILES_PER_FRAME {
            return 0;
        }
        self.budget_compiles += 1;

        let compiled_mask = page.compiled_mask;
        let page_bytes = copy_page_bytes(rdram, page_idx);
        let (f, words_mask) = self.local_compiler.compile_superblock(
            &page_bytes,
            &compiled_mask,
            entry_pc,
            fr_mode,
            self.allow_tail_chain,
        );
        if !Self::icache_words_coherent(icache, rdram, page_idx, &words_mask) {
            self.orphaned_compiles += 1;
            return 0;
        }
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
        page.words_hash = Self::hash_rdram_page_words(rdram, page_idx, &page.code_words);

        let l1_idx = ((entry_pc >> 2) as usize) & L1_CACHE_MASK;
        self.l1[l1_idx].func = f;
        self.l1[l1_idx].pc = entry_pc;

        self.stat_compiles += 1;
        if self.stats_enabled && self.stat_compiles % 500 == 0 {
            eprintln!(
                "[CPU-JIT] compiles={} page_flushes={} false_dirty={} flush_alls={} reclaims={} last_pc={:#x}",
                self.stat_compiles, self.stat_flushes, self.stat_false_dirty, self.stat_flush_alls, self.stat_reclaims, entry_pc
            );
        }
        f
    }

    /// Synchronous compile for lockstep differential verification (`GOPHER64_VERIFY_CPU_JIT=1`).
    fn get_or_compile_sync(
        &mut self,
        rdram: &[u8],
        icache: &[device::cache::ICache; 512],
        code_pages: &mut [u64; CPU_JIT_PAGE_WORDS],
        code_words: &mut [[u64; 16]; CPU_JIT_PAGES],
        entry_pc: u64,
        fr_mode: bool,
        allow_tail_chain: bool,
    ) -> usize {
        let phys = entry_pc & 0x1FFF_FFFF;
        let page_idx = (phys >> 12) as usize;
        let word_idx = ((phys & 0xFFF) >> 2) as usize;

        if let Some(page) = &self.pages[page_idx] {
            let f = page.entries[word_idx];
            if f != 0 {
                if allow_tail_chain {
                    let l1_idx = ((entry_pc >> 2) as usize) & L1_CACHE_MASK;
                    self.l1[l1_idx].func = f;
                    self.l1[l1_idx].pc = entry_pc;
                }
                return f;
            }
        }
        let mut entry_words = [0u64; 16];
        entry_words[word_idx >> 6] = 1u64 << (word_idx & 63);
        if !Self::icache_words_coherent(icache, rdram, page_idx, &entry_words) {
            return 0;
        }
        let page_bytes = copy_page_bytes(rdram, page_idx);
        let compiled_mask = self.pages[page_idx]
            .as_ref()
            .map(|p| p.compiled_mask)
            .unwrap_or([0; 16]);
        let (f, words_mask) = self.local_compiler.compile_superblock(
            &page_bytes,
            &compiled_mask,
            entry_pc,
            fr_mode,
            allow_tail_chain,
        );
        if !Self::icache_words_coherent(icache, rdram, page_idx, &words_mask) {
            self.orphaned_compiles += 1;
            return 0;
        }
        let page = self.pages[page_idx].get_or_insert_with(|| CpuPage {
            entries: Box::new([0; WORDS_PER_PAGE]),
            compiled_mask: [0; 16],
            queued_mask: [0; 16],
            code_words: [0; 16],
            hits: Box::new([0; WORDS_PER_PAGE]),
            epoch: 0,
            compiled_count: 0,
            flush_count: 0,
            words_hash: 0,
        });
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
        page.words_hash = Self::hash_rdram_page_words(rdram, page_idx, &page.code_words);
        if allow_tail_chain {
            let l1_idx = ((entry_pc >> 2) as usize) & L1_CACHE_MASK;
            self.l1[l1_idx].func = f;
            self.l1[l1_idx].pc = entry_pc;
        }
        f
    }
}

/// True iff `op` is emitted purely inline with zero possibility of early block exit or exception
/// (no DCache/MMIO slow path, no `emit_exec_helper`). Any delay-slot op where this is false MUST
/// split on the branch condition so `ds_tag`, `ds_target`, and `after_pc` are exact!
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
                16 => matches!(funct, 0..=7 | 33 | 48..=63),
                17 => matches!(funct, 0..=7 | 32 | 48..=63),
                20 | 21 => matches!(funct, 32 | 33),
                _ => false,
            }
        }
        _ => false,
    }
}

fn op_can_exit_in_ds(op: u32) -> bool {
    !op_is_pure_inline(op)
}

// ============================================================================
// IR emission helpers
// ============================================================================

struct CpuHelpers {
    fr_mode: bool,
    allow_tail_chain: bool,
    ptr_ty: Type,
    tail_sig: cranelift_codegen::ir::SigRef,
    dev_ptr: Value,
    ctx_ptr: Value,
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
    off_icache: i32,
    off_icache_valid: i32,
    off_icache_tag: i32,
    icache_stride: i32,
    off_dcache: i32,
    off_dcache_valid: i32,
    off_dcache_dirty: i32,
    off_dcache_tag: i32,
    off_dcache_words: i32,
    dcache_stride: i64,
    off_jit_dirty: i32,
    off_ctx_cycles: i32,
    off_ctx_next_event: i32,
    off_ctx_pc: i32,
    off_ctx_exit: i32,
    v_cycles: Variable,
    v_next_event: Variable,
    h_icache_fill: cranelift_codegen::ir::FuncRef,
    h_mem_slow: cranelift_codegen::ir::FuncRef,
    h_mtc0: cranelift_codegen::ir::FuncRef,
    h_exec_op: cranelift_codegen::ir::FuncRef,
    h_c_cond_s: cranelift_codegen::ir::FuncRef,
    h_c_cond_d: cranelift_codegen::ir::FuncRef,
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

    /// Direct static block chaining via `CallConv::Tail` + `return_call_indirect`.
    /// On L1 hit (`slot.pc == pc` with `cycles <= next_event` and `!cpu_any_dirty`), jumps
    /// straight to the next compiled superblock with zero stack growth and zero return to Rust!
    fn emit_chain_imm(&self, fb: &mut FunctionBuilder, regs: &SsaGprCache, pc: u64) {
        regs.flush_all_nonmut(fb, self);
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
            &[self.dev_ptr, self.ctx_ptr, cur_c, cur_ne, self.l1_ptr],
        );

        fb.switch_to_block(miss_blk);
        self.emit_return_imm(fb, pc, EXIT_CONTINUE);
    }

    /// Indirect block chaining (`jr $ra`, `jalr`) via inline L1 lookup + `return_call_indirect`.
    fn emit_chain_val(&self, fb: &mut FunctionBuilder, regs: &SsaGprCache, pc_val: Value) {
        regs.flush_all_nonmut(fb, self);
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
            &[self.dev_ptr, self.ctx_ptr, cur_c, cur_ne, self.l1_ptr],
        );

        fb.switch_to_block(miss_blk);
        self.emit_return_val(fb, pc_val, EXIT_CONTINUE);
    }

    /// Byte offset of 32-bit FPU word `idx` inside `device.cpu.cop1.fgr` (little-endian host).
    fn fgr_word_offset(&self, idx: usize) -> i32 {
        if self.fr_mode {
            self.off_fgr + (idx as i32) * 8
        } else {
            self.off_fgr + ((idx & !1) as i32) * 8 + ((idx & 1) as i32) * 4
        }
    }

    /// Byte offset of `fs` register inside `device.cpu.cop1.fgr` (respects `Status.FR`).
    fn fgr_fs_offset(&self, fs: usize) -> i32 {
        let idx = if self.fr_mode { fs } else { fs & !1 };
        self.off_fgr + (idx as i32) * 8
    }

    /// Byte offset of `ft` or `fd` register inside `device.cpu.cop1.fgr`.
    fn fgr_raw_offset(&self, idx: usize) -> i32 {
        self.off_fgr + (idx as i32) * 8
    }
}

#[derive(Copy, Clone)]
struct CycleAcc {
    pending: u64,
    block_slack: u32,
}

impl CycleAcc {
    fn new(block_slack: u32) -> Self {
        Self {
            pending: 0,
            block_slack,
        }
    }

    fn add(&mut self, n: u64) {
        self.pending += n;
    }

    fn flush_to_var(&mut self, fb: &mut FunctionBuilder, h: &CpuHelpers) {
        if self.pending != 0 {
            let cur = fb.use_var(h.v_cycles);
            let next = fb.ins().iadd_imm_s(cur, self.pending as i64);
            fb.def_var(h.v_cycles, next);
            self.pending = 0;
        }
    }

    fn flush_to_ctx(&mut self, fb: &mut FunctionBuilder, h: &CpuHelpers) {
        self.flush_to_var(fb, h);
        let c = fb.use_var(h.v_cycles);
        fb.ins()
            .store(MemFlagsData::new().with_notrap(), c, h.ctx_ptr, h.off_ctx_cycles);
    }
}

/// Hybrid GPR register cache:
/// - Cross-block SSA (`is_ssa = true`) for tight loops (`<= 7` GPRs, fits in host regs with 0 spills).
/// - Lazy per-block caching (`is_ssa = false`) for wide/branching blocks (zero spurious prologue loads
///   or exit stores on untaken paths).
struct SsaGprCache {
    is_ssa: bool,
    vars: [Option<Variable>; 32],
    used_mask: u32,
    written_mask: u32,
    vals: [Option<Value>; 32],
    dirty: u32,
}

impl SsaGprCache {
    fn init_ssa(fb: &mut FunctionBuilder, h: &CpuHelpers, used_mask: u32, written_mask: u32) -> Self {
        let trusted = MemFlagsData::new().with_notrap();
        let mut vars = [None; 32];
        let mut mask = used_mask & !1;
        while mask != 0 {
            let r = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let v = fb.declare_var(types::I64);
            let init_val = fb
                .ins()
                .load(types::I64, trusted, h.dev_ptr, h.off_gpr + (r as i32) * 8);
            fb.def_var(v, init_val);
            vars[r] = Some(v);
        }
        Self {
            is_ssa: true,
            vars,
            used_mask: used_mask & !1,
            written_mask: written_mask & !1,
            vals: [None; 32],
            dirty: 0,
        }
    }

    fn init_lazy() -> Self {
        Self {
            is_ssa: false,
            vars: [None; 32],
            used_mask: 0,
            written_mask: 0,
            vals: [None; 32],
            dirty: 0,
        }
    }

    fn begin_block(&mut self) {
        if !self.is_ssa {
            self.vals = [None; 32];
            self.dirty = 0;
        }
    }

    fn read(&mut self, fb: &mut FunctionBuilder, h: &CpuHelpers, r: usize) -> Value {
        if r == 0 {
            return fb.ins().iconst(types::I64, 0);
        }
        if self.is_ssa {
            if let Some(v) = self.vars[r] {
                return fb.use_var(v);
            }
            return fb.ins().load(
                types::I64,
                MemFlagsData::new().with_notrap(),
                h.dev_ptr,
                h.off_gpr + (r as i32) * 8,
            );
        }
        if let Some(v) = self.vals[r] {
            return v;
        }
        let v = fb.ins().load(
            types::I64,
            MemFlagsData::new().with_notrap(),
            h.dev_ptr,
            h.off_gpr + (r as i32) * 8,
        );
        self.vals[r] = Some(v);
        v
    }

    fn write(&mut self, fb: &mut FunctionBuilder, h: &CpuHelpers, r: usize, val: Value) {
        if r == 0 {
            return;
        }
        if self.is_ssa {
            if let Some(v) = self.vars[r] {
                fb.def_var(v, val);
            } else {
                fb.ins().store(
                    MemFlagsData::new().with_notrap(),
                    val,
                    h.dev_ptr,
                    h.off_gpr + (r as i32) * 8,
                );
            }
            return;
        }
        self.vals[r] = Some(val);
        self.dirty |= 1u32 << r;
    }

    /// Flush before an internal basic-block jump (no-op in SSA loop mode!).
    fn flush_boundary(&mut self, fb: &mut FunctionBuilder, h: &CpuHelpers) {
        if !self.is_ssa {
            self.flush_all(fb, h);
        }
    }

    fn flush_all(&mut self, fb: &mut FunctionBuilder, h: &CpuHelpers) {
        self.flush_all_nonmut(fb, h);
        if !self.is_ssa {
            self.dirty = 0;
        }
    }

    /// Flush without clearing `dirty` (for cold branches that merge back or return early).
    fn flush_all_nonmut(&self, fb: &mut FunctionBuilder, h: &CpuHelpers) {
        let trusted = MemFlagsData::new().with_notrap();
        if self.is_ssa {
            let mut mask = self.written_mask;
            while mask != 0 {
                let r = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                if let Some(v) = self.vars[r] {
                    let val = fb.use_var(v);
                    fb.ins()
                        .store(trusted, val, h.dev_ptr, h.off_gpr + (r as i32) * 8);
                }
            }
        } else {
            let mut mask = self.dirty;
            while mask != 0 {
                let r = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                if let Some(v) = self.vals[r] {
                    fb.ins()
                        .store(trusted, v, h.dev_ptr, h.off_gpr + (r as i32) * 8);
                }
            }
        }
    }

    fn reload_all(&mut self, fb: &mut FunctionBuilder, h: &CpuHelpers) {
        if self.is_ssa {
            let trusted = MemFlagsData::new().with_notrap();
            let mut mask = self.used_mask;
            while mask != 0 {
                let r = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                if let Some(v) = self.vars[r] {
                    let val = fb
                        .ins()
                        .load(types::I64, trusted, h.dev_ptr, h.off_gpr + (r as i32) * 8);
                    fb.def_var(v, val);
                }
            }
        } else {
            self.vals = [None; 32];
            self.dirty = 0;
        }
    }
}

fn emit_icache_check(
    fb: &mut FunctionBuilder,
    h: &CpuHelpers,
    regs: &SsaGprCache,
    cyc: &mut CycleAcc,
    virt_pc: u64,
    remaining_cycles: u32,
) {
    let trusted = MemFlagsData::new().with_notrap();
    let phys = virt_pc & 0x1FFF_FFFF;
    let line = ((virt_pc >> 5) & 0x1FF) as i32;
    let expected_tag = (phys & !0xFFF) as u32;
    let line_base = h.off_icache + line * h.icache_stride;

    let valid = fb.ins().load(types::I8, trusted, h.dev_ptr, line_base + h.off_icache_valid);
    let tag = fb.ins().load(types::I32, trusted, h.dev_ptr, line_base + h.off_icache_tag);
    let tag_masked = fb.ins().band_imm_s(tag, 0x1fff_fffc);
    let tag_ok = fb.ins().icmp_imm_s(IntCC::Equal, tag_masked, expected_tag as i64);
    let valid_ok = fb.ins().icmp_imm_s(IntCC::NotEqual, valid, 0);
    let hit = fb.ins().band(valid_ok, tag_ok);

    let hit_blk = fb.create_block();
    let miss_blk = fb.create_block();
    fb.ins().brif(hit, hit_blk, &[], miss_blk, &[]);

    fb.switch_to_block(miss_blk);
    // Flush pending cycles (and modified GPRs if early exit is possible) ONLY on the cold miss path!
    if remaining_cycles > 0 {
        regs.flush_all_nonmut(fb, h);
    }
    let mut miss_cyc = *cyc;
    miss_cyc.flush_to_ctx(fb, h);
    let line_v = fb.ins().iconst(types::I32, line as i64);
    let pc_v = fb.ins().iconst(types::I64, virt_pc as i64);
    let rem_v = fb.ins().iconst(types::I32, remaining_cycles as i64);
    let call = fb
        .ins()
        .call(h.h_icache_fill, &[h.dev_ptr, h.ctx_ptr, line_v, pc_v, rem_v]);
    let exited = fb.inst_results(call)[0];
    let new_c = fb.ins().load(types::I64, trusted, h.ctx_ptr, h.off_ctx_cycles);
    let adjusted = if cyc.pending != 0 {
        fb.ins().iadd_imm_s(new_c, -(cyc.pending as i64))
    } else {
        new_c
    };
    fb.def_var(h.v_cycles, adjusted);
    if remaining_cycles > 0 {
        fb.ins().brif(exited, h.ret_blk, &[], hit_blk, &[]);
    } else {
        fb.ins().jump(hit_blk, &[]);
    }

    fb.switch_to_block(hit_blk);
}

enum CpuBranch {
    Always(u64),
    Indirect(Value, Option<usize>), // target, optional link_rd
    Cond(Value, u64),
}

fn emit_cpu_branch_eval(
    fb: &mut FunctionBuilder,
    h: &CpuHelpers,
    regs: &mut SsaGprCache,
    pc: u64,
    op: u32,
) -> CpuBranch {
    let rs = ((op >> 21) & 0x1F) as usize;
    let rt = ((op >> 16) & 0x1F) as usize;
    let rd = ((op >> 11) & 0x1F) as usize;
    let link_pc = pc.wrapping_add(8);

    match op >> 26 {
        0 => match op & 0x3F {
            8 => CpuBranch::Indirect(regs.read(fb, h, rs), None),
            9 => CpuBranch::Indirect(regs.read(fb, h, rs), if rd != 0 { Some(rd) } else { None }),
            _ => unreachable!(),
        },
        1 => {
            let target = branch_target_u64(pc, op).unwrap();
            let a = regs.read(fb, h, rs);
            let cond = match rt {
                0 | 2 => fb.ins().icmp_imm_s(IntCC::SignedLessThan, a, 0),
                1 | 3 => fb.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, a, 0),
                16 | 18 => {
                    let c = fb.ins().icmp_imm_s(IntCC::SignedLessThan, a, 0);
                    let lp = fb.ins().iconst(types::I64, link_pc as i64);
                    regs.write(fb, h, 31, lp);
                    c
                }
                17 | 19 => {
                    let c = fb.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, a, 0);
                    let lp = fb.ins().iconst(types::I64, link_pc as i64);
                    regs.write(fb, h, 31, lp);
                    c
                }
                _ => unreachable!(),
            };
            CpuBranch::Cond(cond, target)
        }
        2 => CpuBranch::Always(branch_target_u64(pc, op).unwrap()),
        3 => {
            let lp = fb.ins().iconst(types::I64, link_pc as i64);
            regs.write(fb, h, 31, lp);
            CpuBranch::Always(branch_target_u64(pc, op).unwrap())
        }
        4 | 20 => {
            let a = regs.read(fb, h, rs);
            let b = regs.read(fb, h, rt);
            let c = fb.ins().icmp(IntCC::Equal, a, b);
            CpuBranch::Cond(c, branch_target_u64(pc, op).unwrap())
        }
        5 | 21 => {
            let a = regs.read(fb, h, rs);
            let b = regs.read(fb, h, rt);
            let c = fb.ins().icmp(IntCC::NotEqual, a, b);
            CpuBranch::Cond(c, branch_target_u64(pc, op).unwrap())
        }
        6 | 22 => {
            let a = regs.read(fb, h, rs);
            let c = fb.ins().icmp_imm_s(IntCC::SignedLessThanOrEqual, a, 0);
            CpuBranch::Cond(c, branch_target_u64(pc, op).unwrap())
        }
        7 | 23 => {
            let a = regs.read(fb, h, rs);
            let c = fb.ins().icmp_imm_s(IntCC::SignedGreaterThan, a, 0);
            CpuBranch::Cond(c, branch_target_u64(pc, op).unwrap())
        }
        17 => {
            // BC1F / BC1T / BC1FL / BC1TL
            let trusted = MemFlagsData::new().with_notrap();
            let fcr31 = fb.ins().load(types::I32, trusted, h.dev_ptr, h.off_fcr31);
            let bit = fb.ins().band_imm_s(fcr31, device::cop1::FCR31_CMP_BIT as i64);
            let is_true = (rt & 1) != 0;
            let c = if is_true {
                fb.ins().icmp_imm_s(IntCC::NotEqual, bit, 0)
            } else {
                fb.ins().icmp_imm_s(IntCC::Equal, bit, 0)
            };
            CpuBranch::Cond(c, branch_target_u64(pc, op).unwrap())
        }
        _ => unreachable!(),
    }
}

/// Compact 3-block branchless KSEG0 RDRAM DCache read fast-path.
/// Keeps loaded GPR values in host SSA registers via `merge_blk` parameter.
#[allow(clippy::too_many_arguments)]
fn emit_dcache_load(
    fb: &mut FunctionBuilder,
    h: &CpuHelpers,
    regs: &mut SsaGprCache,
    cyc: &mut CycleAcc,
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
    let virt = if imm == 0 { base } else { fb.ins().iadd_imm_s(base, imm) };

    // Branchless check: sign-extended aligned KSEG0 RDRAM AND DCache hit (line_idx is in 0..512)
    let kseg0_mask: u64 = match kind {
        MEM_LB | MEM_LBU => 0xFFFF_FFFF_FF00_0000,
        MEM_LH | MEM_LHU => 0xFFFF_FFFF_FF00_0001,
        _ => 0xFFFF_FFFF_FF00_0003,
    };
    let seg = fb.ins().band_imm_s(virt, kseg0_mask as i64);
    let is_kseg0 = fb.ins().icmp_imm_s(IntCC::Equal, seg, 0xFFFF_FFFF_8000_0000u64 as i64);

    let phys_raw = fb.ins().band_imm_s(virt, 0x1FFF_FFFF);
    let phys_aligned = match kind {
        MEM_LB | MEM_LBU | MEM_LH | MEM_LHU => fb.ins().band_imm_s(phys_raw, !3i64),
        _ => phys_raw,
    };
    let line_idx = {
        let s = fb.ins().ushr_imm_s(virt, 4);
        fb.ins().band_imm_s(s, 0x1FF)
    };
    let line_off = fb.ins().imul_imm_s(line_idx, h.dcache_stride);
    let line_ptr = fb.ins().iadd(h.dev_ptr, line_off);

    let valid = fb.ins().load(types::I8, trusted, line_ptr, h.off_dcache + h.off_dcache_valid);
    let tag = fb.ins().load(types::I32, trusted, line_ptr, h.off_dcache + h.off_dcache_tag);
    let tag_masked = fb.ins().band_imm_s(tag, 0x1fff_fffc);
    let phys32 = fb.ins().ireduce(types::I32, phys_aligned);
    let expected_tag = fb.ins().band_imm_s(phys32, !0xFFFi64);

    let v_ok = fb.ins().icmp_imm_s(IntCC::NotEqual, valid, 0);
    let t_ok = fb.ins().icmp(IntCC::Equal, tag_masked, expected_tag);
    let vt_ok = fb.ins().band(v_ok, t_ok);
    let fast_hit = fb.ins().band(is_kseg0, vt_ok);

    let hit_blk = fb.create_block();
    let slow_blk = fb.create_block();
    let merge_blk = fb.create_block();
    let returns_gpr = kind != MEM_LWC1 && rt != 0;
    if returns_gpr {
        fb.append_block_param(merge_blk, types::I64);
    }

    fb.ins().brif(fast_hit, hit_blk, &[], slow_blk, &[]);

    // --- Fast DCache HIT (+1 cycle folded into CycleAcc::pending -> 0 extra add insns!) ---
    fb.switch_to_block(hit_blk);
    let word_off = fb.ins().band_imm_s(phys_aligned, 0xC);
    let word_ptr = fb.ins().iadd(line_ptr, word_off);
    let word = fb.ins().load(types::I32, trusted, word_ptr, h.off_dcache + h.off_dcache_words);

    if kind == MEM_LWC1 {
        let foff = h.fgr_word_offset(rt);
        fb.ins().store(trusted, word, h.dev_ptr, foff);
        fb.ins().jump(merge_blk, &[]);
    } else if rt != 0 {
        let res = match kind {
            MEM_LW => fb.ins().sextend(types::I64, word),
            MEM_LWU => fb.ins().uextend(types::I64, word),
            MEM_LB | MEM_LBU => {
                let b0 = fb.ins().band_imm_s(phys_raw, 3);
                let b1 = fb.ins().bxor_imm_s(b0, 3);
                let shift = fb.ins().ishl_imm_s(b1, 3);
                let shift32 = fb.ins().ireduce(types::I32, shift);
                let shifted = fb.ins().ushr(word, shift32);
                let byte = fb.ins().ireduce(types::I8, shifted);
                if kind == MEM_LB {
                    fb.ins().sextend(types::I64, byte)
                } else {
                    fb.ins().uextend(types::I64, byte)
                }
            }
            MEM_LH | MEM_LHU => {
                let h0 = fb.ins().band_imm_s(phys_raw, 2);
                let h1 = fb.ins().bxor_imm_s(h0, 2);
                let shift = fb.ins().ishl_imm_s(h1, 3);
                let shift32 = fb.ins().ireduce(types::I32, shift);
                let shifted = fb.ins().ushr(word, shift32);
                let half = fb.ins().ireduce(types::I16, shifted);
                if kind == MEM_LH {
                    fb.ins().sextend(types::I64, half)
                } else {
                    fb.ins().uextend(types::I64, half)
                }
            }
            _ => unreachable!(),
        };
        fb.ins().jump(merge_blk, &[res.into()]);
    } else {
        fb.ins().jump(merge_blk, &[]);
    }

    // --- Slow path (KSEG0 DCache miss OR KSEG1/MMIO/TLB) ---
    fb.switch_to_block(slow_blk);
    regs.flush_all_nonmut(fb, h);
    let mut miss_cyc = *cyc;
    miss_cyc.flush_to_ctx(fb, h);

    let meta = (kind as u32) | ((ds_tag as u32) << 8) | ((cyc.block_slack.min(0xFFFF)) << 16);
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
    // Adjust v_cycles so after merge_blk + cyc.add(1), true cycles == new_c!
    let adj_c = fb.ins().iadd_imm_s(new_c, -((cyc.pending + 1) as i64));
    fb.def_var(h.v_cycles, adj_c);
    fb.def_var(h.v_next_event, new_ne);

    if returns_gpr {
        let slow_val = fb.ins().load(types::I64, trusted, h.dev_ptr, h.off_gpr + (rt as i32) * 8);
        fb.ins().brif(exited, h.ret_blk, &[], merge_blk, &[slow_val.into()]);
    } else {
        fb.ins().brif(exited, h.ret_blk, &[], merge_blk, &[]);
    }

    fb.switch_to_block(merge_blk);
    cyc.add(1); // +1 DCache read hit cycle (deferred at compile time!)
    if returns_gpr {
        let val = fb.block_params(merge_blk)[0];
        regs.write(fb, h, rt, val);
    }
}

/// Compact 3-block branchless KSEG0 RDRAM DCache store fast-path.
#[allow(clippy::too_many_arguments)]
fn emit_dcache_store(
    fb: &mut FunctionBuilder,
    h: &CpuHelpers,
    regs: &mut SsaGprCache,
    cyc: &mut CycleAcc,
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
    let virt = if imm == 0 { base } else { fb.ins().iadd_imm_s(base, imm) };

    let store_val32 = if kind == MEM_SWC1 {
        let foff = h.fgr_word_offset(rt);
        fb.ins().load(types::I32, trusted, h.dev_ptr, foff)
    } else {
        let v64 = regs.read(fb, h, rt);
        fb.ins().ireduce(types::I32, v64)
    };

    let kseg0_mask: u64 = match kind {
        MEM_SB => 0xFFFF_FFFF_FF00_0000,
        MEM_SH => 0xFFFF_FFFF_FF00_0001,
        _ => 0xFFFF_FFFF_FF00_0003,
    };
    let seg = fb.ins().band_imm_s(virt, kseg0_mask as i64);
    let is_kseg0 = fb.ins().icmp_imm_s(IntCC::Equal, seg, 0xFFFF_FFFF_8000_0000u64 as i64);

    let phys_raw = fb.ins().band_imm_s(virt, 0x1FFF_FFFF);
    let phys_aligned = match kind {
        MEM_SB | MEM_SH => fb.ins().band_imm_s(phys_raw, !3i64),
        _ => phys_raw,
    };

    let line_idx = {
        let s = fb.ins().ushr_imm_s(virt, 4);
        fb.ins().band_imm_s(s, 0x1FF)
    };
    let line_off = fb.ins().imul_imm_s(line_idx, h.dcache_stride);
    let line_ptr = fb.ins().iadd(h.dev_ptr, line_off);

    let valid = fb.ins().load(types::I8, trusted, line_ptr, h.off_dcache + h.off_dcache_valid);
    let tag = fb.ins().load(types::I32, trusted, line_ptr, h.off_dcache + h.off_dcache_tag);
    let tag_masked = fb.ins().band_imm_s(tag, 0x1fff_fffc);
    let phys32 = fb.ins().ireduce(types::I32, phys_aligned);
    let expected_tag = fb.ins().band_imm_s(phys32, !0xFFFi64);

    let v_ok = fb.ins().icmp_imm_s(IntCC::NotEqual, valid, 0);
    let t_ok = fb.ins().icmp(IntCC::Equal, tag_masked, expected_tag);
    let vt_ok = fb.ins().band(v_ok, t_ok);
    let fast_hit = fb.ins().band(is_kseg0, vt_ok);

    let hit_blk = fb.create_block();
    let slow_blk = fb.create_block();
    let merge_blk = fb.create_block();

    fb.ins().brif(fast_hit, hit_blk, &[], slow_blk, &[]);

    // --- Fast DCache WRITE HIT (0 extra cycles, update word + set dirty = 1) ---
    fb.switch_to_block(hit_blk);
    let word_off = fb.ins().band_imm_s(phys_aligned, 0xC);
    let word_ptr = fb.ins().iadd(line_ptr, word_off);
    match kind {
        MEM_SW | MEM_SWC1 => {
            fb.ins()
                .store(trusted, store_val32, word_ptr, h.off_dcache + h.off_dcache_words);
        }
        MEM_SB => {
            let b0 = fb.ins().band_imm_s(phys_raw, 3);
            let b1 = fb.ins().bxor_imm_s(b0, 3);
            let sh = fb.ins().ishl_imm_s(b1, 3);
            let sh32 = fb.ins().ireduce(types::I32, sh);
            let sv = fb.ins().ishl(store_val32, sh32);
            let ff = fb.ins().iconst(types::I32, 0xFF);
            let mv = fb.ins().ishl(ff, sh32);
            let old = fb
                .ins()
                .load(types::I32, trusted, word_ptr, h.off_dcache + h.off_dcache_words);
            let nmask = fb.ins().bnot(mv);
            let kept = fb.ins().band(old, nmask);
            let ins_v = fb.ins().band(sv, mv);
            let comb = fb.ins().bor(kept, ins_v);
            fb.ins()
                .store(trusted, comb, word_ptr, h.off_dcache + h.off_dcache_words);
        }
        MEM_SH => {
            let h0 = fb.ins().band_imm_s(phys_raw, 2);
            let h1 = fb.ins().bxor_imm_s(h0, 2);
            let sh = fb.ins().ishl_imm_s(h1, 3);
            let sh32 = fb.ins().ireduce(types::I32, sh);
            let sv = fb.ins().ishl(store_val32, sh32);
            let ffff = fb.ins().iconst(types::I32, 0xFFFF);
            let mv = fb.ins().ishl(ffff, sh32);
            let old = fb
                .ins()
                .load(types::I32, trusted, word_ptr, h.off_dcache + h.off_dcache_words);
            let nmask = fb.ins().bnot(mv);
            let kept = fb.ins().band(old, nmask);
            let ins_v = fb.ins().band(sv, mv);
            let comb = fb.ins().bor(kept, ins_v);
            fb.ins()
                .store(trusted, comb, word_ptr, h.off_dcache + h.off_dcache_words);
        }
        _ => unreachable!(),
    }
    let one = fb.ins().iconst(types::I8, 1);
    fb.ins()
        .store(trusted, one, line_ptr, h.off_dcache + h.off_dcache_dirty);
    fb.ins().jump(merge_blk, &[]);

    // --- Slow path (KSEG0 DCache write miss OR KSEG1/MMIO/TLB) ---
    fb.switch_to_block(slow_blk);
    regs.flush_all_nonmut(fb, h);
    let mut miss_cyc = *cyc;
    miss_cyc.flush_to_ctx(fb, h);

    let meta = (kind as u32) | ((ds_tag as u32) << 8) | ((cyc.block_slack.min(0xFFFF)) << 16);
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
    let adj_c = if cyc.pending != 0 {
        fb.ins().iadd_imm_s(new_c, -(cyc.pending as i64))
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
    regs: &mut SsaGprCache,
    cyc: &mut CycleAcc,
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
    regs.flush_all(fb, h);
    cyc.flush_to_ctx(fb, h);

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
    regs.reload_all(fb, h);

    let ok_s = fb.ins().icmp_imm_s(IntCC::Equal, status, 0);
    let cont_blk = fb.create_block();
    let exit_blk = fb.create_block();
    fb.ins().brif(ok_s, cont_blk, &[], exit_blk, &[]);

    fb.switch_to_block(exit_blk);
    let is_exc = fb.ins().icmp_imm_s(IntCC::Equal, status, 1);
    let exc_blk = fb.create_block();
    let ev_blk = fb.create_block();
    fb.ins().brif(is_exc, exc_blk, &[], ev_blk, &[]);

    fb.switch_to_block(exc_blk);
    let exc_r = fb.ins().iconst(types::I8, EXIT_EXCEPTION as i64);
    fb.ins().store(trusted, exc_r, h.ctx_ptr, h.off_ctx_exit);
    fb.ins().return_(&[]);

    fb.switch_to_block(ev_blk);
    let ec = fb.use_var(h.v_cycles);
    let ec1 = fb.ins().iadd_imm_s(ec, 1);
    fb.def_var(h.v_cycles, ec1);
    match after_pc {
        Some(npc) => h.emit_return_imm(fb, npc, EXIT_CONTINUE),
        None => h.emit_return_val(fb, ds_target, EXIT_CONTINUE),
    }

    fb.switch_to_block(cont_blk);
}

#[allow(clippy::too_many_arguments)]
fn emit_cpu_op(
    fb: &mut FunctionBuilder,
    h: &CpuHelpers,
    regs: &mut SsaGprCache,
    cyc: &mut CycleAcc,
    pc: u64,
    op: u32,
    ds_tag: u8,
    ds_target: Value,
    after_pc: Option<u64>,
) {
    if op == 0 {
        return; // NOP
    }
    let trusted = MemFlagsData::new().with_notrap();
    let op_hi = op >> 26;
    let rs = ((op >> 21) & 0x1F) as usize;
    let rt = ((op >> 16) & 0x1F) as usize;
    let rd = ((op >> 11) & 0x1F) as usize;
    let sa = ((op >> 6) & 0x1F) as i64;
    let imm_u16 = op as u16;
    let imm_i16 = imm_u16 as i16;

    match op_hi {
        0 => {
            // SPECIAL
            match op & 0x3F {
                0 => {
                    // SLL
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        let v32 = fb.ins().ireduce(types::I32, v);
                        let s = if sa == 0 { v32 } else { fb.ins().ishl_imm_s(v32, sa) };
                        let res = fb.ins().sextend(types::I64, s);
                        regs.write(fb, h, rd, res);
                    }
                }
                2 => {
                    // SRL
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        let v32 = fb.ins().ireduce(types::I32, v);
                        let s = if sa == 0 { v32 } else { fb.ins().ushr_imm_s(v32, sa) };
                        let res = fb.ins().sextend(types::I64, s);
                        regs.write(fb, h, rd, res);
                    }
                }
                3 => {
                    // SRA (matches cpu_instructions::sra exact 64-bit shift then i32 sign-extend)
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        let s64 = if sa == 0 { v } else { fb.ins().sshr_imm_s(v, sa) };
                        let s32 = fb.ins().ireduce(types::I32, s64);
                        let res = fb.ins().sextend(types::I64, s32);
                        regs.write(fb, h, rd, res);
                    }
                }
                4 => {
                    // SLLV
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        let a = regs.read(fb, h, rs);
                        let v32 = fb.ins().ireduce(types::I32, v);
                        let a32 = fb.ins().ireduce(types::I32, a);
                        let s = fb.ins().ishl(v32, a32);
                        let res = fb.ins().sextend(types::I64, s);
                        regs.write(fb, h, rd, res);
                    }
                }
                6 => {
                    // SRLV
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        let a = regs.read(fb, h, rs);
                        let v32 = fb.ins().ireduce(types::I32, v);
                        let a32 = fb.ins().ireduce(types::I32, a);
                        let s = fb.ins().ushr(v32, a32);
                        let res = fb.ins().sextend(types::I64, s);
                        regs.write(fb, h, rd, res);
                    }
                }
                7 => {
                    // SRAV
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        let a = regs.read(fb, h, rs);
                        let amt = fb.ins().band_imm_s(a, 31);
                        let s64 = fb.ins().sshr(v, amt);
                        let s32 = fb.ins().ireduce(types::I32, s64);
                        let res = fb.ins().sextend(types::I64, s32);
                        regs.write(fb, h, rd, res);
                    }
                }
                15 => {} // SYNC
                16 => {
                    // MFHI
                    if rd != 0 {
                        let v = fb.ins().load(types::I64, trusted, h.dev_ptr, h.off_hi);
                        regs.write(fb, h, rd, v);
                    }
                }
                17 => {
                    // MTHI
                    let v = regs.read(fb, h, rs);
                    fb.ins().store(trusted, v, h.dev_ptr, h.off_hi);
                }
                18 => {
                    // MFLO
                    if rd != 0 {
                        let v = fb.ins().load(types::I64, trusted, h.dev_ptr, h.off_lo);
                        regs.write(fb, h, rd, v);
                    }
                }
                19 => {
                    // MTLO
                    let v = regs.read(fb, h, rs);
                    fb.ins().store(trusted, v, h.dev_ptr, h.off_lo);
                }
                20 => {
                    // DSLLV
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        let a = regs.read(fb, h, rs);
                        let res = fb.ins().ishl(v, a);
                        regs.write(fb, h, rd, res);
                    }
                }
                22 => {
                    // DSRLV
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        let a = regs.read(fb, h, rs);
                        let res = fb.ins().ushr(v, a);
                        regs.write(fb, h, rd, res);
                    }
                }
                23 => {
                    // DSRAV
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        let a = regs.read(fb, h, rs);
                        let res = fb.ins().sshr(v, a);
                        regs.write(fb, h, rd, res);
                    }
                }
                24 => {
                    // MULT (exact VR4300 quirk: rs as i64 * ((rt << 29) >> 29))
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
                    cyc.add(4);
                }
                25 => {
                    // MULTU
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
                    cyc.add(4);
                }
                26 => {
                    let a = regs.read(fb, h, rs);
                    let b = regs.read(fb, h, rt);
                    fb.ins().call(h.h_div, &[h.dev_ptr, a, b]);
                    cyc.add(36);
                }
                27 => {
                    let a = regs.read(fb, h, rs);
                    let b = regs.read(fb, h, rt);
                    fb.ins().call(h.h_divu, &[h.dev_ptr, a, b]);
                    cyc.add(36);
                }
                28 => {
                    let a = regs.read(fb, h, rs);
                    let b = regs.read(fb, h, rt);
                    fb.ins().call(h.h_dmult, &[h.dev_ptr, a, b]);
                    cyc.add(7);
                }
                29 => {
                    let a = regs.read(fb, h, rs);
                    let b = regs.read(fb, h, rt);
                    fb.ins().call(h.h_dmultu, &[h.dev_ptr, a, b]);
                    cyc.add(7);
                }
                30 => {
                    let a = regs.read(fb, h, rs);
                    let b = regs.read(fb, h, rt);
                    fb.ins().call(h.h_ddiv, &[h.dev_ptr, a, b]);
                    cyc.add(68);
                }
                31 => {
                    let a = regs.read(fb, h, rs);
                    let b = regs.read(fb, h, rt);
                    fb.ins().call(h.h_ddivu, &[h.dev_ptr, a, b]);
                    cyc.add(68);
                }
                33 => {
                    // ADDU
                    if rd != 0 {
                        let a = regs.read(fb, h, rs);
                        let b = regs.read(fb, h, rt);
                        let a32 = fb.ins().ireduce(types::I32, a);
                        let b32 = fb.ins().ireduce(types::I32, b);
                        let sum = fb.ins().iadd(a32, b32);
                        let res = fb.ins().sextend(types::I64, sum);
                        regs.write(fb, h, rd, res);
                    }
                }
                35 => {
                    // SUBU
                    if rd != 0 {
                        let a = regs.read(fb, h, rs);
                        let b = regs.read(fb, h, rt);
                        let a32 = fb.ins().ireduce(types::I32, a);
                        let b32 = fb.ins().ireduce(types::I32, b);
                        let diff = fb.ins().isub(a32, b32);
                        let res = fb.ins().sextend(types::I64, diff);
                        regs.write(fb, h, rd, res);
                    }
                }
                36 => {
                    if rd != 0 {
                        let a = regs.read(fb, h, rs);
                        let b = regs.read(fb, h, rt);
                        let res = fb.ins().band(a, b);
                        regs.write(fb, h, rd, res);
                    }
                }
                37 => {
                    if rd != 0 {
                        let a = regs.read(fb, h, rs);
                        let b = regs.read(fb, h, rt);
                        let res = fb.ins().bor(a, b);
                        regs.write(fb, h, rd, res);
                    }
                }
                38 => {
                    if rd != 0 {
                        let a = regs.read(fb, h, rs);
                        let b = regs.read(fb, h, rt);
                        let res = fb.ins().bxor(a, b);
                        regs.write(fb, h, rd, res);
                    }
                }
                39 => {
                    if rd != 0 {
                        let a = regs.read(fb, h, rs);
                        let b = regs.read(fb, h, rt);
                        let o = fb.ins().bor(a, b);
                        let res = fb.ins().bnot(o);
                        regs.write(fb, h, rd, res);
                    }
                }
                42 => {
                    if rd != 0 {
                        let a = regs.read(fb, h, rs);
                        let b = regs.read(fb, h, rt);
                        let c = fb.ins().icmp(IntCC::SignedLessThan, a, b);
                        let res = fb.ins().uextend(types::I64, c);
                        regs.write(fb, h, rd, res);
                    }
                }
                43 => {
                    if rd != 0 {
                        let a = regs.read(fb, h, rs);
                        let b = regs.read(fb, h, rt);
                        let c = fb.ins().icmp(IntCC::UnsignedLessThan, a, b);
                        let res = fb.ins().uextend(types::I64, c);
                        regs.write(fb, h, rd, res);
                    }
                }
                45 => {
                    // DADDU
                    if rd != 0 {
                        let a = regs.read(fb, h, rs);
                        let b = regs.read(fb, h, rt);
                        let res = fb.ins().iadd(a, b);
                        regs.write(fb, h, rd, res);
                    }
                }
                47 => {
                    // DSUBU
                    if rd != 0 {
                        let a = regs.read(fb, h, rs);
                        let b = regs.read(fb, h, rt);
                        let res = fb.ins().isub(a, b);
                        regs.write(fb, h, rd, res);
                    }
                }
                56 => {
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        let res = if sa == 0 { v } else { fb.ins().ishl_imm_s(v, sa) };
                        regs.write(fb, h, rd, res);
                    }
                }
                58 => {
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        let res = if sa == 0 { v } else { fb.ins().ushr_imm_s(v, sa) };
                        regs.write(fb, h, rd, res);
                    }
                }
                59 => {
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        let res = if sa == 0 { v } else { fb.ins().sshr_imm_s(v, sa) };
                        regs.write(fb, h, rd, res);
                    }
                }
                60 => {
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        let res = fb.ins().ishl_imm_s(v, 32 + sa);
                        regs.write(fb, h, rd, res);
                    }
                }
                62 => {
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        let res = fb.ins().ushr_imm_s(v, 32 + sa);
                        regs.write(fb, h, rd, res);
                    }
                }
                63 => {
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        let res = fb.ins().sshr_imm_s(v, 32 + sa);
                        regs.write(fb, h, rd, res);
                    }
                }
                _ => emit_exec_helper(fb, h, regs, cyc, pc, op, ds_tag, ds_target, after_pc),
            }
        }
        9 => {
            // ADDIU
            if rt != 0 {
                let a = regs.read(fb, h, rs);
                let a32 = fb.ins().ireduce(types::I32, a);
                let sum = fb.ins().iadd_imm_s(a32, imm_i16 as i64);
                let res = fb.ins().sextend(types::I64, sum);
                regs.write(fb, h, rt, res);
            }
        }
        10 => {
            // SLTI
            if rt != 0 {
                let a = regs.read(fb, h, rs);
                let c = fb.ins().icmp_imm_s(IntCC::SignedLessThan, a, imm_i16 as i64);
                let res = fb.ins().uextend(types::I64, c);
                regs.write(fb, h, rt, res);
            }
        }
        11 => {
            // SLTIU
            if rt != 0 {
                let a = regs.read(fb, h, rs);
                let c = fb.ins().icmp_imm_s(IntCC::UnsignedLessThan, a, imm_i16 as i64);
                let res = fb.ins().uextend(types::I64, c);
                regs.write(fb, h, rt, res);
            }
        }
        12 => {
            if rt != 0 {
                let a = regs.read(fb, h, rs);
                let res = fb.ins().band_imm_s(a, imm_u16 as i64);
                regs.write(fb, h, rt, res);
            }
        }
        13 => {
            if rt != 0 {
                let a = regs.read(fb, h, rs);
                let res = fb.ins().bor_imm_s(a, imm_u16 as i64);
                regs.write(fb, h, rt, res);
            }
        }
        14 => {
            if rt != 0 {
                let a = regs.read(fb, h, rs);
                let res = fb.ins().bxor_imm_s(a, imm_u16 as i64);
                regs.write(fb, h, rt, res);
            }
        }
        15 => {
            // LUI
            if rt != 0 {
                let val = ((imm_u16 as u32) << 16) as i32 as i64;
                let res = fb.ins().iconst(types::I64, val);
                regs.write(fb, h, rt, res);
            }
        }
        25 => {
            // DADDIU
            if rt != 0 {
                let a = regs.read(fb, h, rs);
                let res = fb.ins().iadd_imm_s(a, imm_i16 as i64);
                regs.write(fb, h, rt, res);
            }
        }
        32 => emit_dcache_load(fb, h, regs, cyc, pc, op, MEM_LB, ds_tag, ds_target, after_pc),
        33 => emit_dcache_load(fb, h, regs, cyc, pc, op, MEM_LH, ds_tag, ds_target, after_pc),
        35 => emit_dcache_load(fb, h, regs, cyc, pc, op, MEM_LW, ds_tag, ds_target, after_pc),
        36 => emit_dcache_load(fb, h, regs, cyc, pc, op, MEM_LBU, ds_tag, ds_target, after_pc),
        37 => emit_dcache_load(fb, h, regs, cyc, pc, op, MEM_LHU, ds_tag, ds_target, after_pc),
        39 => emit_dcache_load(fb, h, regs, cyc, pc, op, MEM_LWU, ds_tag, ds_target, after_pc),
        40 => emit_dcache_store(fb, h, regs, cyc, pc, op, MEM_SB, ds_tag, ds_target, after_pc),
        41 => emit_dcache_store(fb, h, regs, cyc, pc, op, MEM_SH, ds_tag, ds_target, after_pc),
        43 => emit_dcache_store(fb, h, regs, cyc, pc, op, MEM_SW, ds_tag, ds_target, after_pc),
        49 => emit_dcache_load(fb, h, regs, cyc, pc, op, MEM_LWC1, ds_tag, ds_target, after_pc),
        57 => emit_dcache_store(fb, h, regs, cyc, pc, op, MEM_SWC1, ds_tag, ds_target, after_pc),
        16 => {
            // Inline MFC0 (rs=0) and fast-helper MTC0 (rs=4)
            match rs {
                0 => {
                    // MFC0: rd=9 (COUNT), or direct cop0.regs[rd], or helper for RANDOM/latch
                    if rt != 0 {
                        if rd == device::cop0::COP0_COUNT_REG {
                            cyc.flush_to_var(fb, h);
                            let c = fb.use_var(h.v_cycles);
                            let sh = fb.ins().ushr_imm_s(c, 1);
                            let v32 = fb.ins().ireduce(types::I32, sh);
                            let res = fb.ins().sextend(types::I64, v32);
                            regs.write(fb, h, rt, res);
                        } else if rd != 1 && !matches!(rd, 7 | 21 | 22 | 23 | 24 | 25 | 31) {
                            let v32 = fb.ins().load(
                                types::I32,
                                trusted,
                                h.dev_ptr,
                                h.off_cop0_regs + (rd as i32) * 8,
                            );
                            let res = fb.ins().sextend(types::I64, v32);
                            regs.write(fb, h, rt, res);
                        } else {
                            emit_exec_helper(fb, h, regs, cyc, pc, op, ds_tag, ds_target, after_pc);
                        }
                    }
                }
                4 => {
                    // MTC0: inline fast-path for COP0_STATUS_REG (__osDisableInt / __osRestoreInt)
                    if rd == device::cop0::COP0_STATUS_REG {
                        let val = regs.read(fb, h, rt);
                        let old_status = fb.ins().load(types::I64, trusted, h.dev_ptr, h.off_cop0_status);
                        let kept = fb.ins().band_imm_s(old_status, !(COP0_STATUS_WRITE_MASK as i64));
                        let masked = fb.ins().band_imm_s(val, COP0_STATUS_WRITE_MASK as i64);
                        let new_status = fb.ins().bor(kept, masked);

                        // Fast path safe iff CU1/FR unchanged AND (interrupts disabled OR no pending MI/CAUSE int)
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
                        cyc.flush_to_var(fb, h);
                        fb.ins().brif(fast_ok, fast_blk, &[], slow_blk, &[]);

                        fb.switch_to_block(fast_blk);
                        fb.ins().store(trusted, val, h.dev_ptr, h.off_cop0_latch);
                        fb.ins().store(trusted, new_status, h.dev_ptr, h.off_cop0_status);
                        fb.ins().jump(merge_blk, &[]);

                        fb.switch_to_block(slow_blk);
                        regs.flush_all_nonmut(fb, h);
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
                        // Other COP0 regs: fast helper (stays in JIT block unless interrupt/event)
                        regs.flush_all(fb, h);
                        cyc.flush_to_ctx(fb, h);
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
                        let cont_blk = fb.create_block();
                        fb.ins().brif(exited, h.ret_blk, &[], cont_blk, &[]);
                        fb.switch_to_block(cont_blk);
                    }
                }
                _ => emit_exec_helper(fb, h, regs, cyc, pc, op, ds_tag, ds_target, after_pc),
            }
        }
        17 => emit_cop1_op(fb, h, regs, cyc, pc, op, ds_tag, ds_target, after_pc),
        _ => emit_exec_helper(fb, h, regs, cyc, pc, op, ds_tag, ds_target, after_pc),
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_cop1_op(
    fb: &mut FunctionBuilder,
    h: &CpuHelpers,
    regs: &mut SsaGprCache,
    cyc: &mut CycleAcc,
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
            // MFC1
            if ft != 0 {
                let w = fb.ins().load(types::I32, trusted, h.dev_ptr, h.fgr_word_offset(fs));
                let res = fb.ins().sextend(types::I64, w);
                regs.write(fb, h, ft, res);
            }
        }
        1 => {
            // DMFC1
            if ft != 0 {
                let d = fb.ins().load(types::I64, trusted, h.dev_ptr, h.fgr_fs_offset(fs));
                regs.write(fb, h, ft, d);
            }
        }
        4 => {
            // MTC1
            let v = regs.read(fb, h, ft);
            let w = fb.ins().ireduce(types::I32, v);
            fb.ins().store(trusted, w, h.dev_ptr, h.fgr_word_offset(fs));
        }
        5 => {
            // DMTC1
            let v = regs.read(fb, h, ft);
            fb.ins().store(trusted, v, h.dev_ptr, h.fgr_fs_offset(fs));
        }
        16 => {
            // FMT = S (f32)
            // Note: get_fs reads low 32 bits of fgr[fs_index(fs)]; get_ft reads low 32 bits of fgr[ft];
            // set_fd writes u64 zero-extended bits into fgr[fd] (clearing upper 32 bits)!
            match funct {
                0 | 1 | 2 | 3 => {
                    let a = fb.ins().load(types::F32, trusted, h.dev_ptr, h.fgr_fs_offset(fs));
                    let b = fb.ins().load(types::F32, trusted, h.dev_ptr, h.fgr_raw_offset(ft));
                    let (res, extra) = match funct {
                        0 => (fb.ins().fadd(a, b), 2),
                        1 => (fb.ins().fsub(a, b), 2),
                        2 => (fb.ins().fmul(a, b), 4),
                        _ => (fb.ins().fdiv(a, b), 28),
                    };
                    let bits32 = fb.ins().bitcast(types::I32, MemFlagsData::new(), res);
                    let bits64 = fb.ins().uextend(types::I64, bits32);
                    fb.ins().store(trusted, bits64, h.dev_ptr, h.fgr_raw_offset(fd));
                    cyc.add(extra);
                }
                4 => {
                    let a = fb.ins().load(types::F32, trusted, h.dev_ptr, h.fgr_fs_offset(fs));
                    let res = fb.ins().sqrt(a);
                    let bits32 = fb.ins().bitcast(types::I32, MemFlagsData::new(), res);
                    let bits64 = fb.ins().uextend(types::I64, bits32);
                    fb.ins().store(trusted, bits64, h.dev_ptr, h.fgr_raw_offset(fd));
                    cyc.add(28);
                }
                5 => {
                    let a = fb.ins().load(types::F32, trusted, h.dev_ptr, h.fgr_fs_offset(fs));
                    let res = fb.ins().fabs(a);
                    let bits32 = fb.ins().bitcast(types::I32, MemFlagsData::new(), res);
                    let bits64 = fb.ins().uextend(types::I64, bits32);
                    fb.ins().store(trusted, bits64, h.dev_ptr, h.fgr_raw_offset(fd));
                    cyc.add(2);
                }
                6 => {
                    // MOV.S copies the whole 64-bit register
                    let v = fb.ins().load(types::I64, trusted, h.dev_ptr, h.fgr_fs_offset(fs));
                    fb.ins().store(trusted, v, h.dev_ptr, h.fgr_raw_offset(fd));
                }
                7 => {
                    let a = fb.ins().load(types::F32, trusted, h.dev_ptr, h.fgr_fs_offset(fs));
                    let res = fb.ins().fneg(a);
                    let bits32 = fb.ins().bitcast(types::I32, MemFlagsData::new(), res);
                    let bits64 = fb.ins().uextend(types::I64, bits32);
                    fb.ins().store(trusted, bits64, h.dev_ptr, h.fgr_raw_offset(fd));
                }
                33 => {
                    // CVT.D.S
                    let a = fb.ins().load(types::F32, trusted, h.dev_ptr, h.fgr_fs_offset(fs));
                    let res = fb.ins().fpromote(types::F64, a);
                    fb.ins().store(trusted, res, h.dev_ptr, h.fgr_raw_offset(fd));
                    cyc.add(4);
                }
                48..=63 => {
                    // C.cond.S (subnormal-preserving helper)
                    let op_v = fb.ins().iconst(types::I32, op as i64);
                    fb.ins().call(h.h_c_cond_s, &[h.dev_ptr, op_v]);
                }
                _ => emit_exec_helper(fb, h, regs, cyc, pc, op, ds_tag, ds_target, after_pc),
            }
        }
        17 => {
            // FMT = D (f64)
            match funct {
                0 | 1 | 2 | 3 => {
                    let a = fb.ins().load(types::F64, trusted, h.dev_ptr, h.fgr_fs_offset(fs));
                    let b = fb.ins().load(types::F64, trusted, h.dev_ptr, h.fgr_raw_offset(ft));
                    let (res, extra) = match funct {
                        0 => (fb.ins().fadd(a, b), 2),
                        1 => (fb.ins().fsub(a, b), 2),
                        2 => (fb.ins().fmul(a, b), 7),
                        _ => (fb.ins().fdiv(a, b), 57),
                    };
                    fb.ins().store(trusted, res, h.dev_ptr, h.fgr_raw_offset(fd));
                    cyc.add(extra);
                }
                4 => {
                    let a = fb.ins().load(types::F64, trusted, h.dev_ptr, h.fgr_fs_offset(fs));
                    let res = fb.ins().sqrt(a);
                    fb.ins().store(trusted, res, h.dev_ptr, h.fgr_raw_offset(fd));
                    cyc.add(57);
                }
                5 => {
                    let a = fb.ins().load(types::F64, trusted, h.dev_ptr, h.fgr_fs_offset(fs));
                    let res = fb.ins().fabs(a);
                    fb.ins().store(trusted, res, h.dev_ptr, h.fgr_raw_offset(fd));
                    cyc.add(2);
                }
                6 => {
                    let v = fb.ins().load(types::I64, trusted, h.dev_ptr, h.fgr_fs_offset(fs));
                    fb.ins().store(trusted, v, h.dev_ptr, h.fgr_raw_offset(fd));
                }
                7 => {
                    let a = fb.ins().load(types::F64, trusted, h.dev_ptr, h.fgr_fs_offset(fs));
                    let res = fb.ins().fneg(a);
                    fb.ins().store(trusted, res, h.dev_ptr, h.fgr_raw_offset(fd));
                }
                32 => {
                    // CVT.S.D
                    let a = fb.ins().load(types::F64, trusted, h.dev_ptr, h.fgr_fs_offset(fs));
                    let res = fb.ins().fdemote(types::F32, a);
                    let bits32 = fb.ins().bitcast(types::I32, MemFlagsData::new(), res);
                    let bits64 = fb.ins().uextend(types::I64, bits32);
                    fb.ins().store(trusted, bits64, h.dev_ptr, h.fgr_raw_offset(fd));
                    cyc.add(4);
                }
                48..=63 => {
                    let op_v = fb.ins().iconst(types::I32, op as i64);
                    fb.ins().call(h.h_c_cond_d, &[h.dev_ptr, op_v]);
                }
                _ => emit_exec_helper(fb, h, regs, cyc, pc, op, ds_tag, ds_target, after_pc),
            }
        }
        20 => {
            // FMT = W (i32)
            match funct {
                32 => {
                    // CVT.S.W
                    let a = fb.ins().load(types::I32, trusted, h.dev_ptr, h.fgr_fs_offset(fs));
                    let res = fb.ins().fcvt_from_sint(types::F32, a);
                    let bits32 = fb.ins().bitcast(types::I32, MemFlagsData::new(), res);
                    let bits64 = fb.ins().uextend(types::I64, bits32);
                    fb.ins().store(trusted, bits64, h.dev_ptr, h.fgr_raw_offset(fd));
                    cyc.add(4);
                }
                33 => {
                    // CVT.D.W
                    let a = fb.ins().load(types::I32, trusted, h.dev_ptr, h.fgr_fs_offset(fs));
                    let res = fb.ins().fcvt_from_sint(types::F64, a);
                    fb.ins().store(trusted, res, h.dev_ptr, h.fgr_raw_offset(fd));
                    cyc.add(4);
                }
                _ => emit_exec_helper(fb, h, regs, cyc, pc, op, ds_tag, ds_target, after_pc),
            }
        }
        21 => {
            // FMT = L (i64)
            match funct {
                32 => {
                    let a = fb.ins().load(types::I64, trusted, h.dev_ptr, h.fgr_fs_offset(fs));
                    let res = fb.ins().fcvt_from_sint(types::F32, a);
                    let bits32 = fb.ins().bitcast(types::I32, MemFlagsData::new(), res);
                    let bits64 = fb.ins().uextend(types::I64, bits32);
                    fb.ins().store(trusted, bits64, h.dev_ptr, h.fgr_raw_offset(fd));
                    cyc.add(4);
                }
                33 => {
                    let a = fb.ins().load(types::I64, trusted, h.dev_ptr, h.fgr_fs_offset(fs));
                    let res = fb.ins().fcvt_from_sint(types::F64, a);
                    fb.ins().store(trusted, res, h.dev_ptr, h.fgr_raw_offset(fd));
                    cyc.add(4);
                }
                _ => emit_exec_helper(fb, h, regs, cyc, pc, op, ds_tag, ds_target, after_pc),
            }
        }
        _ => emit_exec_helper(fb, h, regs, cyc, pc, op, ds_tag, ds_target, after_pc),
    }
}

// ============================================================================
// Exact single-step interpreter helper (mirrors cpu::run_interpreter)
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

    if let Some(virt_address) = cached {
        let line_index = device::cache::icache_line(virt_address);
        if !device::cache::icache_hit(device, line_index, device.cpu.pc_phys) {
            device::cache::icache_fill(device, line_index, device.cpu.pc_phys);
        }
        let item = ((device.cpu.pc_phys >> 2) & 7) as usize;
        let opcode = device.memory.icache[line_index].words[item];
        // Decode directly from `words[item]` so lines filled by `cpu_helper_icache_fill`
        // (which skips decoding `icache.instruction`) execute identically!
        device::cpu::decode_opcode(device, opcode)(device, opcode);
    } else {
        let opcode = device.memory.memory_map_read[(device.cpu.pc_phys >> 16) as usize](
            device,
            device.cpu.pc_phys,
            device::memory::AccessSize::Word,
        );
        device::cpu::decode_opcode(device, opcode)(device, opcode);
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
// Main CPU JIT execution loop & differential lockstep verifier
// ============================================================================

pub fn run(device: &mut device::Device) {
    if device.jit.verify_cpu {
        run_verified(device);
        return;
    }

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
    let trampoline = jit.trampoline;

    while device.cpu.running {
        // Ultra-fast L1 dispatch -> tail-chained superblocks stay inside native code across
        // jumps/calls until an event fires, an uncompiled block is hit, or code is invalidated!
        let mut ran_block = false;
        if !device.jit.cpu_any_dirty {
            let pc = ctx.pc;
            let entry = jit.l1[((pc >> 2) as usize) & L1_CACHE_MASK];
            if entry.pc == pc {
                unsafe {
                    trampoline(
                        device as *mut device::Device,
                        &mut ctx as *mut CpuJitCtx,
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
                jit.flush_dirty(
                    &device.rdram.mem,
                    &device.memory.icache,
                    &mut device.jit.cpu_code_pages,
                    &mut device.jit.cpu_code_words,
                    &mut device.jit.cpu_dirty_pages,
                    &mut device.jit.cpu_invalidate_all,
                    &mut device.jit.cpu_verify_all,
                );
                device.jit.cpu_any_dirty = false;
            }

            // Only JIT sign-extended KSEG0 RDRAM code when not mid-delay-slot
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
            let func = jit.lookup_or_queue(
                &device.rdram.mem,
                &device.memory.icache,
                &mut device.jit.cpu_code_pages,
                &mut device.jit.cpu_code_words,
                pc,
                fr_mode,
                ctx.cycles,
            );
            if func == 0 {
                // Cold or compiling in background: interpret 1 basic block (zero stall!)
                device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] = ctx.cycles;
                device.cpu.pc = ctx.pc;
                let mut steps = 0u32;
                while device.cpu.running && steps < 32 {
                    let prev_pc = device.cpu.pc;
                    step_cpu_interpreter_one(device);
                    steps += 1;
                    if device.cpu.branch_state.state == device::cpu::State::Step
                        && device.cpu.pc != prev_pc.wrapping_add(4)
                    {
                        break;
                    }
                }
                // Finish any delay slot and advance to next branch target or already-cached block
                // so hardware events don't flood the background compiler with mid-block PCs!
                let mut tail = 0u32;
                while device.cpu.running && tail < 16 {
                    if device.cpu.branch_state.state == device::cpu::State::Step {
                        let cur_pc = device.cpu.pc;
                        let e = jit.l1[((cur_pc >> 2) as usize) & L1_CACHE_MASK];
                        if e.pc == cur_pc {
                            break;
                        }
                    }
                    let prev_pc = device.cpu.pc;
                    step_cpu_interpreter_one(device);
                    tail += 1;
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
                    if !device.jit.cpu_any_dirty {
                        jit.drain_results(
                            &device.rdram.mem,
                            &device.memory.icache,
                            &mut device.jit.cpu_code_pages,
                            &mut device.jit.cpu_code_words,
                        );
                    }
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
                if !device.jit.cpu_any_dirty {
                    jit.drain_results(
                        &device.rdram.mem,
                        &device.memory.icache,
                        &mut device.jit.cpu_code_pages,
                        &mut device.jit.cpu_code_words,
                    );
                }
            }
            EXIT_NEAR_EVENT => {
                device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] = ctx.cycles;
                device.cpu.pc = ctx.pc;
                if device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] > device.cpu.next_event_count {
                    device::events::trigger_event(device);
                } else {
                    let target_event = device.cpu.next_event_count;
                    let mut steps = 0u32;
                    while device.cpu.running
                        && device.cpu.next_event_count == target_event
                        && device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] <= target_event
                        && steps < 256
                    {
                        step_cpu_interpreter_one(device);
                        steps += 1;
                    }
                }
                // Finish any delay slot and advance to next branch target or already-cached block
                // so hardware events don't flood the background compiler with mid-block PCs!
                let mut tail = 0u32;
                while device.cpu.running && tail < 16 {
                    if device.cpu.branch_state.state == device::cpu::State::Step {
                        let cur_pc = device.cpu.pc;
                        let e = jit.l1[((cur_pc >> 2) as usize) & L1_CACHE_MASK];
                        if e.pc == cur_pc {
                            break;
                        }
                    }
                    let prev_pc = device.cpu.pc;
                    step_cpu_interpreter_one(device);
                    tail += 1;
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
                if !device.jit.cpu_any_dirty {
                    jit.drain_results(
                        &device.rdram.mem,
                        &device.memory.icache,
                        &mut device.jit.cpu_code_pages,
                        &mut device.jit.cpu_code_words,
                    );
                }
            }
            EXIT_INTERP_STEP => {
                device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] = ctx.cycles;
                device.cpu.pc = ctx.pc;
                step_cpu_interpreter_one(device);
                // Finish any delay slot and advance to next branch target or already-cached block
                // so hardware events don't flood the background compiler with mid-block PCs!
                let mut tail = 0u32;
                while device.cpu.running && tail < 16 {
                    if device.cpu.branch_state.state == device::cpu::State::Step {
                        let cur_pc = device.cpu.pc;
                        let e = jit.l1[((cur_pc >> 2) as usize) & L1_CACHE_MASK];
                        if e.pc == cur_pc {
                            break;
                        }
                    }
                    let prev_pc = device.cpu.pc;
                    step_cpu_interpreter_one(device);
                    tail += 1;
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

/// Differential lockstep verifier (`GOPHER64_VERIFY_CPU_JIT=1`):
/// Before every JIT superblock, snapshots CPU registers + DCache + ICache; runs the JIT
/// superblock; if no external IO / RDRAM writeback occurred, re-runs the exact same range
/// in the reference interpreter and asserts bit-exact & cycle-exact equality!
fn run_verified(device: &mut device::Device) {
    let mut jit = device
        .jit
        .cpu
        .take()
        .unwrap_or_else(|| Box::new(CpuJit::new(true)));

    device.cpu.running = true;
    let verify_tail = std::env::var_os("GOPHER64_VERIFY_TAIL").is_some();
    let rdram_limit = device.rdram.mem.len() as u64;
    let trampoline = jit.trampoline;
    let mut verified_blocks: u64 = 0;
    let mut total_blocks: u64 = 0;

    while device.cpu.running {
        if device.jit.cpu_any_dirty {
            jit.flush_dirty(
                &device.rdram.mem,
                &device.memory.icache,
                &mut device.jit.cpu_code_pages,
                &mut device.jit.cpu_code_words,
                &mut device.jit.cpu_dirty_pages,
                &mut device.jit.cpu_invalidate_all,
                &mut device.jit.cpu_verify_all,
            );
            device.jit.cpu_any_dirty = false;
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
        let func = jit.get_or_compile_sync(
            &device.rdram.mem,
            &device.memory.icache,
            &mut device.jit.cpu_code_pages,
            &mut device.jit.cpu_code_words,
            pc,
            fr_mode,
            verify_tail,
        );
        if func == 0 {
            step_cpu_interpreter_one(device);
            continue;
        }

        let pre_gpr = device.cpu.gpr;
        let pre_hi = device.cpu.hi;
        let pre_lo = device.cpu.lo;
        let pre_pc = device.cpu.pc;
        let pre_count = device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG];
        let pre_status = device.cpu.cop0.regs[device::cop0::COP0_STATUS_REG];
        let pre_latch = device.cpu.cop0.reg_latch;
        let pre_fgr = device.cpu.cop1.fgr;
        let pre_fcr31 = device.cpu.cop1.fcr31;
        let pre_dcache = device.memory.dcache;
        let pre_icache_tags: [(bool, u32); 512] =
            std::array::from_fn(|i| (device.memory.icache[i].valid, device.memory.icache[i].tag));
        let pre_icache_words: [[u32; 8]; 512] =
            std::array::from_fn(|i| device.memory.icache[i].words);

        let mut ctx = CpuJitCtx {
            cycles: pre_count,
            next_event: device.cpu.next_event_count,
            pc: pre_pc,
            exit_reason: EXIT_CONTINUE,
            had_external_io: 0,
            _pad: [0; 6],
        };

        unsafe {
            trampoline(
                device as *mut device::Device,
                &mut ctx as *mut CpuJitCtx,
                ctx.cycles,
                ctx.next_event,
                jit.l1.as_ptr(),
                func,
            );
        }
        total_blocks += 1;

        let advanced = ctx.cycles > pre_count || ctx.pc != pre_pc;
        if ctx.had_external_io == 0
            && advanced
            && matches!(ctx.exit_reason, EXIT_CONTINUE | EXIT_NEAR_EVENT)
            && ctx.cycles <= device.cpu.next_event_count
        {
            let jit_gpr = device.cpu.gpr;
            let jit_hi = device.cpu.hi;
            let jit_lo = device.cpu.lo;
            let jit_pc = ctx.pc;
            let jit_count = ctx.cycles;
            let jit_status = device.cpu.cop0.regs[device::cop0::COP0_STATUS_REG];
            let jit_latch = device.cpu.cop0.reg_latch;
            let jit_fgr = device.cpu.cop1.fgr;
            let jit_fcr31 = device.cpu.cop1.fcr31;
            let jit_dcache = device.memory.dcache;

            // Restore pre-block state and step interpreter until COUNT reaches jit_count
            device.cpu.gpr = pre_gpr;
            device.cpu.hi = pre_hi;
            device.cpu.lo = pre_lo;
            device.cpu.pc = pre_pc;
            device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] = pre_count;
            device.cpu.cop0.regs[device::cop0::COP0_STATUS_REG] = pre_status;
            device.cpu.cop0.reg_latch = pre_latch;
            device.cpu.cop1.fgr = pre_fgr;
            device.cpu.cop1.fcr31 = pre_fcr31;
            device.memory.dcache = pre_dcache;
            for i in 0..512 {
                device.memory.icache[i].valid = pre_icache_tags[i].0;
                device.memory.icache[i].tag = pre_icache_tags[i].1;
                device.memory.icache[i].words = pre_icache_words[i];
            }

            let mut guard = 0u32;
            while device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] < jit_count
                && guard < 10_000_000
            {
                step_cpu_interpreter_one(device);
                guard += 1;
            }
            while device.cpu.branch_state.state != device::cpu::State::Step && guard < 10_000_000 {
                step_cpu_interpreter_one(device);
                guard += 1;
            }

            assert_eq!(
                jit_count, device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG],
                "CPU JIT COUNT mismatch! start_pc={:#x} jit_pc={:#x} interp_pc={:#x} jit_c={} interp_c={}",
                pre_pc, jit_pc, device.cpu.pc, jit_count, device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG]
            );
            assert_eq!(
                jit_pc, device.cpu.pc,
                "CPU JIT PC mismatch! start_pc={:#x} jit_pc={:#x} interp_pc={:#x}",
                pre_pc, jit_pc, device.cpu.pc
            );
            for r in 0..32 {
                if jit_gpr[r] != device.cpu.gpr[r] {
                    eprintln!(
                        "MISMATCH GPR[{}] start_pc={:#x} end_pc={:#x} jit={:#x} interp={:#x} pre={:#x}",
                        r, pre_pc, jit_pc, jit_gpr[r], device.cpu.gpr[r], pre_gpr[r]
                    );
                    let base = (pre_pc & 0x1FFF_FFFF) as usize;
                    for k in 0..16 {
                        let w = read_rdram_word(&device.rdram.mem, (base + k * 4) as u64);
                        eprintln!(
                            "  {:#010x}: {:#010x} op={:2} rs={:2} rt={:2} rd={:2} sa={:2} fn={:2} imm={:#06x}",
                            (pre_pc as u32).wrapping_add((k * 4) as u32),
                            w, w >> 26, (w >> 21) & 31, (w >> 16) & 31, (w >> 11) & 31, (w >> 6) & 31, w & 63, w & 0xFFFF
                        );
                    }
                }
                assert_eq!(
                    jit_gpr[r], device.cpu.gpr[r],
                    "CPU JIT GPR[{}] mismatch! start_pc={:#x} end_pc={:#x} jit={:#x} interp={:#x}",
                    r, pre_pc, jit_pc, jit_gpr[r], device.cpu.gpr[r]
                );
            }
            assert_eq!(jit_hi, device.cpu.hi, "CPU JIT HI mismatch at {:#x}", pre_pc);
            assert_eq!(jit_lo, device.cpu.lo, "CPU JIT LO mismatch at {:#x}", pre_pc);
            assert_eq!(
                jit_status, device.cpu.cop0.regs[device::cop0::COP0_STATUS_REG],
                "CPU JIT COP0_STATUS mismatch at {:#x}", pre_pc
            );
            assert_eq!(
                jit_latch, device.cpu.cop0.reg_latch,
                "CPU JIT COP0 reg_latch mismatch at {:#x}", pre_pc
            );
            assert_eq!(jit_fcr31, device.cpu.cop1.fcr31, "CPU JIT FCR31 mismatch at {:#x}", pre_pc);
            for f in 0..32 {
                assert_eq!(
                    jit_fgr[f], device.cpu.cop1.fgr[f],
                    "CPU JIT FGR[{}] mismatch! start_pc={:#x} end_pc={:#x} jit={:#018x} interp={:#018x}",
                    f, pre_pc, jit_pc, jit_fgr[f], device.cpu.cop1.fgr[f]
                );
            }
            for i in 0..512 {
                assert_eq!(
                    (jit_dcache[i].valid, jit_dcache[i].dirty, jit_dcache[i].tag, jit_dcache[i].words),
                    (
                        device.memory.dcache[i].valid,
                        device.memory.dcache[i].dirty,
                        device.memory.dcache[i].tag,
                        device.memory.dcache[i].words
                    ),
                    "CPU JIT DCache[{}] mismatch! start_pc={:#x} end_pc={:#x}",
                    i, pre_pc, jit_pc
                );
            }

            verified_blocks += 1;
            if verified_blocks % 25_000 == 0 {
                eprintln!(
                    "[CPU-VERIFY] passed {verified_blocks} verified superblocks ({total_blocks} total)"
                );
            }
        }

        // Apply post-JIT state and handle exit reason
        device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] = ctx.cycles;
        device.cpu.pc = ctx.pc;
        match ctx.exit_reason {
            EXIT_CONTINUE => {
                if device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] > device.cpu.next_event_count
                {
                    device::events::trigger_event(device);
                }
            }
            EXIT_EVENT | EXIT_EXCEPTION => {
                if device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] > device.cpu.next_event_count
                {
                    device::events::trigger_event(device);
                }
            }
            EXIT_NEAR_EVENT => {
                if device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] > device.cpu.next_event_count
                {
                    device::events::trigger_event(device);
                } else {
                    let target_event = device.cpu.next_event_count;
                    let mut steps = 0u32;
                    while device.cpu.running
                        && device.cpu.next_event_count == target_event
                        && device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] <= target_event
                        && steps < 256
                    {
                        step_cpu_interpreter_one(device);
                        steps += 1;
                    }
                }
            }
            EXIT_INTERP_STEP => {
                step_cpu_interpreter_one(device);
                // Finish any delay slot and advance to next branch target or already-cached block
                // so hardware events don't flood the background compiler with mid-block PCs!
                let mut tail = 0u32;
                while device.cpu.running && tail < 16 {
                    if device.cpu.branch_state.state == device::cpu::State::Step {
                        let cur_pc = device.cpu.pc;
                        let e = jit.l1[((cur_pc >> 2) as usize) & L1_CACHE_MASK];
                        if e.pc == cur_pc {
                            break;
                        }
                    }
                    let prev_pc = device.cpu.pc;
                    step_cpu_interpreter_one(device);
                    tail += 1;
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
            }
            _ => unreachable!(),
        }
    }

    device.jit.cpu = Some(jit);
}
